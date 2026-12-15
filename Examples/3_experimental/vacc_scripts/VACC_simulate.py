"""Simulate the Clark et al. (2021) cultures with giFBA or MICOM on the VACC.

One SLURM array task simulates every `n_tasks`-th culture (round-robin, so each task
gets a similar mix of richness) for one method and one taxonomic rank, and appends one
row per culture to `results/<method>_<rank>/task_<id>.csv`. Re-running a task skips
cultures that already have a row, so a timed-out task can simply be resubmitted.

Inputs, all from `build_community_dataframes.ipynb` and `generate_min_med.ipynb`:
    data/communities_<rank>.csv    members and renormalized abundances per culture
    data/models_<rank>/            merged models from micom.workflows.build_database
    data/DM38_min_medium.csv       medium shared by both methods (giFBA sign convention)

Both methods drop members below `--cutoff` relative abundance (0.001, as in the MICOM
paper) and renormalize. SCFA rates are reported per gram of total community biomass:
    <scfa>_production  sum over members of abundance * secretion flux, the same
                       quantity as micom.measures.production_rates
    <scfa>_net         sum over members of abundance * exchange flux (secretion > 0)

Usage:
    python VACC_simulate.py --method gifba --rank species
    python VACC_simulate.py --method micom --rank genus --task-id 3 --n-tasks 50
"""

import argparse
import os
import time
import traceback
from pathlib import Path

import cobra as cb
import numpy as np
import pandas as pd

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = EXPERIMENT_DIR / "data"
RESULTS_DIR = EXPERIMENT_DIR / "results"

# measured SCFA -> giFBA exchange IDs (lactate sums both isomers)
SCFA_EXCHANGES: dict[str, list[str]] = {
    "acetate": ["EX_ac(e)"],
    "butyrate": ["EX_but(e)"],
    "lactate": ["EX_lac_L(e)", "EX_lac_D(e)"],
    "succinate": ["EX_succ(e)"],
}
BIOMASS_EXCHANGE = "EX_biomass(e)"
RESULT_COLUMNS: list[str] = (
    ["sample_id", "method", "rank", "n_members", "status", "error", "seconds",
     "iter_converged", "periodicity", "n_fba_calls"]
    + [f"{scfa}_{kind}" for scfa in SCFA_EXCHANGES for kind in ("production", "net")]
)


def micom_metabolite(exchange_id: str) -> str:
    """Convert an AGORA exchange ID to MICOM's medium metabolite ID, e.g. `but_m`."""
    return exchange_id.removeprefix("EX_").replace("(e)", "_m")


def load_communities(rank: str, paper_only: bool) -> pd.DataFrame:
    """Load the community table for `rank`, optionally restricted to the MICOM paper's cultures.

    Args:
        rank: `species` or `genus`.
        paper_only: Keep only cultures with `in_micom_paper` in the measurements table.

    Returns:
        One row per culture and member with `sample_id`, `id`, `<rank>` and `abundance`.
    """
    table = pd.read_csv(DATA_DIR / f"communities_{rank}.csv")
    if paper_only:
        meas = pd.read_csv(DATA_DIR / "community_measurements.csv")
        keep = meas.loc[meas["in_micom_paper"], "sample_id"]
        table = table[table["sample_id"].isin(keep)]
    return table[["sample_id", "id", rank, "abundance"]]


def apply_cutoff(members: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """Drop members below `cutoff` relative abundance and renormalize the rest."""
    members = members[members["abundance"] > cutoff].copy()
    members["abundance"] /= members["abundance"].sum()
    return members


def model_file(rank: str, taxon: str) -> Path:
    """Path of a merged model, named the way `micom.workflows.build_database` names it."""
    model_id = pd.Series([taxon]).str.replace(r"[^\w\_]", "_", regex=True).iloc[0]
    return DATA_DIR / f"models_{rank}" / f"{model_id}.json"


def load_medium() -> dict[str, float]:
    """Read the minimal medium as giFBA media: exchange ID -> negative uptake flux."""
    medium = pd.read_csv(DATA_DIR / "DM38_min_medium.csv")
    return dict(zip(medium["reaction"], medium["flux"].astype(float)))


class ModelCache:
    """Load each merged model once per task and hand out copies."""

    def __init__(self, rank: str, solver: str) -> None:
        self.rank = rank
        self.solver = solver
        self._models: dict[str, cb.Model] = {}

    def get(self, taxon: str) -> cb.Model:
        """Return a fresh copy of the merged model for `taxon`."""
        if taxon not in self._models:
            model = cb.io.load_json_model(str(model_file(self.rank, taxon)))
            model.solver = self.solver
            self._models[taxon] = model
        return self._models[taxon].copy()


def separate_biomass(model: cb.Model, suffix: str) -> None:
    """Give a member its own biomass exchange so giFBA does not pool biomass across members."""
    if BIOMASS_EXCHANGE not in model.reactions:
        return
    rxn = model.reactions.get_by_id(BIOMASS_EXCHANGE)
    for met in list(rxn.metabolites):
        met.id = f"{met.id}_{suffix}"
    rxn.id = f"{BIOMASS_EXCHANGE}_{suffix}"
    model.repair()


def run_gifba(
    members: pd.DataFrame, rank: str, cache: ModelCache, medium: dict[str, float],
    args: argparse.Namespace,
) -> tuple[dict, pd.DataFrame]:
    """Simulate one culture with giFBA.

    Args:
        members: The culture's members after the abundance cutoff.
        rank: `species` or `genus`.
        cache: Model cache for this rank.
        medium: giFBA media.
        args: Parsed command-line arguments (iteration count and solver settings).

    Returns:
        `(row, growth)`: the SCFA and convergence fields of the result row, and one
        growth row per member.
    """
    import gifba

    models = []
    for i, taxon in enumerate(members[rank]):
        model = cache.get(taxon)
        model.id = pd.Series([taxon]).str.replace(r"[^\w\_]", "_", regex=True).iloc[0]
        separate_biomass(model, str(i))
        models.append(model)

    community = gifba.gifbaObject(models, medium, rel_abund=members["abundance"].to_numpy())
    _, org_final = community.run_gifba(
        n_iterations=args.gifba_iterations,
        method="pfba",
        fp_method=args.fp_method,
        relaxation_ratio=args.relaxation_ratio,
    )

    row: dict = {
        "iter_converged": community.iter_converged,
        "periodicity": community.periodicity,
        "n_fba_calls": community.simulation_count,
    }
    for scfa, exchanges in SCFA_EXCHANGES.items():
        cols = [ex for ex in exchanges if ex in org_final.columns]
        fluxes = org_final[cols].to_numpy() if cols else np.zeros((len(models), 1))
        row[f"{scfa}_production"] = float(np.clip(fluxes, 0, None).sum())
        row[f"{scfa}_net"] = float(fluxes.sum())

    abund = members["abundance"].to_numpy()
    obj = np.array([org_final.loc[i, community.objective_rxns[i]] for i in range(len(models))])
    growth = pd.DataFrame({
        "member": members["id"].to_numpy(),
        "abundance": abund,
        "growth_rate": np.divide(obj, abund, out=np.zeros_like(obj), where=abund > 0),
    })
    return row, growth


def run_micom(
    members: pd.DataFrame, sample_id: str, rank: str, medium: dict[str, float],
    args: argparse.Namespace,
) -> tuple[dict, pd.DataFrame]:
    """Simulate one culture with MICOM's cooperative tradeoff, as in the MICOM paper.

    Runs the same steps as `micom.workflows.build` followed by `micom.workflows.grow`,
    but keeps the community in memory: the workflows pickle every community to disk,
    which can exceed the cluster's disk quota for large merged models.

    Args:
        members: The culture's members after the abundance cutoff.
        sample_id: Culture ID.
        rank: `species` or `genus`.
        medium: giFBA media, converted here to MICOM's `EX_<met>_m` form.
        args: Parsed command-line arguments (tradeoff, strategy and solver).

    Returns:
        `(row, growth)`: the SCFA fields of the result row, and one growth row per member.
    """
    import importlib

    from micom import Community

    # `micom.workflows.grow` the attribute is the function; the module is needed here
    micom_grow = importlib.import_module("micom.workflows.grow")

    community = Community(
        members.assign(sample_id=sample_id), model_db=str(DATA_DIR / f"models_{rank}"),
        id=sample_id, rel_threshold=args.cutoff, solver=args.micom_solver, progress=False,
    )
    micom_medium = pd.DataFrame({
        "reaction": ["EX_" + micom_metabolite(ex) for ex in medium],
        "flux": np.abs(list(medium.values())),
    })
    # grow() loads each community with load_pickle(path); hand it the in-memory one instead
    manifest = pd.DataFrame({"sample_id": [sample_id], "file": [sample_id]})
    load_pickle = micom_grow.load_pickle
    micom_grow.load_pickle = lambda _: community
    try:
        results = micom_grow.grow(
            manifest, "", micom_medium, tradeoff=args.tradeoff, threads=1,
            strategy=args.micom_strategy,
        )
    finally:
        micom_grow.load_pickle = load_pickle

    ex = results.exchanges
    ex = ex[ex["taxon"] != "medium"]
    sign = np.where(ex["direction"] == "export", 1.0, -1.0)
    # member exchanges name metabolites `but[e]`, the medium names them `but_m`
    base = ex["metabolite"].str.replace(r"\[e\]$", "", regex=True)
    ex = ex.assign(weighted=ex["abundance"] * ex["flux"].abs() * sign, base=base)
    row: dict = {}
    for scfa, exchanges in SCFA_EXCHANGES.items():
        mets = [micom_metabolite(e).removesuffix("_m") for e in exchanges]
        sub = ex[ex["base"].isin(mets)]
        row[f"{scfa}_production"] = float(sub["weighted"].clip(lower=0).sum())
        row[f"{scfa}_net"] = float(sub["weighted"].sum())

    rates = results.growth_rates.reset_index(drop=True)
    growth = pd.DataFrame({
        "member": rates["taxon"].to_numpy(),
        "abundance": rates["abundance"].to_numpy(),
        "growth_rate": rates["growth_rate"].to_numpy(),
    })
    return row, growth


def check_growth(rank: str, taxa: list[str], cache: ModelCache, medium: dict[str, float]) -> None:
    """Warn about members that cannot grow alone on the medium."""
    for taxon in sorted(set(taxa)):
        model = cache.get(taxon)
        with model:
            model.medium = {ex: abs(f) for ex, f in medium.items() if ex in model.reactions}
            rate = model.slim_optimize(error_value=0.0)
        if rate < 1e-6:
            print(f"WARNING: {rank} model {taxon} does not grow alone on DM38_min_medium.csv")


def append_rows(path: Path, rows: pd.DataFrame) -> None:
    """Append rows to a CSV, writing the header only when the file is new."""
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--method", choices=["gifba", "micom"], required=True)
    p.add_argument("--rank", choices=["species", "genus"], required=True)
    p.add_argument("--task-id", type=int,
                   default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 1)),
                   help="1-based task index (default: SLURM_ARRAY_TASK_ID or 1)")
    p.add_argument("--n-tasks", type=int,
                   default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)),
                   help="number of tasks sharing the cultures (default: SLURM_ARRAY_TASK_COUNT or 1)")
    p.add_argument("--samples", nargs="+", help="simulate only these culture IDs (for testing)")
    p.add_argument("--paper-only", action="store_true",
                   help="only the 1577 cultures in the MICOM paper's analysis")
    p.add_argument("--cutoff", type=float, default=0.001,
                   help="drop members below this relative abundance (default 0.001)")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    # giFBA
    p.add_argument("--gifba-iterations", type=int, default=100)
    p.add_argument("--fp-method", choices=["relaxation", "picard"], default="relaxation")
    p.add_argument("--relaxation-ratio", type=float, default=None)
    p.add_argument("--gifba-solver", default="glpk")
    # MICOM
    p.add_argument("--tradeoff", type=float, default=0.7, help="MICOM tradeoff (paper: 0.7)")
    p.add_argument("--micom-strategy", default="minimal imports",
                   help="MICOM grow strategy (paper used the default, 'minimal imports')")
    p.add_argument("--micom-solver", default=None,
                   help="MICOM solver, e.g. gurobi or osqp (default: MICOM's choice)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cb.Configuration().solver = args.gifba_solver

    communities = load_communities(args.rank, args.paper_only)
    samples = sorted(communities["sample_id"].unique())
    if args.samples:
        samples = [s for s in samples if s in set(args.samples)]
    samples = samples[args.task_id - 1::args.n_tasks]

    out_dir = args.out_dir / f"{args.method}_{args.rank}"
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"task_{args.task_id:04d}.csv"
    growth_path = out_dir / f"task_{args.task_id:04d}_growth.csv"
    # cultures that errored are retried; compare_results.py keeps each culture's last row
    done = set()
    if result_path.exists():
        previous = pd.read_csv(result_path)
        done = set(previous.loc[previous["status"] == "ok", "sample_id"])
    todo = [s for s in samples if s not in done]
    print(f"{args.method} {args.rank} task {args.task_id}/{args.n_tasks}: "
          f"{len(samples)} cultures, {len(samples) - len(todo)} already done")

    communities = communities[communities["sample_id"].isin(todo)]
    taxa = communities[args.rank].unique().tolist()
    missing = [t for t in taxa if not model_file(args.rank, t).exists()]
    if missing:
        raise FileNotFoundError(f"No merged model in data/models_{args.rank}/ for {missing}")

    medium = load_medium()
    cache = ModelCache(args.rank, args.gifba_solver)
    check_growth(args.rank, taxa, cache, medium)

    by_sample = dict(tuple(communities.groupby("sample_id")))
    for n, sample_id in enumerate(todo, start=1):
        members = apply_cutoff(by_sample[sample_id], args.cutoff)
        row: dict = {
            "sample_id": sample_id, "method": args.method, "rank": args.rank,
            "n_members": len(members), "status": "ok", "error": None,
        }
        growth = pd.DataFrame()
        start = time.perf_counter()
        try:
            if args.method == "gifba":
                result, growth = run_gifba(members, args.rank, cache, medium, args)
            else:
                result, growth = run_micom(members, sample_id, args.rank, medium, args)
            row.update(result)
        except Exception as err:
            row["status"] = "error"
            row["error"] = f"{type(err).__name__}: {err}"
            traceback.print_exc()
        row["seconds"] = round(time.perf_counter() - start, 2)

        if not growth.empty:
            append_rows(growth_path, growth.assign(sample_id=sample_id))
        append_rows(result_path, pd.DataFrame([row]).reindex(columns=RESULT_COLUMNS))
        print(f"[{n}/{len(todo)}] {sample_id}: {row['status']} in {row['seconds']} s "
              f"({len(members)} members)", flush=True)


if __name__ == "__main__":
    main()
