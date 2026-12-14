"""Compare giFBA and MICOM SCFA predictions with the measured values.

Collects the per-task CSVs that `vacc_scripts/VACC_simulate.py` writes to
`results/<method>_<rank>/`, joins them to `data/community_measurements.csv` and scores
each method, rank and SCFA against the measured concentration divided by OD, as in
Figure 2 of the MICOM paper. Cultures are split into low (1-5 members) and high
(10 or more) richness like the paper; `all` pools every culture.

Writes:
    results/predictions.csv    one row per culture, method, rank and SCFA
    results/summary_stats.csv  Pearson r, r^2 and Spearman rho per group

Usage:
    python compare_results.py
    python compare_results.py --paper-only --rate net
"""

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

EXPERIMENT_DIR = Path(__file__).resolve().parent
DATA_DIR = EXPERIMENT_DIR / "data"
RESULTS_DIR = EXPERIMENT_DIR / "results"
SCFAS: list[str] = ["acetate", "butyrate", "lactate", "succinate"]


def load_results(results_dir: Path) -> pd.DataFrame:
    """Concatenate every `task_*.csv` under `results_dir`, keeping the last row per culture."""
    files = sorted(results_dir.glob("*_*/task_[0-9]*[0-9].csv"))
    if not files:
        raise FileNotFoundError(f"No task CSVs under {results_dir}")
    runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return runs.drop_duplicates(subset=["sample_id", "method", "rank"], keep="last")


def richness_group(richness: pd.Series) -> pd.Series:
    """Label cultures `low` (1-5 members), `high` (10 or more) or `mid`."""
    return pd.cut(richness, [0, 5, 9, 1000], labels=["low", "mid", "high"]).astype(str)


def score(df: pd.DataFrame) -> pd.Series:
    """Correlation of predicted and measured rates for one group."""
    n = len(df)
    if n < 3 or df["predicted"].nunique() < 2 or df["measured"].nunique() < 2:
        return pd.Series({"n": n, "pearson_r": None, "r2": None, "pearson_p": None,
                          "spearman_rho": None})
    r, p = stats.pearsonr(df["measured"], df["predicted"])
    rho = stats.spearmanr(df["measured"], df["predicted"]).statistic
    return pd.Series({"n": n, "pearson_r": r, "r2": r**2, "pearson_p": p, "spearman_rho": rho})


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--rate", choices=["production", "net"], default="production",
                   help="predicted rate to score (default: production, as in the MICOM paper)")
    p.add_argument("--paper-only", action="store_true",
                   help="score only the cultures in the MICOM paper's analysis")
    p.add_argument("--max-measured", type=float, default=100.0,
                   help="drop measured mM/OD values outside [0, this] (the paper used 100)")
    args = p.parse_args()

    runs = load_results(args.results_dir)
    failed = runs[runs["status"] != "ok"]
    if not failed.empty:
        print("Failed cultures (excluded):")
        print(failed.groupby(["method", "rank"]).size().to_string())
    runs = runs[runs["status"] == "ok"]

    meas = pd.read_csv(DATA_DIR / "community_measurements.csv")
    if args.paper_only:
        meas = meas[meas["in_micom_paper"]]
    meas = meas[meas["OD"] > 0]

    pred = runs.melt(
        id_vars=["sample_id", "method", "rank"],
        value_vars=[f"{s}_{args.rate}" for s in SCFAS],
        var_name="scfa", value_name="predicted",
    )
    pred["scfa"] = pred["scfa"].str.removesuffix(f"_{args.rate}")
    measured = meas.melt(
        id_vars=["sample_id", "micom_sample_id", "richness", "OD"],
        value_vars=[s.capitalize() for s in SCFAS], var_name="scfa", value_name="measured_mM",
    )
    measured["scfa"] = measured["scfa"].str.lower()
    measured["measured"] = measured["measured_mM"] / measured["OD"]

    table = pred.merge(measured, on=["sample_id", "scfa"], how="inner")
    table = table[table["measured"].between(0, args.max_measured)]
    table["richness_group"] = richness_group(table["richness"])
    table.to_csv(args.results_dir / "predictions.csv", index=False)

    keys = ["method", "rank", "scfa"]
    by_group = table.groupby(keys + ["richness_group"]).apply(score, include_groups=False)
    pooled = table.groupby(keys).apply(score, include_groups=False)
    pooled["richness_group"] = "all"
    summary = pd.concat([by_group.reset_index(), pooled.reset_index()], ignore_index=True)
    summary = summary.sort_values(keys + ["richness_group"])
    summary.to_csv(args.results_dir / "summary_stats.csv", index=False)

    butyrate = summary[summary["scfa"] == "butyrate"].set_index(
        ["rank", "richness_group", "method"])[["n", "pearson_r", "r2"]]
    print(f"Butyrate ({args.rate} rate vs measured mM/OD):")
    print(butyrate.unstack("method").round(3).to_string())
    print(f"Wrote {args.results_dir / 'predictions.csv'} and {args.results_dir / 'summary_stats.csv'}")


if __name__ == "__main__":
    main()
