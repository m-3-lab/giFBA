"""Benchmark giFBA against clamped-biomass dFBA on the A. hallii / B. infantis pair (UVM VACC).

Each run is one JSON log, `<output-dir>/<run_id>.json`. A fresh run samples dFBA
hyperparameters, runs giFBA, then dFBA, checkpointing after each step. A rerun keeps a
logged run's parameters and models and re-runs giFBA, dFBA or both (see
`benchmark_checkpoint.py` and the benchmark README):

    python VACC_Benchmark_AH_BI.py                                    # fresh run
    python VACC_Benchmark_AH_BI.py --stage dfba --run-id 7300000_12   # re-run dFBA only
    python VACC_Benchmark_AH_BI.py --stage gifba --run-list reruns.txt  # in a SLURM array
"""
import os
import copy
import json
import time
import traceback
from tqdm import tqdm

import numpy as np
import pandas as pd
import cobra as cb
from scipy.integrate import solve_ivp

import gifba
import benchmark_checkpoint as bc
cobra_config = cb.Configuration()
cobra_config.solver = "glpk"


# Paths & constants
agora_dir_base = "/gpfs2/scratch/rdsiegel/agora2_shared"
# agora_dir_base = "/home/rseag/AGORA2_All_Models"
EURO_MEDIA_FILE = "/users/r/d/rdsiegel/giFBA/dFBA_runs/euro_diet.tsv"
# EURO_MEDIA_FILE = "/home/rseag/UVM/M3_Lab/giFBA/Examples/2_real_models/data/euro_diet.tsv"
output_dir = "Benchmark_AH_BI_OCfix_12152026"  # default --output-dir; rerun after the OC fix, rename to "Benchmark_AH_BI" once the old results are retired
LOG_EVERY_N_CALLS = 500
OLD_BIOMASS_ID = "EX_biomass(e)"
COBRA_SOLVER = "glpk"
t_start, t_end = 0, 100
GIFBA_ITERATIONS = 100

# Monte Carlo sampling space for (N_models, Vmax, Km, ODE solver)
# N_models_list = list(range(1, 11))
N_models_list = [2]
V_MAX_LIST = list(np.logspace(0, 2, 100))  # (mmol/(gi*hr)) max uptake rate
KM_LIST = list(np.logspace(-1, 0, 100))    # (mmol) Michaelis-Menten constant
SOLVER_LIST = ["RK45", "BDF"]
EARLY_STOP_WINDOW_LIST = list(range(10, 30)) # window size for linear regression in early stopping event
EARLY_STOP_TOL_LIST = list(np.logspace(-7, -4, 100))  # tolerances for residuals in early stopping event

# used to calculate initial concentrations from the media flux
# factors and offsets are simply slopes and intercepts for a linear transformation of the media fluxes to initial concentrations
# Transformation ONLY APPLIED TO NON-ZERO MEDIA FLUXES (i.e., only the metabolites that are actually being consumed by the community)
Y0_FACTORS_LIST = list(np.logspace(-3, 0, 100))
Y0_OFFSETS_LIST = list(np.logspace(-4, 1, 100))

# run state, set in main() once the run ID and stage are known
output_file = None
experiment_logs = {}
n_dfba_pfba_calls = 0
track_dfba_calls = True  # False on a giFBA-only rerun, so the stored dFBA call count is kept


def init_logs():
    global experiment_logs
    experiment_logs = {
        "N_models": None,
        "model_names": None,
        "rel_abund": None,
        "y0_factor": None,
        "y0_offset": None,
        "media": None,
        "sum_N_rxns": None,
        "sum_N_mets": None,
        "vmax": None,
        "km": None,
        "solver_method": None,
        "early_stop_window": None,
        "early_stop_tol": None,
        "model_solver": COBRA_SOLVER,
        "gifba_solve_time": None,
        "dfba_solve_time": None,
        "gifba_pfba_calls": None,
        "dfba_pfba_calls": None,
        "dfba_status": "Not Started",
        "error": None,
        "status": None,
        "gifba_fluxes": None,
        "dfba_fluxes": None,
        "gifba_iter_converged": None,
        "gifba_periodicity": None,
        "min_media": None,
        "base_env_fluxes": None,
        "dfba_base_env_fluxes": None,
        "dfba_stale": False,
        "gifba_oc_caps": None,
        "gifba_oc_lifts": None,
        "gifba_oc_refills": None,
        "gifba_oc_unresolved": None,
        "gifba_oc_max_reruns": None,
        "gifba_oc_rounding": None,
        "gifba_growth_min_obj": None,
        "gifba_oc_log": None,
        "stage_history": [],
    }


def save_checkpoint(status: str) -> None:
    """
    Save the current state of `experiment_logs` to this run's JSON log.

    Args:
        status (str): New run status. A "dfba_*" status other than "dfba_stale" is also the
            dFBA stage's own status (`dfba_status`); "dfba_stale" only marks the run as a
            whole, so the stored dFBA status survives a giFBA rerun.
    """
    experiment_logs["status"] = status
    if status.startswith("dfba") and status != "dfba_stale":
        experiment_logs["dfba_status"] = status
    if track_dfba_calls:
        experiment_logs["dfba_pfba_calls"] = int(n_dfba_pfba_calls)

    bc.write_log(experiment_logs, output_file)
    return


# Model loading
def rename_community_biomass(models, old_biomass_id="EX_Bio(e)"):
    """
    Renames the biomass exchange reactions and their associated metabolites
    to track individual species separately.
    """
    # Deepcopy ensures we don't accidentally modify the original template models
    updated_models = copy.deepcopy(models)

    for idx, model in enumerate(updated_models):
        suffix = f"_{idx + 1}"  # e.g., _1, _2

        if old_biomass_id in model.reactions:
            # 1. Isolate the biomass reaction
            biomass_rxn = model.reactions.get_by_id(old_biomass_id)

            # 2. Rename the associated biomass metabolite(s) FIRST
            # Cast to list() to avoid modifying a dictionary while iterating over it
            for metabolite in list(biomass_rxn.metabolites):
                metabolite.id = f"{metabolite.id}{suffix}"
                metabolite.name = f"{metabolite.name} (Species {idx + 1})"

            # 3. Rename the reaction itself
            biomass_rxn.id = f"{old_biomass_id}{suffix}"
            biomass_rxn.name = f"{biomass_rxn.name} (Species {idx + 1})"

    return updated_models


# Load order sets the model index: model 0 is E. hallii (biomass suffix _1) and model 1 is
# B. infantis. Logs written before checkpoint support listed these names in reverse order.
AH_BI_MODEL_FILES = [
    "Eubacterium_hallii_DSM_3353.mat",
    "Bifidobacterium_longum_infantis_ATCC_15697.mat",
]


def choose_agora_models(N: int) -> list[str]:
    """Return the AGORA2 file names for the run, in load order (always the AH/BI pair)."""
    return list(AH_BI_MODEL_FILES)


def load_agora_models(model_files: list[str]) -> list[cb.Model]:
    """
    Load AGORA2 models in the given order.

    Args:
        model_files (list[str]): File names under `agora_dir_base`, in model-index order.

    Returns:
        list[cb.Model]: The models, solver set to `COBRA_SOLVER`.
    """
    models = []
    for model_file in model_files:
        model = cb.io.load_matlab_model(os.path.join(agora_dir_base, model_file))
        model.solver = COBRA_SOLVER
        models.append(model)
    return models

def load_medium():
    # """Load the Euro-diet medium and key it by AGORA-style exchange IDs."""
    # df = pd.read_csv(EURO_MEDIA_FILE, sep="\t", header=0, index_col=0)
    # flux_dict = df.to_dict()["Flux Value"]
    # media = {ex.replace("[e]", "(e)"): -flux for ex, flux in flux_dict.items()}

    media = {
        'EX_o2(e)': 0, #aerobic/anaerobic
        'EX_h2o(e)': -1000,
        'EX_pi(e)': -1000,
        'EX_fe2(e)': -1000,
        'EX_fe3(e)': -1000,
        'EX_zn2(e)': -1000,
        'EX_so4(e)': -1000,
        'EX_cu2(e)': -1000,
        'EX_k(e)': -1000,
        'EX_mg2(e)': -1000,
        'EX_mn2(e)': -1000,
        'EX_cd2(e)': -1000,
        'EX_cl(e)': -1000,
        'EX_ca2(e)': -1000,
        'EX_cobalt2(e)': -1000,
        'EX_glc_D(e)': -10,
        'EX_nh4(e)': -20,

        'EX_ribflv(e)': -1000,
        'EX_pnto_R(e)': -1000,
        'EX_nac(e)': -1000,
        'EX_his_L(e)': -1000,
        'EX_asn_L(e)': -1000,
        'EX_glycys(e)': -1000,

        'EX_lys_L(e)': -1000,
        'EX_ala_L(e)': -1000,
        'EX_met_L(e)': -1000,
        'EX_leu_L(e)': -1000,
        'EX_hxan(e)': -1000,    
        'EX_glyglu(e)': -1000
        }
    
    return media



def sample_parameters():
    """Randomly draw one Monte Carlo parameter set."""
    N = int(np.random.choice(N_models_list))
    REL_ABUND = [0.5, 0.5]  # relative abundances for the two models
    Y0_FACTOR = float(np.random.choice(Y0_FACTORS_LIST))
    Y0_OFFSET = float(np.random.choice(Y0_OFFSETS_LIST))
    V_MAX_ALL = float(np.random.choice(V_MAX_LIST))
    K_M_ALL = float(np.random.choice(KM_LIST))
    SOLVER = str(np.random.choice(SOLVER_LIST))
    EARLY_STOP_WINDOW_SIZE = int(np.random.choice(EARLY_STOP_WINDOW_LIST))
    EARLY_STOP_TOL = float(np.random.choice(EARLY_STOP_TOL_LIST))
    return N, REL_ABUND, Y0_FACTOR, Y0_OFFSET, V_MAX_ALL, K_M_ALL, SOLVER, EARLY_STOP_WINDOW_SIZE, EARLY_STOP_TOL

def transform_y0(m_vals, Y0_FACTOR, Y0_OFFSET):
    """Transform the initial concentrations based on the media fluxes.
    Only applies the transformation to non-zero media fluxes.
    """
    y0 = m_vals.copy()
    is_present_mask = m_vals != 0
    y0[is_present_mask] = Y0_FACTOR * m_vals[is_present_mask] + Y0_OFFSET
    y0[~is_present_mask] = 0.0  # safety check
    return y0

def model_objective_id(model: cb.Model) -> str:
    """Return the ID of the model's (single) objective reaction."""
    return next(iter(cb.util.solver.linear_reaction_coefficients(model))).id


# clamped dFBA
def dsdt(t, S, models, vmax, km, media_keys, base_env, rel_abund, pbar=None):
    global n_dfba_pfba_calls

    dsdt_rates = np.zeros(len(S))

    # Quick lookup: {metabolite_id: current_concentration}
    conc_map = dict(zip(media_keys, S))

    for mdl_idx, model in enumerate(models):
        # Update lower bounds based on Michaelis-Menten kinetics
        for ex_id in media_keys:
            if ex_id in model.reactions and "bio" not in ex_id:
                v_max = vmax.loc[str(mdl_idx), ex_id]
                k_m = km.loc[str(mdl_idx), ex_id]
                c = conc_map[ex_id]

                if c < 1e-6:
                    c = 0.0  # avoid very small concentrations causing numerical errors

                uptake_limit = (v_max * c) / (k_m + c)  # (mmol/(gi*hr))
                model.reactions.get_by_id(ex_id).lower_bound = -uptake_limit

        # Run pFBA. The progress bar shows the pFBA objective rather than a separate
        # slim_optimize, which would add an uncounted LP per organism to every ODE evaluation
        # and inflate dfba_solve_time.
        try:
            solution = cb.flux_analysis.parsimonious.pfba(model)
            n_dfba_pfba_calls += 1
            if pbar is not None:
                pbar.set_postfix_str(f"growth = {solution.fluxes[model_objective_id(model)]:.6f}")

            # Add fluxes to the net rate of change (weighted by clamped relative abundance)
            if solution.status == "optimal":
                for i, ex_id in enumerate(media_keys):
                    flux_per_hr = solution.fluxes.get(ex_id, 0)
                    dsdt_rates[i] += flux_per_hr * rel_abund[mdl_idx].item()
        except cb.exceptions.Infeasible:
            n_dfba_pfba_calls += 1
            if pbar is not None:
                pbar.set_postfix_str("growth = 0.000000 (Infeasible)")

    # Add baseline media exchange fluxes (fixed: the base medium giFBA derived, f_0)
    for i, ex_id in enumerate(media_keys):
        media_flux = base_env[ex_id]
        dsdt_rates[i] += media_flux

    if n_dfba_pfba_calls % LOG_EVERY_N_CALLS == 0:
        save_checkpoint(f"dfba_in_progress_{n_dfba_pfba_calls}")

    return dsdt_rates


class dFBATracker:
    """Wraps dsdt() for solve_ivp and implements an early-stopping event
    based on the residual of a rolling-window linear fit (steady state)."""

    def __init__(self, t_start, t_end, window_size=5, tol=1e-5):
        self.highest_t = t_start
        self.tol = tol
        self.window_size = window_size

        # History for early stopping
        self.t_history = []
        self.s_history = []

        self.t_start = t_start
        self.t_end = t_end
        self.last_t = t_start
        self.pbar = tqdm(total=self.t_end, desc="dFBA Simulation Progress", unit="s")

    def ode_wrapper(self, t, S,*args):
        self.pbar.n = t
        self.pbar.refresh()

        
        return dsdt(t, S, *args)

    def check_stop_condition(self, t, S, *args):
        self.t_history.append(t)
        self.s_history.append(np.copy(S))

        if len(self.t_history) < self.window_size:
            return 1.0  # keep running

        t_recent = np.array(self.t_history[-self.window_size:])
        s_recent = np.array(self.s_history[-self.window_size:])

        _, residuals, _, _, _ = np.polyfit(t_recent, s_recent, deg=1, full=True)

        if residuals.size == 0:
            max_residual = 0.0
        else:
            rmse_per_variable = np.sqrt(residuals / self.window_size)
            max_residual = np.max(rmse_per_variable)

        if max_residual < self.tol:
            return 0.0
        
        return 1.0  # keep running


# run gifba algorithm
def benchmark_gifba(renamed_models, medium, rel_abund):
    community = gifba.gifbaObject(renamed_models, [medium, 0.1], rel_abund=rel_abund)

    gifba_start_time = time.time()
    env_flux, org_flux = community.run_gifba(n_iterations=GIFBA_ITERATIONS, method="pfba")
    gifba_end_time = time.time()

    gifba_solve_time = gifba_end_time - gifba_start_time
    gifba_pfba_calls = community.simulation_count

    return community, env_flux, org_flux, gifba_solve_time, gifba_pfba_calls

# run dfba algo.
def benchmark_dfba(renamed_models, vmax_vals, km_vals, m_keys, y0, base_env, rel_abund, solver, early_stop_window, early_stop_tol):
    tracker = dFBATracker(t_start=t_start, t_end=t_end, window_size=early_stop_window, tol=early_stop_tol)

    def steady_state_event(t, S, *args):
        return tracker.check_stop_condition(t, S, *args)

    steady_state_event.terminal = True
    steady_state_event.direction = -1  # trigger only dropping below/to zero

    # Deep-copy models so the dFBA phase never mutates the bounds giFBA left behind
    dfba_args = (copy.deepcopy(renamed_models), vmax_vals, km_vals, m_keys, base_env, rel_abund, tracker.pbar)

    dfba_time_start = time.time()
    sol = solve_ivp(
        tracker.ode_wrapper,
        t_span=(t_start, t_end),
        y0=y0,
        args=dfba_args,
        method=solver,
        events=[steady_state_event],
    )
    dfba_time_end = time.time()
    dfba_solve_time = dfba_time_end - dfba_time_start

    return sol, dfba_solve_time


def run_dfba_stage(renamed_models: list[cb.Model], base_env: dict[str, float]) -> dict:
    """
    Run clamped dFBA for this run and evaluate each organism's fluxes at the final time.

    [Flow / Hierarchy]
    Build the dFBA inputs from the logged parameters: initial concentrations from the base
        medium `base_env`, per-organism Vmax and Km tables, relative abundances.
    Call `benchmark_dfba()` to integrate the community ODE.
    Per model, set Michaelis-Menten uptake bounds at the final concentrations and run pFBA.

    Args:
        renamed_models (list[cb.Model]): The run's models after `rename_community_biomass()`.
        base_env (dict[str, float]): Base medium f_0 from giFBA (`base_env_fluxes`), keyed
            by exchange ID, uptake positive. Units in ( mmol/(gT * hr) ).

    State Inputs (Attributes Used):
        experiment_logs (dict): Reads `vmax`, `km`, `rel_abund`, `solver_method`,
            `early_stop_window` and `early_stop_tol`.

    Returns:
        dict: `dfba_solve_time`, `dfba_pfba_calls`, `dfba_success`, `dfba_message`,
            `dfba_termination_t` and `dfba_fluxes` (`{reaction: {model_idx: flux}}`).

    Calls:
        - `benchmark_dfba(...)`
    """
    n_models = len(renamed_models)
    rel_abund = gifba.utils.check_rel_abund(experiment_logs["rel_abund"], n_models)  # (n_models, 1), sums to 1

    m_keys = list(base_env.keys())
    m_vals = np.array([base_env[k] for k in m_keys])

    # get initial concentrations from the media fluxes
    y0 = transform_y0(m_vals, experiment_logs["y0_factor"], experiment_logs["y0_offset"])

    vmax_vals = pd.DataFrame(
        np.full((n_models, len(m_keys)), experiment_logs["vmax"]),
        columns=m_keys,
        index=[str(mdl_idx) for mdl_idx in range(n_models)],
    )
    km_vals = pd.DataFrame(
        np.full((n_models, len(m_keys)), experiment_logs["km"]),
        columns=m_keys,
        index=[str(mdl_idx) for mdl_idx in range(n_models)],
    )

    sol, dfba_solve_time = benchmark_dfba(
        renamed_models, vmax_vals, km_vals, m_keys, y0, base_env, rel_abund,
        experiment_logs["solver_method"], experiment_logs["early_stop_window"], experiment_logs["early_stop_tol"]
    )

    # get final fluxes at last time, one row per model over every community reaction
    reaction_ids = list(dict.fromkeys(rxn.id for model in renamed_models for rxn in model.reactions))
    dfba_final_fluxes = pd.DataFrame(0.0, index=range(n_models), columns=reaction_ids)
    final_conc = sol.y[:, -1]
    conc_map = dict(zip(m_keys, final_conc))
    for mdl_idx, model in enumerate(renamed_models):
        # Update lower bounds based on Michaelis-Menten kinetics
        for ex_id in m_keys:
            if ex_id in model.reactions and "bio" not in ex_id:
                v_max = vmax_vals.loc[str(mdl_idx), ex_id]
                k_m = km_vals.loc[str(mdl_idx), ex_id]
                c = conc_map[ex_id]

                # if c < 1e-6:
                #     c = 0.0  # avoid very small concentrations causing numerical errors

                uptake_limit = (v_max * c) / (k_m + c)  # (mmol/(gi*hr))
                model.reactions.get_by_id(ex_id).lower_bound = -uptake_limit

        # an organism that cannot grow at the final concentrations keeps zero flux, as in dsdt()
        try:
            solution = cb.flux_analysis.parsimonious.pfba(model)
        except cb.exceptions.Infeasible:
            print(f"Model {mdl_idx} is infeasible at the final concentrations; fluxes left at 0.")
            continue

        # Add fluxes to the net rate of change (weighted by clamped relative abundance)
        if solution.status == "optimal":
            dfba_final_fluxes.loc[mdl_idx, list(solution.fluxes.index)] = solution.fluxes * rel_abund[mdl_idx].item()

        print(f"Model {mdl_idx} final fluxes: {solution.fluxes.to_dict()}")

    return {
        "dfba_solve_time": float(dfba_solve_time),
        "dfba_pfba_calls": int(n_dfba_pfba_calls),
        "dfba_success": bool(sol.success),
        "dfba_message": str(sol.message),
        "dfba_termination_t": float(sol.t[-1]) if len(sol.t) > 0 else None,
        "dfba_fluxes": dfba_final_fluxes.to_dict(),
    }


def main() -> None:
    """
    Run one benchmark run, or re-run a stage of a logged one, checkpointing after each step.

    [Flow / Hierarchy]
    Parse the command line. With no run to resume, start a fresh log under this job's ID;
        otherwise load `<source-dir>/<run_id>.json` and back up any log it will overwrite.
    Append this job to the log's `stage_history` and stop early if gifba predates the OC fix.
    Fresh run: sample parameters, choose models and load the medium.
    Load the run's models in their logged order.
    giFBA stage ("all" or "gifba"): run giFBA and log its fluxes, base medium `f_0` and
        overconsumption corrections.
    dFBA stage ("all" or "dfba"): run dFBA from the logged base medium and log its fluxes.
    giFBA-only rerun: keep the stored dFBA result if it used the same base medium, else mark
        the run "dfba_stale" so the analysis drops it until dFBA is re-run.

    Calls:
        - `bc.parse_args(output_dir, __doc__)`, `bc.select_run_id(args)`
        - `sample_parameters()`, `choose_agora_models(N)`, `load_medium()`
        - `load_agora_models(model_files)`, `rename_community_biomass(models, old_biomass_id)`
        - `benchmark_gifba(renamed_models, medium, rel_abund)`
        - `run_dfba_stage(renamed_models, base_env)`
        - `save_checkpoint(status)`
    """
    global experiment_logs, output_file, n_dfba_pfba_calls, track_dfba_calls

    args = bc.parse_args(output_dir, __doc__)
    log = bc.setup_logging()
    run_id = bc.select_run_id(args)
    fresh_run = run_id is None
    do_gifba = args.stage in ("all", "gifba")
    do_dfba = args.stage in ("all", "dfba")
    n_dfba_pfba_calls = 0
    track_dfba_calls = do_dfba

    # start a fresh log, or reload the run being resumed
    if fresh_run:
        run_id = bc.new_job_id()
        init_logs()
    else:
        experiment_logs = bc.load_run_log(args.source_dir, run_id)
        experiment_logs["error"] = None
        experiment_logs.pop("traceback", None)
    output_file = os.path.join(args.output_dir, f"{run_id}.json")
    backup = bc.backup_run_log(args.output_dir, run_id)
    if backup is not None:
        log.info("backed up the previous log to %s", backup)
    stage_entry = bc.start_stage(experiment_logs, args.stage, bc.new_job_id())
    log.info("run %s: stage=%s, writing %s", run_id, args.stage, output_file)

    try:
        bc.check_gifba_has_oc_fix(gifba.gifbaObject)

        # fresh run: sample parameters, choose models and load the medium
        if fresh_run:
            N, REL_ABUND, Y0_FACTOR, Y0_OFFSET, V_MAX_ALL, K_M_ALL, SOLVER, EARLY_STOP_WINDOW_SIZE, EARLY_STOP_TOL = sample_parameters()
            experiment_logs.update(N_models=N,
                                   rel_abund=REL_ABUND,
                                   y0_factor=Y0_FACTOR,
                                   y0_offset=Y0_OFFSET,
                                   vmax=V_MAX_ALL,
                                   km=K_M_ALL,
                                   solver_method=SOLVER,
                                   early_stop_window=EARLY_STOP_WINDOW_SIZE,
                                   early_stop_tol=EARLY_STOP_TOL)
            experiment_logs["model_names"] = choose_agora_models(N)
            experiment_logs["media"] = load_medium()
            save_checkpoint(status="params_sampled")

        # AGORA model loading, in the logged order
        selected_models = load_agora_models(experiment_logs["model_names"])
        renamed_models = rename_community_biomass(selected_models, old_biomass_id=OLD_BIOMASS_ID)
        experiment_logs.update(
            sum_N_rxns=int(sum(len(model.reactions) for model in renamed_models)),
            sum_N_mets=int(sum(len(model.metabolites) for model in renamed_models)),
        )
        save_checkpoint(status="models_loaded")

        # giFBA
        if do_gifba:
            log.info("giFBA: start (%d models)", len(renamed_models))
            community, env_flux, org_flux, gifba_solve_time, gifba_pfba_calls = benchmark_gifba(
                renamed_models, experiment_logs["media"], experiment_logs["rel_abund"]
            )
            experiment_logs.update(
                gifba_solve_time=float(gifba_solve_time),
                gifba_pfba_calls=int(gifba_pfba_calls),
                gifba_iter_converged=community.iter_converged,
                gifba_periodicity=community.periodicity,
                gifba_fluxes=org_flux.to_dict(),
                # the derived minimal medium and f_0 over every exchange; dFBA starts from f_0
                min_media=dict(community.media),
                base_env_fluxes=community.env_fluxes.loc[0, :].to_dict(),
                **bc.summarize_oc(community),
            )
            save_checkpoint(status="gifba_complete")
            log.info(
                "giFBA: done in %.1f s, %d pFBA calls, converged at %s, %d OC corrections, %d unresolved",
                gifba_solve_time, gifba_pfba_calls, community.iter_converged,
                len(community.oc_log), len(community.oc_unresolved),
            )

        # Clamped dFBA
        if do_dfba:
            base_env = experiment_logs.get("base_env_fluxes")
            if base_env is None:
                raise RuntimeError(
                    f"Run {run_id} has no base_env_fluxes; run --stage gifba (or all) before --stage dfba."
                )
            experiment_logs.update(dfba_base_env_fluxes=base_env, dfba_stale=False)
            save_checkpoint(status="dfba_started")
            log.info("dFBA: start (%s)", experiment_logs["solver_method"])
            experiment_logs.update(run_dfba_stage(renamed_models, base_env))
            final_status = "dfba_complete"
            log.info("dFBA: done in %.1f s, %d pFBA calls",
                     experiment_logs["dfba_solve_time"], experiment_logs["dfba_pfba_calls"])

        # giFBA-only rerun: the stored dFBA result still pairs only if f_0 did not move
        else:
            dfba_base = experiment_logs.get("dfba_base_env_fluxes")
            if dfba_base is None:
                final_status = "gifba_complete"
            elif bc.same_base_media(dfba_base, experiment_logs["base_env_fluxes"]):
                experiment_logs["dfba_stale"] = False
                final_status = experiment_logs["dfba_status"]
            else:
                experiment_logs["dfba_stale"] = True
                final_status = "dfba_stale"
                log.warning("giFBA derived a different base medium than the stored dFBA used; "
                            "re-run this run with --stage dfba.")

        bc.finish_stage(stage_entry, final_status)
        save_checkpoint(status=final_status)
        log.info("run %s: %s", run_id, final_status)

    except Exception as exc:
        experiment_logs["error"] = f"{type(exc).__name__}: {exc}"
        experiment_logs["traceback"] = traceback.format_exc()
        bc.finish_stage(stage_entry, "failed")
        save_checkpoint(status="failed")
        raise


if __name__ == "__main__":
    main()
