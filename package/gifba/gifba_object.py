"""Core giFBA simulation object."""

import warnings

import cobra as cb
import numpy as np
import pandas as pd
from cobra.util.solver import linear_reaction_coefficients
from scipy.optimize import root_scalar
from typing import Callable, Literal
from . import utils
from .config import GROWTH_MIN_OBJ, ROUND
from .summary import CommunitySummary


def _waterfill_cap(demand_per_gram: np.ndarray, rel_abund: np.ndarray, supply: float) -> float:
    """Find the shared per-gram cap that splits a metabolite's supply across organisms.

    Solves `sum_i a_i * min(X, u_i) = supply` for X, so organisms that want less than X
    keep their demand and the rest share what is left equally per gram.

    Args:
        demand_per_gram (np.ndarray): Per-gram uptake demand u_i of each organism, shape
            `(n_models,)`. Uptake is positive; negative entries (secretion) count as zero
            demand.
        rel_abund (np.ndarray): Relative abundance a_i of each organism, shape `(n_models,)`.
        supply (float): Amount of the metabolite available in the environment
            (mmol/(gT * hr)), positive.

    Returns:
        float: The cap X. Equals `max(u)` when the supply covers the whole demand.
    """
    demand = np.maximum(0.0, np.asarray(demand_per_gram, dtype=float).flatten()) # secretion = zero demand
    abund = np.asarray(rel_abund, dtype=float).flatten()
    max_demand = float(demand.max()) # max(u_i) = max(X) when supply covers all demand
    if supply >= float(np.sum(abund * demand)):
        return max_demand

    def residual(cap: float) -> float:
        return float(np.sum(abund * np.minimum(cap, demand))) - supply # residual = 0 when uptake=supply

    # residual(0) = -supply < 0 and residual(max u) > 0, so [0, max u] always brackets the root.
    return float(root_scalar(residual, bracket=[0.0, max_demand], method="brentq").root)


def _shared_cap(demand_per_gram: np.ndarray,
                rel_abund: np.ndarray,
                supply: float,
                min_uptake: np.ndarray,
                tol: float = 10.0 ** -ROUND
                ) -> tuple[float, set[int]]:
    """
    Find the shared per-gram cap on one metabolite, excluding organisms that cannot grow on it.

    An organism with a maintenance requirement has a step response to the cap: no uptake below
    its minimum viable uptake m_i, and min(X, u_i) above it. Plain water-filling assumes a
    continuous response and can set X below some m_i, which leaves that organism infeasible.
    This function removes such organisms, largest m_i first, and water-fills the supply over
    the rest.

    [Flow / Hierarchy]
    Include every organism with positive demand.
    Loop: call `_waterfill_cap()` over the included organisms. If every included organism has
        m_i <= X + tol, stop. Otherwise exclude the one with the largest m_i, together with any
        tied with it (within tol), and repeat. Ties go together so the result does not depend
        on model order.
    If nobody is left, the cap is 0 and everyone who wanted the metabolite is excluded.
    Excluded organisms are never re-admitted, even if X later rises above their m_i.

    Args:
        demand_per_gram (np.ndarray): Per-gram uptake demand u_i of each organism, shape
            `(n_models,)`. Uptake is positive; negative entries count as zero demand.
            Units in ( mmol/(gi * hr) ).
        rel_abund (np.ndarray): Relative abundance a_i of each organism, shape `(n_models,)`.
        supply (float): Amount of the metabolite available in the environment, positive.
            Units in ( mmol/(gT * hr) ).
        min_uptake (np.ndarray): Minimum viable uptake m_i of each organism, shape
            `(n_models,)`. `np.inf` marks an organism that cannot grow at any uptake.
            Units in ( mmol/(gi * hr) ).
        tol (float, optional): Slack allowed when comparing m_i with X. Defaults to
            `10**-config.ROUND`.

    Returns:
        tuple[float, set[int]]: A tuple containing:
            - float: The cap X. Units in ( mmol/(gi * hr) ).
            - set[int]: Model indices of the organisms with demand that were excluded.
    """
    demand = np.maximum(0.0, np.asarray(demand_per_gram, dtype=float).flatten())
    abund = np.asarray(rel_abund, dtype=float).flatten()
    min_up = np.asarray(min_uptake, dtype=float).flatten()

    # start from every organism that wants the metabolite
    wanting = [i for i in range(demand.size) if demand[i] > 0]
    included = list(wanting)

    # drop the least viable organism until the cap covers every remaining minimum
    while included:
        cap = _waterfill_cap(demand[included], abund[included], supply)
        too_low = [i for i in included if min_up[i] > cap + tol] # if cap is below min_uptake, organism cannot grow
        if not too_low:
            return cap, set(wanting) - set(included) # cap works for all included organisms, return it and the excluded orgs that want j but cant eat j
        worst = max(min_up[i] for i in too_low) # exclude the worst organism(s) and repeat
        included = [i for i in included if min_up[i] < worst - tol] 

    # nobody can live on this supply - when divided among organisms. They can use it, but no way to split it without leaving some below their minimum viable uptake.
    return 0.0, set(wanting)


def _newton_waterfill_cap(demand_per_gram: np.ndarray, rel_abund: np.ndarray, supply: float) -> float:
    """
    Find the shared per-gram cap with a first-order Newton root finder on the water-fill residual.

    Same contract as `_waterfill_cap()`. The residual `g(X) = sum_i a_i * min(X, u_i) - supply` is
    increasing, concave and piecewise linear, so each Newton step is exact on its linear piece.
    Starting from `X = max u`, the first step can land left of the root; from there the iterates
    climb monotonically, at most about one step per distinct demand.

    Args:
        demand_per_gram (np.ndarray): Per-gram uptake demand u_i of each organism, shape
            `(n_models,)`. Uptake is positive; negative entries (secretion) count as zero demand.
            Units in ( mmol/(gi * hr) ).
        rel_abund (np.ndarray): Relative abundance a_i of each organism, shape `(n_models,)`.
        supply (float): Amount of the metabolite available in the environment, positive.
            Units in ( mmol/(gT * hr) ).

    Returns:
        float: The cap X. Equals `max(u)` when the supply covers the whole demand.
            Units in ( mmol/(gi * hr) ).
    """
    demand = np.maximum(0.0, np.asarray(demand_per_gram, dtype=float).flatten()) # secretion = zero demand
    abund = np.asarray(rel_abund, dtype=float).flatten()
    max_demand = float(demand.max())
    if supply >= float(np.sum(abund * demand)):
        return max_demand

    # Newton iteration from the right end: X <- X - g(X) / g'(X)
    cap = max_demand
    for _ in range(demand.size + 2): # guard; the exact piecewise steps finish well before this
        residual = float(np.sum(abund * np.minimum(cap, demand))) - supply
        slope = float(np.sum(abund[demand >= cap])) # g'(X) = sum of a_i still on the X branch of min(X, u_i)
        step = residual / slope
        cap -= step
        if abs(step) <= 1e-14 * max(1.0, abs(cap)):
            break
    return cap


def _newton_shared_cap(demand_per_gram: np.ndarray,
                       rel_abund: np.ndarray,
                       supply: float,
                       min_uptake_fn: Callable[[int], float],
                       tol: float = 10.0 ** -ROUND
                       ) -> tuple[float, set[int]]:
    """
    Find the shared per-gram cap on one metabolite, solving minimum-uptake LPs only when needed.

    Same contract and result as `_shared_cap()`, with `_newton_waterfill_cap()` for the cap and
    the minimum viable uptakes m_i fetched lazily from `min_uptake_fn`. An organism that wants the
    metabolite grew at its uptake u_i under the current bounds, so m_i <= u_i. If u_i <= X + tol it
    can never be too far below the cap, and its LP is skipped.

    [Flow / Hierarchy]
    Include every organism with positive demand.
    Loop: call `_newton_waterfill_cap()` over the included organisms. Fetch m_i for every included
        organism with u_i > X + tol and find those with m_i > X + tol. If there are none, stop.
        Otherwise find the largest such m_i (`worst`). Fetch m_i for every included organism with
        u_i >= worst - tol, since only those could tie with it, then exclude every organism with
        m_i >= worst - tol and repeat.
    If nobody is left, the cap is 0 and everyone who wanted the metabolite is excluded.

    Args:
        demand_per_gram (np.ndarray): Per-gram uptake demand u_i of each organism, shape
            `(n_models,)`. Uptake is positive; negative entries count as zero demand.
            Units in ( mmol/(gi * hr) ).
        rel_abund (np.ndarray): Relative abundance a_i of each organism, shape `(n_models,)`.
        supply (float): Amount of the metabolite available in the environment, positive.
            Units in ( mmol/(gT * hr) ).
        min_uptake_fn (Callable[[int], float]): Returns the minimum viable uptake m_i of a model
            index, `np.inf` if it cannot grow at any uptake. Called at most once per organism.
            Units in ( mmol/(gi * hr) ).
        tol (float, optional): Slack allowed when comparing m_i with X. Defaults to
            `10**-config.ROUND`.

    Returns:
        tuple[float, set[int]]: A tuple containing:
            - float: The cap X. Units in ( mmol/(gi * hr) ).
            - set[int]: Model indices of the organisms with demand that were excluded.

    Calls:
        - `_newton_waterfill_cap(demand_per_gram, rel_abund, supply)`
        - `min_uptake_fn(model_idx)`
    """
    demand = np.maximum(0.0, np.asarray(demand_per_gram, dtype=float).flatten())
    abund = np.asarray(rel_abund, dtype=float).flatten()

    # start from every organism that wants the metabolite
    wanting = [i for i in range(demand.size) if demand[i] > 0]
    included = list(wanting)

    # m_i cache: each organism's LP runs at most once per call
    known: dict[int, float] = {}

    def min_up(model_idx: int) -> float:
        """Return m_i for one organism, solving its LP on first use."""
        if model_idx not in known:
            known[model_idx] = float(min_uptake_fn(model_idx))
        return known[model_idx]

    # drop the least viable organism until the cap covers every remaining minimum
    while included:
        cap = _newton_waterfill_cap(demand[included], abund[included], supply)

        # only organisms that want more than the cap can be below their minimum at it (m_i <= u_i)
        too_low = [i for i in included if demand[i] > cap + tol and min_up(i) > cap + tol]
        if not too_low:
            return cap, set(wanting) - set(included)
        worst = max(known[i] for i in too_low)

        # an organism with unknown m_i can tie with the worst only if u_i >= worst - tol
        for i in included:
            if demand[i] >= worst - tol:
                min_up(i)

        # unknown m_i satisfy m_i <= u_i < worst - tol, so they stay
        included = [i for i in included if known.get(i, 0.0) < worst - tol]

    return 0.0, set(wanting)


def _uptake_ratio(org_exchange_fluxes: np.ndarray, env_current: np.ndarray) -> np.ndarray:
    """Compute each metabolite's consumption ratio from gross community uptake.

    Secretion in the current run is ignored: it reaches the environment only in the next
    iteration (through `_update_media`), and `env_current` already holds the previous
    iteration's secretion. Netting it here would count that secretion twice.

    Args:
        org_exchange_fluxes (np.ndarray): Abundance-weighted exchange fluxes V_ij, shape
            `(n_exchanges, n_models)`. Uptake is negative.
        env_current (np.ndarray): Available media f_j, shape `(n_exchanges, 1)`. Uptake
            available is positive.

    Returns:
        np.ndarray: Ratio of gross uptake to supply, shape `(n_exchanges, 1)`. Exchanges with
            `|f_j| < 1e-12` get 0.
    """
    uptake = -np.minimum(org_exchange_fluxes, 0.0).sum(axis=1).reshape(-1, 1) # get sum uptake (made positive) across orgs
    ratio = np.zeros_like(uptake, dtype=np.float64) 
    present = np.abs(env_current) >= 1e-12 # avoid divide-by-zero for negligible supply
    ratio[present] = uptake[present] / env_current[present].astype(np.float64) # calc OC ratio only for present metabolites
    return ratio


class gifbaObject:
    """A microbial community simulated with greedy interaction FBA.

    Wraps a list of `cobra.Model` instances (deep-copied on construction) and runs the
    giFBA fixed-point loop over a shared media. Can be used as a context manager
    (`with gifbaObject(...) as community:`), which is currently a no-op passthrough.

    Args:
        models (cobra.Model | list[cobra.Model]): The organism model(s) in the community.
            Deep-copied internally.
        media (dict[str, float] | str | list | None): Shared exchange media. A dict maps
            exchange IDs to fluxes (negative = uptake available). `"complete"` or `None`
            opens every exchange to -1000. A `[base_media_dict, min_growth_float]` list derives a
            minimal medium via `utils.find_min_medium`.
        rel_abund (str | array-like): Relative abundance per model. `"equal"` (default)
            splits evenly; otherwise a 1D array-like of length `len(models)`, normalized
            to sum to 1.

    Other Parameters:
        threshold (float): Convergence tolerance. Defaults to 1e-12.
        oc_rounding (int): Decimal places used when checking overconsumption. Defaults
            to `config.ROUND` (6).
        oc_method (str): Solver for the shared cap X in the overconsumption correction.
            `"optim"` water-fills the supply with brentq after solving a minimum-viable-uptake LP
            for every demanding organism. `"newton"` uses a first-order Newton root finder on the
            water-fill equation: same result as optim, but it skips minimum-uptake LPs for
            organisms the cap cannot make non-viable. Defaults to `"optim"`. Any other value
            raises `ValueError`.
        oc_max_reruns (int): Overconsumption corrections allowed per metabolite per iteration.
            A metabolite that reaches the limit triggers a `UserWarning`, keeps its current cap
            for the rest of the iteration and is recorded in `oc_unresolved`. Defaults to 50.
        oc_allow_under (bool): Deprecated and ignored; passing it emits a `DeprecationWarning`.
            Every metabolite capped in an iteration now ends at a consumption ratio of 1 unless
            its cap no longer binds any organism.
        community_id (str | None): Optional label for the community, used by
            `utils.prepare_compartmentalized_model*`.
        debug (bool): Verbose per-iteration/per-rerun debug printing - primarily included 
            for development purposes. Defaults to False.
        verbose (bool): Print Iterations/convergence progress and overconsumption progress. 
            Defaults to False.

    Attributes:
        models (list[cobra.Model]): The (copied) community models.
        media (dict[str, float]): Resolved media dict after validation.
        num_models (int): Number of organisms in the community.
        rel_abund (np.ndarray): Resolved relative abundance column-vector, shape `(num_models, 1)`.
        objective_rxns (dict[int, str]): `{model_index: objective_reaction_id}` for each
            model's linear objective.
        simulation_count (int): Running count of LP solves that cleared the minimum
            growth cutoff, plus every minimum-viable-uptake LP solved by the overconsumption
            correction.
        env_fluxes (pd.DataFrame): Full media flux history, indexed by `Iteration`,
            columns are exchange IDs. Index 0 indicates based media for system. Set by `run_gifba`.
        org_fluxes (pd.DataFrame): Full per-organism flux history, indexed by
            `(Model, Iteration)`, columns are reaction IDs. Iteration 0 indices indicate growth/fluxes
            on the base media - iteration n simulates growht on the n-th iteration media of `env_fluxes` 
            Set by `run_gifba`.
        iter_converged (int | None): Iteration where convergence/periodicity was
            detected, or None. Set by `run_gifba`.
        periodicity (int | None): Length of the detected attractor cycle (1 = true fixed
            point), or None if no convergence detected. Set by `run_gifba`.
        exchange_ids (list[str]): Unique exchange IDs across the whole community. Set by
            `create_vars`.
        reaction_ids (list[str]): Unique reaction IDs across the whole community. Set by
            `create_vars`.
        exchange_to_metabolite_id (dict[str, str]): Exchange ID to metabolite ID lookup,
            used for reporting. Set by `create_vars`.
        metabolite_id_to_name (dict[str, str]): Metabolite ID to name lookup, used for
            reporting. Set by `create_vars`.
        model_names (dict[int, str]): `{model_index: model.name}`. Set by `create_vars`.
        oc_log (list[dict]): One entry per overconsumption correction, with keys `iteration`,
            `rerun`, `exchange`, `action` ("cap", "lift" or "refill"), `X` (per-gram cap, None
            for "lift"), `excluded` (model indices barred from the exchange because they cannot
            grow at X), `ratio_before` and `ratio_after`. Set by `run_gifba`.
        oc_unresolved (list[dict]): Metabolites that reached `oc_max_reruns`, as
            `{"iteration", "exchange", "ratio"}`. Set by `run_gifba`.
    """

    def __init__(self, models, media, rel_abund="equal",
                 **kwargs):
        self.models = utils.check_models(models)
        self.media = media
        self.media = utils.check_media(self)
        self.num_models = len(self.models)
        self.rel_abund = utils.check_rel_abund(rel_abund, self.num_models)
        self.flow = None
        self.n_iterations = None
        self.simulation_count = 0
        
        # simulation parameters with defaults
        self.threshold = kwargs.get("threshold", 1e-12)
        self.oc_rounding = kwargs.get("oc_rounding", ROUND)
        self.oc_method = utils.check_oc_method(kwargs.get("oc_method", "optim"))
        self.oc_max_reruns: int = kwargs.get("oc_max_reruns", 50)
        if "oc_allow_under" in kwargs:
            warnings.warn(
                "oc_allow_under no longer has an effect: every metabolite capped in an iteration "
                "ends at a consumption ratio of 1 unless its cap no longer binds any organism.",
                DeprecationWarning,
                stacklevel=2,
            )

        # optional user parameters
        self.community_id = kwargs.get("community_id", None)
        self.debug = kwargs.get("debug", False)
        self.verbose = kwargs.get("verbose", False)

        # get obj rxn ids
        model_obj_rxns = []
        for model in self.models:
            obj_rxn = linear_reaction_coefficients(model).keys()
            model_obj_rxns.extend([rxn.id for rxn in obj_rxn])
        self.objective_rxns = dict(zip(range(self.num_models), 
                                       model_obj_rxns))

    def run_gifba(self, 
                  n_iterations: int, 
                  method: Literal["pfba", "fba"], 
                  threshold: float | None = None, 
                  attractor_size: float | None = None, 
                  relaxation_ratio: float | None = None, 
                  fp_method: Literal["picard", "relaxation"] | None = None, 
                  verbose: bool = False, 
                  debug: bool = False
                  ) -> tuple[pd.Series, pd.DataFrame]:
        """ 
        Run giFBA for a given number of iterations on the community of models with the given media.

        [Flow / Hierarchy]
        Call `create_vars()` to initialize storage variables for the simulation.
        Call `_update_media()` for each iteration to simulate growth at each discrete step and update 
            state variables in accordance with fixed point iteration-based solver method. See `_update_media()` 
            for more details.
        Check fixed point convergence by comparing current iteration to all previous iterations to 
            identify fixed points/periodic behavior.
        Upon completion/convergence, call `average_periodicity()` to perform element-wise average of
            state variables in fixed point/period/attractor.

        Args:
            n_iterations (int): Maximum number of iterations to run the simulation.
            method (str): The FBA method to use for the simulation - must be "pfba" (recommended) or 
                "fba".
            threshold (float, optional): The numerical threshold for convergence. Defaults to 1e-12 
                if None provided.
            attractor_size (float, optional): The size of the attractor (in percentage of number of 
                iterations) if convergence is not achieved. For a 10 iteration simulation, an attractor 
                of size 0.9 would correspond to averaging over the last 9 iterations. Defaults to 0.9 
                if None provided.
            relaxation_ratio (float, optional): Ratio value chosen for relaxation method used in fixed 
                point solver. Defaults to 1.0 if None provided. Ignored when fp_method is "picard".
            fp_method (str, optional): The fixed point solver method to use for the simulation - must 
                be "picard" or "relaxation" (recommended). Defaults to "relaxation" if None provided, 
                so relaxation_ratio still applies. "picard" is relaxation with relaxation_ratio 
                forced to 1.0. "anderson" is reserved and not yet implemented.
            v (bool, optional): Toggle verbose output. True will provide printed outputs for current 
                iteration and any re-runs from overconsumption adjustment. Defaults to False.
            debug (bool, optional): Development mode. True will provide additional debugging 
                information detailing the simulation process (media & org. fluxes at each step, 
                overconsumption ratio, overconsumption adjustment). Not recommended for real-world 
                community models. Defaults to False.

        Raises:
            NotImplementedError: If fp_method is "anderson". Raised before any solving starts.
        
        State Modified (Side Effects):
            self.env_fluxes (pd.DataFrame): Full environmental fluxes DataFrame for all iterations and 
                runs. Multi-indexed by iteration and run, with columns as unique exchange reaction IDs 
                for the entire community (size=(n_iterations, n_exchanges)). (runs currently unused and 
                part of future development). Units in ( mmol/(gT * hr) ).
            self.org_fluxes (pd.DataFrame): Full organism fluxes DataFrame for all iterations and runs. 
                Multi-indexed by model, iteration, and run, with columns as unique (internal and 
                exchange) reaction IDs for the entire community 
                (size=(n_iterations*n_models, n_reactions)). (runs currently unused and part of future 
                development). Units in ( mmol/(gT * hr) ).
            self.periodicity (int): Period of the system if convergence is achieved. If convergence is 
                not achieved, this will be None.
            self.iter_converged (int): Iteration at which convergence is achieved. If convergence is 
                not achieved, this will be None.

        Returns:
            tuple[pd.Series, pd.DataFrame]: A tuple containing two pandas objects for simulation 
                steady-state fluxes:
                - pd.Series: Media/Environment fluxes ($f_{n,j}$) at steady state in units of 
                    ( mmol/(gT * hr) ). Size=(n_exchanges,). Returns fixed points, average of periodic 
                    fixed points, or average of last <attractor_size> * <iterations> if convergence is 
                    not achieved.
                - pd.DataFrame: Per-organism fluxes ($V_{i,j}$) at steady state in units of 
                    ( mmol/(gT * hr) ). Size=(n_models, n_reactions). Returns fixed points, average of 
                    periodic fixed points, or average of last <attractor_size> * <iterations> if 
                    convergence is not achieved.
        
        Calls:
            - `self.create_vars()`
            - `self._update_media()`
            - `self.average_periodicity()`
        """
        self.n_iterations = utils.check_n_iterations(n_iterations)
        self.method = utils.check_method(method)
        self.threshold = self.threshold if threshold is None else threshold
        self.attractor_size = 0.9 if attractor_size is None else attractor_size
        if fp_method == "anderson":
            raise NotImplementedError("fp_method='anderson' is not implemented yet; use 'relaxation' or 'picard'.")
        if fp_method not in (None, "picard", "relaxation"):
            raise ValueError(f"fp_method must be 'picard', 'relaxation', or None, got {fp_method!r}.")
        self.relaxation_ratio = 1.0 if relaxation_ratio is None or fp_method == "picard" else relaxation_ratio
        self.fp_method = "relaxation" if fp_method is None or fp_method == "picard" else fp_method
        self.verbose = verbose
        self.debug = debug # will print info on every iteration and re-run, so use with caution
        
        # create storage variables
        self.create_vars()
        self.simulation_count = 0

        # reset overconsumption-correction records for this run
        self.oc_log = []
        self.oc_unresolved = []
        self._oc_n_resolves = 0

        # run iterations
        for iteration in range(self.n_iterations):
            self.current_iteration = iteration
            if self.debug or self.verbose: print(f"\nIteration: {iteration}")

            # update media for the iteration
            self._is_rerun = False # reset re-run flag for overconsumption
            self._update_media(iteration)

            # check early stopping condition
            if (self.current_iteration > 0) or (iteration == self.n_iterations - 1):
                if self.debug: print("Checking Convergence...")
                for lag in range(1, iteration+1):
                    # check if last (-1) and lag+1 iteration from end are the same (accounting for rounding) 
                    env_delta = self.env_fluxes.iloc[iteration].values - self.env_fluxes.iloc[iteration-lag].values
                    org_delta = self.org_fluxes.iloc[self.num_models*iteration:self.num_models*(iteration+1)].values - self.org_fluxes.iloc[self.num_models*(iteration-lag):self.num_models*(iteration-lag+1)].values
                    
                    if np.all(np.abs(org_delta) < self.threshold) and np.all(np.abs(env_delta) < self.threshold):
                        self.periodicity = lag
                        self.iter_converged = iteration
                        break

                if self.iter_converged is not None:
                    if self.verbose: print("Converged at iteration", iteration)
                    break
                        
        # drop run col
        self.org_fluxes = self.org_fluxes.droplevel("Run")
        self.env_fluxes = self.env_fluxes.droplevel("Run")

        # copy converged rows to end of iterations after convergence (if applicable)
        if self.iter_converged is not None:
            for iters_copy in range(self.iter_converged, self.n_iterations):
                # org fluxes
                vals = self.org_fluxes.iloc[self.num_models*(iters_copy-self.periodicity):self.num_models*(iters_copy-self.periodicity+1), :].values
                self.org_fluxes.iloc[self.num_models*iters_copy:self.num_models*(iters_copy+1), :] = vals

                # env fluxes
                self.env_fluxes.loc[iters_copy+1, :] = self.env_fluxes.loc[iters_copy+1-self.periodicity, :].values

        # check periodic/adjust
        env_final, self.org_final = self.average_periodicity()
        
        # return results for total fluxes
        return env_final, self.org_final

    def create_vars(self, m_vals=[1,1]):
        """ 
        Initialize storage for state variables, set initial media, and extract pertinent community 
        details.

        Called automatically at the start of `run_gifba`; only call directly if you need a 
        freshly-initialized community without running it.

        [Flow / Hierarchy]
        Setup method. Called at the beginning of the simulation before the iterative fixed-point solver 
        begins.

        Args:
            m_vals (list[int], optional): Currently unused; reserved for future package development. 
                Defaults to [1,1] representing each iteration uses 1 input run to modify 1 output run, 
                per iteration. Standard giFBA currently only uses 1 run per iteration.
        
        State Inputs (Attributes Used):
            self.media (dict[str, float]): The baseline media conditions for the community. Keys are 
                exchange IDs and values are fluxes (which must be negative).
            self.models (list[cb.Model]): A list of all Cobra models present in the community.
            self.n_iterations (int): The total number of iterations to run for the simulation.
            self.num_models (int): The total number of models in the community.

        State Modified (Side Effects):
            self.env_fluxes (pd.DataFrame): Full environmental fluxes DataFrame for all iterations and 
                runs. Multi-indexed by iteration and run, with columns as unique exchange reaction IDs 
                for the entire community. Size is (n_iterations, n_exchanges). Units are mmol/(gT * hr).
            self.org_fluxes (pd.DataFrame): Full organism fluxes DataFrame for all iterations and runs. 
                Multi-indexed by model, iteration, and run, with columns as unique (internal and 
                exchange) reaction IDs for the entire community. 
                Size is (n_iterations * n_models, n_reactions). Units are mmol/(gT * hr).
            self.exchange_to_metabolite_id (dict[str, str]): Mapping of exchange reaction IDs to their corresponding 
                metabolite IDs.
            self.metabolite_id_to_name (dict[str, str]): Mapping of metabolite IDs to their human-readable names 
                (or exchange reaction IDs).
            self.exchange_metabolites (list[cb.Metabolite]): A list of all Cobra Metabolite objects 
                across the community.
            self.exchanges (list[str]): A list of all unique exchange reaction IDs in the community.
            self.exchange_ids (list[str]): A list of organism-specific exchange reaction IDs.
            self.biomass_exchange_ids (list[str]): A list of all unique biomass exchange reaction IDs in the 
                community.
            self.model_names (dict[int, str]): A mapping of the community model index to its string 
                model ID.
        """
        # default initialization of vars
        self.n_iterations = 1 if self.n_iterations is None else self.n_iterations
        self.iter_converged = None
        self.periodicity = None
        self.m_vals = m_vals # default to [1,1] for community giFBA, can be set to [n, m] for sampling via giFBA_sampling m_vals arg
        # get list of all unique rxns and exchanges
        self.exchange_to_metabolite_id = {}
        self.metabolite_id_to_name = {}
        self.exchange_metabolites = []
        self.exchanges = []
        self.exchange_ids = set()
        self.reaction_ids = set()
        self.biomass_exchange_ids = set()

        # rxns/echanges/boundary mets per model
        for model in self.models:
            exchange_id_set = set(model.exchanges.list_attr("id"))
            self.exchange_ids = self.exchange_ids | exchange_id_set # exchanges

            reaction_id_set = set(model.reactions.list_attr("id"))
            self.reaction_ids = self.reaction_ids | reaction_id_set # reactions

            for rxn in model.exchanges:
                mets = list(rxn.metabolites.keys())
                if len(mets) == 1:
                    self.exchange_to_metabolite_id[rxn.id] = mets[0].id if pd.notnull(mets[0].id) else rxn.id
                    self.metabolite_id_to_name[mets[0].id] = mets[0].name if pd.notnull(mets[0].name) else mets[0].id
                    self.exchange_metabolites.extend(mets)
                    self.exchanges.append(rxn.id)

                    # add biomass exs to separate set
                    if "biomass" in list(rxn.metabolites.keys())[0].id.lower():
                        self.biomass_exchange_ids = self.biomass_exchange_ids | {rxn.id}
        
        # convert to attribute lists
        self.exchange_ids = list(self.exchange_ids)
        self.reaction_ids = list(self.reaction_ids)
        self.exchange_metabolites = list(set(self.exchange_metabolites))
        self.exchanges = list(set(self.exchanges))
        self.biomass_exchange_ids = list(self.biomass_exchange_ids)

        # initialize env
        self.media = utils.check_media(self)
        rows = (self.n_iterations) * self.m_vals[0] * self.m_vals[1] + 1 # add one iteration for initial env
        cols = len(self.exchange_ids)
        self.env_fluxes = np.zeros((rows, cols))
        initial_media_masks = [np.array(self.exchange_ids) == rxn_id for rxn_id in list(self.media.keys())]
        for flux_idx, flux in enumerate(list(self.media.values())):
            self.env_fluxes[0][initial_media_masks[flux_idx]] = -flux

        # set columns for multi-indexing
        iters_col = np.repeat(np.arange(1, self.n_iterations+1), self.m_vals[0] * self.m_vals[1]) 
        run_col = np.tile(np.arange(self.m_vals[0] * self.m_vals[1]), self.n_iterations)
        iters_col = np.insert(iters_col, 0, 0) # add 0th iteration
        run_col = np.insert(run_col, 0, 0) # add 0th run 
        multi_idx = [iters_col, run_col]
        self.env_fluxes = pd.DataFrame(self.env_fluxes, columns=self.exchange_ids, index=multi_idx) # convert to interprettable df
        self.env_fluxes.index.names = ["Iteration", "Run"]

        # initialize org_fluxes
        rows = self.n_iterations * self.m_vals[0] * self.m_vals[1] * len(self.models)
        cols = len(self.reaction_ids)
        self.org_fluxes = np.zeros((rows, cols)) # pfba will drop run column
        
        # create unique multi-index for org_fluxes
        models_col = np.tile(np.arange(self.num_models), self.n_iterations * self.m_vals[0] * self.m_vals[1]) 
        iters_col = np.repeat(np.arange(self.n_iterations), self.m_vals[0] * self.m_vals[1] * self.num_models) 
        run_col = np.tile(np.repeat(np.arange(self.m_vals[0] * self.m_vals[1]), self.num_models), self.n_iterations) 
        multi_idx = [models_col, iters_col, run_col]
        self.org_fluxes = pd.DataFrame(self.org_fluxes, columns=self.reaction_ids, index=multi_idx)	# convert to interprettable df
        self.org_fluxes.index.names = ["Model", "Iteration", "Run"]

        # store model names
        self.model_names = {model_idx: model.name for model_idx, model in enumerate(self.models)}

        return
        
    def _update_media(self, iteration): 
        """ 
        Update the media conditions for each iteration based on the fluxes simulated for each model. 
        This method wraps around the _flux_function and handles the media update logic in accordance 
        with fixed point solvers. 2 Fixed point solver methods can currently be used.

        [Flow / Hierarchy]
        Call to `_flux_function()` to simulate fluxes for each model in the community in the current 
            iteration's environment.
        Call to fixed point solver methods: `_relaxation_iteration_update()` or 
            `_anderson_iteration_update()` dependent on the self.fp_method attribute, to update
            the media conditions for the next iteration based on the current iteration's fluxes. The
            default method uses relaxation with a relaxation_ratio of 1.0 (picard-equivalent), which
            updates the media conditions based on the sum of the organism fluxes and the current media
            conditions.
            The Anderson method is not implemented; `run_gifba()` rejects it before solving.

        Args:
            iteration (int): The current iteration number for the simulation. Used to index into the environmental and organism fluxes DataFrames to update the media conditions for the next iteration.
        
        State Inputs (Attributes Used):
            self.env_fluxes (pd.DataFrame): Full environmental fluxes DataFrame for all iterations and 
                runs. Multi-indexed by iteration and run, with columns as unique exchange reaction IDs 
                for the entire community. Size is (n_iterations, n_exchanges). Units are mmol/(gT * hr).
            self.org_fluxes (pd.DataFrame): Full organism fluxes DataFrame for all iterations and runs. 
                Multi-indexed by model, iteration, and run, with columns as unique (internal and 
                exchange) reaction IDs for the entire community. 
                Size is (n_iterations * n_models, n_reactions). Units are mmol/(gT * hr).

        State Modified (Side Effects):
            self.env_fluxes (pd.DataFrame): Updated environmental fluxes DataFrame for the next 
                iteration based on the current iteration's organism fluxes and media conditions. The 
                update is performed according to the chosen fixed point solver method.

        Calls:
            - `self._flux_function(iteration)`
            - `self._relaxation_iteration_update()`
            - `self._anderson_iteration_update()` - reserved for future development, not currently implemented.
        """
        # run organism flux function
        self._flux_function(iteration)

        # update media: f_n+1 = f_n - sum(v_nij)
        env_current = self.env_fluxes.loc[iteration, 0][:].to_numpy().reshape(-1, 1)   # (row, col) = (n_ex, 1)     # uptake = positive
        org_exchange_fluxes = self.org_fluxes.loc[:, iteration, 0][self.env_fluxes.columns].to_numpy().T # (row, col) = (n_ex, n_org) # uptake = negative flux
        sum_org_flux = org_exchange_fluxes.sum(axis=1).reshape(-1, 1) # (n_ex, n_org) -> (n_ex, ) sum across orgs

        # get init env for iteration 0
        env_current = self.env_fluxes.loc[0, 0][:].to_numpy().reshape(-1, 1)

        # pull ex info for iteration and set uptake to 0
        org_exchange_fluxes = self.org_fluxes.loc[:, iteration, 0][self.env_fluxes.columns].to_numpy().T # (row, col) = (n_ex, n_org) # uptake = negative flux
        org_exchange_fluxes[org_exchange_fluxes < 0] = 0 # only secretion counts
        
        # sum org fluxes and media
        sum_org_flux = org_exchange_fluxes.sum(axis=1).reshape(-1, 1)
        self.env_fluxes.loc[iteration+1, 0] = (env_current + sum_org_flux).flatten() # (n_ex, 1) + (n_ex, 1) -> (n_ex, 1)
        
        # add fixed point relaxation method
        if self.fp_method == "relaxation":
            self._relaxation_iteration_update()
        return

    def _relaxation_iteration_update(self):
        """
        Update the environmental fluxes for the next iteration using a relaxation/picard method. 
        If the `self.fp_method` attribute is set to "picard", the relaxation method applies with 
        a relaxation ratio of 1.0, effectively performing a standard Picard iteration.

        State Inputs (Attributes Used):
            self.env_fluxes (pd.DataFrame): Full environmental fluxes DataFrame for all iterations and 
                runs. Multi-indexed by iteration and run, with columns as unique exchange reaction IDs
                for the entire community. Size is (n_iterations, n_exchanges). Units are mmol/(gT * hr).
            self.relaxation_ratio (float): The relaxation ratio used for updating the environmental 
                fluxes. A value of 1.0 corresponds to a standard Picard iteration
        """
        self.env_fluxes.loc[self.current_iteration+1, 0] = (1- self.relaxation_ratio) * self.env_fluxes.loc[self.current_iteration, 0] + self.relaxation_ratio * self.env_fluxes.loc[self.current_iteration+1, 0]
        return

    def _anderson_iteration_update(self):
        """
        Update the environmental fluxes for the next iteration using an Anderson acceleration method. 
        This method is currently under development and not fully implemented.

        State Inputs (Attributes Used):
            self.env_fluxes (pd.DataFrame): Full environmental fluxes DataFrame for all iterations and 
                runs. Multi-indexed by iteration and run, with columns as unique exchange reaction IDs
                for the entire community. Size is (n_iterations, n_exchanges). Units are mmol/(gT * hr).
        """
        # Placeholder for Anderson acceleration method implementation
        raise NotImplementedError("Anderson acceleration method is not yet implemented.")
        
    def _flux_function(self, iteration: int) -> None:
        """
        Simulate every organism for one iteration, correcting overconsumption until consumption
        matches the environment.

        [Flow / Hierarchy]
        Initialize the environmental scaling factors (reciprocal of each organism's relative
            abundance) and clear the cap and exclusion registries, re-run counters and frozen
            set. Caps and exclusions do not carry across iterations.
        Call `_solve_models()` to simulate every organism on the uncapped environment.
        Loop: call `_check_overconsumption()` for the next correction. If it returns None, stop.
            Otherwise call `_apply_oc_action()`, which changes one metabolite's cap and
            re-solves. The per-metabolite limit `self.oc_max_reruns` bounds the loop.

        Args:
            iteration (int): The current iteration number for the simulation. Used to index into the
                environmental and organism fluxes DataFrames.

        State Modified (Side Effects):
            self._env_scaling_factors (np.ndarray): Per-organism multipliers on the environmental
                fluxes, used by `_set_env()` to set exchange lower bounds. Size=(n_models, n_exchanges).
            self._oc_caps (dict[str, float]): Exchange ID to per-gram cap X for the metabolites capped
                in this iteration. Units in ( mmol/(gi * hr) ).
            self._oc_excluded (dict[str, set[int]]): Exchange ID to the model indices barred from
                it in this iteration because they cannot grow at its shared cap.
            self._oc_rerun_counts (dict[str, int]): Exchange ID to the number of corrections applied
                to it in this iteration.
            self._oc_frozen (set[str]): Exchanges that reached `self.oc_max_reruns` in this iteration.
            self._is_rerun (bool): False here, True once any correction re-solves the organisms.
            self._rerun_count (int): Re-solves since the start of the iteration.

        Calls:
            - `self._solve_models(iteration)`
            - `self._check_overconsumption(iteration)`
            - `self._apply_oc_action(iteration, action)`
        """
        # initialize scaling factors: each organism sees env_j / a_i
        self._env_scaling_factors = np.ones((self.num_models, len(self.exchange_ids)))  # (n_org, n_ex)
        for model_idx in range(self.num_models):
            self._env_scaling_factors[model_idx, :] = self._env_scaling_factors[model_idx, :] / self.rel_abund[model_idx]

        # reset cap state for this iteration
        self._is_rerun = False
        self._rerun_count = 0
        self._oc_caps = {}
        self._oc_excluded = {}
        self._oc_rerun_counts = {}
        self._oc_frozen = set()

        # simulate each organism on the uncapped environment
        self._solve_models(iteration)

        # correct one metabolite per re-run until nothing needs correcting
        while True:
            action = self._check_overconsumption(iteration)
            if action is None: # no more overconsumption corrections needed
                break
            self._apply_oc_action(iteration, action)

        return

    def _solve_models(self, iteration: int) -> None:
        """
        Set each organism's environment and simulate it.

        Args:
            iteration (int): The current iteration number for the simulation.

        Calls:
            - `self._set_env(iteration, model_idx)`
            - `self._sim_fba(iteration, model_idx)`
        """
        # each organism's LP depends only on its own bounds, so only organisms whose bound on
        # the changed exchange moved need re-solving; re-solving all of them is simpler
        for model_idx in range(self.num_models):
            self._set_env(iteration, model_idx)
            self._sim_fba(iteration, model_idx)
        return

    def _set_env(self, iteration, model_idx):
        """
        Function to set the exchange reactions of a model to match the environment fluxes
        for a given iteration and run. This is mainly provided to ensure a cleaner wrapper function.

        Args:
            iteration (int): The current iteration number for the simulation. Used to index into the 
                environmental fluxes DataFrame to set the exchange reaction bounds for the model.
            model_idx (int): The index of the model for which to set the environment.
        
        State Inputs (Attributes Used):
            self.models (list[cb.Model]): A list of all Cobra models present in the community. Each
                model's exchange reactions will be set to match the environmental fluxes for the current
                iteration.
            self.env_fluxes (pd.DataFrame): Full environmental fluxes DataFrame for all iterations and 
                runs. Multi-indexed by iteration and run, with columns as unique exchange reaction IDs
                for the entire community. Size is (n_iterations, n_exchanges). Units are mmol/(gT * hr).
            self._env_scaling_factors (np.ndarray): An array of scaling factors for the environmental 
                fluxes. Used to scale the exchange reaction bounds for each model based on the relative 
                abundances and/or overconsumption of the models in the community.
        """
        for ex in self.models[model_idx].exchanges:
            mask = np.array(self.exchange_ids) == ex.id
            if mask.any():  # Check if the exchange reaction exists in exchange_ids
                # .item() because boolean-indexing _env_scaling_factors yields a
                # 1-element array, and cobra needs a scalar bound: numpy >= 2.0
                # raises TypeError when it calls isinf() on a 1-d array.
                ex.lower_bound = (-self._env_scaling_factors[model_idx, mask] * self.env_fluxes.loc[iteration, 0][ex.id]).item()
       
        return

    def _sim_fba(self, iteration, model_idx):
        """
        Simulate parsimonious FBA (pFBA) or FBA on a model and store the results, checks if the 
        solution is above a minimum growth objective, and stores the resulting fluxes in the provided 
        DataFrame.

        Args:
            iteration (int): The current iteration number for the simulation. Used to index into the 
                organism fluxes DataFrame to store the resulting fluxes for the model.
            model_idx (int): The index of the model for which to simulate FBA.
        
        State Inputs (Attributes Used):
            self.models (list[cb.Model]): A list of all Cobra models present in the community. Each
                model will be simulated using the specified FBA method.
            self.method (str): The FBA method to use for the simulation
        
        State Modified (Side Effects):
            self.org_fluxes (pd.DataFrame): Updated organism fluxes DataFrame with the results of the 
                FBA simulation for the model at the given iteration. The fluxes are scaled by the model's
                relative abundance in the community, converting v_ij (mmol/(g_i * hr)) to 
                V_ij (mmol/(gT * hr)).
        """
        # run check growth
        growth_check = self.models[model_idx].slim_optimize(error_value=0.0)
        
        if self.debug:
            if model_idx == 0:
                print("#"*45)
                print("Run Info")
            print(f"Objective value (model {model_idx}): {growth_check}")


        if growth_check >= GROWTH_MIN_OBJ:
            self.simulation_count +=1
            if self.method == "pfba":
                solution = cb.flux_analysis.parsimonious.pfba(self.models[model_idx])

            elif self.method == "fba":
                solution = self.models[model_idx].optimize()
            
            self.org_fluxes.loc[(model_idx, iteration, 0), list(solution.fluxes.index)] = self.rel_abund[model_idx] * solution.fluxes.values 
        else:
            # set row to zeros
            self.org_fluxes.loc[(model_idx, iteration, 0), :] = 0.0
            if self.verbose: print(f"Model {model_idx} failed to meet minimum growth objective ({GROWTH_MIN_OBJ}) (infeasibility treated as zero growth) and was skipped in iteration {iteration}.")
            
        return
    
    def _check_overconsumption(self, iteration: int) -> dict | None:
            """
            Decide the next overconsumption correction for the current iteration, without applying it.
    
            Ratios count gross uptake only (see `_uptake_ratio()`) and are rounded to
            `self.oc_rounding` before any comparison with 1. Frozen exchanges (those that reached
            `self.oc_max_reruns`) are skipped and keep their current cap.
    
            [Flow / Hierarchy]
            Call `_consumption_state()` for the consumption ratio of every exchange.
            1. Over: if some ratio is above 1, pick the largest. Call `_optim_method_x()` or
                `_newton_method_x()` for the cap X and the organisms too far below their minimum
                viable uptake to keep, and return a "cap" action.
            2. Stale: otherwise, among exchanges capped earlier in this iteration, find those with a
                ratio below 1 while at least one organism not barred from the exchange has a per-gram
                uptake still at the cap (within `10**-oc_rounding`). Return a "push_up" action for
                the one with the lowest ratio. A capped exchange that nobody is held at is left alone.
            3. Done: otherwise return None.
            If the picked exchange has used its re-run budget, call `_freeze()` and decide again.
    
            Args:
                iteration (int): The current iteration number for the simulation.
    
            State Inputs (Attributes Used):
                self.oc_method (str): "optim" or "newton", the solver for the cap X in step 1.
                self.oc_rounding (int): Decimal places used to compare ratios with 1.
                self.oc_max_reruns (int): Corrections allowed per metabolite per iteration.
                self._oc_caps (dict[str, float]): Per-gram cap X of each exchange capped this iteration.
                self._oc_excluded (dict[str, set[int]]): Organisms barred from each capped exchange.
                self._oc_rerun_counts (dict[str, int]): Corrections applied per exchange so far.
                self._oc_frozen (set[str]): Exchanges excluded from further corrections.
    
            State Modified (Side Effects):
                self._oc_frozen (set[str]): Gains any exchange that reached its re-run limit.
                self.oc_unresolved (list[dict]): Gains an entry (`iteration`, `exchange`, `ratio`) per
                    frozen exchange.
    
            Returns:
                dict | None: None when no correction is needed. Otherwise the action, with keys
                    `exchange_idx` (int), `action` ("cap" or "push_up"), `X` (float, None for
                    "push_up"), `excluded` (set[int], empty for "push_up") and `ratio_before` (float).
    
            Calls:
                - `self._consumption_state(iteration)`
                - `self._optim_method_x(iteration, overconsumption_ratio, org_exchange_fluxes, env_current)`
                - `self._newton_method_x(iteration, overconsumption_ratio, org_exchange_fluxes, env_current)`
                - `self._freeze(iteration, ex_id, ratio)`
            """
            overconsumption_ratio, org_exchange_fluxes, env_current = self._consumption_state(iteration)
    
            if self.debug:
                print("\nenv fluxes (mmol/(gT/hr)):")
                print(self.env_fluxes.loc[iteration, 0].T)
                print("\norg fluxes (mmol/(gT/hr)):")
                print(self.org_fluxes.loc[:, iteration, 0][self.env_fluxes.columns])
                print("#"*45)
                print()
    
            # rounding avoids re-runs on numerical noise around a ratio of 1
            rounded_ratio = overconsumption_ratio.round(self.oc_rounding)  # (n_ex, 1)
            rel_abund = self.rel_abund.flatten()
            uptake_per_gram = np.maximum(0.0, -org_exchange_fluxes / rel_abund)  # (n_ex, n_org) # v_ij, uptake = positive
            tol = 10.0 ** -self.oc_rounding
    
            while True:
                # frozen exchanges keep their current cap and drop out of later decisions
                masked_ratio = overconsumption_ratio.copy()
                for ex_id in self._oc_frozen:
                    masked_ratio[self.env_fluxes.columns.get_loc(ex_id), 0] = 0.0
    
                # 1. over: cap the most overconsumed exchange
                if masked_ratio.max().round(self.oc_rounding) > 1:
                    ex_idx = int(np.argmax(masked_ratio))
                    ex_id = self.env_fluxes.columns[ex_idx]

                    # freeze if the exchange has already been corrected too many times this iteration
                    if self._oc_rerun_counts.get(ex_id, 0) >= self.oc_max_reruns:
                        self._freeze(iteration, ex_id, float(overconsumption_ratio[ex_idx, 0]))
                        continue
    
                    solver = self._newton_method_x if self.oc_method == "newton" else self._optim_method_x
                    ex_idx, cap, excluded = solver(iteration, masked_ratio, org_exchange_fluxes, env_current)
                    return {
                        "exchange_idx": ex_idx,
                        "action": "cap",
                        "X": cap,
                        "excluded": excluded,
                        "ratio_before": float(overconsumption_ratio[ex_idx, 0]),
                    }
    
                # 2. stale: a capped exchange is under-consumed while some organism is still held at its cap
                # always checked (not just when OC >1) because a new cap may reduce another exchange's ratio below 1, and we want to push it up to avoid starving organisms
                stale = []
                for ex_id, cap in self._oc_caps.items():
                    ex_idx = self.env_fluxes.columns.get_loc(ex_id)
                    # barred organisms sit at 0 uptake and never count as held; without this, a cap
                    # of 0 (nobody viable) would look held by everyone and be pushed up forever
                    barred = self._oc_excluded.get(ex_id, set()) # organisms that cannot grow at the cap
                    allowed = [i for i in range(self.num_models) if i not in barred] # organisms that can grow at the cap
                    held_at_cap = np.any(uptake_per_gram[ex_idx, allowed] >= cap - tol) # orgs with min viable uptake > cap

                    # if not frozen and under-consumed and at least one organism is held at the cap, push it up
                    if ex_id not in self._oc_frozen and rounded_ratio[ex_idx, 0] < 1 and held_at_cap:
                        stale.append((float(overconsumption_ratio[ex_idx, 0]), ex_idx, ex_id))
                if not stale:
                    return None # no underconsumed caps = move on to next iteration
    
                # push up the least-consumed stale exchange
                ratio, ex_idx, ex_id = min(stale)
                if self._oc_rerun_counts.get(ex_id, 0) >= self.oc_max_reruns:
                    self._freeze(iteration, ex_id, ratio)
                    continue
                if self.verbose: print(ex_id, f"under-consumed at its cap by factor of {ratio:.12f}")
                return {
                    "exchange_idx": ex_idx,
                    "action": "push_up",
                    "X": None,
                    "excluded": set(),
                    "ratio_before": ratio,
                }
            
    def _consumption_state(self, iteration: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Read the current iteration's media and organism exchange fluxes and their consumption ratio.

        Args:
            iteration (int): The current iteration number for the simulation.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: A tuple containing:
                - np.ndarray: Gross-uptake consumption ratio, see `_uptake_ratio()`.
                    Size=(n_exchanges, 1).
                - np.ndarray: Abundance-weighted exchange fluxes V_ij, uptake negative.
                    Size=(n_exchanges, n_models). Units in ( mmol/(gT * hr) ).
                - np.ndarray: Available media f_j, uptake available positive. Size=(n_exchanges, 1).
                    Units in ( mmol/(gT * hr) ).
        """
        env_current = self.env_fluxes.loc[iteration, 0][:].to_numpy().reshape(-1, 1)   # (n_ex, 1) # uptake = positive
        org_exchange_fluxes = self.org_fluxes.loc[:, iteration, 0][self.env_fluxes.columns].to_numpy().T  # (n_ex, n_org) # uptake = negative
        overconsumption_ratio = _uptake_ratio(org_exchange_fluxes, env_current)  # (n_ex, 1)
        return overconsumption_ratio, org_exchange_fluxes, env_current

    def _freeze(self, iteration: int, ex_id: str, ratio: float) -> None:
            """
            Warn that an exchange reached its re-run limit and keep its current cap for the iteration.
    
            Args:
                iteration (int): The current iteration number for the simulation.
                ex_id (str): The exchange that reached `self.oc_max_reruns`.
                ratio (float): Its current consumption ratio.
    
            State Modified (Side Effects):
                self._oc_frozen (set[str]): Gains `ex_id`.
                self.oc_unresolved (list[dict]): Gains `{"iteration", "exchange", "ratio"}`.
            """
            warnings.warn(
                f"Iteration {iteration}: {ex_id} reached oc_max_reruns={self.oc_max_reruns} with "
                f"consumption ratio {ratio:.{self.oc_rounding}f}; keeping its current cap.",
                UserWarning,
                stacklevel=2,
            )
            self._oc_frozen.add(ex_id)
            self.oc_unresolved.append({"iteration": iteration, "exchange": ex_id, "ratio": ratio})
            return

    def _optim_method_x(self,
                        iteration: int,
                        overconsumption_ratio: np.ndarray,
                        org_exchange_fluxes: np.ndarray,
                        env_current: np.ndarray
                        ) -> tuple[int, float, set[int]]:
        """
        Find the shared per-gram cap X on the most overconsumed metabolite, excluding organisms
        that cannot grow at it.

        [Flow / Hierarchy]
        Pick the exchange with the largest ratio and read each organism's per-gram demand.
        Call `_min_viable_uptakes()` for each demanding organism's minimum viable uptake, under
            the bounds of the last `_solve_models()`.
        Call `_shared_cap()` to water-fill the supply over the organisms that stay viable.

        Args:
            iteration (int): The current iteration number for the simulation.
            overconsumption_ratio (np.ndarray): Consumption ratio per exchange, frozen exchanges
                masked to 0. The largest entry is the one capped. Size=(n_exchanges, 1).
            org_exchange_fluxes (np.ndarray): Abundance-weighted exchange fluxes V_ij, uptake
                negative. Size=(n_exchanges, n_models). Units in ( mmol/(gT * hr) ).
            env_current (np.ndarray): Available media f_j. Size=(n_exchanges, 1).
                Units in ( mmol/(gT * hr) ).

        State Inputs (Attributes Used):
            self.rel_abund (np.ndarray): Relative abundance of each organism. Size=(n_models, 1).
            self.oc_rounding (int): Sets the tolerance `10**-oc_rounding` for comparing m_ij with X.

        Returns:
            tuple[int, float, set[int]]: A tuple containing:
                - int: Column index of the capped exchange.
                - float: The cap X. Units in ( mmol/(gi * hr) ).
                - set[int]: Model indices to bar from the exchange.

        Calls:
            - `self._min_viable_uptakes(ex_idx, demand_per_gram)`
            - `_shared_cap(demand_per_gram, rel_abund, supply, min_uptake, tol)`
        """
        ex_over = int(np.argmax(overconsumption_ratio))
        oc_factor = overconsumption_ratio[ex_over, 0]
        if self.verbose: print(self.env_fluxes.columns[ex_over], f"over-consumed by factor of {oc_factor:.12f} (rerun count: {self._rerun_count})")

        # per-gram demand v_ij = -V_ij / a_i  # uptake = positive, secretion = 0
        rel_abund = self.rel_abund.flatten()
        v_ij_magnitudes = np.maximum(0.0, -1 * org_exchange_fluxes[ex_over, :] / rel_abund)  # (n_org,)

        # shared cap over the organisms that can still grow at it
        min_uptake = self._min_viable_uptakes(ex_over, v_ij_magnitudes)
        X_opt, excluded = _shared_cap(v_ij_magnitudes, rel_abund, env_current[ex_over, 0], min_uptake,
                                      tol=10.0 ** -self.oc_rounding)
        return ex_over, X_opt, excluded

    def _newton_method_x(self,
                         iteration: int,
                         overconsumption_ratio: np.ndarray,
                         org_exchange_fluxes: np.ndarray,
                         env_current: np.ndarray
                         ) -> tuple[int, float, set[int]]:
        """
        Find the shared per-gram cap X on the most overconsumed metabolite with a Newton root finder,
        excluding organisms that cannot grow at it.

        Gives the same cap and exclusions as `_optim_method_x()`. The cap comes from a first-order
        Newton iteration on the water-fill equation instead of brentq, and minimum-viable-uptake LPs
        run only for organisms the cap could leave below their minimum, so it never solves more LPs.

        [Flow / Hierarchy]
        Pick the exchange with the largest ratio and read each organism's per-gram demand.
        Call `_newton_shared_cap()` to water-fill the supply over the organisms that stay viable,
            calling `_min_viable_uptake()` lazily under the bounds of the last `_solve_models()`.

        Args:
            iteration (int): The current iteration number for the simulation.
            overconsumption_ratio (np.ndarray): Consumption ratio per exchange, frozen exchanges
                masked to 0. The largest entry is the one capped. Size=(n_exchanges, 1).
            org_exchange_fluxes (np.ndarray): Abundance-weighted exchange fluxes V_ij, uptake
                negative. Size=(n_exchanges, n_models). Units in ( mmol/(gT * hr) ).
            env_current (np.ndarray): Available media f_j. Size=(n_exchanges, 1).
                Units in ( mmol/(gT * hr) ).

        State Inputs (Attributes Used):
            self.rel_abund (np.ndarray): Relative abundance of each organism. Size=(n_models, 1).
            self.oc_rounding (int): Sets the tolerance `10**-oc_rounding` for comparing m_ij with X.

        Returns:
            tuple[int, float, set[int]]: A tuple containing:
                - int: Column index of the capped exchange.
                - float: The cap X. Units in ( mmol/(gi * hr) ).
                - set[int]: Model indices to bar from the exchange.

        Calls:
            - `_newton_shared_cap(demand_per_gram, rel_abund, supply, min_uptake_fn, tol)`
            - `self._min_viable_uptake(model_idx, ex_id)`
        """
        ex_over = int(np.argmax(overconsumption_ratio))
        ex_id = self.env_fluxes.columns[ex_over]
        oc_factor = overconsumption_ratio[ex_over, 0]
        if self.verbose: print(ex_id, f"over-consumed by factor of {oc_factor:.12f} (rerun count: {self._rerun_count})")

        # per-gram demand v_ij = -V_ij / a_i  # uptake = positive, secretion = 0
        rel_abund = self.rel_abund.flatten()
        v_ij_magnitudes = np.maximum(0.0, -1 * org_exchange_fluxes[ex_over, :] / rel_abund)  # (n_org,)

        # shared cap over the organisms that can still grow at it, m_ij solved only when needed
        X_newton, excluded = _newton_shared_cap(v_ij_magnitudes, rel_abund, env_current[ex_over, 0],
                                                lambda model_idx: self._min_viable_uptake(model_idx, ex_id),
                                                tol=10.0 ** -self.oc_rounding)
        if self.debug: print(f"  newton {ex_id}: demand = {v_ij_magnitudes}, X = {X_newton}, excluded = {sorted(excluded)}")
        return ex_over, X_newton, excluded

    def _apply_oc_action(self, iteration: int, action: dict) -> None:
        """
        Apply one correction from `_check_overconsumption()`, re-solve, and log it.

        [Flow / Hierarchy]
        Count the correction against the exchange's re-run budget.
        For "cap", call `_set_cap()` with the action's exclusions plus any already on the
            exchange, then `_resolve()`.
        For "push_up", call `_lift_cap()` and `_resolve()` to probe every organism's uncensored
            demand, barred ones included. If the probe's rounded ratio is at most 1, the cap is
            not needed and stays lifted ("lift"). Otherwise call `_shared_cap_for()` on the
            probe demand, under the probe bounds, then `_set_cap()` and `_resolve()` ("refill").
        Append an entry to `self.oc_log` with the ratio after the last re-solve.

        Args:
            iteration (int): The current iteration number for the simulation.
            action (dict): The correction, as returned by `_check_overconsumption()`.

        State Modified (Side Effects):
            self._oc_rerun_counts (dict[str, int]): Incremented for the corrected exchange.
            self.oc_log (list[dict]): Gains one entry with keys `iteration`, `rerun`, `exchange`,
                `action` ("cap", "lift" or "refill"), `X` (None for "lift"), `excluded` (sorted
                list of barred model indices), `ratio_before` and `ratio_after`.

        Calls:
            - `self._set_cap(ex_idx, cap, env_flux, excluded)`
            - `self._lift_cap(ex_idx)`
            - `self._resolve(iteration)`
            - `self._consumption_state(iteration)`
            - `self._shared_cap_for(ex_idx, demand_per_gram, supply)`
        """
        ex_idx = action["exchange_idx"]
        ex_id = self.env_fluxes.columns[ex_idx]
        env_flux = float(self.env_fluxes.loc[(iteration, 0), ex_id])
        self._oc_rerun_counts[ex_id] = self._oc_rerun_counts.get(ex_id, 0) + 1

        if action["action"] == "cap":
            # apply the cap and re-solve; organisms barred earlier in the iteration have zero
            # demand now, so they are not in action["excluded"] and must stay barred explicitly
            cap = action["X"]
            excluded = action["excluded"] | self._oc_excluded.get(ex_id, set())
            self._set_cap(ex_idx, cap, env_flux, excluded)
            self._resolve(iteration)
            logged_action = "cap"
        else:
            # lift the stale cap (and its exclusions) and re-solve to observe every organism's
            # uncensored demand
            self._lift_cap(ex_idx)
            self._resolve(iteration)
            probe_ratio, org_exchange_fluxes, _ = self._consumption_state(iteration)

            if probe_ratio[ex_idx, 0].round(self.oc_rounding) <= 1:
                # the cap no longer binds; the probe solution is the current state
                cap = None
                excluded = set()
                logged_action = "lift"
            else:
                # shared cap on the uncensored demand: sum_{i viable} a_i * min(X, v_ij) = f_j
                rel_abund = self.rel_abund.flatten()
                demand_per_gram = np.maximum(0.0, -org_exchange_fluxes[ex_idx, :] / rel_abund)  # (n_org,) # uptake = positive
                cap, excluded = self._shared_cap_for(ex_idx, demand_per_gram, env_flux)
                self._set_cap(ex_idx, cap, env_flux, excluded)
                self._resolve(iteration)
                logged_action = "refill"
        if self.debug: print(f"  {logged_action} {ex_id}: X = {cap}, excluded = {sorted(excluded)}")

        # log the correction with the ratio it produced
        ratio_after, _, _ = self._consumption_state(iteration)
        self.oc_log.append({
            "iteration": iteration,
            "rerun": self._oc_n_resolves,
            "exchange": ex_id,
            "action": logged_action,
            "X": cap,
            "excluded": sorted(excluded),
            "ratio_before": action["ratio_before"],
            "ratio_after": float(ratio_after[ex_idx, 0]),
        })
        return

    def _set_cap(self, ex_idx: int, cap: float, env_flux: float, excluded: set[int]) -> None:
        """
        Cap every included organism's per-gram uptake of one exchange at X and bar the rest.

        Excluded organisms get a lower bound of 0 on the exchange. Leaving them out of the
        water-filling sum is not enough: once they are gone the cap rises, and an organism that
        still saw the higher cap could grow on it again and overconsume.

        Args:
            ex_idx (int): Column index of the exchange in `self.env_fluxes`.
            cap (float): Per-gram cap X. Units in ( mmol/(gi * hr) ).
            env_flux (float): Current media flux f_j of the exchange. Units in ( mmol/(gT * hr) ).
            excluded (set[int]): Model indices barred from the exchange for the rest of the
                iteration.

        State Modified (Side Effects):
            self._oc_caps (dict[str, float]): Records X for the exchange.
            self._oc_excluded (dict[str, set[int]]): Records the barred organisms.
            self._env_scaling_factors (np.ndarray): Column `ex_idx` set so that scaling * f_j = X
                for included organisms, and to 0 for excluded ones.
        """
        ex_id = self.env_fluxes.columns[ex_idx]
        self._oc_caps[ex_id] = cap
        self._oc_excluded[ex_id] = set(excluded)
        self._env_scaling_factors[:, ex_idx] = cap / env_flux
        for model_idx in excluded:
            self._env_scaling_factors[model_idx, ex_idx] = 0.0
        return

    def _lift_cap(self, ex_idx: int) -> None:
        """
        Remove the cap and exclusions on one exchange, restoring each organism's share to f_j / a_i.

        Exclusions are cleared too, so a push-up probe sees every organism's uncensored demand,
        including organisms that were barred. The refill then decides exclusions again.

        Args:
            ex_idx (int): Column index of the exchange in `self.env_fluxes`.

        State Modified (Side Effects):
            self._oc_caps (dict[str, float]): Drops the exchange.
            self._oc_excluded (dict[str, set[int]]): Drops the exchange.
            self._env_scaling_factors (np.ndarray): Column `ex_idx` reset to 1 / a_i.
        """
        ex_id = self.env_fluxes.columns[ex_idx]
        self._oc_caps.pop(ex_id, None)
        self._oc_excluded.pop(ex_id, None)
        self._env_scaling_factors[:, ex_idx] = 1.0 / self.rel_abund.flatten()
        return

    def _shared_cap_for(self,
                        ex_idx: int,
                        demand_per_gram: np.ndarray,
                        supply: float
                        ) -> tuple[float, set[int]]:
        """
        Find the viability-aware shared cap on one exchange with the solver `self.oc_method` picks.

        [Flow / Hierarchy]
        For "newton", call `_newton_shared_cap()`, which solves `_min_viable_uptake()` only for
            organisms the cap could leave below their minimum.
        For "optim", call `_min_viable_uptakes()` for every demanding organism, then `_shared_cap()`.

        Args:
            ex_idx (int): Column index of the exchange in `self.env_fluxes`.
            demand_per_gram (np.ndarray): Per-gram uptake demand u_ij, uptake positive.
                Size=(n_models,). Units in ( mmol/(gi * hr) ).
            supply (float): Current media flux f_j of the exchange. Units in ( mmol/(gT * hr) ).

        State Inputs (Attributes Used):
            self.oc_method (str): "optim" or "newton".
            self.rel_abund (np.ndarray): Relative abundance of each organism. Size=(n_models, 1).
            self.oc_rounding (int): Sets the tolerance `10**-oc_rounding` for comparing m_ij with X.

        Returns:
            tuple[float, set[int]]: A tuple containing:
                - float: The cap X. Units in ( mmol/(gi * hr) ).
                - set[int]: Model indices to bar from the exchange.

        Calls:
            - `_newton_shared_cap(demand_per_gram, rel_abund, supply, min_uptake_fn, tol)`
            - `self._min_viable_uptake(model_idx, ex_id)`
            - `self._min_viable_uptakes(ex_idx, demand_per_gram)`
            - `_shared_cap(demand_per_gram, rel_abund, supply, min_uptake, tol)`
        """
        ex_id = self.env_fluxes.columns[ex_idx]
        rel_abund = self.rel_abund.flatten()
        tol = 10.0 ** -self.oc_rounding

        if self.oc_method == "newton":
            return _newton_shared_cap(demand_per_gram, rel_abund, supply,
                                      lambda model_idx: self._min_viable_uptake(model_idx, ex_id),
                                      tol=tol)

        min_uptake = self._min_viable_uptakes(ex_idx, demand_per_gram)
        return _shared_cap(demand_per_gram, rel_abund, supply, min_uptake, tol=tol)

    def _min_viable_uptakes(self, ex_idx: int, demand_per_gram: np.ndarray) -> np.ndarray:
        """
        Collect the minimum viable uptake of one exchange for every organism that demands it.

        Args:
            ex_idx (int): Column index of the exchange in `self.env_fluxes`.
            demand_per_gram (np.ndarray): Per-gram uptake demand u_ij, uptake positive.
                Size=(n_models,). Units in ( mmol/(gi * hr) ).

        Returns:
            np.ndarray: m_ij per organism, 0 for organisms without demand. Size=(n_models,).
                Units in ( mmol/(gi * hr) ).

        Calls:
            - `self._min_viable_uptake(model_idx, ex_id)`
        """
        ex_id = self.env_fluxes.columns[ex_idx]
        min_uptake = np.zeros(self.num_models)
        for model_idx in range(self.num_models):
            if demand_per_gram[model_idx] > 0: # only check when demand exists; otherwise m_ij = 0
                min_uptake[model_idx] = self._min_viable_uptake(model_idx, ex_id)
        return min_uptake

    def _min_viable_uptake(self, model_idx: int, ex_id: str) -> float:
        """
        Solve for the smallest per-gram uptake of the given exchange that lets an organism grow.

        Every bound except the one on `ex_id` stays as `_set_env()` last set it, including caps on
        other metabolites. The model is restored on return.

        Args:
            model_idx (int): Index of the organism.
            ex_id (str): Exchange ID of the metabolite.

        State Inputs (Attributes Used):
            self.models (list[cb.Model]): The community models, bounds set by `_set_env()`.
            self.objective_rxns (dict[int, str]): Objective reaction of each model.

        State Modified (Side Effects):
            self.simulation_count (int): Incremented by 1 per call, feasible or not, so the count
                reflects all LP work done to reach the solution.

        Returns:
            float: Minimum viable uptake m_ij, positive. Units in ( mmol/(gi * hr) ). `np.inf` if
                the organism cannot reach `GROWTH_MIN_OBJ` at any uptake of the metabolite.
        """
        model = self.models[model_idx]
        self.simulation_count += 1

        with model:
            # open the exchange and require minimum growth
            exchange = model.reactions.get_by_id(ex_id)
            exchange.lower_bound = -1000.0 
            model.reactions.get_by_id(self.objective_rxns[model_idx]).lower_bound = GROWTH_MIN_OBJ

            # maximize the exchange flux; uptake is negative, so this minimizes uptake
            model.objective = exchange
            model.objective_direction = "max"
            value = model.slim_optimize(error_value=None)

        if value is None or np.isnan(value):
            return np.inf # m = inf means m > X, therefore any sharing cap will exclude the organism
        return max(0.0, -float(value)) # return positive uptake, 0 if the organism can grow without the metabolite

    def _resolve(self, iteration: int) -> None:
            """
            Re-solve every organism after a cap change and count the re-run.
    
            Args:
                iteration (int): The current iteration number for the simulation.
    
            State Modified (Side Effects):
                self._is_rerun (bool): Set to True.
                self._rerun_count (int): Incremented by 1.
                self._oc_n_resolves (int): Incremented by 1.
    
            Calls:
                - `self._solve_models(iteration)`
            """
            self._is_rerun = True
            self._rerun_count += 1
            self._oc_n_resolves += 1
            self._solve_models(iteration)
            return

    


    
    
    
    
    def __enter__(self):
        """Context manager entry point."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit point."""
        return False

    def summarize(self, element: str = "C") -> CommunitySummary:
        """Build a summary of the community's final fluxes.

        Args:
            element (str, optional): Chemical element (as in `cobra.Metabolite.elements`)
                used for the %-of-flux breakdowns. Defaults to `"C"` (carbon).

        Returns:
            CommunitySummary: Uptake/secretion tables for the community and each organism.
        """
        return CommunitySummary(self, element=element)
    
    def average_periodicity(self):
        """Average the flux history over the detected attractor.

        Averages `env_fluxes`/`org_fluxes` over the detected period, or, absent
        convergence, over the last `attractor_size` fraction of iterations with a printed
        warning. Called automatically at the end of `run_gifba`.

        Returns:
            tuple[pd.Series, pd.DataFrame]: `(env_flux_avg, org_flux_avg)`, the averaged
                media fluxes indexed by exchange ID and the averaged per-organism fluxes
                indexed by model.
        """
        # if no convergence, give warning and return average of all iterations
        if self.periodicity is None and self.iter_converged is None:
            self.periodicity = int(self.n_iterations * self.attractor_size) # set periodicity to a percentage of total n_iterations if no convergence, so at least some averaging is done

            print("Model did not converge or show periodicity within the iteration limit, results may be unreliable.")
            print(f"{self.periodicity} iterations ({self.attractor_size*100:.1f}%) will be used for flux calculations, but consider increasing the number of iterations or checking model setup.")

        if self.periodicity is not None and self.iter_converged is not None:
            if self.periodicity == 1:
                if self.verbose: print("System Fixed Point found at iteration", self.iter_converged, f"({self.iter_converged + 1} iterations run).")
            else:
                if self.verbose: print("System has periodic behavior with a period of", self.periodicity, "iterations. Last ", self.periodicity, "iterations will be averaged and stored.")
        
        # calculate average for the period size
        env_flux_avg = self.env_fluxes.loc[(slice(self.n_iterations - self.periodicity, self.n_iterations -1)), :].mean()
        org_flux_avg = self.org_fluxes.iloc[-self.periodicity * self.num_models:].groupby(level="Model").mean()
        return env_flux_avg, org_flux_avg
