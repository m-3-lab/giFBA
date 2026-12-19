"""Tests for the over-/under-consumption correction in ``gifbaObject``.

The communities here are built in code. Three organisms share two nutrients:

* ``o1`` needs both (``A + B -> BIO``),
* ``o2`` eats only A,
* ``o3`` eats only B.

Capping one nutrient lowers ``o1``'s demand for the other, which can leave an
earlier cap on that other nutrient too tight. The "stale" cases are built so
that this happens, and the correction must push the stale cap back up.

A second toy covers maintenance: two organisms share A, and an ``ATPM`` lower
bound gives an organism a minimum viable uptake. The shared cap must exclude an
organism that cannot grow at it instead of cycling through re-runs.
"""

import warnings

import cobra as cb
import numpy as np
import pytest
from scipy.optimize import root_scalar

from gifba.config import GROWTH_MIN_OBJ, ROUND
from gifba.gifba_object import (
    _newton_shared_cap,
    _newton_waterfill_cap,
    _uptake_ratio,
    gifbaObject,
)

SOLVER = "glpk"
N_ITERATIONS = 10
TOL = 1e-6


def _make_model(model_id: str, nutrients: list[str]) -> cb.Model:
    """Build an organism that turns one unit of each nutrient into one unit of biomass.

    Args:
        model_id: Model ID and name.
        nutrients: Nutrient letters the organism takes up, e.g. ``["A", "B"]``.

    Returns:
        A GLPK-pinned model with an exchange ``EX_<n>_e`` per nutrient and a
        ``BIO`` objective.
    """
    model = cb.Model(model_id)
    model.name = model_id
    biomass = cb.Reaction("BIO", lower_bound=0.0, upper_bound=1000.0)
    exchanges = []
    for nutrient in nutrients:
        met = cb.Metabolite(f"{nutrient}_e", compartment="e")
        exchange = cb.Reaction(f"EX_{nutrient}_e", lower_bound=-1000.0, upper_bound=1000.0)
        exchange.add_metabolites({met: -1.0})
        biomass.add_metabolites({met: -1.0})
        exchanges.append(exchange)
    model.add_reactions(exchanges + [biomass])
    model.objective = "BIO"
    model.solver = SOLVER
    return model


def _three_org_community(
    media_a: float, media_b: float, rel_abund: list[float], **kwargs: object
) -> gifbaObject:
    """Build the unrun o1/o2/o3 community on the given A and B supply."""
    models = [
        _make_model("o1", ["A", "B"]),
        _make_model("o2", ["A"]),
        _make_model("o3", ["B"]),
    ]
    media = {"EX_A_e": -float(media_a), "EX_B_e": -float(media_b)}
    return gifbaObject(models, media, rel_abund=rel_abund, **kwargs)


def _per_gram_growth(community: gifbaObject, org_final) -> list[float]:
    """Biomass flux per gram of each organism, ordered by model index."""
    rel_abund = community.rel_abund.flatten()
    return [
        float(org_final.loc[model_idx, "BIO"]) / rel_abund[model_idx]
        for model_idx in range(community.num_models)
    ]


def _gross_ratios(community: gifbaObject, iteration: int) -> dict[str, float]:
    """Gross-uptake consumption ratio per exchange present in the iteration's media."""
    env_ids = community.env_fluxes.columns
    env = community.env_fluxes.loc[iteration].to_numpy()
    uptake = (
        community.org_fluxes.xs(iteration, level="Iteration")[env_ids]
        .clip(upper=0)
        .sum(axis=0)
        .to_numpy()
    )
    return {
        ex_id: -uptake[j] / env[j]
        for j, ex_id in enumerate(env_ids)
        if abs(env[j]) >= 1e-12
    }


STALE_CASES = {
    "stale_A": ((5, 6), [0.25, 0.25, 0.5], [8.0, 12.0, 8.0]),
    "stale_B": ((6, 5), [0.25, 0.5, 0.25], [8.0, 8.0, 12.0]),
}
ALL_CASES = {
    **STALE_CASES,
    "no_stale": ((10, 16), [1 / 3, 1 / 3, 1 / 3], [15.0, 15.0, 33.0]),
}


@pytest.mark.parametrize("case", list(ALL_CASES))
def test_three_org_growth(case: str) -> None:
    """Each organism grows at the exact shared-cap equilibrium."""
    (media_a, media_b), rel_abund, expected = ALL_CASES[case]
    community = _three_org_community(media_a, media_b, rel_abund)
    _, org_final = community.run_gifba(n_iterations=N_ITERATIONS, method="pfba")

    assert _per_gram_growth(community, org_final) == pytest.approx(expected, abs=TOL)


@pytest.mark.parametrize("case", list(ALL_CASES))
def test_capped_metabolites_end_at_ratio_one(case: str) -> None:
    """Capped exchanges are consumed exactly; every other exchange stays at or below supply."""
    (media_a, media_b), rel_abund, _ = ALL_CASES[case]
    community = _three_org_community(media_a, media_b, rel_abund)
    community.run_gifba(n_iterations=N_ITERATIONS, method="pfba")

    ratios = _gross_ratios(community, community.iter_converged)
    tol = 10.0 ** -community.oc_rounding
    assert community._oc_caps, "no metabolite was capped"
    for ex_id, ratio in ratios.items():
        if ex_id in community._oc_caps:
            assert ratio == pytest.approx(1.0, abs=tol), ex_id
        else:
            assert ratio <= 1 + tol, ex_id


@pytest.mark.parametrize("case", list(STALE_CASES))
def test_stale_cap_is_pushed_up(case: str) -> None:
    """The stale cases reach the push-up step and record it in the log."""
    (media_a, media_b), rel_abund, _ = STALE_CASES[case]
    community = _three_org_community(media_a, media_b, rel_abund)
    community.run_gifba(n_iterations=N_ITERATIONS, method="pfba")

    actions = {entry["action"] for entry in community.oc_log}
    assert actions & {"lift", "refill"}


def test_oc_log_entries_are_complete() -> None:
    """Every log entry carries the documented keys."""
    community = _three_org_community(5, 6, [0.25, 0.25, 0.5])
    community.run_gifba(n_iterations=N_ITERATIONS, method="pfba")

    keys = {
        "iteration", "rerun", "exchange", "action", "X", "excluded", "ratio_before", "ratio_after"
    }
    assert community.oc_log
    for entry in community.oc_log:
        assert set(entry) == keys


def test_rerun_limit_is_per_metabolite() -> None:
    """With one re-run allowed per metabolite, A and B are each capped once, then A freezes."""
    community = _three_org_community(5, 6, [0.25, 0.25, 0.5], oc_max_reruns=1)
    with pytest.warns(UserWarning, match="EX_A_e"):
        _, org_final = community.run_gifba(n_iterations=N_ITERATIONS, method="pfba")

    first_iteration = [e for e in community.oc_log if e["iteration"] == 0]
    assert [(e["exchange"], e["action"]) for e in first_iteration] == [
        ("EX_A_e", "cap"),
        ("EX_B_e", "cap"),
    ]
    assert "EX_A_e" in {entry["exchange"] for entry in community.oc_unresolved}
    # A is left at its stale cap, which is what the limit is for.
    assert _per_gram_growth(community, org_final) == pytest.approx([8.0, 10.0, 8.0], abs=TOL)


def test_oc_allow_under_is_deprecated() -> None:
    """Passing the removed flag warns and has no effect."""
    with pytest.warns(DeprecationWarning, match="oc_allow_under"):
        community = _three_org_community(5, 6, [0.25, 0.25, 0.5], oc_allow_under=False)
    assert not hasattr(community, "oc_allow_under")


def test_oc_method_is_deprecated() -> None:
    """Passing the removed solver choice warns and has no effect."""
    with pytest.warns(DeprecationWarning, match="oc_method"):
        community = _three_org_community(5, 6, [0.25, 0.25, 0.5], oc_method="optim")
    assert not hasattr(community, "oc_method")


WATERFILL_CASES = [
    ((20.0, 20.0), (0.5, 0.5), 10.0, 10.0),
    ((4.0, 20.0), (0.5, 0.5), 10.0, 16.0),
    ((4.0, 6.0), (0.5, 0.5), 10.0, 6.0),  # supply exceeds demand: no cap needed
    ((-5.0, 20.0), (0.5, 0.5), 5.0, 10.0),  # the secreter counts as zero demand
]


@pytest.mark.parametrize(("demand", "rel_abund", "supply", "expected"), WATERFILL_CASES)
def test_newton_waterfill_cap(
    demand: tuple[float, ...],
    rel_abund: tuple[float, ...],
    supply: float,
    expected: float,
) -> None:
    """The cap X solves sum_i a_i * min(X, u_i) = supply."""
    cap = _newton_waterfill_cap(np.array(demand), np.array(rel_abund), supply)
    assert cap == pytest.approx(expected, abs=1e-9)


def test_uptake_ratio_ignores_same_run_secretion() -> None:
    """Secretion in the current run does not offset uptake against the media."""
    org_exchange_fluxes = np.array([[5.0, -8.0]])  # (n_ex, n_org): org 0 secretes, org 1 takes up
    env_current = np.array([[6.0]])
    ratio = _uptake_ratio(org_exchange_fluxes, env_current)
    assert ratio[0, 0] == pytest.approx(8.0 / 6.0)


def test_uptake_ratio_skips_empty_media() -> None:
    """Exchanges absent from the media get a ratio of 0 instead of dividing by zero."""
    org_exchange_fluxes = np.array([[-1.0], [-2.0]])
    env_current = np.array([[0.0], [4.0]])
    ratio = _uptake_ratio(org_exchange_fluxes, env_current)
    assert ratio.flatten() == pytest.approx([0.0, 0.5])


def _make_atpm_model(model_id: str, atpm_lb: float | None) -> cb.Model:
    """Build an organism that turns A into biomass, optionally with a maintenance drain.

    Args:
        model_id: Model ID and name.
        atpm_lb: Lower bound on ``ATPM: A_c ->``, or None for no maintenance reaction.

    Returns:
        A GLPK-pinned model ``EX_A_e -> TR -> A_c -> BIO`` with a ``BIO`` objective.
    """
    model = cb.Model(model_id)
    model.name = model_id
    a_e = cb.Metabolite("A_e", compartment="e")
    a_c = cb.Metabolite("A_c", compartment="c")

    exchange = cb.Reaction("EX_A_e", lower_bound=-1000.0, upper_bound=1000.0)
    exchange.add_metabolites({a_e: -1.0})
    transport = cb.Reaction("TR", lower_bound=0.0, upper_bound=1000.0)
    transport.add_metabolites({a_e: -1.0, a_c: 1.0})
    biomass = cb.Reaction("BIO", lower_bound=0.0, upper_bound=1000.0)
    biomass.add_metabolites({a_c: -1.0})
    reactions = [exchange, transport, biomass]

    if atpm_lb is not None:
        atpm = cb.Reaction("ATPM", lower_bound=atpm_lb, upper_bound=1000.0)
        atpm.add_metabolites({a_c: -1.0})
        reactions.append(atpm)

    model.add_reactions(reactions)
    model.objective = "BIO"
    model.solver = SOLVER
    return model


def _atpm_community(atpm_lbs: tuple[float | None, float | None], **kwargs: object) -> gifbaObject:
    """Build the unrun o1/o2 maintenance community on 6 of A at equal abundance."""
    models = [_make_atpm_model("o1", atpm_lbs[0]), _make_atpm_model("o2", atpm_lbs[1])]
    return gifbaObject(models, {"EX_A_e": -6.0}, rel_abund=[0.5, 0.5], **kwargs)


def _run_without_user_warning(community: gifbaObject):
    """Run the community, failing on any UserWarning (e.g. the re-run limit)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        return community.run_gifba(n_iterations=N_ITERATIONS, method="pfba")


def test_infeasible_at_fair_share_is_excluded() -> None:
    """o1 needs 7 of A but its fair share is 6: it is excluded and o2 takes the whole supply."""
    community = _atpm_community((7.0, None))
    _, org_final = _run_without_user_warning(community)

    assert _per_gram_growth(community, org_final) == pytest.approx([0.0, 12.0], abs=TOL)
    ratios = _gross_ratios(community, community.iter_converged)
    assert ratios["EX_A_e"] == pytest.approx(1.0, abs=TOL)
    assert any(0 in entry["excluded"] for entry in community.oc_log)
    assert not community.oc_unresolved


def test_feasible_at_fair_share_is_kept() -> None:
    """o1 needs 4 of A and its fair share is 6: both keep the equal per-gram cap."""
    community = _atpm_community((4.0, None))
    _, org_final = _run_without_user_warning(community)

    assert _per_gram_growth(community, org_final) == pytest.approx([2.0, 6.0], abs=TOL)
    assert all(not entry["excluded"] for entry in community.oc_log)


def test_nobody_viable() -> None:
    """Both need 7 of A on a fair share of 6: both are excluded without hitting the re-run limit."""
    community = _atpm_community((7.0, 7.0))
    _, org_final = _run_without_user_warning(community)

    assert _per_gram_growth(community, org_final) == pytest.approx([0.0, 0.0], abs=TOL)
    assert not community.oc_unresolved


SHARED_CAP_CASES = [
    ((12.0, 12.0), (0.5, 0.5), 6.0, (7.0, 0.0), 12.0, {0}),
    ((12.0, 12.0), (0.5, 0.5), 6.0, (4.0, 0.0), 6.0, set()),
    ((12.0, 12.0), (0.5, 0.5), 6.0, (7.0, 7.0), 0.0, {0, 1}),
    # a fair share of 4 rescues the m = 3 organisms once the m = 5 one is gone
    ((12.0, 12.0, 12.0), (1 / 3, 1 / 3, 1 / 3), 4.0, (5.0, 3.0, 3.0), 6.0, {0}),
    # tied minimums leave together, so model order does not pick the survivor
    ((12.0, 12.0, 12.0), (1 / 3, 1 / 3, 1 / 3), 3.0, (5.0, 5.0, 1.0), 9.0, {0, 1}),
    # an organism without demand is never excluded
    ((0.0, 12.0), (0.5, 0.5), 3.0, (0.0, 1.0), 6.0, set()),
]
SHARED_CAP_ARGS = ("demand", "rel_abund", "supply", "min_uptake", "expected_cap", "expected_excluded")


@pytest.mark.parametrize(SHARED_CAP_ARGS, SHARED_CAP_CASES)
def test_newton_shared_cap(
    demand: tuple[float, ...],
    rel_abund: tuple[float, ...],
    supply: float,
    min_uptake: tuple[float, ...],
    expected_cap: float,
    expected_excluded: set[int],
) -> None:
    """Organisms whose minimum viable uptake exceeds the cap are removed, largest first."""
    cap, excluded = _newton_shared_cap(
        np.array(demand), np.array(rel_abund), supply, lambda i: min_uptake[i]
    )
    assert cap == pytest.approx(expected_cap, abs=1e-9)
    assert excluded == expected_excluded


def _random_sharing_problem(
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Draw demands, abundances, a supply and minimum uptakes with m_i <= u_i.

    Half the draws take demands and minimums from a coarse grid, so exact ties and minimums equal
    to the demand come up often enough to exercise the tie rule.

    Returns:
        Demand u (some zero or negative), abundance a (sums to 1), supply (below or above the
        total demand) and minimum uptake m (0 where u <= 0).
    """
    n_orgs = int(rng.integers(1, 8))
    if rng.random() < 0.5:
        demand = rng.choice([-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 12.0], size=n_orgs)
        fraction = rng.choice([0.0, 0.25, 0.5, 1.0], size=n_orgs)
    else:
        demand = rng.uniform(-2.0, 15.0, size=n_orgs)
        fraction = rng.uniform(0.0, 1.0, size=n_orgs)
    rel_abund = rng.uniform(0.05, 1.0, size=n_orgs)
    rel_abund /= rel_abund.sum()

    total_demand = float(np.sum(rel_abund * np.maximum(0.0, demand)))
    supply = float(rng.uniform(0.01, 1.2)) * max(total_demand, 1.0)
    min_uptake = np.maximum(0.0, demand) * fraction
    return demand, rel_abund, supply, min_uptake


def _reference_waterfill_cap(demand: np.ndarray, rel_abund: np.ndarray, supply: float) -> float:
    """Water-fill cap by brentq, as an independent check on the Newton root finder."""
    demand = np.maximum(0.0, demand)
    if supply >= float(np.sum(rel_abund * demand)):
        return float(demand.max())

    def residual(cap: float) -> float:
        return float(np.sum(rel_abund * np.minimum(cap, demand))) - supply

    return float(root_scalar(residual, bracket=[0.0, float(demand.max())], method="brentq").root)


def _reference_shared_cap(
    demand: np.ndarray, rel_abund: np.ndarray, supply: float, min_uptake: np.ndarray, tol: float
) -> tuple[float, set[int]]:
    """Viability-aware cap that knows every m_i up front, as the supplement states it."""
    wanting = [i for i in range(demand.size) if demand[i] > 0]
    included = list(wanting)
    while included:
        cap = _reference_waterfill_cap(demand[included], rel_abund[included], supply)
        too_low = [i for i in included if min_uptake[i] > cap + tol]
        if not too_low:
            return cap, set(wanting) - set(included)
        worst = max(min_uptake[i] for i in too_low)
        included = [i for i in included if min_uptake[i] < worst - tol]
    return 0.0, set(wanting)


def test_newton_matches_brentq_on_random_problems() -> None:
    """On 2,000 random problems the Newton helpers match brentq and the eager m_i rule, with at
    most one LP per organism."""
    rng = np.random.default_rng(20261216)
    for _ in range(2000):
        demand, rel_abund, supply, min_uptake = _random_sharing_problem(rng)
        if not np.any(demand > 0):
            continue

        # water-fill alone
        expected = _reference_waterfill_cap(demand, rel_abund, supply)
        assert _newton_waterfill_cap(demand, rel_abund, supply) == pytest.approx(expected, abs=1e-8)

        # viability-aware cap, counting LP calls
        calls: list[int] = []

        def min_uptake_fn(model_idx: int) -> float:
            calls.append(model_idx)
            return float(min_uptake[model_idx])

        expected_cap, expected_excluded = _reference_shared_cap(
            demand, rel_abund, supply, min_uptake, tol=10.0 ** -ROUND
        )
        cap, excluded = _newton_shared_cap(demand, rel_abund, supply, min_uptake_fn)
        assert cap == pytest.approx(expected_cap, abs=1e-8)
        assert excluded == expected_excluded
        assert len(calls) == len(set(calls))
        assert len(calls) <= int(np.sum(demand > 0))


def test_min_viable_uptake() -> None:
    """With nothing else limiting, o1 needs its ATPM drain plus minimum growth, and the model is restored."""
    community = _atpm_community((7.0, None))
    count_before = community.simulation_count

    m = community._min_viable_uptake(0, "EX_A_e")

    assert m == pytest.approx(7.0 + GROWTH_MIN_OBJ, abs=1e-6)
    assert community.simulation_count == count_before + 1
    model = community.models[0]
    assert str(model.objective.expression).startswith("1.0*BIO")
    assert model.reactions.BIO.lower_bound == 0.0


def _make_floor_model(model_id: str, floor: float) -> cb.Model:
    """Build ``EX_A_e``, an ``A_e -> bio_c`` objective with lower bound `floor`, and ``EX_bio_e``.

    Biomass is a product here, so the objective is not a boundary reaction and `_set_env()`
    leaves its floor alone.
    """
    model = cb.Model(model_id)
    model.name = model_id
    a_e = cb.Metabolite("A_e", compartment="e")
    bio = cb.Metabolite("bio_c", compartment="c")
    exchange = cb.Reaction("EX_A_e", lower_bound=-1000.0, upper_bound=1000.0)
    exchange.add_metabolites({a_e: -1.0})
    growth = cb.Reaction("GROWTH", lower_bound=floor, upper_bound=1000.0)
    growth.add_metabolites({a_e: -1.0, bio: 1.0})
    secretion = cb.Reaction("EX_bio_e", lower_bound=0.0, upper_bound=1000.0)
    secretion.add_metabolites({bio: -1.0})
    model.add_reactions([exchange, growth, secretion])
    model.objective = "GROWTH"
    model.solver = SOLVER
    return model


def _floor_on_objective_community(media_a: float) -> gifbaObject:
    """Build the supplement's ATPM example: o1's ``A -> biomass`` objective has a floor of 7."""
    models = [_make_floor_model("o1", 7.0), _make_floor_model("o2", 0.0)]
    return gifbaObject(models, {"EX_A_e": -float(media_a)}, rel_abund=[0.5, 0.5])


def _per_gram_objective(community: gifbaObject, org_final) -> list[float]:
    """Objective flux per gram of each organism, ordered by model index."""
    rel_abund = community.rel_abund.flatten()
    return [
        float(org_final.loc[idx, rxn]) / rel_abund[idx]
        for idx, rxn in community.objective_rxns.items()
    ]


def test_min_viable_uptake_keeps_a_floor_on_the_objective() -> None:
    """A floor above GROWTH_MIN_OBJ on the objective reaction sets m_i, and is restored afterwards."""
    community = _floor_on_objective_community(5)

    assert community._min_viable_uptake(0, "EX_A_e") == pytest.approx(7.0, abs=1e-6)
    assert community._min_viable_uptake(1, "EX_A_e") == pytest.approx(GROWTH_MIN_OBJ, abs=1e-6)
    assert community.models[0].reactions.GROWTH.lower_bound == 7.0


@pytest.mark.parametrize(
    ("media_a", "expected", "excluded"),
    [(10, [10.0, 10.0], False), (5, [0.0, 10.0], True)],
    ids=["supply_10", "supply_5"],
)
def test_supplement_atpm_example(media_a: float, expected: list[float], excluded: bool) -> None:
    """With f_A = 5, o1 cannot reach its floor at the fair share of 5: it is barred and o2 takes
    the whole supply, without cycling to the re-run limit."""
    community = _floor_on_objective_community(media_a)
    _, org_final = _run_without_user_warning(community)

    assert _per_gram_objective(community, org_final) == pytest.approx(expected, abs=TOL)
    assert any(0 in entry["excluded"] for entry in community.oc_log) == excluded
    assert not community.oc_unresolved
