"""Tests for the over-/under-consumption correction in ``gifbaObject``.

The communities here are built in code. Three organisms share two nutrients:

* ``o1`` needs both (``A + B -> BIO``),
* ``o2`` eats only A,
* ``o3`` eats only B.

Capping one nutrient lowers ``o1``'s demand for the other, which can leave an
earlier cap on that other nutrient too tight. The "stale" cases are built so
that this happens, and the correction must push the stale cap back up.
"""

import cobra as cb
import numpy as np
import pytest

from gifba.gifba_object import _uptake_ratio, _waterfill_cap, gifbaObject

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

    keys = {"iteration", "rerun", "exchange", "action", "X", "ratio_before", "ratio_after"}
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


@pytest.mark.parametrize(
    ("demand", "rel_abund", "supply", "expected"),
    [
        ((20.0, 20.0), (0.5, 0.5), 10.0, 10.0),
        ((4.0, 20.0), (0.5, 0.5), 10.0, 16.0),
        ((4.0, 6.0), (0.5, 0.5), 10.0, 6.0),  # supply exceeds demand: no cap needed
        ((-5.0, 20.0), (0.5, 0.5), 5.0, 10.0),  # the secreter counts as zero demand
    ],
)
def test_waterfill_cap(
    demand: tuple[float, ...],
    rel_abund: tuple[float, ...],
    supply: float,
    expected: float,
) -> None:
    """The cap X solves sum_i a_i * min(X, u_i) = supply."""
    cap = _waterfill_cap(np.array(demand), np.array(rel_abund), supply)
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
