"""Tests for the standalone helpers in ``gifba.utils``."""

from importlib.resources import files

import cobra as cb
from cobra.util.solver import linear_reaction_coefficients
import pandas as pd
import pytest

import gifba
from gifba import utils


def _model_state(model: cb.Model) -> list[tuple]:
    """Snapshot what the helpers under test used to mutate: IDs, compartments, bounds."""
    mets = [(met.id, met.compartment) for met in model.metabolites]
    rxns = [(rxn.id, rxn.lower_bound, rxn.upper_bound) for rxn in model.reactions]
    return mets + rxns


def test_load_simple_models_2_3_media(toy_models) -> None:
    models, media = toy_models("2_3_superfluous_crossfeed")
    assert media == {"EX_A(e)": -10, "EX_B(e)": -10}
    exchanges = {rxn.id for model in models for rxn in model.exchanges}
    assert set(media) <= exchanges


def test_find_min_medium_with_model_list(toy_models) -> None:
    models, _ = toy_models("4_1_crossfeed_competition")
    before = [_model_state(model) for model in models]

    medium = utils.find_min_medium(models=models, base_media={"EX_A(e)": -10}, min_growth=0.1)

    assert medium == {"EX_A(e)": -10.0}
    assert [_model_state(model) for model in models] == before


def test_find_min_medium_with_single_model(toy_models) -> None:
    models, _ = toy_models("1_1_single")
    medium = utils.find_min_medium(models=models[0], min_growth=0.1)
    assert set(medium) == {"EX_A(e)"}
    assert medium["EX_A(e)"] < 0


def test_find_min_medium_matches_community_path(toy_models) -> None:
    models, _ = toy_models("4_1_crossfeed_competition")
    community = gifba.gifbaObject(models, [{"EX_A(e)": -10}, 0.1])
    assert community.media == utils.find_min_medium(
        models=models, base_media={"EX_A(e)": -10}, min_growth=0.1
    )


def test_medium_shortfall_tops_up_short_model(toy_models) -> None:
    models, _ = toy_models("1_1_single")
    model = models[0]
    with model:
        model.medium = {"EX_A(e)": 1000}
        full_growth = model.slim_optimize()
    target = 0.5 * full_growth
    before = _model_state(model)

    extra = utils._medium_shortfall(model, {"EX_A(e)": 0.0}, target, 1000.0)

    assert set(extra) == {"EX_A(e)"} and extra["EX_A(e)"] > 0
    with model:
        model.medium = extra
        assert model.slim_optimize() == pytest.approx(target)
    assert utils._medium_shortfall(model, extra, target, 1000.0) == {}
    assert _model_state(model) == before


def test_find_min_medium_needs_models() -> None:
    with pytest.raises(ValueError):
        utils.find_min_medium()


def _stub_minimal_medium(monkeypatch: pytest.MonkeyPatch, uptake: dict[str, float]) -> None:
    """Make `cobra.medium.minimal_medium` return fixed exchange uptakes, so the combining
    step is tested independently of which degenerate solution a solver picks."""
    monkeypatch.setattr(
        cb.medium, "minimal_medium", lambda *args, **kwargs: pd.Series(uptake, dtype=float)
    )


def test_find_min_medium_adds_base_supply_to_exchange_uptake(toy_models, monkeypatch) -> None:
    models, _ = toy_models("1_1_single")
    _stub_minimal_medium(monkeypatch, {"EX_A(e)": 0.05})

    medium = utils.find_min_medium(models=models, base_media={"EX_A(e)": -0.05}, min_growth=0.1)

    assert medium["EX_A(e)"] == pytest.approx(-0.1)


def test_find_min_medium_caps_uptake_at_open_bound(toy_models, monkeypatch) -> None:
    models, _ = toy_models("1_1_single")
    _stub_minimal_medium(monkeypatch, {"EX_A(e)": 1000.0})

    medium = utils.find_min_medium(models=models, base_media={"EX_A(e)": -0.05}, min_growth=0.1)

    assert medium["EX_A(e)"] == -1000.0


def test_find_min_medium_takes_largest_requirement_across_models(toy_models, monkeypatch) -> None:
    models, _ = toy_models("1_1_single")
    uptakes = iter([{"EX_A(e)": 0.02}, {"EX_A(e)": 0.3}])
    monkeypatch.setattr(
        cb.medium,
        "minimal_medium",
        lambda *args, **kwargs: pd.Series(next(uptakes), dtype=float),
    )

    medium = utils.find_min_medium(
        models=[models[0], models[0]], base_media={"EX_A(e)": -0.05}, min_growth=0.1
    )

    assert medium["EX_A(e)"] == pytest.approx(-0.35)


def test_find_min_medium_raises_when_growth_unreachable(toy_models) -> None:
    models, _ = toy_models("1_1_single")
    with pytest.raises(ValueError, match="No minimal medium"):
        utils.find_min_medium(models=models, min_growth=1e6)



@pytest.mark.parametrize("case", ["2_1_crossfeed", "2_3_superfluous_crossfeed"])
def test_prepare_compartmentalized_model_leaves_community_untouched(toy_community, case: str) -> None:
    community = toy_community(case, rel_abund=[0.3, 0.7])
    before = [_model_state(model) for model in community.models]

    utils.prepare_compartmentalized_model(community, rel_abund=community.rel_abund)

    assert [_model_state(model) for model in community.models] == before


def test_prepare_compartmentalized_model_is_repeatable(toy_community) -> None:
    community = toy_community("2_1_crossfeed")
    obj_ids = ["EX_Bio(e1)", "EX_Bio(e2)"]

    first, first_obj = utils.prepare_compartmentalized_model(community, obj_rxn_ids=obj_ids)
    second, second_obj = utils.prepare_compartmentalized_model(community, obj_rxn_ids=obj_ids)

    assert [rxn.id for rxn in first_obj] == obj_ids
    assert sorted(rxn.id for rxn in first.reactions) == sorted(rxn.id for rxn in second.reactions)
    assert first.slim_optimize() == pytest.approx(second.slim_optimize())


def test_prepare_compartmentalized_model_scales_by_abundance(toy_community) -> None:
    community = toy_community("2_1_crossfeed", rel_abund=[0.25, 0.75])
    comp_model, _ = utils.prepare_compartmentalized_model(community)

    # Each organism's exchange carries its share of the shared e0 pool.
    ex1 = comp_model.reactions.get_by_id("EX_A(e1)")
    assert ex1.metabolites[comp_model.metabolites.get_by_id("A[e1]")] == pytest.approx(-4.0)
    assert ex1.lower_bound == pytest.approx(-10 / 0.25)



def test_prepare_compartmentalized_model_more_than_nine_organisms(toy_models) -> None:
    models = []
    for i in range(11):
        model = toy_models("1_1_single")[0][0]
        model.id = f"org{i + 1}"
        models.append(model)
    rel_abund = [i + 1 for i in range(11)]
    community = gifba.gifbaObject(models, {"EX_A(e)": -10}, rel_abund=rel_abund)

    comp_model, _ = utils.prepare_compartmentalized_model(community)

    # e11 must map to organism 11, not organism 1 from its last digit.
    abund = community.rel_abund.flatten()
    for idx in (0, 9, 10):
        ex = comp_model.reactions.get_by_id(f"EX_A(e{idx + 1})")
        met = comp_model.metabolites.get_by_id(f"A[e{idx + 1}]")
        assert ex.metabolites[met] == pytest.approx(-1 / abund[idx])


@pytest.mark.parametrize(
    ("case", "growth"),
    [("2_4_costly_crossfeed", (10.0, 0.0)), ("2_5_costly_crossfeed", (0.0, 20.0))],
)
def test_cfba_crossfeeds_only_when_it_pays(toy_community, case: str, growth: tuple) -> None:
    """cFBA hands all of A to B production once organism 2's yield on B is the better one.

    giFBA never crossfeeds in either case (see golden_values.py). In 2_4 the two
    routes tie, so only the community total is pinned there.
    """
    community = toy_community(case)
    comp_model, obj = utils.prepare_compartmentalized_model(
        community, obj_rxn_ids=["EX_Bio(e1)", "EX_Bio(e2)"]
    )
    # the shared e0 pool must hold only the medium, as in the toy-model notebooks
    for ex in comp_model.exchanges:
        ex.lower_bound, ex.upper_bound = 0, 1000
    comp_model.reactions.get_by_id("EX_A(e0)").lower_bound = community.media["EX_A(e)"]

    fluxes = comp_model.optimize().fluxes
    assert fluxes[obj[0].id] + fluxes[obj[1].id] == pytest.approx(sum(growth))
    if case == "2_5_costly_crossfeed":
        assert (fluxes[obj[0].id], fluxes[obj[1].id]) == pytest.approx(growth)
        assert fluxes["A_to_B(c1)"] > 0


def test_prepare_compartmentalized_model_with_micom(toy_community) -> None:
    pytest.importorskip("micom")
    case = "2_3_superfluous_crossfeed"
    community = toy_community(case)
    before = [_model_state(model) for model in community.models]
    paths = [str(files("gifba").joinpath("Toy_Models", f"sim2_3_org{i}.json")) for i in (1, 2)]

    comp_model, obj = utils.prepare_compartmentalized_model_with_micom(
        community, paths, {"EX_A(e)": -5}, rel_abund=[0.2, 0.8]
    )

    assert [rxn.id for rxn in obj] == [f"{community.objective_rxns[i]}__Org{i+1}" for i in range(2)]
    coefs = linear_reaction_coefficients(comp_model)
    assert coefs[obj[0]] == pytest.approx(0.2)
    assert coefs[obj[1]] == pytest.approx(0.8)
    assert comp_model.reactions.get_by_id("EX_A_m").lower_bound == -5
    assert comp_model.reactions.get_by_id("EX_B_m").lower_bound == 0
    assert [_model_state(model) for model in community.models] == before


def test_run_optcom_matches_known_growth(toy_community) -> None:
    pytest.importorskip("gurobipy")
    for case, expected in [("1_3_parallel", [10.0, 10.0]), ("2_1_crossfeed", [20.0, 10.0])]:
        _, summary = utils.run_optcom(toy_community(case))
        # the nonconvex solve stops within Gurobi's default optimality gap
        assert summary["growth"].tolist() == pytest.approx(expected, abs=1e-4)
        assert summary["duality_gap"].abs().max() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("case", ["2_4_costly_crossfeed", "2_5_costly_crossfeed"])
def test_run_optcom_never_pays_for_costly_crossfeeding(toy_community, case: str) -> None:
    """Organism 1's inner optimum never spends A on B, unlike cFBA in 2_5."""
    pytest.importorskip("gurobipy")
    optcom, summary = utils.run_optcom(toy_community(case))
    assert summary["growth"].tolist() == pytest.approx([10.0, 0.0], abs=1e-4)

    front = utils.optcom_pareto_front(optcom, n_points=5)
    assert front["First_Org_Flux"].tolist() == pytest.approx([10.0] * 5, abs=1e-4)
    assert front["Second_Org_Max_Flux"].tolist() == pytest.approx([0.0] * 5, abs=1e-4)


def test_run_optcom_organisms_are_at_their_inner_optimum(toy_community) -> None:
    pytest.importorskip("gurobipy")
    community = toy_community("2_1_crossfeed")
    optcom, summary = utils.run_optcom(community)
    abund = community.rel_abund.flatten()

    # plain FBA with the allocated uptake must reproduce each organism's growth
    for k, model in enumerate(community.models):
        with model:
            for ex in model.exchanges:
                if ex.id in optcom.uptake[k]:
                    ex.lower_bound = -optcom.uptake[k][ex.id].X
            assert abund[k] * model.slim_optimize() == pytest.approx(summary["growth"][k], abs=1e-6)


def test_run_optcom_leaves_community_untouched(toy_community) -> None:
    pytest.importorskip("gurobipy")
    community = toy_community("2_1_crossfeed")
    before = [_model_state(model) for model in community.models]
    utils.run_optcom(community)
    assert [_model_state(model) for model in community.models] == before


@pytest.mark.parametrize(
    ("case", "left", "right"),
    [
        ("1_3_parallel", (10.0, 10.0), (10.0, 10.0)),
        ("3_competition", (0.0, 10.0), (10.0, 0.0)),
        ("4_2_coupling", (5.0, 5.0), (10.0, 0.0)),
    ],
)
def test_optcom_pareto_front_ends(toy_community, case: str, left: tuple, right: tuple) -> None:
    pytest.importorskip("gurobipy")
    optcom, _ = utils.run_optcom(toy_community(case))
    front = utils.optcom_pareto_front(optcom, n_points=11)

    assert len(front) == 11
    first, last = front.iloc[0], front.iloc[-1]
    assert (first["First_Org_Flux"], first["Second_Org_Max_Flux"]) == pytest.approx(left, abs=1e-4)
    assert (last["First_Org_Flux"], last["Second_Org_Max_Flux"]) == pytest.approx(right, abs=1e-4)


def test_optcom_pareto_front_restores_the_model(toy_community) -> None:
    gp = pytest.importorskip("gurobipy")
    optcom, summary = utils.run_optcom(toy_community("3_competition"))
    n_constrs = optcom.model.NumConstrs

    utils.optcom_pareto_front(optcom, n_points=5)

    optcom.model.optimize()
    assert optcom.model.Status == gp.GRB.OPTIMAL
    assert optcom.model.NumConstrs == n_constrs
    assert optcom.model.ObjVal == pytest.approx(summary["growth"].sum(), abs=1e-6)
