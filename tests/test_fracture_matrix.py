import pytest

from n2bio.fba.cell import ReservoirCellState
from n2bio.geochemistry.minerals import BinaryMineral, equilibrate_binary
from n2bio.simulation.fracture_matrix import ExchangeLink, WaterBoundary, simulate_fracture_matrix


@pytest.mark.parametrize("ca,co3,solid", [(0.1, 0.2, 0), (0, 0.003, 1), (0, 0, 1e-6)])
def test_calcite_conserves_both_elements_across_phase_changes(ca, co3, solid):
    litres, ksp = 5, 1e-6
    result = equilibrate_binary(ca, co3, solid, litres, ksp)
    assert result.cation_mol_l * litres + result.solid_mol == pytest.approx(ca * litres + solid)
    assert result.anion_mol_l * litres + result.solid_mol == pytest.approx(co3 * litres + solid)
    product = result.cation_mol_l * result.anion_mol_l
    if result.solid_mol:
        assert product == pytest.approx(ksp)
    else:
        assert product < ksp
    assert min(result) >= 0


def test_fracture_matrix_conserves_solutes_with_well_and_mineral():
    volumes = {"matrix": 8, "fracture": 2}
    cells = {"matrix": ReservoirCellState({"H2_aq": 0.125}, {}),
             "fracture": ReservoirCellState({}, {})}
    result = simulate_fracture_matrix(
        cells, volumes, [ExchangeLink("matrix", "fracture", 2)],
        wells={"fracture": WaterBoundary(1, 1, {"Ca_aq": 0.001})},
        dt_h=0.5, steps=8, solid_mol={"matrix": {"calcite": 0.1}},
        minerals=[BinaryMineral("calcite", "Ca_aq", "CO3_aq", 1e-6)],
    )
    for snap in result["snapshots"]:
        def total(solute):
            dissolved = sum(volumes[k] * v.solutes.get(solute, 0) for k, v in snap["cells"].items())
            return dissolved + snap["produced_mol"].get(solute, 0)
        assert total("H2_aq") == pytest.approx(1)
        assert total("Ca_aq") + snap["solid_mol"]["matrix"]["calcite"] == pytest.approx(0.1 + 0.001 * snap["time_h"])
        assert total("CO3_aq") + snap["solid_mol"]["matrix"]["calcite"] == pytest.approx(0.1)
    assert snap["recovered_H2_mol"] > 0
    assert cells["matrix"].solutes == {"H2_aq": 0.125}


def test_exchange_matches_two_volume_backward_euler_and_respects_disconnection():
    cells = {k: ReservoirCellState({"tracer": c}, {}) for k, c in zip("abc", (1, 0, 7))}
    result = simulate_fracture_matrix(cells, dict(a=2, b=1, c=3), [ExchangeLink("a", "b", 1)],
                                      dt_h=1, steps=1)
    state = result["snapshots"][-1]["cells"]
    assert [state[k].solutes["tracer"] for k in "abc"] == pytest.approx([0.8, 0.4, 7])


def test_rejects_invalid_link():
    with pytest.raises(ValueError, match="link"):
        simulate_fracture_matrix({"a": ReservoirCellState({}, {})}, {"a": 2},
                                 [ExchangeLink("a", "b", 1)], dt_h=1, steps=1)


def test_directed_fracture_flow_matches_series_tanks_and_requires_water_balance():
    from n2bio.simulation.fracture_matrix import FractureFlow

    empty = ReservoirCellState({}, {})
    inputs = dict(cells={"inlet": empty, "outlet": empty}, water_l={"inlet": 1, "outlet": 1},
                  links=[], fracture_flows=[FractureFlow("inlet", "outlet", 1)], dt_h=1, steps=1)
    with pytest.raises(ValueError, match="balance"):
        simulate_fracture_matrix(**inputs)
    result = simulate_fracture_matrix(**inputs, wells={"inlet": WaterBoundary(1, 0, {"salt": 1}),
                                                       "outlet": WaterBoundary(0, 1, {})})
    snap = result["snapshots"][1]
    assert snap["cells"]["inlet"].solutes["salt"] == pytest.approx(0.5)
    assert snap["cells"]["outlet"].solutes["salt"] == pytest.approx(0.25)
    assert snap["produced_mol"]["salt"] == pytest.approx(0.25)


def test_competing_calcite_and_gypsum_conserve_the_common_calcium_pool():
    from n2bio.geochemistry.minerals import equilibrate_assemblage
    phases = {m.name: m for m in (BinaryMineral("calcite", "Ca", "CO3", 1e-6),
                                  BinaryMineral("gypsum", "Ca", "SO4", 3e-6))}
    for initial in ({"calcite": 1, "gypsum": 1}, {"gypsum": 1, "calcite": 1}):
        dissolved, solids = equilibrate_assemblage({}, initial, phases, 2)
        assert dissolved == pytest.approx({"Ca": 0.002, "CO3": 0.0005, "SO4": 0.0015})
        assert 2 * dissolved["Ca"] + sum(solids.values()) == pytest.approx(2)
        for ion, phase in [("CO3", "calcite"), ("SO4", "gypsum")]:
            assert 2 * dissolved[ion] + solids[phase] == pytest.approx(1)


def test_fracture_matrix_refinement_converges_to_analytic_tracer_decay():
    from math import exp

    cells = {"matrix": ReservoirCellState({"tracer": 1}, {}),
             "fracture": ReservoirCellState({}, {})}
    # V1=2, V2=1, G=1. The concentration difference decays at G*(1/V1+1/V2).
    exact = exp(-1.5)
    errors = []
    for steps in (8, 16, 32):
        history = simulate_fracture_matrix(cells, {"matrix": 2, "fracture": 1},
                                           [ExchangeLink("matrix", "fracture", 1)],
                                           dt_h=1/steps, steps=steps)
        final = history["snapshots"][-1]["cells"]
        difference = final["matrix"].solutes["tracer"] - final["fracture"].solutes["tracer"]
        errors.append(abs(difference - exact))
    assert errors[1] < 0.55 * errors[0]
    assert errors[2] < 0.55 * errors[1]
