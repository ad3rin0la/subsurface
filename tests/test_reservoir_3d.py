import numpy as np
import pytest

from n2bio import simulate_reservoir_3d
from n2bio.kinetics.parameters import KineticParameters, ReservoirConditions
from n2bio.simulation.state import BiologicalState


def _run_reservoir(initial=None, **overrides):
    kwargs = {
        "nx": 4,
        "ny": 3,
        "nz": 2,
        "length_x_m": 40.0,
        "length_y_m": 30.0,
        "length_z_m": 10.0,
        "darcy_velocity_x_m_per_h": 0.05,
        "duration_h": 24.0,
        "dt_h": 1.0,
        "n_snapshots": 3,
    }
    kwargs.update(overrides)
    return simulate_reservoir_3d(
        KineticParameters(),
        ReservoirConditions(),
        initial or BiologicalState(
            N2_aq=5.0e-4,
            NH4_aq=1.0e-4,
            HC_ali=4.25e-3,
            HC_arom=0.75e-3,
            X=0.005,
            P_N2=100.0,
        ),
        **kwargs,
    )


def test_reservoir_3d_returns_finite_zyx_fields_and_production_metrics():
    result = _run_reservoir()

    assert result["grid"]["shape_zyx"] == [2, 3, 4]
    assert len(result["snapshots"]) == 3
    for snapshot in result["snapshots"]:
        for field in (
            "N2_aq",
            "H2_aq",
            "N2_g",
            "CO2_g",
            "H2_g",
            "X",
            "cum_H2",
            "pressure_bar",
        ):
            values = np.asarray(snapshot[field])
            assert values.shape == (2, 3, 4)
            assert np.isfinite(values).all()
            assert (values >= 0.0).all()
        phase_saturation = sum(
            np.asarray(snapshot[name]) for name in ("S_w", "S_o", "S_g")
        )
        assert np.allclose(phase_saturation, 1.0)

    assert result["injection"]["dissolved_N2_boundary_mol_L"] == pytest.approx(5e-4)
    assert result["metrics"]["total_H2_generated_mol"] > 0.0
    assert result["metrics"]["recovered_H2_mol"] >= 0.0
    assert result["metrics"]["recovered_dissolved_H2_mol"] >= 0.0
    assert result["metrics"]["recovered_gas_H2_mol"] >= 0.0
    assert result["metrics"]["recovered_H2_mol"] == pytest.approx(
        result["metrics"]["recovered_dissolved_H2_mol"]
        + result["metrics"]["recovered_gas_H2_mol"]
    )
    assert result["thermodynamics"]["equilibrated_components"] == [
        "N2",
        "CO2",
        "H2",
    ]
    assert result["thermodynamics"]["max_flash_component_balance_error_mol"] < 1e-8


def test_reservoir_3d_scales_inlet_n2_with_pressure_and_transports_in_x():
    result = _run_reservoir(
        initial=BiologicalState(N2_aq=1.0e-4, P_N2=100.0),
        darcy_velocity_x_m_per_h=0.1,
        duration_h=12.0,
        injection_P_N2_bar=200.0,
    )
    final_n2 = np.asarray(result["snapshots"][-1]["N2_aq"])

    assert result["injection"]["dissolved_N2_boundary_mol_L"] == pytest.approx(2e-4)
    assert final_n2[0, 0, 0] > final_n2[0, 0, -1]


def test_flashing_hydrogen_can_be_recovered_in_gas_phase():
    initial = BiologicalState(
        N2_aq=0.0,
        H2_aq=0.2,
        HC_ali=0.0,
        HC_arom=0.0,
        X=0.0,
        P_N2=0.0,
        P_H2=0.0,
    )
    result = _run_reservoir(
        initial=initial,
        water_saturation=0.7,
        gas_saturation=0.1,
        injection_gas_fraction=0.5,
        duration_h=12.0,
    )

    assert result["metrics"]["recovered_gas_H2_mol"] > 0.0
    assert result["metrics"]["recovered_H2_mol"] == pytest.approx(
        result["metrics"]["recovered_gas_H2_mol"]
        + result["metrics"]["recovered_dissolved_H2_mol"]
    )


def test_reservoir_3d_rejects_nonphysical_initial_concentrations():
    with pytest.raises(ValueError, match="Initial concentrations"):
        _run_reservoir(initial=BiologicalState(N2_aq=-1e-4, P_N2=100.0))


@pytest.mark.parametrize(
    "overrides",
    [
        {"nx": 1},
        {"length_y_m": 0.0},
        {"darcy_velocity_z_m_per_h": -0.01},
    ],
)
def test_reservoir_3d_rejects_invalid_grid_or_flow_settings(overrides):
    with pytest.raises(ValueError):
        _run_reservoir(**overrides)
