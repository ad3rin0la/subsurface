import numpy as np
import pytest

import n2bio.simulation.compositional_3d as compositional_3d
from n2bio.simulation.compositional_3d import (
    simulate_compositional_reservoir_3d,
)
from n2bio.thermophysics.three_phase import (
    COMPOSITIONAL_COMPONENT_NAMES,
    flash_three_phase,
)


def _initial_moles():
    moles = np.zeros(len(COMPOSITIONAL_COMPONENT_NAMES))
    for name, amount in {
        "N2": 0.1,
        "CO2": 0.02,
        "H2": 0.01,
        "methane": 0.2,
        "n-butane": 0.3,
    }.items():
        moles[COMPOSITIONAL_COMPONENT_NAMES.index(name)] = amount
    return moles


def test_fully_implicit_3d_solver_preserves_closed_uniform_state():
    water_l = 0.7
    flash = flash_three_phase(
        _initial_moles(),
        150.0e5,
        358.15,
        water_l,
        1.0,
        0.5,
    )
    cell_pore_volume_l = (
        water_l + flash.gas_volume_l + flash.oil_volume_l
    )
    component_grid = np.broadcast_to(
        _initial_moles()[:, None, None, None],
        (len(COMPOSITIONAL_COMPONENT_NAMES), 2, 2, 2),
    ).copy()
    result = simulate_compositional_reservoir_3d(
        component_grid,
        np.full((2, 2, 2), water_l),
        nx=2,
        ny=2,
        nz=2,
        length_x_m=2.0,
        length_y_m=2.0,
        length_z_m=2.0,
        porosity=cell_pore_volume_l / 1000.0,
        permeability_m2=50.0e-15,
        initial_pressure_bar=150.0,
        temperature_k=358.15,
        salinity_mol_l=0.5,
        duration_h=1.0,
        dt_h=1.0,
        n_snapshots=2,
    )

    assert len(result["snapshots"]) == 2
    assert result["metrics"]["nonlinear_function_evaluations"] >= 0
    assert result["metrics"]["max_final_volume_closure_error_l"] < 1e-6
    assert result["metrics"]["final_component_moles"] == pytest.approx(
        result["metrics"]["initial_component_moles"],
        rel=1e-7,
    )
    assert result["thermodynamics"]["uncalibrated_binary_interactions"]


def test_fully_implicit_solver_requires_explicit_component_grid_shape():
    with pytest.raises(ValueError, match="component moles"):
        simulate_compositional_reservoir_3d(
            np.ones((3, 2, 2, 2)),
            np.ones((2, 2, 2)),
            nx=2,
            ny=2,
            nz=2,
            length_x_m=1.0,
            length_y_m=1.0,
            length_z_m=1.0,
            porosity=0.15,
            permeability_m2=50.0e-15,
            initial_pressure_bar=150.0,
            temperature_k=358.15,
            salinity_mol_l=0.5,
            duration_h=1.0,
            dt_h=1.0,
        )


def test_fully_implicit_solver_accepts_heterogeneous_property_volumes():
    water_l = 0.7
    initial = _initial_moles()
    flash = flash_three_phase(
        initial, 150.0e5, 358.15, water_l, 1.0, 0.5
    )
    factors = np.linspace(0.8, 1.2, 8).reshape((2, 2, 2))
    component_grid = np.broadcast_to(
        initial[:, None, None, None],
        (len(COMPOSITIONAL_COMPONENT_NAMES), 2, 2, 2),
    ).copy() * factors[None, ...]
    result = simulate_compositional_reservoir_3d(
        component_grid,
        water_l * factors,
        nx=2,
        ny=2,
        nz=2,
        length_x_m=2.0,
        length_y_m=2.0,
        length_z_m=2.0,
        porosity=(
            (water_l + flash.gas_volume_l + flash.oil_volume_l) / 1000.0
        ) * factors,
        permeability_m2=np.full((2, 2, 2), 50.0e-15),
        initial_pressure_bar=150.0,
        temperature_k=358.15,
        salinity_mol_l=0.5,
        duration_h=1.0,
        dt_h=1.0,
        n_snapshots=2,
    )
    assert result["metrics"]["final_component_moles"] == pytest.approx(
        result["metrics"]["initial_component_moles"],
        rel=1e-7,
    )


def test_fully_implicit_solver_reduces_timestep_after_nonlinear_failure(monkeypatch):
    water_l = 0.7
    initial = _initial_moles()
    flash = flash_three_phase(
        initial, 150.0e5, 358.15, water_l, 1.0, 0.5
    )
    component_grid = np.broadcast_to(
        initial[:, None, None, None],
        (len(COMPOSITIONAL_COMPONENT_NAMES), 2, 2, 2),
    ).copy()
    component_rates = np.zeros_like(component_grid)
    component_rates[
        COMPOSITIONAL_COMPONENT_NAMES.index("H2"), 0, 0, 0
    ] = 1.0e-5
    attempts = []

    def always_fail(*args, **kwargs):
        attempts.append(kwargs["args"][2])
        raise RuntimeError("forced nonlinear failure")

    monkeypatch.setattr(compositional_3d, "least_squares", always_fail)
    with pytest.raises(RuntimeError, match="forced nonlinear failure"):
        simulate_compositional_reservoir_3d(
            component_grid,
            np.full((2, 2, 2), water_l),
            nx=2,
            ny=2,
            nz=2,
            length_x_m=2.0,
            length_y_m=2.0,
            length_z_m=2.0,
            porosity=(water_l + flash.gas_volume_l + flash.oil_volume_l) / 1000.0,
            permeability_m2=50.0e-15,
            initial_pressure_bar=150.0,
            temperature_k=358.15,
            salinity_mol_l=0.5,
            duration_h=1.0,
            dt_h=1.0,
            component_well_rates_mol_h=component_rates,
            max_timestep_retries=2,
        )

    assert attempts == pytest.approx([1.0, 0.5, 0.25])
