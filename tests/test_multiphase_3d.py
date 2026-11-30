import numpy as np

from n2bio.transport.multiphase_3d import (
    flux_cfl_timestep,
    solve_pressure_and_phase_fluxes,
    update_saturations,
)


def _initial_saturations():
    shape = (2, 2, 3)
    return np.stack(
        (
            np.full(shape, 0.7),
            np.full(shape, 0.2),
            np.full(shape, 0.1),
        )
    )


def test_pressure_gradient_adapts_to_rate_and_permeability_inputs():
    saturations = _initial_saturations()
    pressures = []
    for velocity, permeability in ((0.01, 50e-15), (0.02, 25e-15)):
        pressure, _, _ = solve_pressure_and_phase_fluxes(
            saturations,
            (velocity, 0.0, 0.0),
            (10.0, 10.0, 5.0),
            0.15,
            permeability,
            150.0e5,
            0.4,
        )
        pressures.append(pressure)

    pressure_drop_1 = pressures[0][0, 0, 0] - pressures[0][0, 0, -1]
    pressure_drop_2 = pressures[1][0, 0, 0] - pressures[1][0, 0, -1]
    assert pressure_drop_1 > 0.0
    assert pressure_drop_2 > pressure_drop_1


def test_three_phase_update_preserves_saturation_and_has_cfl_step():
    saturations = _initial_saturations()
    pressure, fluxes, _ = solve_pressure_and_phase_fluxes(
        saturations,
        (0.02, 0.0, 0.0),
        (10.0, 10.0, 5.0),
        0.15,
        50e-15,
        150.0e5,
        0.6,
    )
    dt_h = flux_cfl_timestep(fluxes, (10.0, 10.0, 5.0), 0.15)
    updated = update_saturations(
        saturations,
        fluxes,
        (10.0, 10.0, 5.0),
        0.15,
        dt_h,
    )

    assert np.isfinite(pressure).all()
    assert dt_h > 0.0
    assert np.all(updated >= 0.0)
    assert np.allclose(updated.sum(axis=0), 1.0)
    assert updated[2, 0, 0, 0] > saturations[2, 0, 0, 0]


def test_pressure_solver_reduces_rate_to_preserve_positive_pressure():
    pressure, _, effective_velocities = solve_pressure_and_phase_fluxes(
        _initial_saturations(),
        (0.05, 0.0, 0.0),
        (50.0, 50.0, 10.0),
        0.15,
        50e-15,
        150.0e5,
        0.2,
    )

    assert np.min(pressure) >= 75.0e5
    assert 0.0 < effective_velocities[0] < 0.05
