"""Dynamic thermodynamics / >64-cell compositional simulation regression."""
from types import SimpleNamespace

import numpy as np
import pytest

from n2bio.scaling.eos import ReflashingCompositionalTransport
from n2bio.thermophysics.three_phase import (
    COMPOSITIONAL_COMPONENT_NAMES, flash_three_phase)
from n2bio.simulation.compositional_3d import simulate_compositional_reservoir_3d


def artificial_flash(moles, pressure, temp, water_l, pore_l, nacl):
    fraction = float(np.clip(0.5 * pressure/1.5e7, 0.15, 0.85))
    aq = np.zeros_like(moles)
    aq[0] = moles[0] * fraction
    return SimpleNamespace(
        aqueous_component_moles=aq,
        gas_component_moles=moles-aq,
        oil_component_moles=np.zeros_like(moles),
        water_saturation=water_l/pore_l,
        gas_saturation=1-water_l/pore_l,
        oil_saturation=0.,
        volume_closure_error_l=0.)


def test_phase_updates_when_pressure_changes():
    shape = (2, 2, 2)
    inv = np.tile(np.array([[5.], [3.]]), (1, 8))
    p = np.full(8, 1.5e7)
    solver = ReflashingCompositionalTransport(
        shape, (1., 1., 1.), .2, 1e-13, inv, p, 40., 358.15, .5,
        flash_fn=artificial_flash, max_relative_volume_error=1e-5)
    before = solver.frac.copy()
    p[0] *= 1.1
    updated, _, removed, report = solver.advance(inv, p, 0.1)
    assert not np.array_equal(before, solver.frac)
    assert report["eos_unique_flashes"] >= 2
    np.testing.assert_allclose(updated.sum(axis=1)+removed,
                               inv.sum(axis=1), atol=1e-8)


def test_exact_repeat_flash_reuse_100k():
    calls = []
    def tracked(*args):
        calls.append(1)
        return artificial_flash(*args)
    shape = (20, 50, 100)
    n = int(np.prod(shape))
    inv = np.tile(np.array([[5.], [3.]]), (1, n))
    p = np.full(n, 1.5e7)
    solver = ReflashingCompositionalTransport(
        shape, (1., 1., 1.), .2, 1e-13, inv, p, 40., 358.15, .5,
        flash_fn=tracked, max_relative_volume_error=1e-6)
    updated, pnew, removed, report = solver.advance(inv, p, .1)
    assert len(calls) == 3
    assert report["eos_unique_flashes"] == 2
    np.testing.assert_allclose(updated.sum(axis=1)+removed,
                               inv.sum(axis=1), atol=1e-7)
    np.testing.assert_array_equal(pnew, p)


def test_volume_closure_failure_is_reported():
    def broken(*args):
        f = artificial_flash(*args)
        f.volume_closure_error_l = 30.
        return f
    p = np.full(8, 1.5e7)
    with pytest.raises(RuntimeError, match="volume closure"):
        ReflashingCompositionalTransport(
            (2, 2, 2), (1, 1, 1), .2, 1e-13,
            np.ones((2, 8)), p, 40., 358.15, .5,
            flash_fn=broken, max_relative_volume_error=1e-4)


def test_native_three_phase_eos_public_solver_125_cells():
    moles = np.zeros(len(COMPOSITIONAL_COMPONENT_NAMES))
    for name, value in {"N2": .1, "CO2": .02, "H2": .01,
                        "methane": .2, "n-butane": .3}.items():
        moles[COMPOSITIONAL_COMPONENT_NAMES.index(name)] = value
    flash = flash_three_phase(moles, 150e5, 358.15, .7, 1., .5)
    phi = (.7+flash.gas_volume_l+flash.oil_volume_l)/1000.
    shape = (5, 5, 5)
    initial = np.broadcast_to(moles[:, None, None, None],
                               (len(moles), *shape)).copy()
    result = simulate_compositional_reservoir_3d(
        initial, np.full(shape, .7),
        nx=5, ny=5, nz=5, length_x_m=5., length_y_m=5.,
        length_z_m=5., porosity=phi, permeability_m2=50e-15,
        initial_pressure_bar=150., temperature_k=358.15,
        salinity_mol_l=.5, duration_h=.1, dt_h=.1,
        backend="eos_split", eos_max_relative_volume_error=1e-5,
        snapshot_mode="totals")
    assert result["grid"]["shape_zyx"] == [5, 5, 5]
    assert result["metrics"]["native_eos_flash_calls"] == 3
    assert result["metrics"]["max_abs_component_balance_mol"] < 1e-7
    assert result["metrics"]["max_relative_volume_closure"] < 1e-5
    assert "not fully implicit" in result["thermodynamics"]["coupling"]


def test_native_eos_27_distinct_compositions_and_pore_volumes():
    """Every unique cell state invokes native PR/Henry rather than a frozen phase."""
    moles = np.zeros(len(COMPOSITIONAL_COMPONENT_NAMES))
    for name, value in {"N2": .1, "CO2": .02, "H2": .01,
                        "methane": .2, "n-butane": .3}.items():
        moles[COMPOSITIONAL_COMPONENT_NAMES.index(name)] = value
    flash = flash_three_phase(moles, 150e5, 358.15, .7, 1., .5)
    phi = (.7 + flash.gas_volume_l + flash.oil_volume_l)/1000.
    shape = (3, 3, 3)
    n = 27
    factors = np.linspace(.8, 1.2, n)
    inv = moles[:, None] * factors[None, :]
    p = np.full(n, 150e5)
    engine = ReflashingCompositionalTransport(
        shape, (1., 1., 1.), (phi*factors).reshape(shape), 50e-15,
        inv, p, (.7*factors).reshape(shape), 358.15, .5,
        max_relative_volume_error=1e-5)
    assert engine.eos_diagnostics.unique_flashes == n
    final, _, produced, diag = engine.advance(inv, p, .1)
    assert diag["eos_unique_flashes"] == 2*n
    np.testing.assert_allclose(final.sum(axis=1)+produced,
                               inv.sum(axis=1), atol=1e-7)
    assert diag["eos_max_relative_volume_error"] < 1e-5


def test_native_eos_100k_homogeneous_cells():
    """100k-cell native EOS memory/transport smoke test: only one exact state."""
    moles = np.zeros(len(COMPOSITIONAL_COMPONENT_NAMES))
    for name, value in {"N2": .1, "CO2": .02, "H2": .01,
                        "methane": .2, "n-butane": .3}.items():
        moles[COMPOSITIONAL_COMPONENT_NAMES.index(name)] = value
    flash = flash_three_phase(moles, 150e5, 358.15, .7, 1., .5)
    phi = (.7+flash.gas_volume_l+flash.oil_volume_l)/1000.
    shape = (20, 50, 100)
    n = int(np.prod(shape))
    inv = np.broadcast_to(moles[:, None], (len(moles), n)).copy()
    p = np.full(n, 150e5)
    engine = ReflashingCompositionalTransport(
        shape, (1., 1., 1.), phi, 50e-15, inv, p, .7, 358.15, .5,
        max_relative_volume_error=1e-5)
    result, _, recovered, report = engine.advance(inv, p, .1)
    assert report["eos_unique_flashes"] == 2
    np.testing.assert_allclose(result.sum(axis=1)+recovered,
                               inv.sum(axis=1), atol=1e-7)
    assert report["eos_max_relative_volume_error"] < 1e-5


def test_split_well_requires_positive_physical_storage():
    m = np.zeros((len(COMPOSITIONAL_COMPONENT_NAMES), 2, 2, 2))
    water = np.full((2, 2, 2), .7)
    q = np.zeros((2, 2, 2))
    q[0, 0, 0] = 1e-8
    with pytest.raises(ValueError, match="rock_compressibility"):
        simulate_compositional_reservoir_3d(
            m, water, nx=2, ny=2, nz=2, length_x_m=2.,
            length_y_m=2., length_z_m=2., porosity=.2,
            permeability_m2=1e-13, initial_pressure_bar=150.,
            temperature_k=358.15, salinity_mol_l=.5,
            duration_h=.1, dt_h=.1, backend="eos_split",
            volume_well_rates_m3_h=q)
