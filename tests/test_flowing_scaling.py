import numpy as np
from examples.flowing_benchmark import run
from n2bio.scaling.gas_brine import gas_brine_flash, NAMES
from n2bio.thermophysics.three_phase import (
    COMPOSITIONAL_COMPONENT_NAMES, flash_three_phase)


def test_vectorized_matches_native():
    rng = np.random.default_rng(35)
    p = np.linspace(4e6,2e7,15)
    water = rng.uniform(40,150,p.size)
    mol = rng.uniform(10,200,(3,p.size))
    mol[0,0] = mol[1,1] = 0
    aq,gas = gas_brine_flash(mol,p,water,358.15,.5)
    idx = [COMPOSITIONAL_COMPONENT_NAMES.index(k) for k in NAMES]
    for i,pressure in enumerate(p):
        full = np.zeros(len(COMPOSITIONAL_COMPONENT_NAMES))
        full[idx] = mol[:,i]
        ref = flash_three_phase(full,pressure,358.15,water[i],250.,.5,
                                tolerance=1e-12)
        assert ref.oil_volume_l == 0
        np.testing.assert_allclose(aq[:,i],ref.aqueous_component_moles[idx],
                                   atol=1e-8,rtol=1e-8)
        np.testing.assert_allclose(gas[i],ref.gas_volume_l,rtol=1e-9)


def test_reject_outside_envelope():
    with np.testing.assert_raises_regex(ValueError, "gas-only"):
        gas_brine_flash(np.ones((3,1)),np.array([1e7]),np.ones(1),170.,.5)


def test_flow_and_exchange():
    d = run((5,6,8))
    assert d["unique_pressures"] == 240
    assert d["methane_net_redistribution_mol"] > 0
    assert d["max_relative_volume_error"] < .002
    assert d["max_scaled_step_error"] <= 1
