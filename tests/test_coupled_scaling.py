import numpy as np
import pytest
from n2bio.scaling import AdaptiveEOSCoupler, CoupledState, ExchangeRates
from n2bio.scaling.eos import ReflashingCompositionalTransport
from .test_eos_scaling import artificial_flash


def make(source, **kwargs):
    n = 8
    fluid = np.tile([[5.], [3.]], (1,n))
    p = np.full(n, 1.5e7)
    f = ReflashingCompositionalTransport((2,2,2), (1.,1.,1.),
                .2, 1e-13, fluid, p, 40., 358.15, .5,
                flash_fn=artificial_flash, max_relative_volume_error=1e-6)
    state = CoupledState(fluid, p, np.ones((2,n)), np.zeros((1,n)))
    return AdaptiveEOSCoupler(f, [[1.,1.]], [[1.,2.]], source, **kwargs), state


def decay(state, aq, dt):
    loss = -np.array([[.5], [.2]]) * state.biomass
    return ExchangeRates(np.zeros_like(aq), loss,
                         -np.array([[1.,2.]]) @ loss)


def test_adaptive_species_decay_and_element_balance():
    c,s = make(decay, rtol=1e-3)
    z,prod,d = c.advance(s, 1., 1.)
    assert d["rejected_steps"] > 0
    assert d["accepted_steps"] > 1
    np.testing.assert_allclose(z.biomass[:,0], np.exp(-np.array([.5,.2])),
                               rtol=.04)
    np.testing.assert_allclose(c.elements(z), c.elements(s), atol=1e-10)
    assert d["max_relative_element_balance"] < 1e-10
    np.testing.assert_array_equal(s.biomass, np.ones((2,8)))


def test_conservative_aqueous_exchange():
    def source(s, aq, dt):
        df = -.1*aq
        return ExchangeRates(df, np.zeros_like(s.biomass), -df.sum(axis=0)[None,:])
    c,s = make(source)
    z,_,d = c.advance(s,.2,.2)
    assert np.all(z.fluid[0] < s.fluid[0])
    np.testing.assert_allclose(c.elements(z), c.elements(s), atol=1e-10)


def test_invalid_source_rolls_back():
    def source(s, aq, dt):
        return ExchangeRates(np.ones_like(aq), np.zeros_like(s.biomass),
                             np.zeros_like(s.retained))
    c,s = make(source)
    f = c.flow
    before = f.frac.copy(), f.aqueous_volume_l
    with pytest.raises(ValueError, match="elemental conservation"):
        c.advance(s, 1., 1.)
    np.testing.assert_array_equal(f.frac, before[0])
    np.testing.assert_array_equal(f.aqueous_volume_l, before[1])


def test_unavailable_aqueous_source_fails_without_clipping():
    def source(s, aq, dt):
        rate = np.zeros_like(aq)
        rate[1] = -1.
        return ExchangeRates(rate, np.zeros_like(s.biomass),
                             -rate.sum(axis=0)[None,:])
    c,s = make(source, min_dt_h=.01)
    with pytest.raises(RuntimeError, match="timestep exhausted"):
        c.advance(s, .1, .1)


def test_pressure_gradient_moves_components_with_conservation():
    def zero(s, aq, dt):
        return ExchangeRates(np.zeros_like(aq), np.zeros_like(s.biomass),
                             np.zeros_like(s.retained))
    c,s = make(zero, rtol=1e-2)
    p = s.pressure.copy()
    p[0] *= 1.01
    s = CoupledState(s.fluid, p, s.biomass, s.retained)
    z,_,d = c.advance(s, .01, .01)
    assert not np.array_equal(z.fluid, s.fluid)
    assert np.ptp(z.pressure) < np.ptp(p)
    np.testing.assert_allclose(c.elements(z).sum(axis=1),
                               c.elements(s).sum(axis=1), atol=1e-8)
    assert d["max_relative_element_balance"] < 1e-9


def test_native_eos_reflash_after_conservative_local_exchange():
    from n2bio.thermophysics.three_phase import (
        COMPOSITIONAL_COMPONENT_NAMES, flash_three_phase)
    names = COMPOSITIONAL_COMPONENT_NAMES
    base = np.zeros(len(names))
    for name, amount in {"N2":.1,"CO2":.02,"H2":.01,
                         "methane":.2,"n-butane":.3}.items():
        base[names.index(name)] = amount
    flash = flash_three_phase(base, 150e5, 358.15, .7, 1., .5)
    phi = (.7 + flash.gas_volume_l + flash.oil_volume_l)/1000.
    n = 8
    fluid = np.tile(base[:,None], (1,n))
    p = np.full(n,150e5)
    f = ReflashingCompositionalTransport((2,2,2), (1.,1.,1.), phi,
        50e-15, fluid, p, .7, 358.15, .5, max_relative_volume_error=1e-3)
    idx = names.index("CO2")
    ef = np.zeros((1,len(names)))
    ef[0,idx] = 1.  # track carbon in CO2 and retained pool only
    def source(s, aq, dt):
        df = np.zeros_like(aq)
        df[idx] = -.001*aq[idx]
        return ExchangeRates(df, np.zeros_like(s.biomass), -df[idx:idx+1])
    c = AdaptiveEOSCoupler(f, ef, np.zeros((1,1)), source, rtol=.01)
    state = CoupledState(fluid, p, np.ones((1,n)), np.zeros((1,n)))
    before = f.frac.copy()
    z,_,d = c.advance(state,.01,.01)
    assert np.all(z.fluid[idx] < fluid[idx])
    assert not np.array_equal(before, f.frac)
    np.testing.assert_allclose(c.elements(z),c.elements(state),atol=1e-10)
    assert d["max_relative_volume_error"] < 1e-3
