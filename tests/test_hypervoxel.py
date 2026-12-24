import numpy as np
import pytest
from n2bio.scaling.coupled import CoupledState, ExchangeRates
from n2bio.scaling.hypervoxel import HypervoxelSource, joint_modes


def test_exact_grouping():
    x = np.ones((1, 7))
    s = CoupledState(x, x[0].copy(), x.copy(), x.copy())
    aq = x.copy()
    for i, a in enumerate((s.pressure, s.biomass[0], s.retained[0], aq[0])):
        a[i] += 1

    def source(s, aq, dt):
        return ExchangeRates(s.fluid + s.pressure + aq, s.biomass, s.retained)

    wrapped = HypervoxelSource(source, 6)
    got = wrapped(s, aq, 1.)
    expected = source(s, aq, 1.)
    for k in vars(got):
        np.testing.assert_array_equal(getattr(got, k), getattr(expected, k))
    assert (wrapped.requested, wrapped.evaluated) == (7, 6)


def test_joint_rank_and_small_channel():
    x = np.arange(10.)[None]
    fields = dict(flow=x, chemistry=2*x, biology=1e-10*x[:, ::-1])
    modes, coeff = joint_modes(fields)
    assert len(modes) == 2
    for k, v in fields.items():
        assert np.linalg.norm(coeff[k] @ modes - v) < 1e-6*np.linalg.norm(v)
    assert len(joint_modes(dict(zero=x*0))[0]) == 0
    with pytest.raises(ValueError):
        joint_modes(dict(bad=[[np.nan]]))
