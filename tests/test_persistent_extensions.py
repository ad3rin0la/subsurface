import numpy as np
from scipy.sparse import csr_matrix, diags
from n2bio.scaling.adaptive import partition, AdaptiveGasBrineTransport
from n2bio.scaling.gas_brine import gas_brine_flash, GasBrineTransport
from n2bio.scaling.device import DevicePressure
from n2bio.fba.scalable import ScalableCommunityFBA, LPTemplate


def test_refine():
    x = np.ones((2,105))
    assert np.unique(partition((3,5,7),x)).size == 1
    x[1,-1] += .001
    ids = partition((3,5,7),x)
    assert 1 < np.unique(ids).size < 105
    np.testing.assert_array_equal(x[:,ids],x)
    assert np.unique(partition((3,5,7),x,.01)).size == 1


def case(shape):
    n = int(np.prod(shape))
    p = np.full(n,15e6)
    m = np.tile([[100.],[20.],[250.]],(1,n))
    water = np.full(n,100.)
    _,g = gas_brine_flash(m,p,water,358.15,.5)
    phi = ((water+g)/1000).reshape(shape)
    return (shape,(1.,1.,1.),phi,1e-15,m,p,water.reshape(shape),358.15,.5)


def test_multirate_and_flow():
    args = case((3,5,7))
    a = AdaptiveGasBrineTransport(*args,refresh_every=2)
    b = GasBrineTransport(*args)
    m,p = args[4:6]
    assert a.eos_diagnostics.unique_flashes == 1
    assert a.advance(m,p,.01)[-1]['fresh_eos_cells'] == 0
    assert a.advance(m,p,.01)[-1]['fresh_eos_cells'] == 2
    p = p.copy()
    p[0] += 1000
    x = a.advance(m,p,.01)
    y = b.advance(m,p,.01)
    for i in range(3):
        np.testing.assert_allclose(x[i],y[i],rtol=1e-10)
    np.testing.assert_allclose(x[0].sum(axis=1),m.sum(axis=1))
    assert x[-1]['inherited_regions'] > 0


def test_refresh_and_rollback():
    from n2bio.scaling.coupled import AdaptiveEOSCoupler, CoupledState, ExchangeRates
    args = case((2,2,2))
    flow = AdaptiveGasBrineTransport(*args,drift=1e-5,refresh_every=2)
    m,p = args[4:6]
    changed = p+1.
    assert flow.advance(m,changed,.01)[-1]["fresh_eos_cells"] == 0
    assert flow.advance(m,changed,.01)[-1]["fresh_eos_cells"] == 2
    history = flow.history
    def fail_half_step(state,aq,dt):
        if dt < .01:
            raise ValueError("forced failure")
        return ExchangeRates(np.zeros_like(m),np.zeros((1,8)),np.zeros((1,8)))
    coupled = AdaptiveEOSCoupler(flow,[[1.,1.,1.]],[[1.]],fail_half_step)
    state = CoupledState(m,changed,np.ones((1,8)),np.zeros((1,8)))
    with np.testing.assert_raises_regex(ValueError,"forced failure"):
        coupled.advance(state,.01,.01)
    assert flow.history is history


def test_lp_cache():
    lp = LPTemplate(np.array([0.,1.]),((-10.,100.),(0.,100.)),
        csr_matrix([[1.,1.]]),np.zeros(1),csr_matrix((0,2)),np.empty(0),
        csr_matrix([[1.,0.]]),('substrate',),csr_matrix([[0.,1.]]),('cell',))
    solver = ScalableCommunityFBA(lp,cache_size=1)
    def solve(c):
        return solver.solve_cells([[c]],[1.],1.).objectives[0]
    assert solve(.002) == solve(.002) == 2
    assert solver.cache_hits == solver.lp_solves == 1
    lp.c[1] = 2
    assert solve(.002) == 4
    assert solve(.003) == 6
    assert solve(.002) == 4
    assert solver.lp_solves == 4


def check_device(backend):
    h = DevicePressure((3,5,7),4,backend=backend)
    a = diags([-np.ones(104),np.full(105,3.),-np.ones(104)],[-1,0,1],format='csr')
    x = np.linspace(10.,20.,105)
    result = h.solve(a,a@x,np.ones(105),1e-9,200)
    np.testing.assert_allclose(result,x,rtol=1e-8)
    np.testing.assert_allclose(float(h.compose(x).sum()),x.sum())


def test_device_cpu():
    check_device("numpy")


def test_cuda():
    import pytest
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA device unavailable")
    check_device("cupy")


if __name__ == '__main__':
    test_refine()
    test_multirate_and_flow()
    test_refresh_and_rollback()
    test_lp_cache()
    test_device_cpu()
