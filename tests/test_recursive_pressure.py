import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from n2bio.scaling import PhaseState, SparseCompositionalTransport
from n2bio.scaling.recursive import RecursivePressure
from examples.recursive_pressure import compare


def test_recursive_composition():
    h = RecursivePressure((3,5,7),1)
    a = np.arange(210.).reshape(2,105)
    for level in range(len(h.sizes)):
        np.testing.assert_allclose(h.compose(a,level).sum(axis=1),a.sum(axis=1))
    np.testing.assert_equal(h.compose(a)[0,0],a[0].reshape(3,5,7)[:2,:2,:2].sum())


def test_inherit_rebuild_and_retry():
    h = RecursivePressure((1,1,73),4)
    a = diags([-np.ones(72),np.full(73,3.),-np.ones(72)],[-1,0,1],format="csr")
    p = np.ones(73)
    rhs = np.linspace(1,2,73)
    for offset in (0.,0.,.3,0.):
        mat = a+diags(np.full(73,offset))
        r = h.solve(mat,rhs,p,1e-10,200)
        np.testing.assert_allclose(r,spsolve(mat,rhs),atol=1e-9)
    assert h.builds == 3
    h.solve(mat,rhs,r,1e-10,200)
    assert h.last["iterations"] == 0
    np.testing.assert_array_equal(p,np.ones(73))


def test_recursive_transport():
    f = SparseCompositionalTransport((3,5,7),(1.,1.,1.),.2,1e-14,
        PhaseState(np.array([[.5],[0.],[.5]]),np.array([.6,0.,.4])))
    h = f.enable_recursive_pressure(4)
    p = np.linspace(1.4e7,1.5e7,f.n)
    m = np.ones((1,f.n))
    for dt in (.02,.01):
        m,p,_,_ = f.advance(m,p,dt)
        np.testing.assert_allclose(m.sum(),f.n,rtol=1e-12)
        assert h.last["relative_residual"] <= 1e-9
    assert h.solves == 2
    assert compare((3,5,7),.1)["max_difference_pa"] < .2


if __name__ == "__main__":
    test_recursive_composition()
    test_inherit_rebuild_and_retry()
    test_recursive_transport()
