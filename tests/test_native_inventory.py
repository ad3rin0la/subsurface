import unittest
import numpy as np
from scipy.sparse import csr_matrix
from n2bio.inventory import Reservoir,State,SLATE,WATER
from n2bio.inventory.backends.native import Flash,sparse_lp
from n2bio.inventory.compression.operator import Operator,Transport
from n2bio.inventory.multiphase.flash import W,flash_three_phase
from n2bio.inventory.multiphase.transport import divergence,wells


class Kernels(unittest.TestCase):
    def flash(self,cuda):
        m = np.zeros((3,len(SLATE)))
        m[0,[0,10,W]] = [2000,1000,.4*WATER]
        m[1,W] = m[2,W] = WATER
        m[2,0] = .01
        f = Flash(320,.1,cuda)
        a,v = f(m,[1e7]*3)
        if cuda:
            a,v = a.get(),v.get()
        np.testing.assert_allclose(a.sum(1),m,atol=1e-10)
        ref = flash_three_phase(m[0,:W],1e7,320,400,1000,.1)
        np.testing.assert_allclose(v[0],[.4,ref.oil_volume_l/1000,ref.gas_volume_l/1000],rtol=1e-6)
        np.testing.assert_allclose(v[1:],[[1,0,0]]*2)

    def coupled(self,cuda):
        k = len(SLATE)+2
        atoms = np.eye(k)
        atoms[-1] = atoms[-2]
        f = Reservoir([1,1],1e7,320,[[0,1]],[1e-14],[.001,.003,.00002],atoms)
        m = np.zeros((2,k))
        m[:,W],m[:,-2] = WATER,1.
        state = State(m,[1e7]*2)
        inj = np.zeros_like(m)
        inj[0,W] = WATER*.001
        out = np.zeros((2,3))
        out[1,0] = .001
        ref = f.step(state,1,inj,out)
        compressed = f.step(state,1,inj,out,transport_tol=1e-10)
        np.testing.assert_allclose(compressed.state.mol,ref.state.mol,atol=1e-9)
        E = np.zeros((k,2))
        E[-2,0], E[-1,1] = -1.,1.
        lp = (csr_matrix([[1.,-1.]]),E,[0.,1.],np.tile([0.,.1],(2,2,1)))
        result = f.native_step(state,1,injection=inj,withdrawal=out,lp=lp,cuda=cuda)
        np.testing.assert_allclose(result.state.pa,ref.state.pa,rtol=1e-6)
        np.testing.assert_allclose(result.transformed[:,-1],.1,atol=1e-9)
        self.assertLess(max(result.errors.values()),1e-8)

    def test_reference(self):
        self.flash(False)
        self.coupled(False)

    def test_gpu(self):
        try:
            import cupy
        except ImportError:
            self.skipTest('CuPy unavailable')
        if not cupy.cuda.runtime.getDeviceCount():
            self.skipTest('no GPU')
        self.flash(True)
        self.coupled(True)

    def test_sparse_lp(self):
        args = ([[1,-1]],[[-1,0],[0,1]],[0,1],np.tile([0.,1.],(2,2,1)),[[.4,0],[2,0]])
        np.testing.assert_allclose(sparse_lp(*args,cuda=False),[[.4,.4],[1.,1.]],atol=1e-8)
        from n2bio.inventory.fba.sbml import prepare_reference
        ref = prepare_reference((csr_matrix(args[0]),np.array(args[1]),
                                 np.array(args[2],float),args[3]))
        np.testing.assert_allclose(sparse_lp(*args,cuda=False,reference=ref),
                                   [[.4,.4],[1.,1.]],atol=1e-8)
        with self.assertRaises(RuntimeError):
            sparse_lp(*args,cuda=False,iterations=1)

    def test_operator(self):
        rng = np.random.default_rng(57)
        a = rng.normal(size=(30,2))@rng.normal(size=(2,100))+rng.normal(size=(30,100))*1e-9
        atoms = np.ones((30,1))
        op = Operator(a,1e-6,atoms)
        self.assertLess(op.rank,4)
        x = rng.normal(size=(5,100))
        np.testing.assert_allclose(op.apply(x)@atoms,(x@a.T)@atoms,atol=1e-11)
        c = np.tile(np.arange(20.),(10,3,1))
        op = Transport(c,1e-9)
        self.assertEqual(op.rank,1)
        edges = np.array([[0,1],[1,2]])
        rates = np.array([[1.,-2,3],[2,1,5]])
        np.testing.assert_allclose(divergence(edges,rates,c,False,False,op),
                                   divergence(edges,rates,c,False,False),atol=1e-10)
        np.testing.assert_allclose(wells(c,None,np.ones((10,3)),True,False,op)[1],c.sum(1))
