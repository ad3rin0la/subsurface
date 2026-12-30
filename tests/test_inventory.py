import unittest
import numpy as np
from n2bio.inventory import Reservoir, State, SLATE, WATER, community
from n2bio.inventory import from_guilds
from n2bio.inventory.multiphase.transport import divergence

# N, C, H, O. Two aqueous isomers are appended to the native slate.
ATOMS = np.array([[2,0,0,0], [0,1,0,2], [0,0,2,0]]
                 + [[0,i,2*i+2,0] for i in range(1,9)]
                 + [[0,i,2*i-6,0] for i in [6,7,8,8,8]]
                 + [[0,0,2,1], [0,6,12,6], [0,6,12,6]])
K = len(ATOMS)
P = 1e7


def fixture(n=2, edges=()):
    m = np.zeros((n, K))
    m[:, -3] = WATER
    m[:, -2] = 1
    field = Reservoir(np.ones(n), P, 320, edges, np.full(len(edges), 1e-14),
                      [.001, .003, .00002], ATOMS)
    return field, State(m, np.full(n, P))


def microbes(n, invalid=False):
    E = np.zeros((K, 2))
    E[-2, 0] = -1
    E[-1, 1] = 2 if invalid else 1
    model = ([[1., -1.]], E, [0., 1.])
    return community([model]*2, np.ones((n, 2)),
                     lambda c: [np.tile([0., .75], (n, 2, 1))]*2)


class InventoryTests(unittest.TestCase):
    def test_flash(self):
        field, old = fixture()
        m = old.mol.copy()
        m[:, -3] *= .4
        m[:, 0] = 2000
        m[:, SLATE.index('n-octane')] = 1000
        s = State(m, old.pa)
        phase, v = field.partition(s, field.temp, field.pv, field.salt)
        self.assertTrue((v > 0).all())
        np.testing.assert_allclose(phase.sum(1), m, atol=1e-10)
        result = field.step(s, 1)
        np.testing.assert_allclose(result.volume.sum(1),
                                   np.exp(field.cr*(result.state.pa-P)), rtol=1e-8)

    def test_shared_pool(self):
        field, old = fixture()
        bio = microbes(2)
        a = field.step(old, 1, biology=bio)
        b = field.step(old, 1, biology=bio, compress=False)
        np.testing.assert_allclose(a.state.mol, b.state.mol, atol=1e-9)
        np.testing.assert_allclose(a.state.mol[:, -2:], [[0,1]]*2, atol=1e-9)
        self.assertGreater(bio.cache.hits, 0)
        self.assertGreater(field.partition.cache.hits, 0)
        self.assertTrue((old.mol[:, -2] == 1).all())

    def test_reject(self):
        field, old = fixture()
        with self.assertRaises(RuntimeError):
            field.step(old, 1, biology=microbes(2, True))
        with self.assertRaises(RuntimeError):
            field.step(old, 1, withdrawal=np.ones((2,3))*[0,0,.001])
        self.assertTrue((old.mol[:, -1] == 0).all())

    def test_open_field(self):
        field, old = fixture(2, [[0,1]])
        inj = np.zeros_like(old.mol)
        inj[0, -3] = .001*WATER
        out = np.zeros((2,3))
        out[1, 0] = .001
        step = field.step(old, 1, inj, out)
        self.assertGreater(step.state.pa[0], step.state.pa[1])
        self.assertLess(step.state.mol[0,-2], 1.)
        np.testing.assert_allclose((step.state.mol-old.mol).sum(0),
                                   (step.injected-step.produced).sum(0), atol=1e-6)

    def test_joint_step(self):
        field, old = fixture(2, [[0,1]])
        injection = np.zeros_like(old.mol)
        injection[0, [0,-3]] = [.1, .001*WATER]
        out = np.zeros((2,3))
        out[1,0] = .001
        bio = microbes(2)
        a, b = [field.step(old, 1, injection, out, bio, compress=flag)
                for flag in (True, False)]
        self.assertGreater(a.state.mol[1,0], 0)
        self.assertGreater(a.produced[1,-3], 0)
        self.assertGreater(a.transformed[0,-1], 0)
        self.assertLess(max(a.errors.values()), 1e-8)
        np.testing.assert_allclose(a.state.mol, b.state.mol, atol=1e-9)
        np.testing.assert_allclose(a.state.pa, b.state.pa, rtol=1e-9)

    def test_guild_adapter(self):
        from types import SimpleNamespace
        guild = SimpleNamespace(S=np.array([[1,-1],[-1,0],[0,1]]), n_internal=1,
                                biomass_reaction_idx=1, lb=[0,0], ub=[1,1])
        bio = from_guilds([guild], [[2.]], np.eye(2), .25)
        m = np.array([[1.,0.]])
        np.testing.assert_allclose(bio(m, m, 1), [[-.5,.5]])
        np.testing.assert_allclose(bio(m, m, 10), [[-.1,.1]])

    def test_countercurrent(self):
        c = np.arange(12.).reshape(2, 3, 2)
        for compressed in [True, False]:
            net = divergence(np.array([[0,1]]), np.array([[1.,-2.,3.]]),
                             c, compressed, False)
            np.testing.assert_allclose(net.sum(0), 0)
            np.testing.assert_allclose(net[1], c[0,0]-2*c[1,1]+3*c[0,2])


if __name__ == '__main__':
    unittest.main()
