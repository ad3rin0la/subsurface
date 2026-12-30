"""Connected alternating injector/producer ring with a symmetry predictor."""
import numpy as np
from time import perf_counter
from n2bio.inventory import State, Reservoir, WATER, SLATE, community


def case(n, guess=None):
    p = 1e7
    k = len(SLATE)+2
    atoms = ([[2,0,0,0], [0,1,0,2], [0,0,2,0]]
             + [[0,i,2*i+2,0] for i in range(1,9)]
             + [[0,i,2*i-6,0] for i in [6,7,8,8,8]]
             + [[0,0,2,1],[0,6,12,6],[0,6,12,6]])
    i = np.arange(n)
    field = Reservoir(np.ones(n), p, 320, np.c_[i,(i+1)%n], np.full(n,1e-14),
                      [.001,.003,.00002], atoms)
    m = np.zeros((n,k))
    m[:, -3] = WATER
    m[:, -2] = 1.
    old = State(m, np.full(n,p))
    E = np.zeros((k,2))
    E[-2,0], E[-1,1] = -1, 1
    model = ([[1.,-1.]], E, [0.,1.])
    bio = community([model]*2, np.ones((n,2)), lambda c: [np.tile([0.,.25],(n,2,1))]*2)
    feed = np.zeros_like(m)
    feed[::2,0] = .1
    feed[::2,-3] = WATER*.001
    out = np.zeros((n,3))
    out[1::2,0] = .001
    start = perf_counter()
    step = field.step(old, 1., feed, out, bio, initial_delta=guess)
    elapsed = perf_counter()-start
    assert np.all(step.state.mol[1::2,0] > 0)
    assert np.allclose(step.transformed[:,-1], .5)
    print(n, elapsed, step.errors, flush=True)
    return np.c_[(step.state.mol-m)/np.maximum(1.,m), np.log(step.state.pa/p)]


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cold", action="store_true")
    cold = parser.parse_args().cold
    pattern = None if cold else case(2)
    for n in (10000,100000):
        case(n, None if cold else np.tile(pattern,(n//2,1)))
