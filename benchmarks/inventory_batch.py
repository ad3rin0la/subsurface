"""Run from repo root with python -m benchmarks.inventory_batch."""
from time import perf_counter
import numpy as np
from n2bio.inventory import SLATE, community


def benchmark(n, compressed):
    k = len(SLATE)+2
    E = np.zeros((k, 2))
    E[-2, 0], E[-1, 1] = -1, 1
    model = ([[1., -1.]], E, [0., 1.])
    rate = community([model]*2, np.ones((n, 2)),
                     lambda c: [np.tile([0., .75], (n, 2, 1))]*2)
    m = np.ones((n, k))
    start = perf_counter()
    a = rate(m, m, 1, compressed)
    seconds = perf_counter()-start
    np.testing.assert_allclose(a, np.broadcast_to(E.sum(1), m.shape))
    print(f'{n} cells, compression={compressed}, {seconds:.4f} s')


if __name__ == '__main__':
    for size in (1000, 10000, 100000):
        benchmark(size, True)
        if size == 1000:
            benchmark(size, False)
