"""Run with OPENBLAS_NUM_THREADS=1 python -m examples.recursive_pressure."""
from time import perf_counter
import numpy as np
from n2bio.scaling import PhaseState, SparseCompositionalTransport


def compare(shape, dt):
    n = int(np.prod(shape))
    rng = np.random.default_rng(437)
    flow = SparseCompositionalTransport(
        shape, (1.,1.,1.), .2, rng.uniform(1e-15,5e-15,shape),
        PhaseState(np.array([[.5],[0.],[.5]]), np.array([.6,0.,.4])))
    p = rng.uniform(14.95e6,15.05e6,n)
    q = np.zeros(n)
    start = perf_counter()
    reference = flow.pressure_step(p,q,dt)
    baseline = perf_counter()-start
    start = perf_counter()
    hierarchy = flow.enable_recursive_pressure()
    result = flow.pressure_step(p,q,dt)
    recursive = perf_counter()-start
    return dict(n=n, dt_h=dt, baseline_s=baseline, recursive_s=recursive,
                max_difference_pa=float(abs(result-reference).max()),
                **hierarchy.last)


if __name__ == '__main__':
    for grid in ((10,20,50),(20,50,100)):
        for dt in (.025, 10.):
            runs = [compare(grid,dt) for _ in range(3)]
            result = runs[0].copy()
            for key in ("baseline_s", "recursive_s"):
                result[key] = float(np.median([r[key] for r in runs]))
            print(result, flush=True)
