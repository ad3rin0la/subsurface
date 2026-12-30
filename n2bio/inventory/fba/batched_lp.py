import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from ..compression.hypervoxel import groups
from ..compression.inheritance import Cache


def solver(S, E, objective):
    """One fixed model per cache. HiGHS solves each distinct row once."""
    S, E = csr_matrix(S, copy=True), csr_matrix(E, copy=True)
    obj = np.array(objective, float, copy=True)
    r = len(obj)
    cache = Cache()

    def solve(row):
        bounds = row[:2*r].reshape(r, 2)
        cap = row[2*r:]
        result = linprog(-obj, A_eq=S, b_eq=np.zeros(S.shape[0]),
                         A_ub=-E, b_ub=cap, bounds=bounds, method='highs',
                         options={'primal_feasibility_tolerance': 1e-9,
                                  'dual_feasibility_tolerance': 1e-9})
        if not result.success:
            raise RuntimeError(result.message)
        v = result.x
        if (np.any(abs(S @ v) > 1e-8) or np.any(E @ v < -cap-1e-9)
                or np.any(v < bounds[:, 0]-1e-9) or np.any(v > bounds[:, 1]+1e-9)):
            raise ValueError('invalid metabolic solution')
        return v

    def batch(bounds, cap, compress):
        if bounds.shape != (len(cap), r, 2) or cap.shape[1] != E.shape[0]:
            raise ValueError('LP dimensions')
        rows, index = groups(np.c_[bounds.reshape(len(cap), -1), cap], compress)
        values = [cache.evaluate(row, solve) if compress else solve(row) for row in rows]
        return np.stack(values), index

    batch.cache = cache
    return batch
