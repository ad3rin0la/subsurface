"""Matrix-free backward Euler. Reject failed steps without mutating state."""
import numpy as np
from scipy.optimize import root


def solve(initial, residual, tol, iterations):
    if np.max(abs(residual(initial))) <= tol:
        return initial
    result = root(residual, initial, method='krylov',
                  options={'fatol': tol, 'maxiter': iterations})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f'reduce timestep: {result.message}')
    return result.x
