"""Optional CuPy contractions. No implicit device fallback."""
import numpy as np


def contract(expr, *arrays, cuda=False):
    if not cuda:
        return np.einsum(expr, *arrays, optimize=True)
    import cupy as cp
    return cp.asnumpy(cp.einsum(expr, *(cp.asarray(x) for x in arrays)))
