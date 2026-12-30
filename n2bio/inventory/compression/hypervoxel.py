"""Lossless grouping. Distinct operator inputs split automatically."""
import numpy as np


def groups(rows, compress):
    rows = np.asarray(rows, float)
    if rows.ndim != 2 or not np.isfinite(rows).all():
        raise ValueError('invalid operator input')
    if not compress:
        return rows, np.arange(len(rows))
    unique, inverse = np.unique(rows, axis=0, return_inverse=True)
    return unique, inverse.ravel()
