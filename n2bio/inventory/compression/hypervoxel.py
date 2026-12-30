"""Lossless grouping. Distinct operator inputs split automatically."""
import numpy as np


def groups(rows, compress):
    rows = np.asarray(rows, float)
    if rows.ndim != 2 or not np.isfinite(rows).all():
        raise ValueError('invalid operator input')
    if not compress:
        return rows, np.arange(len(rows))
    # Compare whole contiguous byte records, avoiding per-column field
    # comparisons on wide tensors. Distinguishing signed zero is harmless.
    if not len(rows) or not rows.shape[1]:
        return rows, np.arange(len(rows))
    records = np.ascontiguousarray(rows).view(np.dtype((np.void, rows.shape[1]*rows.itemsize)))
    _, first, inverse = np.unique(records.ravel(), return_index=True, return_inverse=True)
    return rows[first], inverse.ravel()
