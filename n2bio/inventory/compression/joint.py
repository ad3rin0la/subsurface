"""Shared exact dictionary for jointly evaluated operator blocks."""
import numpy as np
from .hypervoxel import groups


def joint(compress, *blocks):
    sizes = [x.shape[1] for x in blocks]
    rows, index = groups(np.concatenate(blocks, axis=1), compress)
    return np.split(rows, np.cumsum(sizes)[:-1], axis=1), index
