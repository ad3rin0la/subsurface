import numpy as np
from ..backends.cuda import contract


def exchange(flux, mapping, cuda=False):
    return contract('ir,kr->ik', flux, mapping, cuda=cuda)


def weighted(blocks, biomass):
    """Convert member-specific bounds to absolute reaction rates per cell."""
    b = np.asarray(biomass, float)
    if not np.isfinite(b).all() or (b < 0).any() or b.shape[1] != len(blocks):
        raise ValueError('invalid biomass')
    return np.concatenate([b[:, i, None, None]*np.asarray(bounds)
                           for i, bounds in enumerate(blocks)], axis=1)
