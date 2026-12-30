"""Biomass inventories are pairs of aqueous and immobile pseudo-components."""
import numpy as np


class Dynamic:
    def __init__(self, pairs, attach, detach, factory):
        self.pairs = np.asarray(pairs)
        if (self.pairs.ndim != 2 or self.pairs.shape[1] != 2
                or self.pairs.dtype.kind not in 'iu'
                or np.unique(self.pairs).size != self.pairs.size):
            raise ValueError('distinct mobile/attached pairs required')
        self.mobile, self.immobile = self.pairs.T
        self.a, self.d = np.broadcast_arrays(attach, detach, np.zeros(len(pairs)))[:2]
        if not np.isfinite([self.a,self.d]).all() or np.any(np.minimum(self.a,self.d)<0):
            raise ValueError('invalid attachment rates')
        self.factory = factory

    def source(self, mol, c, pool, dt, compress, cuda):
        m, a = self.mobile, self.immobile
        biomass = mol[:,m]+mol[:,a]
        rate = self.factory(biomass)(c, pool, dt, compress, cuda)
        transfer = self.a*mol[:,m]-self.d*mol[:,a]
        rate[:,m] -= transfer
        rate[:,a] += transfer
        return rate
