import numpy as np
from ...thermophysics.three_phase import flash_three_phase, COMPOSITIONAL_COMPONENT_NAMES
from ..compression.hypervoxel import groups
from ..compression.inheritance import Cache

SLATE = COMPOSITIONAL_COMPONENT_NAMES + ('H2O',)
W = len(SLATE) - 1
WATER = 55500.0  # mol/m3


def partitioner():
    cache = Cache()

    def local(row):
        p, temp, pv, salt = row[:4]
        m = row[4:]
        water = m[W] / WATER
        r = flash_three_phase(m[:W], p, temp, water*1000, pv*1000, salt)
        vol = np.array([water, r.oil_volume_l/1000, r.gas_volume_l/1000])
        phase = np.zeros((3, len(m)))
        phase[:, :W] = [r.aqueous_component_moles, r.oil_component_moles,
                        r.gas_component_moles]
        phase[0, W:] = m[W:]
        if (not np.isfinite(vol).all() or (vol < 0).any() or (phase < 0).any()
                or not np.allclose(phase.sum(0), m, atol=1e-10, rtol=1e-9)
                or np.any(phase[vol == 0] != 0)):
            raise ValueError('invalid phase inventory')
        return phase, vol

    def partition(state, temp, pv, salt, compress=True):
        # Zero-partial-volume tracers never affect the native EOS. Preserve
        # each individual tracer amount without polluting flash cache keys.
        rows, idx = groups(np.c_[state.pa, temp, pv, salt, state.mol[:,:W+1]], compress)
        pairs = [cache.evaluate(row, local) if compress else local(row) for row in rows]
        phase, volume = map(np.stack, zip(*pairs))
        expanded = np.zeros((len(idx),3,state.mol.shape[1]))
        expanded[:,:,:W+1] = phase[idx]
        expanded[:,0,W+1:] = state.mol[:,W+1:]
        if np.any((volume[idx,0]==0) & (expanded[:,0,W+1:]!=0).any(1)):
            raise ValueError('aqueous tracer in dry cell')
        return expanded, volume[idx]

    partition.cache = cache
    return partition
