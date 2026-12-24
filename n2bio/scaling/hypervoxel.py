"""Bounded cell batches for local exchange and joint spatial rank analysis."""
import numpy as np

from .coupled import CoupledState, ExchangeRates


class HypervoxelSource:
    """Wrap a deterministic, column-local AdaptiveEOSCoupler source.

    Identical input columns share one evaluation within each contiguous block.
    The callback must depend only on the supplied columns and timestep and
    use the same model everywhere. Never wrap spatially indexed callbacks.
    """

    def __init__(self, source, block_size=4096):
        if not isinstance(block_size, int) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        self.source = source
        self.block_size = block_size
        self.evaluated = self.requested = 0

    def __call__(self, state, aqueous, dt):
        n = state.pressure.size
        arrays = (state.fluid, state.biomass, state.retained, aqueous)
        if state.pressure.shape != (n,) or any(
                a.ndim != 2 or a.shape[1] != n for a in arrays):
            raise ValueError("expected flat pressure and row-by-cell arrays")
        outputs = [np.empty(a.shape, float) for a in arrays[:3]]
        for start in range(0, n, self.block_size):
            sl = slice(start, start + self.block_size)
            # Byte keys avoid precision loss from mixing integer and float rows.
            parts = [np.ascontiguousarray(a[:, sl].T).view(np.uint8)
                     for a in (*arrays, state.pressure[None, :])]
            keys = np.concatenate(parts, axis=1)
            keys = keys.view(np.dtype((np.void, keys.shape[1]))).ravel()
            _, idx, inverse = np.unique(keys, return_index=True, return_inverse=True)
            ids = idx + start
            local = CoupledState(state.fluid[:, ids], state.pressure[ids],
                                 state.biomass[:, ids], state.retained[:, ids])
            rates = self.source(local, aqueous[:, ids], dt)
            for out, rate in zip(outputs, (rates.fluid, rates.biomass, rates.retained)):
                rate = np.asarray(rate, float)
                if rate.shape != (out.shape[0], ids.size) or not np.isfinite(rate).all():
                    raise ValueError("invalid representative rates")
                out[:, sl] = rate[:, inverse]
            self.requested += keys.size
            self.evaluated += ids.size
        return ExchangeRates(*outputs)


def joint_modes(fields, tolerance=1e-6):
    """Return shared spatial modes and per-field coefficients for one block.

    Each input is (channels, cells). Reconstruct with coefficients[k] @ modes.
    Select the smallest SVD prefix meeting every relative Frobenius tolerance.
    Diagnostics only. Truncation does not certify local budgets or well outputs.
    """
    if not fields or not 0 <= tolerance < 1:
        raise ValueError("supply fields and a tolerance in [0, 1)")
    blocks = [np.asarray(x, float) for x in fields.values()]
    if any(x.ndim != 2 or not x.size or not np.isfinite(x).all() for x in blocks):
        raise ValueError("expected finite nonempty matrices")
    norms = [np.linalg.norm(x) or 1. for x in blocks]
    stack = np.vstack([x / scale for x, scale in zip(blocks, norms)])
    _, _, modes = np.linalg.svd(stack, full_matrices=False)
    # Reverse cumulative energy avoids cancellation near full rank.
    coeff = [x @ modes.T for x in blocks]
    rank = 0
    for c, scale in zip(coeff, norms):
        tail = np.cumsum(np.sum((c[:, ::-1] / scale)**2, axis=0))
        rank = max(rank, int(np.count_nonzero(tail > tolerance**2)))
    return modes[:rank].copy(), {k: c[:, :rank].copy()
                                 for k, c in zip(fields, coeff)}
