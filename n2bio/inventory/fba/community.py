"""Fixed biomass over a step. Member rates use mol/s per cell."""
import numpy as np
from scipy.sparse import block_diag
from .batched_lp import solver
from .tensor import weighted, exchange


def community(members, biomass, bounds, *, operator_tol=None, atoms=None):
    """members contains (internal S, extracellular E, objective) tuples.
    bounds(concentration) supplies one [cell,reaction,2] array per member.
    E contains signed exchanges in the same order as the inventory.
    """
    internal, maps, objectives = zip(*members)
    mapping = np.hstack(maps)
    optimize = solver(block_diag(internal), mapping, np.concatenate(objectives))

    op = None
    if operator_tol is not None:
        from ..compression.operator import Operator
        op = Operator(mapping, operator_tol, atoms)

    def rate(concentration, available, dt, compress=True, cuda=False):
        limits = weighted(bounds(concentration), biomass)
        flux, index = optimize(limits, available/dt, compress)
        if compress and op is not None:
            result = op.apply(flux, cuda)
            # The Frobenius bound controls each output vector. Recompute
            # high-error or potentially substrate-limited rows exactly.
            unsafe = (op.error*np.linalg.norm(flux,axis=1) > operator_tol)
            unsafe[index[np.any(result[index] < -available/dt,axis=1)]] = True
            if unsafe.any():
                result[unsafe] = exchange(flux[unsafe],mapping,cuda)
            return result[index]
        return exchange(flux, mapping, cuda)[index]

    rate.operator = op
    rate.cache = optimize.cache
    return rate


def from_guilds(guilds, biomass, projection, unit_factor):
    """Adapt N2Bio GuildModel objects using an explicit component-by-exchange map.

    unit_factor converts one unit of native specific flux into mol/(biomass s).
    Account for every external row, including any lumped pools, in projection.
    """
    projection = np.asarray(projection, float)
    if (not np.isfinite(unit_factor) or unit_factor <= 0 or projection.ndim != 2
            or not np.isfinite(projection).all() or not np.all(projection.any(axis=0))):
        raise ValueError('invalid conversion or unmapped exchange')
    models, limits = [], []
    for g in guilds:
        obj = np.zeros(g.S.shape[1])
        obj[g.biomass_reaction_idx] = 1.
        models.append((g.S[:g.n_internal], projection @ g.S[g.n_internal:], obj))
        limits.append(unit_factor*np.column_stack((g.lb, g.ub)))
    return community(models, biomass, lambda c: limits)
