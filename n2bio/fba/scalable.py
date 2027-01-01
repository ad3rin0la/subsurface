"""Batch genome-scale FBA without per-reservoir-cell COBRA model copies.

Compile *all* optlang linear constraints, including community abundance and
custom maintenance constraints, to one SciPy/HiGHS sparse LP. Reservoir cells
share the same stoichiometric/operator structure; only extracellular uptake
RHS differs. Exact duplicate RHS vectors are solved once, with full residual
certificates on every unique LP. Optional uptake bins require a feasible lower solution and an objective gap check.

This is an alternative batch optimization backend for ``CommunityModel``;
COBRApy/SBML remain the metabolic source of truth.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
from hashlib import sha256
from typing import Mapping, Optional, Sequence

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack


@dataclass(frozen=True)
class LPTemplate:
    c: np.ndarray                       # maximize c @ x
    bounds: tuple                      # SciPy list of (lower, upper)
    eq: csr_matrix
    rhs_eq: np.ndarray
    ub: csr_matrix
    rhs_ub: np.ndarray
    exchange_rows: csr_matrix          # rows compute net exported mol/(gDW*h)
    exchange_names: tuple
    growth_rows: csr_matrix            # rows compute per-species growth flux
    growth_names: tuple


def _matrix_from_coefficients(expressions, variables):
    """Compile the coefficient dictionaries of optlang linear constraints."""
    ids = {v.name: i for i, v in enumerate(variables)}
    rows, cols, vals = [], [], []
    for row, expr in enumerate(expressions):
        # Modern optlang exposes this on Constraint and Objective objects.
        coefficients = expr.get_linear_coefficients(variables)
        for variable, coefficient in coefficients.items():
            value = float(coefficient)
            if value:
                rows.append(row)
                cols.append(ids[variable.name])
                vals.append(value)
        # A nonlinear objective/constraint is not an FBA LP. Fail closed.
        if getattr(expr, 'is_Linear', True) is False:
            raise ValueError('nonlinear optlang expression is not supported')
    return csr_matrix((vals, (rows, cols)), shape=(len(expressions), len(variables)))


def compile_community_lp(community, *, uptake_ceiling_flux=1000.0) -> LPTemplate:
    """Compile an existing n2bio.fba.community.CommunityModel (no model copy)."""
    if not np.isfinite(uptake_ceiling_flux) or uptake_ceiling_flux <= 0:
        raise ValueError('uptake_ceiling_flux must be finite and positive')
    model = community.model
    variables = list(model.variables)
    indices = {variable.name: index for index, variable in enumerate(variables)}
    objective = _matrix_from_coefficients([model.objective], variables).toarray()[0]
    if model.objective.direction == 'min':
        objective = -objective
    constraints = list(model.constraints)
    linear = _matrix_from_coefficients(constraints, variables)
    eq_rows, up_rows, up_rhs, eq_rhs = [], [], [], []
    for index, constraint in enumerate(constraints):
        lower, upper = constraint.lb, constraint.ub
        if lower is not None and upper is not None and float(lower) == float(upper):
            eq_rows.append(index)
            eq_rhs.append(float(upper))
        else:
            if upper is not None:
                up_rows.append(linear.getrow(index))
                up_rhs.append(float(upper))
            if lower is not None:
                up_rows.append(-linear.getrow(index))
                up_rhs.append(-float(lower))
    # The native reservoir-cell adapter dynamically opens exchange uptake
    # bounds according to finite substrate inventory. CommunityModel's
    # initial medium defaults to zero uptake; without this relaxation the
    # compiled LP would prohibit *all* uptake even with substrate available.
    variable_bounds = [(float(v.lb) if v.lb is not None else None,
                        float(v.ub) if v.ub is not None else None) for v in variables]
    exchange_rows = []
    for name, reaction_id in community.environment_exchanges.items():
        reaction = model.reactions.get_by_id(reaction_id)
        forward = indices[reaction.forward_variable.name]
        reverse = indices[reaction.reverse_variable.name]
        old_lb, old_ub = variable_bounds[reverse]
        variable_bounds[reverse] = (old_lb,
            max(float(uptake_ceiling_flux), old_ub if old_ub is not None else 0.))
        exchange_rows.append(csr_matrix(([1., -1.], ([0, 0], [forward, reverse])), shape=(1, len(variables))))
    growth_rows = []
    for name, reaction_id in community.biomass_reactions.items():
        reaction = model.reactions.get_by_id(reaction_id)
        forward = indices[reaction.forward_variable.name]
        reverse = indices[reaction.reverse_variable.name]
        growth_rows.append(csr_matrix(([1., -1.], ([0, 0], [forward, reverse])), shape=(1, len(variables))))
    def stack(items):
        return vstack(items, format='csr') if items else csr_matrix((0, len(variables)))
    return LPTemplate(
        c=np.asarray(objective, float),
        bounds=tuple(variable_bounds),
        eq=linear[eq_rows].tocsr() if eq_rows else stack([]),
        rhs_eq=np.asarray(eq_rhs),
        ub=stack(up_rows), rhs_ub=np.asarray(up_rhs),
        exchange_rows=stack(exchange_rows),
        exchange_names=tuple(community.environment_exchanges),
        growth_rows=stack(growth_rows),
        growth_names=tuple(community.biomass_reactions),
    )


@dataclass(frozen=True)
class BatchFBAResult:
    status: np.ndarray
    objectives: np.ndarray
    exchange_fluxes: np.ndarray
    growth_fluxes: np.ndarray
    unique_lps: int
    max_equality_residual: float
    max_inequality_violation: float
    max_negative_inventory: float
    clustered_cells: int = 0
    max_objective_gap: float = 0.


class ScalableCommunityFBA:
    def __init__(self, template: LPTemplate, *, cache_size=256):
        if not isinstance(cache_size, int) or cache_size < 0:
            raise ValueError("invalid LP cache size")
        self.cache_size = cache_size
        self._solutions = OrderedDict()
        self._signature = None
        self.cache_hits = self.lp_solves = 0
        self.lp = template
        n = len(template.c)
        if template.eq.shape[1] != n or template.ub.shape[1] != n or template.exchange_rows.shape != (len(template.exchange_names), n) or template.growth_rows.shape[1] != n:
            raise ValueError('LP dimensions are inconsistent')

    def _validate_cache(self):
        # Include mutable sparse coefficients, bounds, objective and outputs.
        digest = sha256()
        for value in vars(self.lp).values():
            arrays = ((value.indptr,value.indices,value.data)
                      if hasattr(value,"indptr") else (value,))
            digest.update(repr(getattr(value,"shape",None)).encode())
            for a in arrays:
                if isinstance(a,np.ndarray):
                    digest.update(repr((a.shape,a.dtype.str)).encode())
                    digest.update(a.tobytes())
                else:
                    digest.update(repr(a).encode())
        signature = digest.digest()
        if signature != self._signature:
            self._solutions.clear()
            self._signature = signature

    @classmethod
    def from_community(cls, community, *, uptake_ceiling_flux=1000.0):
        return cls(compile_community_lp(community, uptake_ceiling_flux=uptake_ceiling_flux))

    def solve_cells(self, concentrations_mol_l, biomass_gdw_l, dt_h, *, max_unique=10000,
                    cluster_width=None, objective_atol=0.):
        """Run FBA for many reservoir cells without allocating per-cell LP models.

        ``concentrations_mol_l``: [n_exchanges, n_cells], order given by
        ``template.exchange_names``. ``biomass_gdw_l``: [n_cells]. A zero
        biomass cell returns zero exchange and growth, without invoking LP.
        Species biomass ratios remain those used to compile the community;
        rebuild the template when community abundance constraints change.
        Optional cluster_width bins uptake limits in flux units. objective_atol
        bounds the absolute objective loss, not individual flux deviations.
        """
        conc = np.asarray(concentrations_mol_l, float)
        biomass = np.asarray(biomass_gdw_l, float).ravel()
        if conc.ndim != 2 or conc.shape != (len(self.lp.exchange_names), biomass.size):
            raise ValueError('concentrations must be [exchange, cell]')
        if (np.any(conc < 0) or np.any(biomass < 0) or not np.isfinite(conc).all()
            or not np.isfinite(biomass).all() or not np.isfinite(dt_h) or dt_h <= 0):
            raise ValueError('concentrations, biomass and dt must be nonnegative and finite')
        ncell = biomass.size
        ne = len(self.lp.exchange_names)
        ng = len(self.lp.growth_names)
        active = np.flatnonzero(biomass > 0)
        if not len(active):
            return BatchFBAResult(np.full(ncell,"inactive",dtype="<U16"),
                np.zeros(ncell),np.zeros((ne,ncell)),np.zeros((ng,ncell)),
                0,0.,0.,0.)
        # -v_EX <= available * 1000 / (dt * gDW/L), for net-export positive.
        limits = (conc[:, active] * (1000.0/dt_h) / biomass[None, active]).T
        if not np.isfinite(limits).all():
            raise ValueError('invalid uptake limits (overflow)')
        if cluster_width is not None and ne:
            if (not np.isfinite(cluster_width) or cluster_width <= 0 or
                    not np.isfinite(objective_atol) or objective_atol < 0):
                raise ValueError("invalid clustering parameters")
            return self._cluster(limits, active, ncell, cluster_width,
                                 objective_atol, max_unique)
        return self._solve_limits(limits, active, ncell, max_unique)

    def _cluster(self, limits, active, ncell, width, atol, budget):
        # Only the RHS varies. The tight feasible set is a subset of each
        # member's set, which in turn is a subset of the loose feasible set.
        bins = np.floor(limits/width)
        if not np.isfinite(bins).all():
            raise ValueError("cluster width too small")
        keys, group = np.unique(bins, axis=0, return_inverse=True)
        group = group.ravel()
        k = len(keys)
        low = np.full((k,limits.shape[1]),np.inf)
        high = np.zeros_like(low)
        np.minimum.at(low,group,limits)
        np.maximum.at(high,group,limits)
        endpoints = np.vstack((low,high))
        bound = self._solve_limits(endpoints,np.arange(2*k),2*k,budget)
        gap = bound.objectives[k:]-bound.objectives[:k]
        ok = ((bound.status[:k]=="optimal") & (bound.status[k:]=="optimal")
              & (gap >= 0) & (gap <= atol)
              & np.all(low+bound.exchange_fluxes[:,:k].T >= 0,axis=1))
        if max(bound.max_equality_residual,bound.max_inequality_violation)>1e-8:
            ok[:] = False
        share = ok[group]
        fallback = limits[~share]
        all_rhs = np.vstack((endpoints,fallback))
        count = len(np.unique(all_rhs,axis=0))
        if count > budget:
            raise RuntimeError("cluster fallback exceeds max_unique")
        if fallback.size:
            result = self._solve_limits(fallback,active[~share],ncell,budget)
        else:
            result = BatchFBAResult(np.full(ncell,"inactive",dtype="<U16"),
                np.zeros(ncell),np.zeros((limits.shape[1],ncell)),
                np.zeros((len(self.lp.growth_names),ncell)),0,0.,0.,0.)
        sel = active[share]
        idx = group[share]
        result.status[sel] = np.where(gap[idx]>0,"approximate","optimal")
        result.objectives[sel] = bound.objectives[idx]
        result.exchange_fluxes[:,sel] = bound.exchange_fluxes[:,idx]
        result.growth_fluxes[:,sel] = bound.growth_fluxes[:,idx]
        return BatchFBAResult(result.status,result.objectives,result.exchange_fluxes,
            result.growth_fluxes,count,
            max(result.max_equality_residual,bound.max_equality_residual),
            max(result.max_inequality_violation,bound.max_inequality_violation),
            max(result.max_negative_inventory,bound.max_negative_inventory),
            int(np.sum(share & (np.bincount(group)[group]>1))),
            float(np.max(gap[idx],initial=0.)))

    def _solve_limits(self, limits, active, ncell, max_unique):
        ne, ng = len(self.lp.exchange_names), len(self.lp.growth_names)
        result_status = np.full(ncell, 'inactive', dtype='<U16')
        objective = np.zeros(ncell)
        exchanges = np.zeros((ne,ncell))
        growth = np.zeros((ng,ncell))
        unique, reverse = np.unique(limits, axis=0, return_inverse=True)
        if len(unique) > max_unique:
            raise RuntimeError(f'{len(unique)} unique FBA environments exceed max_unique={max_unique}; '
                               'use domain decomposition, parameter clustering with certificates, '
                               'or increase the explicit solve budget')
        inequalities = vstack((self.lp.ub, -self.lp.exchange_rows), format='csr')
        maxeq = maxineq = maxneg = 0.
        if self.cache_size:
            self._validate_cache()
        reverse = reverse.ravel()
        ordered = active[np.argsort(reverse,kind="stable")]
        offsets = np.r_[0,np.cumsum(np.bincount(reverse))]
        for index, bound_vector in enumerate(unique):
            rhs_ub = np.concatenate((self.lp.rhs_ub, bound_vector))
            key = bound_vector.tobytes()
            which = ordered[offsets[index]:offsets[index+1]]
            if self.cache_size and key in self._solutions:
                self.cache_hits += 1
                self._solutions.move_to_end(key)
                obj, ex, gr, eq, ub, neg = self._solutions[key]
                result_status[which] = "optimal"
                objective[which] = obj
                exchanges[:,which] = ex
                growth[:,which] = gr
                maxeq, maxineq, maxneg = max(maxeq,eq), max(maxineq,ub), max(maxneg,neg)
                continue
            self.lp_solves += 1
            solved = linprog(-self.lp.c, A_ub=inequalities if inequalities.shape[0] else None,
                             b_ub=rhs_ub if inequalities.shape[0] else None,
                             A_eq=self.lp.eq if self.lp.eq.shape[0] else None,
                             b_eq=self.lp.rhs_eq if self.lp.eq.shape[0] else None,
                             bounds=self.lp.bounds, method='highs')
            if not solved.success:
                result_status[which] = 'infeasible'
                continue
            x = solved.x
            residual_eq = np.max(np.abs(self.lp.eq@x-self.lp.rhs_eq)) if self.lp.eq.shape[0] else 0.
            residual_ub = np.max((inequalities@x-rhs_ub)) if inequalities.shape[0] else 0.
            negative_inventory = np.max(np.maximum(-(bound_vector + self.lp.exchange_rows@x), 0)) if ne else 0.
            maxeq = max(maxeq, float(residual_eq))
            maxineq = max(maxineq, float(residual_ub))
            maxneg = max(maxneg, float(negative_inventory))
            result_status[which] = 'optimal'
            objective[which] = float(self.lp.c@x)
            exchanges[:, which] = np.asarray(self.lp.exchange_rows@x).reshape(-1, 1)
            growth[:, which] = np.asarray(self.lp.growth_rows@x).reshape(-1, 1)
            if self.cache_size:
                j = which[0]
                self._solutions[key] = (objective[j],exchanges[:,j:j+1].copy(),
                    growth[:,j:j+1].copy(),residual_eq,residual_ub,negative_inventory)
                if len(self._solutions) > self.cache_size:
                    self._solutions.popitem(last=False)
        return BatchFBAResult(result_status, objective, exchanges, growth,
                              len(unique), maxeq, maxineq, maxneg)
