"""Fixed-abundance community LP evaluated at backward Euler trial states."""
from dataclasses import dataclass
import numpy as np
from .adaptive import partition
from ..thermophysics.three_phase import COMPOSITIONAL_COMPONENT_NAMES as NAMES


@dataclass(frozen=True)
class ImplicitCommunity:
    solver: object
    exchange_map: dict
    fractions: dict
    biomass_gdw: object
    max_unique: int = 10000

    @classmethod
    def from_community(cls, community, exchange_map, biomass_gdw, *,
                       uptake_ceiling_flux=1000., max_unique=10000):
        from ..fba.scalable import ScalableCommunityFBA
        if community.growth_variable_name is None:
            raise ValueError("compile a fixed-abundance community")
        solver = ScalableCommunityFBA.from_community(
            community, uptake_ceiling_flux=uptake_ceiling_flux)
        return cls(solver,exchange_map,
                   dict(community.abundances),biomass_gdw,max_unique)

    def bind(self,shape):
        return CommunityRun(self,shape)


class CommunityRun:
    def __init__(self,config,shape):
        self.config = config
        self.shape = shape
        lp = config.solver.lp
        if set(config.exchange_map) != set(lp.exchange_names):
            raise ValueError("map every community exchange exactly once")
        self.rows = [NAMES.index(config.exchange_map[k]) for k in lp.exchange_names]
        if not self.rows or len(set(self.rows)) != len(self.rows):
            raise ValueError("require distinct mapped components")
        if set(config.fractions) != set(lp.growth_names):
            raise ValueError("missing species fractions")
        self.fractions = np.array([config.fractions[k] for k in lp.growth_names],float)
        if np.any(self.fractions<=0) or not np.isclose(self.fractions.sum(),1.,rtol=0,atol=1e-10):
            raise ValueError("positive fractions summing to one required")
        self.biomass = np.broadcast_to(np.asarray(config.biomass_gdw,float),shape).ravel().copy()
        if np.any(self.biomass<0) or not np.isfinite(self.biomass).all():
            raise ValueError("invalid biomass")
        self.exchange = np.zeros(len(self.rows))
        self.calls = self.regions = self.cells = 0
        self.start = (config.solver.lp_solves,config.solver.cache_hits)

    def evaluate(self,aq,water,dt,adaptive,tol):
        # Group by all variable LP inputs including previous biomass.
        old = self.biomass
        fields = np.vstack((old,water,aq[self.rows]))
        if adaptive:
            reps,inv = np.unique(partition(self.shape,fields),return_inverse=True)
            inv = inv.ravel()
        else:
            reps = inv = np.arange(old.size)
        self.calls += 1
        self.cells += old.size
        self.regions += reps.size
        initial = old[reps]
        w = water[reps]
        conc = aq[self.rows][:,reps]/w
        mass = initial.copy()
        for _ in range(60):
            out = self.config.solver.solve_cells(conc,mass/w,dt,
                                                  max_unique=self.config.max_unique)
            if np.any((mass>0)&(out.status!="optimal")):
                raise RuntimeError("community LP failed")
            if max(out.max_negative_inventory,out.max_equality_residual,
                   out.max_inequality_violation)>1e-7:
                raise RuntimeError("community LP residual failed")
            mu = out.growth_fluxes.sum(axis=0)
            if not np.allclose(out.growth_fluxes,self.fractions[:,None]*mu,
                               rtol=1e-7,atol=1e-9):
                raise ValueError("LP growth violates configured fixed fractions")
            if np.any(dt*mu>=1.) or not np.isfinite(mu).all():
                raise RuntimeError("reduce step for implicit biomass growth")
            target = initial/(1.-dt*mu)
            if np.all(abs(target-mass)<=min(tol,1e-10)*np.maximum(target,1e-15)):
                rates = np.zeros_like(aq)
                rates[self.rows] = (out.exchange_fluxes*mass/1000.)[:,inv]
                if not np.isfinite(rates).all():
                    raise RuntimeError("nonfinite exchange")
                return rates,target[inv]
            mass = .5*(mass+target) if _ else target
        raise RuntimeError("implicit biomass iteration failed")

    def commit(self,trial,dt):
        rates,self.biomass = trial
        self.exchange += dt*rates[self.rows].sum(axis=1)

    def report(self):
        solver = self.config.solver
        return dict(evaluations=self.calls,region_visits=self.regions,
                    cell_visits=self.cells,lp_solves=solver.lp_solves-self.start[0],
                    cache_hits=solver.cache_hits-self.start[1],
                    net_exchange_mol=dict(zip(solver.lp.exchange_names,self.exchange.tolist())),
                    biomass_gdw={name:(fraction*self.biomass).reshape(self.shape).tolist()
                        for name,fraction in zip(solver.lp.growth_names,self.fractions)})
