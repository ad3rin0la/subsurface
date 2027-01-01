"""Adaptive conservative coupling of an externally supplied source model to EOS flow.

The source model supplies inventory rates; this module neither invents metabolic
reactions nor chooses biological parameters. State arrays are per cell: fluid
mol, biomass g dry mass, and retained material mol of each conserved element.
The integrator is first-order split; step doubling estimates temporal error.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CoupledState:
    fluid: np.ndarray
    pressure: np.ndarray
    biomass: np.ndarray
    retained: np.ndarray


@dataclass(frozen=True)
class ExchangeRates:
    fluid: np.ndarray       # mol component / h
    biomass: np.ndarray     # g dry mass / h, one row per species
    retained: np.ndarray    # mol conserved element / h


class AdaptiveEOSCoupler:
    """Conservative local sources plus native reflashing transport.

    element_fluid: mol element/mol component; element_biomass: mol element/g.
    The callback receives copies of state and aqueous fluid inventory (mol)
    and returns ExchangeRates. It must be deterministic and side-effect free.
    Biomass and retained inventories are immobile in this driver.
    """
    def __init__(self, flow, element_fluid, element_biomass, source, *,
                 rtol=1e-3, atol=1e-9, balance_tol=1e-9, min_dt_h=1e-8,
                 biology_dt_h=None):
        if biology_dt_h is not None and (not np.isfinite(biology_dt_h) or biology_dt_h <= 0):
            raise ValueError("biology_dt_h must be positive and finite")
        self.biology_dt_h = biology_dt_h
        self.flow = flow
        self.ef = np.asarray(element_fluid, float)
        self.eb = np.asarray(element_biomass, float)
        self.source = source
        self.rtol, self.atol = float(rtol), float(atol)
        self.balance_tol, self.min_dt = float(balance_tol), float(min_dt_h)
        if (self.ef.ndim != 2 or self.eb.ndim != 2
                or self.ef.shape[0] != self.eb.shape[0]
                or self.ef.shape[1] != flow.frac.shape[1]
                or not all(np.isfinite(x).all() and np.all(x >= 0)
                           for x in (self.ef, self.eb))
                or not all(np.isfinite(x) and x > 0 for x in
                           (self.rtol, self.atol, self.balance_tol, self.min_dt))):
            raise ValueError("invalid elemental matrices or tolerances")

    def _check(self, state):
        shapes = [(self.ef.shape[1], self.flow.n), (self.flow.n,),
                  (self.eb.shape[1], self.flow.n), (self.ef.shape[0], self.flow.n)]
        for a, shape in zip((state.fluid, state.pressure, state.biomass,
                             state.retained), shapes):
            if a.shape != shape or not np.isfinite(a).all() or np.any(a < 0):
                raise ValueError("invalid coupled inventory or shape")
        if np.any(state.pressure <= 0):
            raise ValueError("pressure must be positive")

    def _snapshot(self):
        f = self.flow
        return f.phase, f.eos_diagnostics, f._water_l.copy(), getattr(f, "history", None)

    def _restore(self, snapshot):
        f = self.flow
        f._water_l = snapshot[2].copy()
        f._apply_phase(snapshot[0])
        f.eos_diagnostics = snapshot[1]
        if hasattr(f, "history"):
            f.history = snapshot[3]

    def elements(self, state):
        return self.ef @ state.fluid + self.eb @ state.biomass + state.retained

    def _source_step(self, state, dt):
        f = self.flow
        # The source sees fresh phase partitions from the current state.
        phase, _ = f._equilibrate(state.fluid, state.pressure)
        aqueous = state.fluid * phase.fractions[0]
        copied = CoupledState(*(a.copy() for a in
                      (state.fluid, state.pressure, state.biomass, state.retained)))
        r = self.source(copied, aqueous.copy(), dt)
        rates = [np.asarray(a, float) for a in (r.fluid, r.biomass, r.retained)]
        old = [state.fluid, state.biomass, state.retained]
        if any(a.shape != b.shape or not np.isfinite(a).all()
               for a, b in zip(rates, old)):
            raise ValueError("source returned invalid rates")
        df, db, dr = (a * dt for a in rates)
        residual = self.ef @ df + self.eb @ db + dr
        magnitude = self.ef @ abs(df) + self.eb @ abs(db) + abs(dr)
        if np.any(abs(residual) > self.balance_tol * np.maximum(1., magnitude)):
            raise ValueError("source violates per-cell elemental conservation")
        # Net aqueous uptake must fit the actual available phase inventory.
        if np.any(-df > aqueous + 1e-12):
            raise RuntimeError("source exceeds aqueous inventory")
        a, b, c = (x+d for x,d in zip(old, (df,db,dr)))
        if any(np.any(x < 0) or not np.isfinite(x).all() for x in (a,b,c)):
            raise RuntimeError("source exhausts an inventory; reduce timestep")
        return CoupledState(a, state.pressure, b, c)

    def _trial(self, state, dt):
        count = 1
        if self.biology_dt_h is not None:
            count = int(np.ceil(dt/self.biology_dt_h))
            if count > 10000:
                raise RuntimeError("excessive biological subcycling")
        current = state
        for _ in range(count):
            current = self._source_step(current, dt/count)
        b, c = current.biomass, current.retained
        fluid, pressure, produced, report = self.flow.advance(current.fluid, state.pressure, dt)
        report["biology_steps"] = count
        result = CoupledState(fluid, pressure, b, c)
        before = self.elements(state).sum(axis=1)
        after = self.elements(result).sum(axis=1) + self.ef @ produced
        err = np.max(abs(after-before)/np.maximum(1., abs(before)), initial=0.)
        if err > self.balance_tol:
            raise RuntimeError("coupled elemental balance failed")
        return result, produced, report, float(err)

    def advance(self, state, duration_h, dt_h):
        """Closed-boundary flow; accepted solutions use two half steps.

        Rejects on EOS closure, positivity or step-doubling error. An invalid
        source contract is a hard error rather than a smaller timestep.
        """
        self._check(state)
        if not all(np.isfinite(x) and x > 0 for x in (duration_h, dt_h)):
            raise ValueError("positive finite duration and timestep required")
        initial = self._snapshot()
        t, dt = 0., min(dt_h, duration_h)
        accepted = rejected = flashes = biology_steps = 0
        max_balance = max_error = max_volume = 0.
        produced = np.zeros(self.ef.shape[1])
        try:
            while t < duration_h:
                dt = min(dt, duration_h-t)
                snap = self._snapshot()
                try:
                    coarse, pc, rc, ec = self._trial(state, dt)
                    coarse_water = self.flow.aqueous_volume_l
                    self._restore(snap)
                    half, p1, r1, e1 = self._trial(state, dt/2)
                    fine, p2, r2, e2 = self._trial(half, dt/2)
                    pairs = zip((coarse.fluid, coarse.pressure, coarse.biomass,
                                 coarse.retained, coarse_water),
                                (fine.fluid, fine.pressure, fine.biomass,
                                 fine.retained, self.flow._water_l))
                    error = max(float(np.max(abs(a-b)/(self.atol+self.rtol*
                                   np.maximum(abs(a),abs(b))), initial=0.))
                                for a,b in pairs)
                    if error > 1:
                        raise RuntimeError("step doubling error exceeds tolerance")
                except RuntimeError as exc:
                    self._restore(snap)
                    rejected += 1
                    dt *= .5
                    if dt < self.min_dt or t+dt == t:
                        raise RuntimeError("adaptive timestep exhausted") from exc
                    continue
                state = fine
                produced += p1+p2
                t += dt
                accepted += 1
                biology_steps += r1["biology_steps"] + r2["biology_steps"]
                flashes += sum(r["eos_unique_flashes"] for r in (rc,r1,r2))
                max_balance = max(max_balance, e1,e2,ec)
                max_volume = max(max_volume, *(r["eos_max_relative_volume_error"]
                                               for r in (rc,r1,r2)))
                max_error = max(max_error, error)
                dt *= min(2., max(.5, .9/max(error, 1e-12)**.5))
        except Exception:
            self._restore(initial)
            raise
        return state, produced, dict(accepted_steps=accepted, biology_steps=biology_steps,
            rejected_steps=rejected, accepted_trial_transport_flashes=flashes,
            max_relative_element_balance=max_balance,
            max_scaled_step_error=max_error, max_relative_volume_error=max_volume)
