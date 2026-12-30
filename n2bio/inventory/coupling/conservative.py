from dataclasses import dataclass
import numpy as np
from ..multiphase.state import State
from ..multiphase.flash import partitioner, W
from ..multiphase.flow import darcy
from ..multiphase.transport import divergence, wells
from ..solvers.implicit import solve
from ..validation.conservation import check, audit


@dataclass
class Step:
    state: State
    phase_mol: np.ndarray
    volume: np.ndarray
    injected: np.ndarray
    produced: np.ndarray
    transformed: np.ndarray
    errors: dict


class Reservoir:
    def __init__(self, pore_m3, reference_pa, temperature, edges, trans, viscosity,
                 atoms, salt=0., rock_compressibility=1e-9):
        self.partition = partitioner()
        self.pv = np.atleast_1d(np.array(pore_m3, float))
        self.n = len(self.pv)
        self.ref, self.temp, self.salt = [
            np.broadcast_to(np.array(x, float), (self.n,))
            for x in (reference_pa, temperature, salt)]
        self.cr = float(rock_compressibility)
        if np.size(edges) and not np.issubdtype(np.asarray(edges).dtype, np.integer):
            raise ValueError('integer edges required')
        self.edges = np.array(edges, int).reshape(-1, 2)
        self.trans = np.array(trans, float)
        self.mu = np.array(viscosity, float)
        self.atoms = np.array(atoms, float)
        for x in (self.pv, self.ref, self.temp, self.salt, self.trans,
                  self.mu, self.atoms, np.array(self.cr)):
            if not np.isfinite(x).all() or (x < 0).any():
                raise ValueError('negative or nonfinite reservoir parameter')
        if (self.pv.ndim != 1 or not self.n or self.mu.shape != (3,)
                or self.trans.shape != (len(self.edges),)
                or (self.edges < 0).any() or (self.edges >= self.n).any()
                or any((a == 0).any() for a in (self.mu, self.ref, self.temp, self.pv))
                or self.atoms.ndim != 2 or (self.atoms.sum(1) == 0).any()):
            raise ValueError('invalid reservoir geometry or atom table')

    def native_step(self, old, dt, **options):
        """Device flash, sparse LP and nonlinear pressure update. Explicit opt-in."""
        from ..backends.native import implicit
        return implicit(self, old, dt, **options)

    def step(self, old, dt, injection=None, withdrawal=None, biology=None,
             compress=True, cuda=False, tol=1e-8, iterations=60, completions=(),
             predictor=None, initial_delta=None, extraction=None, transport_tol=None):
        """Prescribed mol/s injection and in-situ m3/s withdrawal by phase."""
        m = old.mol
        n, k = m.shape
        if (n != self.n or k <= W or self.atoms.shape[0] != k or
                not np.isfinite([dt, tol]).all() or min(dt, tol) <= 0):
            raise ValueError('invalid timestep, tolerance or slate')

        def controls(x, size):
            a = np.zeros((n, size)) if x is None else np.asarray(x, float)
            if a.shape != (n, size) or not np.isfinite(a).all() or (a < 0).any():
                raise ValueError('invalid well rates')
            return a

        inj, out = controls(injection, k), controls(withdrawal, 3)
        removed = controls(extraction, k)
        fixed = getattr(biology, 'immobile', [])
        if len(fixed) and (np.min(biology.pairs) <= W or np.max(biology.pairs) >= k
                           or not np.array_equal(self.atoms[fixed], self.atoms[biology.mobile])):
            raise ValueError('invalid biomass columns or composition')
        scale = np.maximum(1., m)

        def evaluate(x, final=False):
            delta = x.reshape(n, k+1)
            raw = m + scale*delta[:, :k]
            p = old.pa*np.exp(delta[:, k])
            state = State(np.maximum(raw, 0.), p)
            pv = self.pv*np.exp(self.cr*(p-self.ref))
            phase, vol = self.partition(state, self.temp, pv, self.salt, compress)
            c = np.divide(phase, vol[..., None], out=np.zeros_like(phase),
                          where=vol[..., None] > 0)
            c[:, :, fixed] = 0.
            q = darcy(p, vol/pv[:, None], self.edges, self.trans, self.mu, compress)
            operator = None
            if compress and transport_tol is not None:
                from ..compression.operator import Transport
                operator = Transport(c,transport_tol)
            flow = dt*divergence(self.edges, q, c, compress, cuda, operator)
            inputs, outputs = inj.copy(), out.copy()
            for well in completions:
                well.rates(p, inputs, outputs)
            feed, produced = wells(c, inputs, outputs, compress, cuda, operator)
            produced += removed
            feed, produced = dt*feed, dt*produced
            bio = np.zeros_like(m)
            if biology is not None:
                # Pre-reaction accessible pool reconstructed at trial phase split.
                pool = np.maximum(0., m+flow+feed-produced)
                fraction = np.divide(phase[:, 0], state.mol, out=np.zeros_like(m),
                                     where=state.mol > 0)
                fraction[:, W:] = 1.
                args = (c[:, 0], pool*fraction, dt, compress, cuda)
                if hasattr(biology, 'source'):
                    bio = dt*biology.source(state.mol, *args)
                else:
                    bio = dt*biology(*args)
                if bio.shape != m.shape:
                    raise ValueError('invalid source shape')
            closure = vol.sum(1)-pv
            if not final:
                balance = raw-m-flow-feed+produced-bio
                return np.c_[balance/scale, closure/pv].ravel()
            if (raw < -tol).any() or np.any((outputs > 0) & (vol == 0)):
                raise RuntimeError('negative inventory or absent production phase')
            errors = audit(m, state.mol, flow, feed, produced, bio, self.atoms, tol)
            errors['volume'] = check(closure/pv, 1., 'pore volume', tol)
            return Step(state, phase, vol, feed, produced, bio, errors)

        shape = (n, k+1)
        guess = np.zeros(shape) if predictor is None else predictor.guess(shape)
        if initial_delta is not None:
            guess = np.asarray(initial_delta, float).reshape(shape)
        if np.any(guess):
            try:
                if np.max(abs(evaluate(guess.ravel()))) >= np.max(abs(evaluate(np.zeros(n*(k+1))))):
                    guess = np.zeros(shape)
            except (ValueError, RuntimeError, FloatingPointError):
                guess = np.zeros(shape)
        x = solve(guess.ravel(), evaluate, tol*.1, iterations)
        # Refine accumulated errors for initially absent components.
        residual = evaluate(x).reshape(shape)[:, :k]*scale
        if np.any(abs(residual.sum(0)) > tol*np.maximum(1., m.sum(0))):
            x = solve(x, evaluate, tol/(2*n), iterations)
        result = evaluate(x, True)
        if predictor is not None:
            predictor.update(x.reshape(shape))
        return result
