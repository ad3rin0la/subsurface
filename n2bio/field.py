"""Transient single-carrier field screening. Units: L, h, bar, mmol, gDW."""
from dataclasses import dataclass, replace

import numpy as np
from .inventory.amounts import Amounts
from scipy.optimize import least_squares, minimize
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class Control:
    start: float
    rate: float  # signed carrier L/h, zero shuts in
    bhp: float  # upper limit injecting, lower producing


@dataclass(frozen=True)
class Well:
    name: str
    completions: tuple  # (cell, conductance L/h/bar) pairs
    schedule: tuple  # ordered Controls


@dataclass(frozen=True)
class Field:
    pressure: np.ndarray
    volume: np.ndarray
    storage: np.ndarray  # L/bar
    edges: tuple  # (cell, cell, transmissibility L/h/bar)
    wells: tuple
    pools: dict  # component -> mmol by cell, including N2
    biomass: dict = None  # organism -> gDW by cell


@dataclass(frozen=True)
class Plant:
    fresh: float  # maximum fresh N2 mmol/h
    concentration: float  # injected mmol N2/L
    recycle: float = 0.0  # recovered fraction available next step
    capacity: float = np.inf  # total produced L/h
    fresh_cost: float = 0.0  # currency/mmol
    processing: float = 0.0  # currency/L produced
    prices: dict = None  # currency/mmol recovered, excluding N2


def _index(i, n):
    if not isinstance(i, (int, np.integer)) or not 0 <= i < n:
        raise ValueError("invalid grid index")
    return i


def _setup(f, plant):
    n = len(f.pressure)
    if not n or not f.wells or "N2" not in f.pools:
        raise ValueError("require grid, wells and N2")
    for a in (f.pressure, f.volume, f.storage, *f.pools.values(),
              *(f.biomass or {}).values()):
        if np.shape(a) != (n,) or not np.isfinite(a).all() or np.min(a) < 0:
            raise ValueError("invalid cell data")
    if np.min(f.storage) <= 0 or np.min(f.volume) <= 0:
        raise ValueError("positive volume and storage required")
    if (not 0 <= plant.recycle <= 1 or not plant.capacity >= 0
            or not np.isfinite([plant.fresh, plant.concentration, plant.fresh_cost,
                                plant.processing, *(plant.prices or {}).values()]).all()
            or plant.fresh < 0 or plant.concentration <= 0
            or not (plant.prices or {}).keys() <= f.pools.keys() - {"N2"}):
        raise ValueError("invalid plant")
    names = set()
    for w in f.wells:
        if not w.name or w.name in names or not w.completions or not w.schedule:
            raise ValueError("invalid well registry")
        names.add(w.name)
        previous = -1
        for c in w.schedule:
            if (not np.isfinite([c.start, c.rate, c.bhp]).all()
                    or c.start < 0 or c.start <= previous or c.bhp < 0):
                raise ValueError("invalid controls")
            previous = c.start
        cells = {_index(i, n) for i, wi in w.completions if np.isfinite(wi) and wi > 0}
        if len(cells) != len(w.completions):
            raise ValueError("invalid or duplicate completion")
    a, b, t = [], [], []
    for i, j, k in f.edges:
        if i == j or not np.isfinite(k) or k <= 0:
            raise ValueError("invalid connection")
        a.append(_index(i, n))
        b.append(_index(j, n))
        t.append(k)
    return np.array(a, int), np.array(b, int), np.array(t)


def _flow(f, p, dt, edges, time, limits):
    """Eliminate grid pressure and solve a convex completion-rate problem."""
    a, b, t = edges
    n = len(p)
    lap = coo_matrix((np.r_[t, t, -t, -t], (np.r_[a,b,a,b], np.r_[a,b,b,a])),
                     shape=(n, n))
    solve = splu((lap + diags(f.storage / dt)).tocsc()).solve
    base = solve(p * f.storage / dt)
    controls = [next((c for c in reversed(w.schedule) if c.start <= time),
                     Control(0, 0, 0)) for w in f.wells]
    ports = [(j, i, wi) for j, w in enumerate(f.wells) if controls[j].rate
             for i, wi in w.completions]
    if not ports:
        return base, []
    owner, cell, wi = map(np.array, zip(*ports))
    rates = np.array([c.rate for c in controls], float)
    sign = np.sign(rates[owner])
    # Only store the completion-to-completion Green matrix.
    green = np.empty((len(cell), len(cell)))
    rhs = np.zeros(n)
    for j, i in enumerate(cell):
        rhs[i] = 1
        green[:, j] = solve(rhs)[cell]
        rhs[i] = 0
    h = green * np.outer(sign, sign) + np.diag(1 / wi)
    g = sign * (base[cell] - np.array([controls[j].bhp for j in owner]))
    groups = np.vstack([np.arange(len(rates))[:, None] == owner, sign > 0, sign < 0])
    caps = np.r_[abs(rates), limits]
    use = np.isfinite(caps) & groups.any(axis=1)
    matrix, cap = groups[use].astype(float), caps[use]
    result = minimize(lambda x: (0.5*x @ h @ x + g @ x, h @ x + g),
                      np.zeros(len(cell)), jac=True, method="SLSQP",
                      bounds=[(0, None)] * len(cell),
                      constraints=dict(type="ineq", fun=lambda x: cap - matrix @ x,
                                       jac=lambda x: -matrix),
                      options=dict(ftol=1e-12, maxiter=500))
    x = result.x
    if (not result.success or np.any(matrix @ x > cap + 1e-7)
            or np.any((x > 1e-7) & (h @ x + g > 1e-5))):
        raise RuntimeError("well control solve failed: " + result.message)
    q = x * sign
    pressure = base + solve(np.bincount(cell, weights=q, minlength=n))
    return pressure, list(zip(owner, cell, q))


def _react(model, mass, biomass, vol, dt, compress):
    """Group identical intensive states each step, preserving extensive totals."""
    if model is None:
        return 0
    from .fba.community import simulate_dynamic_community
    if (not model.environment_exchanges.keys() <= mass.keys()
            or model.biomass_reactions.keys() != biomass.keys()):
        raise ValueError("supply every community exchange and organism")
    cache = {}
    for i, v in enumerate(vol):
        pools = {k: a[i]/v for k, a in mass.items()}
        cells = {k: a[i]/v for k, a in biomass.items()}
        if not sum(cells.values()):
            continue
        key = (*pools.values(), *cells.values()) if compress else i
        if key not in cache:
            step = simulate_dynamic_community(model, pools, cells, dt, dt, volume=1.)
            if step.statuses != ("optimal",):
                raise RuntimeError(f"community failed at cell {i}: {step.statuses}")
            cache[key] = step
        for dest, source in ((mass, cache[key].pools), (biomass, cache[key].biomass)):
            for k in dest:
                dest[k][i] = source[k][-1] * v
    return len(cache)


def _transport(matrix, rhs, blocks):
    """Try volume-balanced aggregate equations, splitting inconsistent blocks."""
    if blocks is None:
        return splu(matrix.tocsc()).solve(rhs), len(rhs)
    labels = np.asarray(blocks)
    n = len(rhs)
    if labels.shape != (n,) or labels.dtype.kind not in "iu":
        raise ValueError("one integer hypervoxel label per cell required")
    _, labels = np.unique(labels, return_inverse=True)
    for _ in range(4):
        count = labels.max() + 1
        if count == n:
            break
        lift = coo_matrix((np.ones(n), (np.arange(n), labels)),
                          shape=(n, count)).tocsr()
        coarse = (lift.T @ matrix @ lift).tocsc()
        trial = lift @ splu(coarse).solve(lift.T @ rhs)
        bad = np.any(abs(matrix @ trial - rhs) > 1e-12 * (1 + abs(rhs)), axis=1)
        if not bad.any():
            return trial, count
        split = np.isin(labels, labels[bad])
        labels[split] = count + np.arange(split.sum())
        _, labels = np.unique(labels, return_inverse=True)
    return splu(matrix.tocsc()).solve(rhs), n


def simulate(f, plant, end, dt, community=None, compress=True, blocks=None):
    """Return interval reports. Production and tracer matrices are interval amounts."""
    if not np.isfinite([end, dt]).all() or min(end, dt) <= 0:
        raise ValueError("invalid time horizon")
    edges = _setup(f, plant)
    a, b, t = edges
    p, vol = (np.array(x, float) for x in (f.pressure, f.volume))
    mass = {k: np.array(x, float) for k, x in f.pools.items()}
    biomass = {k: np.array(x, float) for k, x in (f.biomass or {}).items()}
    names = [w.name for w in f.wells]
    n, m, k = len(p), len(names), len(mass)
    tracer = np.zeros((n, m))
    tank = time = 0.
    reports = []
    events = sorted({c.start for w in f.wells for c in w.schedule if c.start < end}
                    | {end})
    for event in events:
        while time < event:
            stop = min(time + dt, event)
            if event - stop < 1e-13 * max(1., event):
                stop = event
            h = stop - time
            if h <= 0:
                raise ValueError("time resolution exhausted")
            limit = (plant.fresh + tank/h) / plant.concentration
            new_p, ports = _flow(f, p, h, edges, time, [limit, plant.capacity])
            new_vol = vol + f.storage * (new_p - p)
            if np.min(new_vol) <= 0 or np.min(new_p) < 0:
                raise ValueError("depleted storage or negative pressure")
            flux = h * t * (new_p[a] - new_p[b])
            src, dst = np.where(flux >= 0, a, b), np.where(flux >= 0, b, a)
            out = np.bincount(src, weights=abs(flux), minlength=n).astype(float)
            rhs = np.column_stack([*mass.values(), tracer])
            rates = np.zeros(m)
            injected = np.zeros(m)
            for j, i, q in ports:
                rates[j] += q
                if q > 0:
                    amount = q*h*plant.concentration
                    injected[j] += amount
                    rhs[i, list(mass).index("N2")] += amount
                    rhs[i, k+j] += amount
                else:
                    out[i] -= q*h
            # Fully implicit donor-cell concentrations, common factorization.
            matrix = diags(new_vol + out) - coo_matrix((abs(flux), (dst, src)),
                                                        shape=(n, n))
            conc, transport_cells = _transport(matrix, rhs, blocks if compress else None)
            produced = np.zeros((m, k+m))
            for j, i, q in ports:
                if q < 0:
                    produced[j] -= q*h*conc[i]
            # The community consumes writable views of this step's amounts.
            inventory = Amounts.from_concentration(conc,new_vol[:,None]).values.copy()
            tracer = inventory[:, k:]
            mass = {key: inventory[:, j] for j, key in enumerate(mass)}
            before = inventory[:, :k].sum(axis=0)
            solves = _react(community, mass, biomass, new_vol, h, compress)
            reaction = np.array([x.sum() for x in mass.values()]) - before
            error = inventory.sum(axis=0) + produced.sum(axis=0) - rhs.sum(axis=0)
            error[:k] -= reaction
            if not np.allclose(error, 0, atol=1e-8 + 1e-10*abs(rhs).sum(axis=0)):
                raise RuntimeError("field balance failure")
            recovered = dict(zip(mass, produced[:, :k].sum(axis=0)))
            used = min(tank, injected.sum())
            fresh = injected.sum() - used
            tank += plant.recycle * recovered["N2"] - used
            cash = (sum(price * recovered[key] for key, price in (plant.prices or {}).items())
                    - plant.fresh_cost*fresh - plant.processing*h*np.maximum(-rates, 0).sum())
            reports.append(dict(time=stop, pressure=new_p, volume=new_vol,
                                rates=dict(zip(names, rates)), injected=injected,
                                produced={name: dict(zip(mass, row[:k]))
                                          for name, row in zip(names, produced)},
                                connectivity=produced[:, k:].T.copy(),
                                tracer_remaining=tracer.sum(axis=0),
                                pools=mass, biomass={s: x.copy() for s, x in biomass.items()},
                                reaction=dict(zip(mass, reaction)), balance=error,
                                fresh=fresh, reused=used, tank=tank, cash=cash,
                                transport_cells=transport_cells, community_solves=solves))
            time, p, vol = stop, new_p, new_vol
    return reports


def best_plan(plans, plant, end, dt, discount_per_hour=0., **kwargs):
    """Exhaustive discounted operating-margin optimization over candidate Fields."""
    if not plans or not np.isfinite(discount_per_hour) or discount_per_hour < 0:
        raise ValueError("invalid plans or discount")
    scores = {name: sum(row["cash"] * np.exp(-discount_per_hour*row["time"])
                        for row in simulate(field, plant, end, dt, **kwargs))
              for name, field in plans.items()}
    return max(scores, key=scores.get), scores


def match_history(field, plant, end, dt, observations, **kwargs):
    """Fit global transmissibility and well-index multipliers from interval data.

    Rows: (report index, 'pressure'|'rates', cell or well name, value, sigma).
    """
    observations = tuple(observations)
    if len(observations) < 2 or any(
            key not in ("pressure", "rates") or not np.isfinite([y, sd]).all() or sd <= 0
            for _, key, _, y, sd in observations):
        raise ValueError("invalid observations")

    def scaled(x):
        tr, wi = np.exp(x)
        return replace(field, edges=tuple((i, j, t*tr) for i, j, t in field.edges),
                       wells=tuple(replace(w, completions=tuple((i, c*wi)
                                   for i, c in w.completions)) for w in field.wells))

    def residual(x):
        rows = simulate(scaled(x), plant, end, dt, **kwargs)
        return [(rows[r][key][loc]-y)/sd for r, key, loc, y, sd in observations]

    fit = least_squares(residual, np.zeros(2), bounds=(-5., 5.), diff_step=1e-4)
    if not fit.success or np.linalg.matrix_rank(fit.jac, tol=1e-6) < 2:
        raise ValueError("history does not resolve both multipliers")
    return scaled(fit.x), fit



def simulate_inventory(f, reservoir, state, end, dt, streams, **options):
    """Reuse field completion controls with SI inventory physics.

    end and dt are in hours. streams[name] = (feed mol/m3, phase fractions).
    The supplied reservoir and state own rock physics and all initial moles.
    This route does not simulate Plant allocation, recycle or costs.
    """
    from .inventory.schedule import run, FieldControl

    if len(f.pressure) != reservoir.n or len(state.pa) != reservoir.n:
        raise ValueError('field and inventory cell counts differ')
    controls = []
    for well in f.wells:
        times = [c.start for c in well.schedule]+[end]
        for i, control in enumerate(well.schedule):
            if control.start >= end:
                break
            stop = min(end,times[i+1])
            if stop <= control.start or control.start < 0:
                raise ValueError('invalid control order')
            if control.rate:
                controls.append(FieldControl(control.start*3600, stop*3600,
                                             well.completions, control, streams[well.name]))
    return run(reservoir, state, end*3600, dt*3600, wells=controls, **options)
