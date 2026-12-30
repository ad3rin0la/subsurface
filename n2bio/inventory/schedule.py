"""Piecewise constant pressure limits. All times and rates use SI units."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Well:
    cell: int
    start: float
    stop: float
    bhp: float
    productivity: float
    limit: float
    stream: tuple
    inject: bool = False

    def rates(self, p, feed, out):
        target = feed if self.inject else out
        weights = np.asarray(self.stream, float)
        values = [self.start, self.stop, self.bhp, self.productivity, self.limit]
        if (not np.isfinite(values).all() or min(values) < 0 or self.bhp == 0
                or self.stop <= self.start or not 0 <= self.cell < len(p)
                or weights.shape != (target.shape[1],) or (weights < 0).any()
                or not np.isclose(weights.sum(), 1.0, rtol=0., atol=1e-12)):
            raise ValueError('invalid completion')
        dp = (self.bhp-p[self.cell]) * (1 if self.inject else -1)
        target[self.cell] += min(self.limit, self.productivity*max(0., dp))*weights


def run(field, state, duration, dt, wells=(), start=0., **options):
    """Yield (end time, Step), splitting exactly at control changes."""
    if not np.isfinite([start, duration, dt]).all() or min(duration, dt) <= 0:
        raise ValueError('invalid schedule')
    wells = tuple(wells)
    end = start+duration
    events = sorted({end, *(t for w in wells for t in (w.start,w.stop) if start<t<end)})
    for event in events:
        while start < event:
            stop = min(start+dt, event)
            if stop <= start:
                raise ValueError('timestep below floating point resolution')
            active = [w for w in wells if w.start <= start < w.stop]
            result = field.step(state, stop-start, completions=active, **options)
            state, start = result.state, stop
            yield start, result


@dataclass(frozen=True)
class FieldControl:
    start: float
    stop: float
    completions: tuple
    control: object
    streams: tuple

    def rates(self, p, feed, out):
        from scipy.optimize import brentq

        cells, wi = zip(*self.completions)
        cells, wi = np.asarray(cells), np.asarray(wi, float)
        inject = self.control.rate > 0
        weights = np.asarray(self.streams[0 if inject else 1], float)
        target = feed if inject else out
        if (cells.dtype.kind not in 'iu' or np.any((cells < 0)|(cells >= len(p)))
                or not np.isfinite(wi).all() or (wi <= 0).any()
                or weights.shape != (target.shape[1],) or (weights < 0).any()
                or not np.isfinite(weights).all() or weights.sum() <= 0
                or (not inject and not np.isclose(weights.sum(),1.,rtol=0,atol=1e-12))
                or not np.isfinite([self.control.bhp,self.control.rate]).all()
                or self.control.bhp <= 0):
            raise ValueError('invalid field completion')
        pressure = p[cells]/1e5
        sign = 1 if inject else -1
        def volume(bhp):
            return wi*np.maximum(sign*(bhp-pressure),0.)
        bhp = self.control.bhp
        limit = abs(self.control.rate)
        if volume(bhp).sum() > limit:
            shut = pressure.min() if inject else pressure.max()
            bhp = brentq(lambda b: volume(b).sum()-limit, min(shut,bhp), max(shut,bhp))
        np.add.at(target,cells,volume(bhp)[:,None]*weights/3.6e6)
