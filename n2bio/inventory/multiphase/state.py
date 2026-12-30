"""SI units. Columns follow the native flash slate, water, then aqueous tracers."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class State:
    mol: np.ndarray
    pa: np.ndarray

    def __post_init__(self):
        for name in ('mol', 'pa'):
            a = np.array(getattr(self, name), float, copy=True)
            if not np.isfinite(a).all() or (a < 0).any():
                raise ValueError(name)
            a.flags.writeable = False
            object.__setattr__(self, name, a)
        if (self.mol.ndim != 2 or self.pa.shape != (len(self.mol),)
                or not self.pa.size or (self.pa <= 0).any()):
            raise ValueError('invalid cell dimensions or pressure')
