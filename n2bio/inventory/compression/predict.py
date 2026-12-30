"""Lossy cell-by-variable predictor. Acceptance always uses full equations."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Predictor:
    tolerance: float = 1e-4
    factors: tuple = ()
    error: float = 0.

    def update(self, delta):
        if not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError('invalid predictor tolerance')
        u, s, v = np.linalg.svd(delta, full_matrices=False)
        for r in range(1, len(s)+1):
            left = u[:, :r]*s[:r]
            self.error = float(np.max(abs(delta-left@v[:r])))
            if self.error <= self.tolerance:
                break
        self.factors = left, v[:r].copy()

    def guess(self, shape):
        if self.factors:
            x = self.factors[0] @ self.factors[1]
            if x.shape == shape:
                return x
        return np.zeros(shape)
