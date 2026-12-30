"""Shared extensive-state boundary for fixed and variable-volume drivers."""
import numpy as np


class Amounts:
    """Columns retain their declared chemical or biomass unit. Never sum unlike columns."""
    def __init__(self, values):
        self.values = np.array(values, dtype=float, copy=True)
        if not np.isfinite(self.values).all() or np.any(self.values < -1e-12):
            raise ValueError('negative or nonfinite inventory')
        np.maximum(self.values,0.,out=self.values)
        self.values.flags.writeable = False

    @classmethod
    def from_concentration(cls, concentration, volume):
        volume = np.asarray(volume)
        if np.any(volume<0):
            raise ValueError('negative volume')
        return cls(np.asarray(concentration)*volume)

    def concentration(self, volume):
        volume = np.asarray(volume)
        if (np.any(volume<0) or not np.isfinite(volume).all()
                or np.any((volume==0)&(self.values>1e-12))):
            raise ValueError('invalid or absent carrier volume')
        return np.divide(self.values,volume,out=np.zeros_like(self.values),where=volume>0)

    def advance(self, change):
        return Amounts(self.values+change)
