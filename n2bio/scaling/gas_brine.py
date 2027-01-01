"""Vectorized gas-only PR branch with brine. Row order N2, H2, methane."""
import numpy as np
from ..components import COMPONENTS, pr_binary_interaction_matrix
from ..thermophysics.eos import PengRobinsonEOS, R
from ..thermophysics.solubility import N2Solubility, H2Solubility
from .compositional import PhaseState
from .eos import ReflashingCompositionalTransport, EOSDiagnostics

NAMES = ("N2", "H2", "methane")


def gas_brine_flash(mol, p, water, temp, salt):
    """Return dissolved moles and gas litres for the all-vapor Wilson branch."""
    mol, p, water = (np.asarray(x, float) for x in (mol, p, water))
    if (p.ndim != 1 or mol.shape != (3, p.size) or water.shape != p.shape
            or not all(np.isfinite(x).all() for x in (mol,p,water,temp,salt))
            or np.any(mol < 0) or np.any(mol[2] <= 0) or np.any(p <= 0)
            or np.any(water <= 0) or temp <= 0 or salt < 0):
        raise ValueError("expected positive methane, water and pressure in each cell")
    comps = [COMPONENTS[k] for k in NAMES]
    if any(temp <= c.Tc or p.max() >= c.Pc*np.exp(
            5.373*(1+c.omega)*(1-c.Tc/temp)) for c in comps):
        raise ValueError("outside gas-only envelope, use the three-phase solver")
    eos = [PengRobinsonEOS(c) for c in comps]
    a = np.array([c.a_param(temp) for c in eos])
    b = np.array([c.b_param for c in eos])
    kij, _ = pr_binary_interaction_matrix(list(NAMES))
    cross = np.sqrt(np.outer(a,a))*(1-kij)
    rt = R*temp
    henry = np.array([s.henry_constant_brine(temp,salt)
                      for s in (N2Solubility(), H2Solubility())])[:,None]
    dissolved = np.zeros_like(mol)
    total = mol.sum(axis=0)
    for _ in range(80):
        gas = mol-dissolved
        amount = gas.sum(axis=0)
        y = gas/amount
        ay = cross @ y
        am = (y*ay).sum(axis=0)
        bm = b @ y
        A, B = am*p/rt**2, bm*p/rt
        c2, c1, c0 = B-1, A-3*B**2-2*B, B*(B+B**2-A)
        # Newton on the increasing branch above the larger stationary point.
        z = 1+B
        for _ in range(15):
            slope = (3*z+2*c2)*z+c1
            if np.any(slope <= 0) or np.any(3*z+c2 <= 0):
                raise RuntimeError("ambiguous PR gas root")
            dz = (((z+c2)*z+c1)*z+c0)/slope
            z = z-dz
            if np.max(abs(dz)) < 1e-12:
                break
        else:
            raise RuntimeError("PR gas root failed to converge")
        if np.any(z <= B) or not np.isfinite(z).all():
            raise RuntimeError("invalid PR volume")
        ratio = b[:2,None]/bm
        s = np.sqrt(2.)
        logterm = np.log1p(2*s*B/(z+(1-s)*B))
        lnphi = (ratio*(z-1)-np.log(z-B)
                 - A/(2*s*B)*(2*ay[:2]/am-ratio)*logterm)
        target = np.minimum(mol[:2], water*y[:2]*np.exp(lnphi)*p/1e5/henry)
        delta = target-dissolved[:2]
        if np.max(abs(delta)/total) < 1e-11:
            return dissolved, amount*z*rt*1000/p
        dissolved[:2] += .5*delta
    raise RuntimeError("gas/brine partition failed to converge")


class GasBrineTransport(ReflashingCompositionalTransport):
    """Three-row restricted backend. Each flash evaluates all cells independently."""
    def _equilibrate(self, mol, pressure):
        n = self._water_l.size
        mol = np.asarray(mol, float).reshape(3,n)
        aq, gas_l = gas_brine_flash(mol, np.asarray(pressure).ravel(),
                                     self._water_l, self._temperature_k,
                                     self._salinity_mol_l)
        volume = gas_l+self._water_l
        mismatch = float(np.max(abs(volume-self._pore_l)/self._pore_l))
        if not np.isfinite(mismatch) or mismatch > self._volume_tol:
            raise RuntimeError("gas/brine volume closure exceeds tolerance")
        sat = np.vstack((self._water_l, np.zeros(n), gas_l))/volume
        frac = np.zeros((3,3,n))
        np.divide(aq,mol,out=frac[0],where=mol>0)
        frac[2] = 1-frac[0]
        err = float(np.max(abs((mol-aq)+aq-mol)))
        return PhaseState(frac,sat), EOSDiagnostics(n,mismatch,err)
