"""Scalable conservative, operator-split compositional transport.

This is a *reduced-physics* field-scale backend, not a replacement for the
fully implicit Peng--Robinson/Henry flash in ``simulation.compositional_3d``.
Phase fractions and saturations are frozen during each advance. Use
``partition_from_flash`` to obtain them from the reference EOS, and refresh
when the thermodynamic state leaves the reference envelope.

Units: pressure Pa, Darcy volumetric flow m3/h, pore volumes m3, component
inventories mol/cell, elapsed time hours. Closed exterior boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import LinearOperator, cg


@dataclass(frozen=True)
class PhaseState:
    """Phase index order: water, oil, gas.

    ``fractions[phase, component, cell]`` must sum to one over phases for
    every component and cell. ``saturations[phase, cell]`` sums to one.
    An absent phase must have zero component fraction to avoid division by zero.
    """

    fractions: np.ndarray
    saturations: np.ndarray


def partition_from_flash(flash) -> Tuple[np.ndarray, np.ndarray]:
    """Extract one reference N2Bio flash's component partition and saturations."""
    phases = np.stack((flash.aqueous_component_moles,
                       flash.oil_component_moles, flash.gas_component_moles))
    total = phases.sum(axis=0)
    frac = np.divide(phases, total, out=np.zeros_like(phases), where=total > 0)
    # Zero-inventory species have undefined split; conservatively assign to gas.
    frac[2, total <= 0] = 1.0
    return frac, np.asarray((flash.water_saturation, flash.oil_saturation,
                             flash.gas_saturation), dtype=float)


class SparseCompositionalTransport:
    """3D finite-volume pressure/phase transport with sparse SPD pressure solve.

    This solves one pressure equation, then conservative upwind advection of
    molecular component inventories. It deliberately does NOT claim fully
    implicit compositional thermodynamic coupling or EOS volume closure.
    """

    def __init__(self, shape: Tuple[int, int, int], spacing_m: Tuple[float, float, float],
                 porosity, permeability_m2, phase_state: PhaseState,
                 *, viscosities_pa_s=(5e-4, 5e-3, 1e-5),
                 rock_compressibility_pa_inv=1e-8):
        if len(shape) != 3 or any(int(s) != s or s < 1 for s in shape):
            raise ValueError('shape must be positive (nz, ny, nx)')
        if len(spacing_m) != 3 or any(s <= 0 for s in spacing_m):
            raise ValueError('spacing must be positive (dz, dy, dx)')
        self.shape = tuple(map(int, shape))
        self.n = int(np.prod(shape))
        self.spacing_m = tuple(map(float, spacing_m))
        self.porosity = np.broadcast_to(np.asarray(porosity, float), shape).ravel().copy()
        self.permeability = np.broadcast_to(np.asarray(permeability_m2, float), shape).ravel().copy()
        self.viscosities = np.asarray(viscosities_pa_s, float)
        self.compressibility = float(rock_compressibility_pa_inv)
        self.phase = phase_state
        self.sat = np.asarray(phase_state.saturations, float)
        self.frac = np.asarray(phase_state.fractions, float)
        if self.sat.ndim == 1 and self.sat.shape == (3,):
            self.sat = np.broadcast_to(self.sat[:, None], (3, self.n)).copy()
        if self.frac.ndim == 2 and self.frac.shape[0] == 3:
            self.frac = np.broadcast_to(self.frac[:, :, None],
                                         (3, self.frac.shape[1], self.n)).copy()
        if self.sat.shape != (3, self.n) or self.frac.ndim != 3 or self.frac.shape[0] != 3 or self.frac.shape[2] != self.n:
            raise ValueError('phase state must contain 3 phases and n cells')
        if not all(np.isfinite(a).all() for a in (self.sat, self.frac, self.porosity, self.permeability)):
            raise ValueError('nonfinite grid properties')
        if np.any(self.sat < 0) or np.any(self.frac < 0) or np.max(np.abs(self.sat.sum(axis=0)-1)) > 1e-10 or np.max(np.abs(self.frac.sum(axis=0)-1)) > 1e-10:
            raise ValueError('phase fractions and saturations must be nonnegative and normalized')
        if np.any((self.sat == 0)[:, None, :] & (self.frac > 0)):
            raise ValueError('component allocated to absent phase')
        if (np.any(self.porosity <= 0) or np.any(self.porosity > 1) or
            np.any(self.permeability <= 0) or np.any(self.viscosities <= 0) or self.compressibility <= 0):
            raise ValueError('invalid porosity, permeability, viscosity or compressibility')
        cell_volume = float(np.prod(spacing_m))
        self.pore_volume = self.porosity * cell_volume
        ids = np.arange(self.n).reshape(shape)
        dz, dy, dx = spacing_m
        faces = ((ids[:, :, :-1], ids[:, :, 1:], dy*dz/dx),
                 (ids[:, :-1, :], ids[:, 1:, :], dx*dz/dy),
                 (ids[:-1, :, :], ids[1:, :, :], dx*dy/dz))
        self.left = np.concatenate([f[0].ravel() for f in faces]).astype(np.int64)
        self.right = np.concatenate([f[1].ravel() for f in faces]).astype(np.int64)
        factors = np.concatenate([np.full(f[0].size, f[2]) for f in faces])
        kleft, kright = self.permeability[self.left], self.permeability[self.right]
        tgeom = factors * (2*kleft*kright/(kleft+kright)) * 3600.0
        # Fixed relative permeability law. These values are not calibrated.
        kr = np.stack((self.sat[0]**3, self.sat[1]**2, self.sat[2]**2))
        mobility = kr / self.viscosities[:, None]
        ml, mr = mobility[:, self.left], mobility[:, self.right]
        harmonic = np.divide(2*ml*mr, ml+mr, out=np.zeros_like(ml), where=ml+mr > 0)
        self.trans = tgeom[None, :] * harmonic    # m3/(Pa*h) per phase
        self.total_trans = self.trans.sum(axis=0)
        self.storage = self.pore_volume * self.compressibility  # m3/Pa
        a, b, t = self.left, self.right, self.total_trans
        self.laplacian = coo_matrix((np.concatenate((t, t, -t, -t)),
                                    (np.concatenate((a, b, a, b)),
                                     np.concatenate((a, b, b, a)))), shape=(self.n, self.n)).tocsr()

    def enable_recursive_pressure(self, coarse_limit=32, *, backend="cpu"):
        """Opt into persistent structured aggregation for this flow instance."""
        from .recursive import RecursivePressure
        if backend == "cpu":
            self.recursive_pressure = RecursivePressure(self.shape, coarse_limit)
        else:
            from .device import DevicePressure
            self.recursive_pressure = DevicePressure(self.shape, coarse_limit, backend=backend)
        return self.recursive_pressure

    def pressure_step(self, pressure_pa, source_m3_h, dt_h, *, rtol=1e-9, maxiter=2000):
        p = np.asarray(pressure_pa, float).reshape(-1)
        q = np.asarray(source_m3_h, float).reshape(-1)
        if p.shape != (self.n,) or q.shape != (self.n,) or not np.isfinite(p).all() or not np.isfinite(q).all() or dt_h <= 0:
            raise ValueError('pressure/source shapes, finite values and dt must be valid')
        # Uniform closed pressure is an exact stationary solution; avoid
        # CG roundoff splitting identical EOS states into unique keys.
        if not np.any(q) and np.all(p == p[0]):
            return p.copy()
        d = self.storage / dt_h
        mat = self.laplacian + diags(d, format='csr')
        rhs = d*p + q
        hierarchy = getattr(self, "recursive_pressure", None)
        if hierarchy is not None:
            return hierarchy.solve(mat, rhs, p, rtol, maxiter)
        inv = 1.0 / np.maximum(mat.diagonal(), 1e-40)
        pre = LinearOperator((self.n, self.n), matvec=lambda x: inv*x)
        try:
            new_p, code = cg(mat, rhs, M=pre, rtol=rtol, atol=0, maxiter=maxiter)
        except TypeError:
            # SciPy 1.10/1.11 exposed tol instead of rtol.
            new_p, code = cg(mat, rhs, M=pre, tol=rtol, atol=0, maxiter=maxiter)
        if code != 0 or not np.isfinite(new_p).all() or np.any(new_p <= 0):
            raise RuntimeError(f'pressure solve failed (CG status {code})')
        return new_p

    def advance(self, inventory_mol, pressure_pa, dt_h, *, volume_sources_m3_h=None,
                injection_mol_h=None, cfl=0.75):
        """Advance with explicit, positivity-preserving subcycling.

        Negative volumetric well sources remove fluids with local phase-weighted
        composition. Positive sources are pressure-only; injection chemistry
        must be supplied through ``injection_mol_h``. Returns (inventory,
        pressure, cumulative production_mol, diagnostics).
        """
        n0 = np.asarray(inventory_mol, float)
        if n0.ndim == 4 and n0.shape[1:] == self.shape:
            n0 = n0.reshape((n0.shape[0], self.n))
        if n0.shape != (self.frac.shape[1], self.n) or not np.isfinite(n0).all() or np.any(n0 < 0) or dt_h <= 0:
            raise ValueError('inventory shape/nonnegativity/dt invalid')
        q = np.zeros(self.n) if volume_sources_m3_h is None else np.asarray(volume_sources_m3_h, float).reshape(-1)
        inj = np.zeros_like(n0) if injection_mol_h is None else np.asarray(injection_mol_h, float).reshape(n0.shape)
        if q.shape != (self.n,) or not np.isfinite(q).all() or not np.isfinite(inj).all() or np.any(inj < 0):
            raise ValueError('invalid wells or injection')
        pnew = self.pressure_step(pressure_pa, q, dt_h)
        rates = self.trans * (pnew[self.left] - pnew[self.right])[None, :]
        # Outgoing phase volume per cell, plus phase-weighted well production.
        outgoing = np.zeros((3, self.n))
        for phase in range(3):
            np.add.at(outgoing[phase], self.left, np.maximum(rates[phase], 0))
            np.add.at(outgoing[phase], self.right, np.maximum(-rates[phase], 0))
        well_mob = self.sat**np.array([3, 2, 2])[:, None]/self.viscosities[:, None]
        well_weights = np.divide(well_mob, well_mob.sum(axis=0),
                                 out=np.zeros_like(well_mob), where=well_mob.sum(axis=0) > 0)
        withdrawal = np.maximum(-q, 0)
        outgoing += well_weights*withdrawal[None, :]
        phase_volume = self.sat*self.pore_volume[None, :]
        ratios = np.divide(outgoing, phase_volume,
                            out=np.zeros_like(outgoing), where=phase_volume > 0)
        # Total removal coefficient per component: mole fractions in each phase.
        per_comp_loss = np.sum(self.frac*ratios[:, None, :], axis=0)
        max_loss = float(np.max(per_comp_loss))
        nsteps = max(1, int(np.ceil(dt_h*max_loss/cfl)))
        if nsteps > 10000:
            raise RuntimeError('excessive explicit substeps; reduce timestep or flow rate')
        step = dt_h/nsteps
        inv = n0.copy()
        produced = np.zeros(n0.shape[0])
        for _ in range(nsteps):
            change = np.zeros_like(inv)
            for phase in range(3):
                if hasattr(self, "compressed_concentration"):
                    conc = self.compressed_concentration(inv, phase, phase_volume[phase])
                else:
                    inv_phase = inv*self.frac[phase]
                    conc = np.divide(inv_phase, phase_volume[phase][None, :],
                                     out=np.zeros_like(inv_phase), where=phase_volume[phase][None, :] > 0)
                rate = rates[phase]
                upstream = np.where(rate >= 0, self.left, self.right)
                transfer = conc[:, upstream] * rate[None, :] * step
                for comp in range(inv.shape[0]):
                    np.add.at(change[comp], self.left, -transfer[comp])
                    np.add.at(change[comp], self.right, transfer[comp])
                sink = conc * (well_weights[phase]*withdrawal*step)[None, :]
                change -= sink
                produced += sink.sum(axis=1)
            inv += change + inj*step
            if np.min(inv) < -1e-9*max(1.0, np.max(n0)):
                raise RuntimeError('transport violated positivity; use shorter timestep')
            inv = np.maximum(inv, 0)
        residual = inv.sum(axis=1)+produced-n0.sum(axis=1)-inj.sum(axis=1)*dt_h
        return inv, pnew, produced, dict(substeps=nsteps,
                                          max_abs_balance_mol=float(np.max(np.abs(residual))),
                                          relative_balance=float(np.max(np.abs(residual)/np.maximum(1, n0.sum(axis=1)))),
                                          physics='frozen-phase, operator-split, no dynamic EOS')
