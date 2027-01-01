"""Sparse compositional transport with native PR/Henry EOS re-equilibration.

Reflashes each cell before and after every macro step; exact duplicate
thermodynamic states reuse a flash. It remains an operator-split IMPES-style
solver, NOT a fully implicit pressure-volume compositional discretization.
Volume-closure violations raise rather than being silently normalized.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .compositional import PhaseState, SparseCompositionalTransport


@dataclass(frozen=True)
class EOSDiagnostics:
    unique_flashes: int
    maximum_relative_volume_error: float
    maximum_component_error_mol: float


class ReflashingCompositionalTransport(SparseCompositionalTransport):
    """Field-sized finite-volume solver with native gas/oil/brine flash.

    All moles are mol/cell; pressures Pa; aqueous volume L/cell; temperature K.
    flash_fn permits tests without importing the thermodynamic library.
    """

    def __init__(self, shape, spacing_m, porosity, permeability_m2,
                 initial_moles, initial_pressure_pa, water_volume_l,
                 temperature_k, salinity_mol_l, *, flash_fn=None,
                 max_relative_volume_error=0.05,
                 rock_compressibility_pa_inv=1e-8,
                 viscosities_pa_s=(5e-4, 5e-3, 1e-5)):
        if flash_fn is None:
            from ..thermophysics.three_phase import flash_three_phase
            flash_fn = flash_three_phase
        self._flash_fn = flash_fn
        self._flash_shape = tuple(shape)
        self._water_l = np.broadcast_to(np.asarray(water_volume_l, float),
                                         shape).ravel().copy()
        self._pore_l = (np.broadcast_to(np.asarray(porosity, float), shape)
                        .ravel() * np.prod(spacing_m) * 1000.)
        self._temperature_k = float(temperature_k)
        self._salinity_mol_l = float(salinity_mol_l)
        self._volume_tol = float(max_relative_volume_error)
        if (not np.isfinite(self._temperature_k) or self._temperature_k <= 0
            or not np.isfinite(self._salinity_mol_l) or self._salinity_mol_l < 0
            or not np.isfinite(self._volume_tol) or self._volume_tol < 0
            or np.any(~np.isfinite(self._water_l)) or np.any(self._water_l <= 0)):
            raise ValueError("Invalid EOS settings or aqueous volume")
        phase, diagnostics = self._equilibrate(initial_moles, initial_pressure_pa)
        super().__init__(shape, spacing_m, porosity, permeability_m2, phase,
                         rock_compressibility_pa_inv=rock_compressibility_pa_inv,
                         viscosities_pa_s=viscosities_pa_s)
        self.eos_diagnostics = diagnostics

    def _equilibrate(self, mol, pressure):
        n = int(np.prod(self._flash_shape))
        mol = np.asarray(mol, float).reshape((-1, n))
        pressure = np.asarray(pressure, float).reshape(-1)
        if (pressure.size != n or np.any(mol < 0) or
            np.any(~np.isfinite(mol)) or np.any(~np.isfinite(pressure))
            or np.any(pressure <= 0)):
            raise ValueError("Invalid EOS pressure or molecular inventories")
        # The exact cache never rounds composition, pressure or water volume.
        states = np.column_stack((pressure, self._water_l, self._pore_l, mol.T))
        return self._flash_states(states)

    def _flash_states(self, states):
        unique, inverse = np.unique(states, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        ncomp = states.shape[1]-3
        fractions = np.empty((3, ncomp, len(unique)))
        saturations = np.empty((3, len(unique)))
        max_v, max_n = 0., 0.
        for i, state in enumerate(unique):
            p, water_l, pore_l = state[:3]
            flash = self._flash_fn(state[3:], float(p), self._temperature_k,
                                   float(water_l), float(pore_l),
                                   self._salinity_mol_l)
            parts = np.stack((flash.aqueous_component_moles,
                              flash.oil_component_moles,
                              flash.gas_component_moles))
            if (parts.shape != (3, ncomp) or np.any(~np.isfinite(parts))
                or np.any(parts < -1e-12)):
                raise RuntimeError("EOS returned invalid component partitions")
            error = float(np.max(np.abs(parts.sum(axis=0) - state[3:])))
            max_n = max(error, max_n)
            if error > 1e-8 * max(1., float(np.max(state[3:]))):
                raise RuntimeError("EOS phase split failed component conservation")
            mismatch = abs(float(flash.volume_closure_error_l)) / pore_l
            max_v = max(mismatch, max_v)
            if mismatch > self._volume_tol:
                raise RuntimeError(
                    f"EOS volume closure {mismatch:.4g} exceeds "
                    f"{self._volume_tol:.4g}; pressure-volume coupling unresolved")
            sat = np.array((flash.water_saturation, flash.oil_saturation,
                            flash.gas_saturation), float)
            if np.any(~np.isfinite(sat)) or np.any(sat < 0) or sat.sum() <= 0:
                raise RuntimeError("EOS returned invalid saturations")
            if abs(sat.sum()-1.) > self._volume_tol + 1e-10:
                raise RuntimeError("EOS saturation sum disagrees with pore volume")
            # Normalize only within the independently reported closure tolerance.
            sat /= sat.sum()
            total = parts.sum(axis=0)
            frac = np.divide(parts, total[None, :],
                             out=np.zeros_like(parts), where=total[None, :] > 0)
            zero = total <= 0
            if np.any(zero):
                frac[int(np.argmax(sat)), zero] = 1.
            if np.any((sat <= 0)[:, None] & (frac > 1e-12)):
                raise RuntimeError("EOS assigned component to an absent phase")
            fractions[:, :, i] = frac
            saturations[:, i] = sat
        return (PhaseState(fractions[:, :, inverse], saturations[:, inverse]),
                EOSDiagnostics(len(unique), max_v, max_n))

    def _apply_phase(self, phase):
        # Retain the parent operator and its conservative transport algorithm.
        # Rebuild mobility/transmissibility only after each new EOS phase split.
        new = SparseCompositionalTransport(
            self.shape, self.spacing_m, self.porosity.reshape(self.shape),
            self.permeability.reshape(self.shape), phase,
            rock_compressibility_pa_inv=self.compressibility,
            viscosities_pa_s=self.viscosities)
        for field in ("phase", "sat", "frac", "trans", "total_trans", "laplacian"):
            setattr(self, field, getattr(new, field))

    @property
    def aqueous_volume_l(self):
        return self._water_l.copy()

    def advance(self, inventory_mol, pressure_pa, dt_h, *,
                volume_sources_m3_h=None, injection_mol_h=None,
                water_injection_l_h=None, cfl=0.75):
        """Transport with EOS refreshed at both ends of each macro timestep."""
        old_phase, old_diag, old_water = (
            self.phase, self.eos_diagnostics, self._water_l.copy())
        q = (np.zeros(self.n) if volume_sources_m3_h is None else
             np.asarray(volume_sources_m3_h, float).reshape(-1))
        water_add = (np.zeros(self.n) if water_injection_l_h is None else
                     np.asarray(water_injection_l_h, float).reshape(-1))
        if (q.shape != (self.n,) or water_add.shape != (self.n,)
            or np.any(~np.isfinite(q)) or np.any(~np.isfinite(water_add))
            or np.any(water_add < 0)):
            raise ValueError("Invalid aqueous or volumetric well rate")
        try:
            before, d0 = self._equilibrate(inventory_mol, pressure_pa)
            self._apply_phase(before)
            new, new_pressure, recovered, report = super().advance(
                inventory_mol, pressure_pa, dt_h, volume_sources_m3_h=q,
                injection_mol_h=injection_mol_h, cfl=cfl)
            # Evolve aqueous volume with exactly the same phase-face fluxes.
            water_rate = self.trans[0] * (
                new_pressure[self.left] - new_pressure[self.right])
            net_water_l_h = np.zeros(self.n)
            np.add.at(net_water_l_h, self.left, -1000.*water_rate)
            np.add.at(net_water_l_h, self.right, 1000.*water_rate)
            mobility = self.sat**np.array([3, 2, 2])[:, None]
            mobility /= self.viscosities[:, None]
            sum_mob = mobility.sum(axis=0)
            water_share = np.divide(mobility[0], sum_mob,
                                    out=np.zeros(self.n), where=sum_mob > 0)
            net_water_l_h -= 1000.*water_share*np.maximum(-q, 0)
            self._water_l = old_water + dt_h*(net_water_l_h + water_add)
            if np.any(~np.isfinite(self._water_l)) or np.any(self._water_l <= 0):
                raise RuntimeError("Aqueous phase depleted; reduce timestep")
            after, d1 = self._equilibrate(new, new_pressure)
            self._apply_phase(after)
            self.eos_diagnostics = d1
        except Exception:
            self._water_l = old_water
            self._apply_phase(old_phase)
            self.eos_diagnostics = old_diag
            raise
        report = dict(report)
        report.update(
            physics="Native PR/Henry EOS refreshed each macrostep; "
                    "operator split, not fully implicit",
            eos_unique_flashes=d0.unique_flashes+d1.unique_flashes,
            eos_max_relative_volume_error=max(
                d0.maximum_relative_volume_error,
                d1.maximum_relative_volume_error),
            eos_max_component_error_mol=max(
                d0.maximum_component_error_mol,
                d1.maximum_component_error_mol),
            aqueous_volume_total_l=float(self._water_l.sum()))
        return new, new_pressure, recovered, report
