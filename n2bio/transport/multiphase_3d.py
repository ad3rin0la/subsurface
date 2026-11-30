"""Pressure-based oil/brine/gas flow on a uniform 3D grid."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg

PhaseFluxes = Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], ...]

_WATER_OIL_VISCOSITY_PA_S = np.asarray((5.0e-4, 5.0e-3))


def _phase_properties(
    saturations: np.ndarray,
    injection_gas_fraction: float,
    capillary_entry_pressure_pa: float,
    gas_viscosity_pa_s: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    water, oil, gas = saturations
    residual_water, residual_oil, residual_gas = 0.1, 0.1, 0.05
    mobile_range = 1.0 - residual_water - residual_oil - residual_gas

    water_eff = np.clip((water - residual_water) / mobile_range, 0.0, 1.0)
    oil_eff = np.clip((oil - residual_oil) / mobile_range, 0.0, 1.0)
    gas_eff = np.clip((gas - residual_gas) / mobile_range, 0.0, 1.0)
    relative_permeability = np.stack(
        (water_eff**3, oil_eff**2, gas_eff**2),
        axis=0,
    )
    viscosities = np.asarray((*_WATER_OIL_VISCOSITY_PA_S, gas_viscosity_pa_s))
    mobility = relative_permeability / viscosities[:, None, None, None]
    total_mobility = np.sum(mobility, axis=0)
    injection_fractions = np.asarray(
        (1.0 - injection_gas_fraction, 0.0, injection_gas_fraction)
    )[:, None, None, None]
    fractions = np.divide(
        mobility,
        total_mobility[None, ...],
        out=np.broadcast_to(injection_fractions, mobility.shape).copy(),
        where=total_mobility[None, ...] > 1.0e-30,
    )

    water_effective = np.clip((water - residual_water) / (1.0 - residual_water), 1.0e-6, 1.0)
    gas_effective = np.clip((gas - residual_gas) / (1.0 - residual_gas), 1.0e-6, 1.0)
    pcow = np.minimum(
        capillary_entry_pressure_pa * water_effective**-0.5,
        1.0e6,
    )
    pcgo = np.minimum(
        capillary_entry_pressure_pa * gas_effective**-0.5,
        1.0e6,
    )
    phase_capillary_pressure = np.stack((-pcow, np.zeros_like(pcow), pcgo))
    return mobility, fractions, phase_capillary_pressure


def _edge_arrays(
    grid_shape: Tuple[int, int, int],
) -> Tuple[Tuple[np.ndarray, np.ndarray, int], ...]:
    nz, ny, nx = grid_shape
    cell_ids = np.arange(nz * ny * nx).reshape(grid_shape)
    return (
        (cell_ids[:, :, :-1].ravel(), cell_ids[:, :, 1:].ravel(), 0),
        (cell_ids[:, :-1, :].ravel(), cell_ids[:, 1:, :].ravel(), 1),
        (cell_ids[:-1, :, :].ravel(), cell_ids[1:, :, :].ravel(), 2),
    )


def solve_pressure_and_phase_fluxes(
    saturations: np.ndarray,
    velocities_m_per_h: Tuple[float, float, float],
    cell_size_m: Tuple[float, float, float],
    porosity: float,
    permeability_m2: float,
    reference_pressure_pa: float,
    injection_gas_fraction: float,
    gas_viscosity_pa_s: float = 1.0e-5,
) -> Tuple[np.ndarray, PhaseFluxes, Tuple[float, float, float]]:
    """Solve incompressible total pressure with capillary phase potentials.

    Requested Darcy velocities are balanced total-rate boundaries and are
    reduced as needed to keep pressure above a positive floor. A pressure
    reference is pinned to the supplied reservoir pressure.
    """
    if not np.isfinite(permeability_m2) or permeability_m2 <= 0.0:
        raise ValueError("Permeability must be finite and positive.")
    if not np.isfinite(reference_pressure_pa) or reference_pressure_pa <= 0.0:
        raise ValueError("Reference pressure must be finite and positive.")
    if not np.isfinite(gas_viscosity_pa_s) or gas_viscosity_pa_s <= 0.0:
        raise ValueError("Gas viscosity must be finite and positive.")
    _, nz, ny, nx = saturations.shape
    dx, dy, dz = cell_size_m
    sizes = (dx, dy, dz)
    areas = (dy * dz, dx * dz, dx * dy)
    mobility, fractions, capillary = _phase_properties(
        saturations,
        injection_gas_fraction,
        1.0e4 * np.sqrt(50.0e-15 / permeability_m2),
        gas_viscosity_pa_s,
    )
    n_cells = nz * ny * nx
    rows = []
    cols = []
    data = []
    capillary_divergence = np.zeros(n_cells)
    edges = _edge_arrays((nz, ny, nx))
    phase_transmissibilities = []
    for (left, right, axis), area in zip(edges, areas):
        distance = sizes[axis]
        left_mob = mobility.reshape(3, -1)[:, left]
        right_mob = mobility.reshape(3, -1)[:, right]
        face_mob = np.divide(
            2.0 * left_mob * right_mob,
            left_mob + right_mob,
            out=np.zeros_like(left_mob),
            where=(left_mob + right_mob) > 0.0,
        )
        trans = permeability_m2 * area / distance * face_mob * 3600.0
        total_trans = np.sum(trans, axis=0)
        delta_pc = capillary.reshape(3, -1)[:, right] - capillary.reshape(3, -1)[:, left]
        q_capillary = -np.sum(trans * delta_pc, axis=0)
        np.add.at(capillary_divergence, left, q_capillary)
        np.add.at(capillary_divergence, right, -q_capillary)

        rows.extend((left, left, right, right))
        cols.extend((left, right, left, right))
        data.extend((total_trans, -total_trans, -total_trans, total_trans))
        phase_transmissibilities.append((left, right, axis, trans))

    matrix = coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_cells, n_cells),
    ).tocsr()

    def pressure_for_rate_scale(rate_scale: float) -> np.ndarray:
        boundary_divergence = np.zeros((nz, ny, nx))
        vx, vy, vz = (value * rate_scale for value in velocities_m_per_h)
        if vx:
            boundary_divergence[:, :, 0] -= vx * areas[0]
            boundary_divergence[:, :, -1] += vx * areas[0]
        if vy:
            boundary_divergence[:, 0, :] -= vy * areas[1]
            boundary_divergence[:, -1, :] += vy * areas[1]
        if vz:
            boundary_divergence[0, :, :] -= vz * areas[2]
            boundary_divergence[-1, :, :] += vz * areas[2]
        rhs = -(capillary_divergence + boundary_divergence.ravel())
        pressure = np.full(n_cells, reference_pressure_pa)
        if n_cells > 1:
            reduced_rhs = rhs[1:] - matrix[1:, 0].toarray().ravel() * pressure[0]
            solution, info = cg(
                matrix[1:, 1:],
                reduced_rhs,
                rtol=1.0e-9,
                atol=1.0e-6,
                maxiter=500,
            )
            if info != 0:
                raise RuntimeError(
                    f"3D pressure solve failed to converge (CG status {info})."
                )
            pressure[1:] = solution
        return pressure.reshape(nz, ny, nx)

    pressure_zero_rate = pressure_for_rate_scale(0.0)
    pressure_requested_rate = pressure_for_rate_scale(1.0)
    pressure_delta = pressure_requested_rate - pressure_zero_rate
    pressure_floor = min(
        reference_pressure_pa,
        max(1.0e5, 0.5 * reference_pressure_pa),
    )
    if np.min(pressure_zero_rate) < pressure_floor:
        raise ValueError(
            "Capillary pressure alone exceeds the available reservoir pressure."
        )
    rate_scale = 1.0
    reducing_cells = pressure_delta < 0.0
    if np.any(reducing_cells):
        scale_limits = (
            (pressure_zero_rate[reducing_cells] - pressure_floor)
            / -pressure_delta[reducing_cells]
        )
        rate_scale = min(1.0, max(0.0, float(np.min(scale_limits))))
    pressure = pressure_zero_rate + rate_scale * pressure_delta
    if not np.isfinite(pressure).all():
        raise ValueError("Pressure solution is non-finite.")
    effective_velocities = tuple(
        value * rate_scale for value in velocities_m_per_h
    )

    phase_fluxes = []
    for axis, (velocity, area) in enumerate(zip(effective_velocities, areas)):
        spatial_axis = 3 - axis
        shape = [3, nz, ny, nx]
        shape[spatial_axis] += 1
        flux = np.zeros(shape, dtype=float)
        low_slice = [slice(None)] * 4
        high_slice = [slice(None)] * 4
        face_slice = [slice(None)] * 4
        low_slice[spatial_axis] = 0
        high_slice[spatial_axis] = -1
        face_slice[spatial_axis] = slice(1, -1)
        if velocity:
            injection_fractions = np.asarray(
                (1.0 - injection_gas_fraction, 0.0, injection_gas_fraction)
            )[:, None, None]
            flux[tuple(low_slice)] = velocity * area * injection_fractions
            flux[tuple(high_slice)] = velocity * area * np.take(
                fractions,
                -1,
                axis=spatial_axis,
            )
        phase_fluxes.append(flux)

    for left, right, axis, trans in phase_transmissibilities:
        phase_potential = pressure.ravel()[None, :] + capillary.reshape(3, -1)
        q_phase = -trans * (phase_potential[:, right] - phase_potential[:, left])
        target = phase_fluxes[axis]
        if axis == 0:
            target[:, :, :, 1:-1] = q_phase.reshape(3, nz, ny, nx - 1)
        elif axis == 1:
            target[:, :, 1:-1, :] = q_phase.reshape(3, nz, ny - 1, nx)
        else:
            target[:, 1:-1, :, :] = q_phase.reshape(3, nz - 1, ny, nx)

    return pressure, tuple(phase_fluxes), effective_velocities


def update_saturations(
    saturations: np.ndarray,
    phase_fluxes: PhaseFluxes,
    cell_size_m: Tuple[float, float, float],
    porosity: float,
    dt_h: float,
) -> np.ndarray:
    """Conservatively advance phase saturations from phase Darcy fluxes."""
    dx, dy, dz = cell_size_m
    fx, fy, fz = phase_fluxes
    updated = saturations.copy()
    pore_volume_m3 = dx * dy * dz * porosity
    for phase in range(3):
        updated[phase] += dt_h * (
            fx[phase, :, :, :-1] - fx[phase, :, :, 1:]
            + fy[phase, :, :-1, :] - fy[phase, :, 1:, :]
            + fz[phase, :-1, :, :] - fz[phase, 1:, :, :]
        ) / pore_volume_m3

    updated = np.maximum(updated, 0.0)
    total = np.sum(updated, axis=0)
    return np.divide(
        updated,
        total[None, ...],
        out=saturations.copy(),
        where=total[None, ...] > 1.0e-12,
    )


def flux_cfl_timestep(
    phase_fluxes: PhaseFluxes,
    cell_size_m: Tuple[float, float, float],
    porosity: float,
    cfl: float = 0.4,
) -> float:
    """Estimate a stable explicit saturation step from phase face fluxes."""
    dx, dy, dz = cell_size_m
    _, nz, ny, nx_plus_one = phase_fluxes[0].shape
    nx = nx_plus_one - 1
    outgoing_rate = np.zeros((nz, ny, nx))
    for axis, flux in enumerate(phase_fluxes):
        phase_rate = np.sum(np.abs(flux), axis=0)
        if axis == 0:
            outgoing_rate += phase_rate[:, :, :-1] + phase_rate[:, :, 1:]
        elif axis == 1:
            outgoing_rate += phase_rate[:, :-1, :] + phase_rate[:, 1:, :]
        else:
            outgoing_rate += phase_rate[:-1, :, :] + phase_rate[1:, :, :]
    max_rate = float(np.max(outgoing_rate))
    if max_rate <= 0.0:
        return float("inf")
    pore_volume = dx * dy * dz * porosity
    return cfl * pore_volume / max_rate
