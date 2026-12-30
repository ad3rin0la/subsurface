"""Screening-level 3D aqueous inoculum transport on a Cartesian grid."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from ..inventory.amounts import Amounts


def simulate_microbial_transport_3d(
    *,
    nx: int,
    ny: int,
    nz: int,
    length_x_m: float,
    length_y_m: float,
    length_z_m: float,
    porosity: float,
    water_saturation: float,
    inoculum_concentration_g_L: float,
    injection_duration_h: float,
    duration_h: float,
    dt_h: float,
    darcy_velocity_x_m_per_h: float,
    darcy_velocity_y_m_per_h: float = 0.0,
    darcy_velocity_z_m_per_h: float = 0.0,
    attachment_rate_h: float = 0.01,
    detachment_rate_h: float = 0.001,
    growth_rate_h: float = 0.0,
    decay_rate_h: float = 0.005,
    dispersion_m2_per_h: float = 0.01,
    biomass_threshold_g_L: float = 1.0e-3,
    n_snapshots: int = 7,
    injection_mode: str = "continuous",
    wag_cycle_h: float = 48.0,
    wag_water_fraction: float = 0.5,
    foam_mobility_reduction_factor: float = 1.0,
) -> Dict[str, object]:
    """Simulate mobile/attached biomass in a 3D structured reservoir grid.

    The array order is ``(z, y, x)``. Concentrations are in g VSS/L of
    water-filled pore volume. Inoculum enters through the x-min face in the
    aqueous phase; N2 gas is not treated as a bacterial carrier. Positive
    Darcy velocities denote flow along the positive coordinate axes.

    WAG switches the aqueous velocity off during the gas portion of each
    cycle and scales its water-period velocity to preserve the cycle-average
    Darcy velocity. ``foam_mobility_reduction_factor`` is only a calibrated
    dispersivity proxy for improved contact, not a foam constitutive model.
    """
    dims = (nx, ny, nz)
    if any(not isinstance(value, int) or value < 2 for value in dims):
        raise ValueError("A true 3D grid requires integer nx, ny, nz values >= 2.")
    lengths = (length_x_m, length_y_m, length_z_m)
    if any(not np.isfinite(value) or value <= 0.0 for value in lengths):
        raise ValueError("Grid lengths must be finite and positive.")

    scalars = (
        porosity, water_saturation, inoculum_concentration_g_L,
        injection_duration_h, duration_h, dt_h,
        darcy_velocity_x_m_per_h, darcy_velocity_y_m_per_h,
        darcy_velocity_z_m_per_h, attachment_rate_h, detachment_rate_h,
        growth_rate_h, decay_rate_h, dispersion_m2_per_h,
        biomass_threshold_g_L, wag_cycle_h, wag_water_fraction,
        foam_mobility_reduction_factor,
    )
    if any(not np.isfinite(value) for value in scalars):
        raise ValueError("All model parameters must be finite.")
    if not 0.0 < porosity <= 1.0 or not 0.0 < water_saturation <= 1.0:
        raise ValueError("Porosity and water saturation must be in (0, 1].")
    if min(inoculum_concentration_g_L, injection_duration_h, duration_h) < 0.0:
        raise ValueError("Inoculum concentration and durations must be non-negative.")
    if dt_h <= 0.0 or n_snapshots < 2:
        raise ValueError("dt_h must be positive and n_snapshots must be at least 2.")
    velocities = (
        darcy_velocity_x_m_per_h,
        darcy_velocity_y_m_per_h,
        darcy_velocity_z_m_per_h,
    )
    if any(value < 0.0 for value in velocities):
        raise ValueError("Darcy velocities must be non-negative.")
    if min(attachment_rate_h, detachment_rate_h, growth_rate_h, decay_rate_h) < 0.0:
        raise ValueError("Reaction rates must be non-negative.")
    if dispersion_m2_per_h < 0.0 or biomass_threshold_g_L < 0.0:
        raise ValueError("Dispersion and biomass threshold must be non-negative.")
    if injection_mode not in {"continuous", "wag"}:
        raise ValueError("injection_mode must be 'continuous' or 'wag'.")
    if wag_cycle_h <= 0.0 or not 0.0 < wag_water_fraction <= 1.0:
        raise ValueError("WAG cycle must be positive and water fraction in (0, 1].")
    if foam_mobility_reduction_factor < 1.0:
        raise ValueError("foam_mobility_reduction_factor must be at least 1.")
    if nx * ny * nz > 20_000:
        raise ValueError("The structured grid cannot exceed 20,000 cells.")

    dx, dy, dz = (
        length_x_m / nx,
        length_y_m / ny,
        length_z_m / nz,
    )
    shape = (nz, ny, nx)
    bulk_cell_volume = dx * dy * dz
    pore_water_volume = bulk_cell_volume * porosity * water_saturation
    effective_dispersion = dispersion_m2_per_h * (
        1.0 + np.log(foam_mobility_reduction_factor)
    )
    max_velocities = np.asarray(velocities, dtype=float)
    if injection_mode == "wag":
        max_velocities /= wag_water_fraction
    face_volume_rate = (
        max_velocities[0] * dy * dz
        + max_velocities[1] * dx * dz
        + max_velocities[2] * dx * dy
    )
    stable_step_h = dt_h
    if face_volume_rate > 0.0:
        stable_step_h = min(
            stable_step_h,
            0.45 * pore_water_volume / face_volume_rate,
        )
    if effective_dispersion > 0.0:
        inverse_spacing_sum = dx ** -2 + dy ** -2 + dz ** -2
        stable_step_h = min(
            stable_step_h,
            0.45 / (2.0 * effective_dispersion * inverse_spacing_sum),
        )
    rate_sum = attachment_rate_h + detachment_rate_h + growth_rate_h + decay_rate_h
    if rate_sum > 0.0:
        stable_step_h = min(stable_step_h, 0.25 / rate_sum)
    if int(np.ceil(duration_h / stable_step_h)) > 1_000_000:
        raise ValueError(
            "Requested settings require more than 1,000,000 solver steps; "
            "increase dt_h or reduce duration, velocity, dispersion, or grid resolution."
        )

    mobile = np.zeros(shape, dtype=float)
    attached = np.zeros(shape, dtype=float)
    litres = pore_water_volume*1000.
    pools = Amounts.from_concentration([mobile,attached],litres)
    snapshot_times = np.linspace(0.0, duration_h, n_snapshots)
    snapshots: List[Dict[str, object]] = []
    current_time = 0.0
    solver_steps = 0

    for snapshot_time in snapshot_times:
        while current_time < snapshot_time - 1.0e-12:
            mobile, attached = pools.concentration(litres)
            step_h = min(dt_h, snapshot_time - current_time)
            if injection_mode == "wag":
                phase_h = current_time % wag_cycle_h
                water_period_h = wag_cycle_h * wag_water_fraction
                boundary_h = (
                    water_period_h - phase_h
                    if phase_h < water_period_h
                    else wag_cycle_h - phase_h
                )
                step_h = min(step_h, boundary_h)
            if current_time < injection_duration_h < current_time + step_h:
                step_h = injection_duration_h - current_time

            midpoint = current_time + 0.5 * step_h
            water_active = (
                injection_mode == "continuous"
                or (midpoint % wag_cycle_h) < wag_cycle_h * wag_water_fraction
            )
            velocity = np.asarray(velocities, dtype=float)
            if not water_active:
                velocity[:] = 0.0
            elif injection_mode == "wag":
                velocity /= wag_water_fraction
            if np.any(velocity > 0.0):
                active_face_rate = (
                    velocity[0] * dy * dz
                    + velocity[1] * dx * dz
                    + velocity[2] * dx * dy
                )
                step_h = min(
                    step_h,
                    0.45 * pore_water_volume / active_face_rate,
                )

            flux_x = np.zeros((nz, ny, nx + 1), dtype=float)
            flux_y = np.zeros((nz, ny + 1, nx), dtype=float)
            flux_z = np.zeros((nz + 1, ny, nx), dtype=float)
            injecting = (
                water_active
                and midpoint <= injection_duration_h
                and velocity[0] > 0.0
            )
            if injecting:
                flux_x[:, :, 0] = (
                    velocity[0] * dy * dz * inoculum_concentration_g_L
                )

            if nx > 1:
                flux_x[:, :, 1:-1] = (
                    velocity[0] * dy * dz * mobile[:, :, :-1]
                    - effective_dispersion * dy * dz
                    * (mobile[:, :, 1:] - mobile[:, :, :-1]) / dx
                )
            if velocity[0] > 0.0:
                flux_x[:, :, -1] = velocity[0] * dy * dz * mobile[:, :, -1]

            if ny > 1:
                flux_y[:, 1:-1, :] = (
                    velocity[1] * dx * dz * mobile[:, :-1, :]
                    - effective_dispersion * dx * dz
                    * (mobile[:, 1:, :] - mobile[:, :-1, :]) / dy
                )
            if velocity[1] > 0.0:
                flux_y[:, -1, :] = velocity[1] * dx * dz * mobile[:, -1, :]

            if nz > 1:
                flux_z[1:-1, :, :] = (
                    velocity[2] * dx * dy * mobile[:-1, :, :]
                    - effective_dispersion * dx * dy
                    * (mobile[1:, :, :] - mobile[:-1, :, :]) / dz
                )
            if velocity[2] > 0.0:
                flux_z[-1, :, :] = velocity[2] * dx * dy * mobile[-1, :, :]

            net = step_h * 1000. * (
                flux_x[:, :, :-1] - flux_x[:, :, 1:]
                + flux_y[:, :-1, :] - flux_y[:, 1:, :]
                + flux_z[:-1, :, :] - flux_z[1:, :, :]
            )
            mobile = Amounts(pools.values[0]).advance(net).concentration(litres)

            attach = attachment_rate_h * mobile
            detach = detachment_rate_h * attached
            growth = growth_rate_h * attached
            decay_mobile = decay_rate_h * mobile
            decay_attached = decay_rate_h * attached
            pools = pools.advance(np.stack((
                net+litres*step_h*(-attach+detach-decay_mobile),
                litres*step_h*(attach-detach+growth-decay_attached))))
            mobile,attached = pools.concentration(litres)
            current_time += step_h
            solver_steps += 1
            if solver_steps > 1_000_000:
                raise ValueError(
                    "Simulation exceeded the 1,000,000-step limit; "
                    "increase dt_h or reduce duration, velocity, or grid resolution."
                )

        active = attached > biomass_threshold_g_L
        total_water_pore_volume = pore_water_volume * nx * ny * nz
        snapshots.append({
            "time_h": float(snapshot_time),
            "mobile_biomass_g_L": mobile.tolist(),
            "attached_biomass_g_L": attached.tolist(),
            "colonized_pore_volume_m3": float(np.count_nonzero(active) * pore_water_volume),
            "biological_sweep_efficiency": float(
                np.count_nonzero(active) * pore_water_volume
                / total_water_pore_volume
            ),
        })

    final = snapshots[-1]
    return {
        "grid": {
            "shape_zyx": [nz, ny, nx],
            "lengths_m_xyz": [length_x_m, length_y_m, length_z_m],
            "cell_size_m_xyz": [dx, dy, dz],
            "x_centers_m": ((np.arange(nx) + 0.5) * dx).tolist(),
            "y_centers_m": ((np.arange(ny) + 0.5) * dy).tolist(),
            "z_centers_m": ((np.arange(nz) + 0.5) * dz).tolist(),
            "water_pore_volume_m3": total_water_pore_volume,
        },
        "snapshots": snapshots,
        "metrics": {
            "colonized_pore_volume_m3": final["colonized_pore_volume_m3"],
            "biological_sweep_efficiency": final["biological_sweep_efficiency"],
            "peak_mobile_biomass_g_L": float(np.max(mobile)),
            "peak_attached_biomass_g_L": float(np.max(attached)),
            "injection_mode": injection_mode,
            "foam_mobility_reduction_factor": foam_mobility_reduction_factor,
        },
        "model_notes": [
            "The 3D domain is a regular Cartesian grid with uniform properties.",
            "Microbes are transported in the aqueous phase, not by N2 gas.",
            "Foam mobility reduction is represented by a dispersivity proxy.",
            "Growth and attachment kinetics require reservoir-specific calibration.",
        ],
    }

