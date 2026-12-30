"""3D structured-grid reservoir flow and microbial reaction model."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from ..inventory.amounts import Amounts

from ..components import COMPONENTS
from ..kinetics.parameters import KineticParameters, ReservoirConditions
from ..simulation.state import BiologicalState
from ..thermophysics.compositional import flash_gas_brine
from ..thermophysics.eos import MixturePREOS, PengRobinsonEOS
from ..thermophysics.viscosity import GasMixtureViscosity
from ..transport.multiphase_3d import (
    flux_cfl_timestep,
    solve_pressure_and_phase_fluxes,
    update_saturations,
)


def _transport_phase_species(
    concentration: np.ndarray,
    phase_fluxes: Tuple[np.ndarray, np.ndarray, np.ndarray],
    cell_size: Tuple[float, float, float],
    dt_h: float,
    dispersion_m2_per_h: float,
    inlet_concentration: float,
    phase_pore_volume_m3: np.ndarray,
    previous_volume_m3=None,
) -> Tuple[np.ndarray, float]:
    """Advance a phase-associated species and return x-outflow [mol/h]."""
    nz, ny, nx = concentration.shape
    dx, dy, dz = cell_size
    area_x, area_y, area_z = dy * dz, dx * dz, dx * dy
    phase_fx, phase_fy, phase_fz = phase_fluxes
    fx = np.zeros((nz, ny, nx + 1), dtype=float)
    fy = np.zeros((nz, ny + 1, nx), dtype=float)
    fz = np.zeros((nz + 1, ny, nx), dtype=float)

    fx[:, :, 0] = phase_fx[:, :, 0] * np.where(
        phase_fx[:, :, 0] >= 0.0,
        inlet_concentration,
        concentration[:, :, 0],
    )
    fx[:, :, -1] = phase_fx[:, :, -1] * np.where(
        phase_fx[:, :, -1] >= 0.0,
        concentration[:, :, -1],
        inlet_concentration,
    )
    if nx > 1:
        q_x = phase_fx[:, :, 1:-1]
        fx[:, :, 1:-1] = (
            q_x * np.where(q_x >= 0.0, concentration[:, :, :-1], concentration[:, :, 1:])
            - dispersion_m2_per_h * area_x
            * (concentration[:, :, 1:] - concentration[:, :, :-1]) / dx
        )
    if ny > 1:
        q_y = phase_fy[:, 1:-1, :]
        fy[:, 1:-1, :] = (
            q_y * np.where(q_y >= 0.0, concentration[:, :-1, :], concentration[:, 1:, :])
            - dispersion_m2_per_h * area_y
            * (concentration[:, 1:, :] - concentration[:, :-1, :]) / dy
        )
    fy[:, 0, :] = phase_fy[:, 0, :] * np.where(
        phase_fy[:, 0, :] >= 0.0,
        inlet_concentration,
        concentration[:, 0, :],
    )
    fy[:, -1, :] = phase_fy[:, -1, :] * np.where(
        phase_fy[:, -1, :] >= 0.0,
        concentration[:, -1, :],
        inlet_concentration,
    )
    if nz > 1:
        q_z = phase_fz[1:-1, :, :]
        fz[1:-1, :, :] = (
            q_z * np.where(q_z >= 0.0, concentration[:-1, :, :], concentration[1:, :, :])
            - dispersion_m2_per_h * area_z
            * (concentration[1:, :, :] - concentration[:-1, :, :]) / dz
        )
    fz[0, :, :] = phase_fz[0, :, :] * np.where(
        phase_fz[0, :, :] >= 0.0,
        inlet_concentration,
        concentration[0, :, :],
    )
    fz[-1, :, :] = phase_fz[-1, :, :] * np.where(
        phase_fz[-1, :, :] >= 0.0,
        concentration[-1, :, :],
        inlet_concentration,
    )

    previous = phase_pore_volume_m3 if previous_volume_m3 is None else previous_volume_m3
    inventory = Amounts.from_concentration(concentration,previous*1000.)
    net = dt_h * 1000. * (
        fx[:, :, :-1] - fx[:, :, 1:]
        + fy[:, :-1, :] - fy[:, 1:, :]
        + fz[:-1, :, :] - fz[1:, :, :]
    )
    updated = inventory.advance(net).concentration(phase_pore_volume_m3*1000.)
    outflow_mol_h = float(
        np.sum(np.maximum(phase_fx[:, :, -1], 0.0) * concentration[:, :, -1])
        * 1000.0
    )
    return np.maximum(updated, 0.0), outflow_mol_h


def _apply_local_compositional_flash(
    fields: Dict[str, np.ndarray],
    saturations: np.ndarray,
    pressure_field_pa: np.ndarray,
    conditions: ReservoirConditions,
    cell_pore_volume_l: float,
) -> float:
    """Equilibrate volatile components and return maximum cell balance error."""
    names = ("N2", "CO2", "H2")
    aqueous = np.stack([fields[f"{name}_aq"] for name in names])
    gas = np.stack([fields[f"{name}_g"] for name in names])
    old_oil_volume_l = cell_pore_volume_l * saturations[1]
    oil_component_moles = {
        name: fields[name] * old_oil_volume_l
        for name in ("HC_ali", "HC_arom")
    }
    result = flash_gas_brine(
        aqueous,
        gas,
        pressure_field_pa,
        conditions.temperature,
        cell_pore_volume_l,
        saturations[0],
        saturations[2],
        fields["NaCl_aq"],
    )
    for index, name in enumerate(names):
        fields[f"{name}_aq"] = result.aqueous_mol_l[index]
        fields[f"{name}_g"] = result.gas_mol_l[index]
    new_oil_volume_l = cell_pore_volume_l * result.oil_saturation
    for name, amount in oil_component_moles.items():
        if np.any((new_oil_volume_l <= 0.0) & (amount > 1.0e-20)):
            raise ValueError(
                "Local flash displaced the oil phase while hydrocarbon "
                "components remain."
            )
        fields[name] = np.divide(
            amount,
            new_oil_volume_l,
            out=np.zeros_like(amount),
            where=new_oil_volume_l > 0.0,
        )
    saturations[1] = result.oil_saturation
    saturations[2] = result.gas_saturation
    return result.max_component_balance_error_mol


def simulate_reservoir_3d(
    params: KineticParameters,
    conditions: ReservoirConditions,
    initial: BiologicalState,
    *,
    nx: int,
    ny: int,
    nz: int,
    length_x_m: float,
    length_y_m: float,
    length_z_m: float,
    darcy_velocity_x_m_per_h: float,
    darcy_velocity_y_m_per_h: float = 0.0,
    darcy_velocity_z_m_per_h: float = 0.0,
    water_saturation: float = 0.8,
    gas_saturation: float = 0.05,
    injection_gas_fraction: float = 0.2,
    injection_P_N2_bar: float = 100.0,
    duration_h: float = 720.0,
    dt_h: float = 6.0,
    dispersion_m2_per_h: float = 0.01,
    n_snapshots: int = 7,
) -> Dict[str, object]:
    """Run 3D oil/brine/gas flow coupled to microbial reactions.

    Pressure-driven phase fluxes use Corey-type relative permeabilities and
    Brooks-Corey capillary potentials on a uniform ``(z, y, x)`` grid. The
    requested Darcy velocities are reduced if needed to keep pressures above
    the configured positive-pressure floor. N₂, CO₂, and H₂ are locally flashed
    between PR gas and Henry-law brine; hydrocarbons remain in the oil phase.
    """
    dims = (nx, ny, nz)
    if any(not isinstance(value, int) or value < 2 for value in dims):
        raise ValueError("A 3D reservoir requires integer nx, ny, nz values >= 2.")
    if nx * ny * nz > 20_000:
        raise ValueError("The 3D reservoir grid cannot exceed 20,000 cells.")
    lengths = (length_x_m, length_y_m, length_z_m)
    if any(not np.isfinite(value) or value <= 0.0 for value in lengths):
        raise ValueError("Grid lengths must be finite and positive.")
    velocities = (
        darcy_velocity_x_m_per_h,
        darcy_velocity_y_m_per_h,
        darcy_velocity_z_m_per_h,
    )
    if any(not np.isfinite(value) or value < 0.0 for value in velocities):
        raise ValueError("Darcy velocities must be finite and non-negative.")
    if not 0.0 < water_saturation < 1.0:
        raise ValueError("Water saturation must be in (0, 1).")
    if (
        not np.isfinite(gas_saturation)
        or gas_saturation < 0.0
        or water_saturation + gas_saturation >= 1.0
    ):
        raise ValueError(
            "Initial gas saturation must be non-negative and leave positive oil saturation."
        )
    if (
        not np.isfinite(injection_gas_fraction)
        or not 0.0 <= injection_gas_fraction <= 1.0
    ):
        raise ValueError("Injected gas fraction must be in [0, 1].")
    if not np.isfinite(injection_P_N2_bar) or injection_P_N2_bar < 0.0:
        raise ValueError("N2 injection pressure must be finite and non-negative.")
    if not np.isfinite(duration_h) or duration_h <= 0.0:
        raise ValueError("Simulation duration must be finite and positive.")
    if not np.isfinite(dt_h) or dt_h <= 0.0:
        raise ValueError("Time step must be finite and positive.")
    if not np.isfinite(dispersion_m2_per_h) or dispersion_m2_per_h < 0.0:
        raise ValueError("Dispersion must be finite and non-negative.")
    if not isinstance(n_snapshots, int) or n_snapshots < 2 or n_snapshots > 20:
        raise ValueError("n_snapshots must be between 2 and 20.")
    state_values = (
        initial.N2_aq,
        initial.CO2_aq,
        initial.H2_aq,
        initial.NH4_aq,
        initial.HC_ali,
        initial.HC_arom,
        initial.X,
        initial.cum_H2,
        initial.Cys_aq,
        initial.P_N2,
        initial.P_CO2,
        initial.P_H2,
        initial.NaCl_aq,
    )
    if any(not np.isfinite(value) or value < 0.0 for value in state_values):
        raise ValueError(
            "Initial concentrations and N2 pressure must be finite and non-negative."
        )

    dx, dy, dz = length_x_m / nx, length_y_m / ny, length_z_m / nz
    cell_size = (dx, dy, dz)
    shape = (nz, ny, nx)
    velocities_array = np.asarray(velocities, dtype=float)
    face_rate = (
        velocities_array[0] * dy * dz
        + velocities_array[1] * dx * dz
        + velocities_array[2] * dx * dy
    )
    stable_dt = dt_h
    if face_rate > 0.0:
        stable_dt = min(
            stable_dt,
            0.45
            * dx * dy * dz
            * conditions.porosity
            / face_rate,
        )
    if dispersion_m2_per_h > 0.0:
        stable_dt = min(
            stable_dt,
            0.45
            / (
                2.0 * dispersion_m2_per_h
                * (dx ** -2 + dy ** -2 + dz ** -2)
            ),
        )
    max_reaction_rate = max(params.mu_max, 0.1)
    stable_dt = min(stable_dt, 0.25 / max_reaction_rate, 1.0)
    if int(np.ceil(duration_h / stable_dt)) > 1_000_000:
        raise ValueError(
            "Requested settings require more than 1,000,000 solver steps; "
            "increase dt_h or reduce duration, velocity, dispersion, or grid resolution."
        )

    fields = {
        "N2_aq": np.full(shape, initial.N2_aq),
        "CO2_aq": np.full(shape, initial.CO2_aq),
        "H2_aq": np.full(shape, initial.H2_aq),
        "NH4_aq": np.full(shape, initial.NH4_aq),
        "NaCl_aq": np.full(shape, initial.NaCl_aq),
        "HC_ali": np.full(shape, initial.HC_ali),
        "HC_arom": np.full(shape, initial.HC_arom),
        "X": np.full(shape, initial.X),
        "cum_H2": np.full(shape, initial.cum_H2),
    }
    gas_eos = MixturePREOS(
        [COMPONENTS["N2"], COMPONENTS["CO2"], COMPONENTS["H2"]]
    )
    gas_viscosity_model = GasMixtureViscosity(
        ["N2", "CO2", "H2"],
        [
            PengRobinsonEOS(COMPONENTS[name])
            for name in ("N2", "CO2", "H2")
        ],
    )
    initial_gas_partials = np.asarray(
        (initial.P_N2, initial.P_CO2, initial.P_H2),
        dtype=float,
    )
    gas_partial_sum = float(np.sum(initial_gas_partials))
    initial_gas_composition = (
        initial_gas_partials / gas_partial_sum
        if gas_partial_sum > 0.0
        else np.asarray((1.0, 0.0, 0.0))
    )
    injection_gas_partials = np.asarray(
        (injection_P_N2_bar, initial.P_CO2, initial.P_H2),
        dtype=float,
    )
    injection_partial_sum = float(np.sum(injection_gas_partials))
    injection_gas_composition = (
        injection_gas_partials / injection_partial_sum
        if injection_partial_sum > 0.0
        else np.asarray((1.0, 0.0, 0.0))
    )
    gas_z_factor = gas_eos.Z_factor(
        conditions.temperature,
        conditions.pressure * 1.0e5,
        initial_gas_composition,
        phase="gas",
    )
    gas_molar_concentration = (
        conditions.pressure * 1.0e5
        / (gas_z_factor * 8.314 * conditions.temperature)
        / 1000.0
    )
    initial_gas_components = initial_gas_composition * gas_molar_concentration
    injection_gas_z_factor = gas_eos.Z_factor(
        conditions.temperature,
        conditions.pressure * 1.0e5,
        injection_gas_composition,
        phase="gas",
    )
    injection_gas_concentration = (
        conditions.pressure * 1.0e5
        / (injection_gas_z_factor * 8.314 * conditions.temperature)
        / 1000.0
    )
    injection_gas_components = (
        injection_gas_composition * injection_gas_concentration
    )
    for name, concentration in zip(("N2_g", "CO2_g", "H2_g"), initial_gas_components):
        fields[name] = np.full(shape, concentration)
    saturations = np.stack(
        (
            np.full(shape, water_saturation),
            np.full(shape, 1.0 - water_saturation - gas_saturation),
            np.full(shape, gas_saturation),
        )
    )
    water_saturation_field = saturations[0]
    if initial.P_N2 > 0.0:
        N2_injected = initial.N2_aq * (injection_P_N2_bar / initial.P_N2)
        injection_scaling = "initial dissolved N2 scaled by injection/reference N2 pressure"
    else:
        N2_injected = initial.N2_aq
        injection_scaling = "initial dissolved N2; reference N2 pressure was zero"
    cell_pore_volume_l = dx * dy * dz * conditions.porosity * 1000.0
    pressure_field_pa = np.full(shape, conditions.pressure * 1.0e5)
    flash_balance_error_mol = _apply_local_compositional_flash(
        fields,
        saturations,
        pressure_field_pa,
        conditions,
        cell_pore_volume_l,
    )
    snapshot_times = np.linspace(0.0, duration_h, n_snapshots)
    snapshots: List[Dict[str, object]] = []
    current_time = 0.0
    total_steps = 0
    recovered_H2_mol = 0.0
    recovered_H2_aqueous_mol = 0.0
    recovered_H2_gas_mol = 0.0
    effective_velocities = velocities
    cys_factor = initial.Cys_aq / (
        params.K_Cys_nit + initial.Cys_aq
    )

    for snapshot_time in snapshot_times:
        while current_time < snapshot_time - 1.0e-12:
            gas_phase_volume_l = (
                dx * dy * dz * conditions.porosity * saturations[2] * 1000.0
            )
            gas_component_amounts = np.asarray([
                np.sum(fields[name] * gas_phase_volume_l)
                for name in ("N2_g", "CO2_g", "H2_g")
            ])
            gas_amount_total = float(np.sum(gas_component_amounts))
            gas_composition = (
                gas_component_amounts / gas_amount_total
                if gas_amount_total > 0.0
                else injection_gas_composition
            )
            gas_viscosity_pa_s = gas_viscosity_model.viscosity(
                conditions.temperature,
                float(np.mean(pressure_field_pa)),
                gas_composition,
                phase="gas",
            ) * 1.0e-6
            (
                pressure_field_pa,
                phase_fluxes,
                effective_velocities,
            ) = solve_pressure_and_phase_fluxes(
                saturations,
                velocities,
                cell_size,
                conditions.porosity,
                conditions.permeability,
                conditions.pressure * 1.0e5,
                injection_gas_fraction,
                gas_viscosity_pa_s,
            )
            step_h = min(
                stable_dt,
                snapshot_time - current_time,
                flux_cfl_timestep(
                    phase_fluxes,
                    cell_size,
                    conditions.porosity,
                ),
            )
            old_volumes = saturations * (cell_pore_volume_l/1000.)
            saturations = update_saturations(
                saturations,
                phase_fluxes,
                cell_size,
                conditions.porosity,
                step_h,
            )
            water_saturation_field = saturations[0]
            oil_saturation_field = saturations[1]
            water_pore_volume_m3 = (
                dx * dy * dz * conditions.porosity * water_saturation_field
            )
            oil_pore_volume_m3 = (
                dx * dy * dz * conditions.porosity * oil_saturation_field
            )
            water_fluxes = tuple(axis_flux[0] for axis_flux in phase_fluxes)
            oil_fluxes = tuple(axis_flux[1] for axis_flux in phase_fluxes)
            gas_fluxes = tuple(axis_flux[2] for axis_flux in phase_fluxes)
            gas_pore_volume_m3 = (
                dx * dy * dz * conditions.porosity * saturations[2]
            )
            fields["N2_aq"], _ = _transport_phase_species(
                fields["N2_aq"],
                water_fluxes,
                cell_size,
                step_h,
                dispersion_m2_per_h,
                N2_injected,
                water_pore_volume_m3, old_volumes[0],
            )
            fields["H2_aq"], h2_outflow_mol_h = _transport_phase_species(
                fields["H2_aq"],
                water_fluxes,
                cell_size,
                step_h,
                dispersion_m2_per_h,
                0.0,
                water_pore_volume_m3, old_volumes[0],
            )
            recovered_H2_mol += h2_outflow_mol_h * step_h
            recovered_H2_aqueous_mol += h2_outflow_mol_h * step_h
            fields["NH4_aq"], _ = _transport_phase_species(
                fields["NH4_aq"],
                water_fluxes,
                cell_size,
                step_h,
                dispersion_m2_per_h,
                initial.NH4_aq,
                water_pore_volume_m3, old_volumes[0],
            )
            fields["CO2_aq"], _ = _transport_phase_species(
                fields["CO2_aq"],
                water_fluxes,
                cell_size,
                step_h,
                dispersion_m2_per_h,
                initial.CO2_aq,
                water_pore_volume_m3, old_volumes[0],
            )
            fields["NaCl_aq"], _ = _transport_phase_species(
                fields["NaCl_aq"],
                water_fluxes,
                cell_size,
                step_h,
                dispersion_m2_per_h,
                initial.NaCl_aq,
                water_pore_volume_m3, old_volumes[0],
            )
            fields["HC_ali"], _ = _transport_phase_species(
                fields["HC_ali"],
                oil_fluxes,
                cell_size,
                step_h,
                0.0,
                initial.HC_ali,
                oil_pore_volume_m3, old_volumes[1],
            )
            fields["HC_arom"], _ = _transport_phase_species(
                fields["HC_arom"],
                oil_fluxes,
                cell_size,
                step_h,
                0.0,
                initial.HC_arom,
                oil_pore_volume_m3, old_volumes[1],
            )
            for name, inlet_concentration in zip(
                ("N2_g", "CO2_g", "H2_g"),
                injection_gas_components,
            ):
                fields[name], gas_outflow_mol_h = _transport_phase_species(
                    fields[name],
                    gas_fluxes,
                    cell_size,
                    step_h,
                    0.0,
                    inlet_concentration,
                    gas_pore_volume_m3, old_volumes[2],
                )
                if name == "H2_g":
                    recovered_H2_mol += gas_outflow_mol_h * step_h
                    recovered_H2_gas_mol += gas_outflow_mol_h * step_h

            # Mobile water volume can change independently of retained biomass.
            for key in ('X','cum_H2'):
                fields[key] = Amounts.from_concentration(
                    fields[key],old_volumes[0]*1000.).concentration(water_pore_volume_m3*1000.)
            n2 = fields["N2_aq"]
            h2 = fields["H2_aq"]
            nh4 = fields["NH4_aq"]
            hc_ali = fields["HC_ali"]
            hc_arom = fields["HC_arom"]
            biomass = fields["X"]
            h2_pressure_atm = (
                h2 * 15.0 / 1.01325 * params.f_buoyancy_seg
            )
            mu = (
                params.mu_max
                * hc_ali / (params.K_S + hc_ali)
                * nh4 / (params.K_N_fixed + nh4)
                * n2 / (params.K_N2 + n2)
            )
            r_nit_specific = (
                params.r_nit_max
                * n2 / (params.K_N2 + n2)
                * params.K_I_H2 / (params.K_I_H2 + h2_pressure_atm)
                * params.K_I_arom / (params.K_I_arom + hc_arom)
                * cys_factor
            )
            r_n2 = np.minimum(r_nit_specific * biomass, n2 / step_h)
            r_hc_oil = np.minimum(
                params.k_ali * hc_ali * biomass,
                hc_ali / step_h,
            )
            oil_to_water = oil_saturation_field / np.maximum(
                water_saturation_field,
                1.0e-12,
            )
            r_hc = r_hc_oil * oil_to_water
            r_hc_arom = np.minimum(
                params.k_arom * hc_arom * biomass,
                hc_arom / step_h,
            )
            growth_nh4_demand = (
                mu * biomass / params.Y * (params.Y_N / 14.0)
            )
            available_nh4_rate = nh4 / step_h + 2.0 * r_n2
            growth_scale = np.minimum(
                1.0,
                np.divide(
                    available_nh4_rate,
                    growth_nh4_demand,
                    out=np.ones_like(available_nh4_rate),
                    where=growth_nh4_demand > 0.0,
                ),
            )
            mu *= growth_scale
            r_ferm_h2 = (
                r_hc * 60.052 * 1.0667 * params.Y_HC_H2
            )
            r_h2 = r_n2 + r_ferm_h2
            h2_stripping = np.minimum(0.1 * h2, h2 / step_h)

            fields["N2_aq"] = np.maximum(n2 - step_h * r_n2, 0.0)
            fields["H2_aq"] = np.maximum(
                h2 + step_h * (r_h2 - h2_stripping), 0.0
            )
            fields["NH4_aq"] = np.maximum(
                nh4 + step_h * (2.0 * r_n2 - growth_nh4_demand * growth_scale),
                0.0,
            )
            fields["HC_ali"] = np.maximum(
                hc_ali - step_h * r_hc_oil,
                0.0,
            )
            fields["HC_arom"] = np.maximum(
                hc_arom - step_h * r_hc_arom, 0.0
            )
            fields["X"] = np.maximum(
                biomass + step_h * (mu - params.b_decay) * biomass,
                0.0,
            )
            fields["cum_H2"] += step_h * r_h2
            flash_balance_error_mol = max(
                flash_balance_error_mol,
                _apply_local_compositional_flash(
                    fields,
                    saturations,
                    pressure_field_pa,
                    conditions,
                    cell_pore_volume_l,
                ),
            )
            current_time += step_h
            total_steps += 1
            if total_steps > 1_000_000:
                raise ValueError(
                    "Requested settings require more than 1,000,000 solver steps; "
                    "increase dt_h or reduce duration, velocity, dispersion, or grid resolution."
                )

        f_arom = np.divide(
            fields["HC_arom"],
            fields["HC_ali"] + fields["HC_arom"],
            out=np.full(shape, params.f_arom0),
            where=(fields["HC_ali"] + fields["HC_arom"]) > 1.0e-12,
        )
        aqueous_cell_volume_l = (
            dx
            * dy
            * dz
            * conditions.porosity
            * water_saturation_field
            * 1000.0
        )
        total_generated_mol = float(
            np.sum(fields["cum_H2"] * aqueous_cell_volume_l)
        )
        snapshots.append({
            "time_h": float(snapshot_time),
            **{name: value.tolist() for name, value in fields.items()},
            "pressure_bar": (pressure_field_pa / 1.0e5).tolist(),
            "S_w": saturations[0].tolist(),
            "S_o": saturations[1].tolist(),
            "S_g": saturations[2].tolist(),
            "f_arom": f_arom.tolist(),
            "total_H2_generated_mol": total_generated_mol,
            "recovered_H2_mol": float(recovered_H2_mol),
        })

    total_bulk_volume = dx * dy * dz * nx * ny * nz
    total_pore_volume = total_bulk_volume * conditions.porosity
    final = snapshots[-1]
    final_gas_volume_l = (
        dx * dy * dz * conditions.porosity * saturations[2] * 1000.0
    )
    final_gas_amounts = np.asarray([
        np.sum(fields[name] * final_gas_volume_l)
        for name in ("N2_g", "CO2_g", "H2_g")
    ])
    final_gas_total = float(np.sum(final_gas_amounts))
    final_gas_composition = (
        final_gas_amounts / final_gas_total
        if final_gas_total > 0.0
        else injection_gas_composition
    )
    final_mean_pressure_pa = float(np.mean(pressure_field_pa))
    final_gas_z = gas_eos.Z_factor(
        conditions.temperature,
        final_mean_pressure_pa,
        final_gas_composition,
        phase="gas",
    )
    final_gas_density = gas_eos.density(
        conditions.temperature,
        final_mean_pressure_pa,
        final_gas_composition,
        phase="gas",
    )
    return {
        "grid": {
            "shape_zyx": [nz, ny, nx],
            "lengths_m_xyz": [length_x_m, length_y_m, length_z_m],
            "cell_size_m_xyz": [dx, dy, dz],
            "x_centers_m": ((np.arange(nx) + 0.5) * dx).tolist(),
            "y_centers_m": ((np.arange(ny) + 0.5) * dy).tolist(),
            "z_centers_m": ((np.arange(nz) + 0.5) * dz).tolist(),
            "bulk_volume_m3": total_bulk_volume,
            "pore_volume_m3": total_pore_volume,
            "water_pore_volume_m3": (
                total_pore_volume * float(np.mean(saturations[0]))
            ),
        },
        "injection": {
            "N2_pressure_bar": injection_P_N2_bar,
            "dissolved_N2_boundary_mol_L": float(N2_injected),
            "boundary_scaling": injection_scaling,
            "gas_fraction": injection_gas_fraction,
            "water_fraction": 1.0 - injection_gas_fraction,
            "gas_mole_fractions": {
                name: float(value)
                for name, value in zip(
                    ("N2", "CO2", "H2"),
                    injection_gas_composition,
                )
            },
            "gas_Z_factor": float(injection_gas_z_factor),
            "darcy_velocity_m_per_h_xyz": list(velocities),
            "effective_darcy_velocity_m_per_h_xyz": list(effective_velocities),
        },
        "thermodynamics": {
            "flash": "Peng-Robinson gas fugacity / brine Henry-law equilibrium",
            "interphase_transfer": "instantaneous local equilibrium each timestep",
            "equilibrated_components": ["N2", "CO2", "H2"],
            "hydrocarbon_phase": "nonvolatile oil-phase pseudo-components",
            "max_flash_component_balance_error_mol": flash_balance_error_mol,
        },
        "snapshots": snapshots,
        "metrics": {
            "total_H2_generated_mol": final["total_H2_generated_mol"],
            "recovered_H2_mol": final["recovered_H2_mol"],
            "recovered_dissolved_H2_mol": recovered_H2_aqueous_mol,
            "recovered_gas_H2_mol": recovered_H2_gas_mol,
            "final_peak_biomass_g_L": float(np.max(fields["X"])),
            "final_mean_biomass_g_L": float(np.mean(fields["X"])),
            "final_mean_N2_aq_mol_L": float(np.mean(fields["N2_aq"])),
            "final_mean_water_saturation": float(np.mean(saturations[0])),
            "final_mean_oil_saturation": float(np.mean(saturations[1])),
            "final_mean_gas_saturation": float(np.mean(saturations[2])),
            "final_gas_mole_fractions": {
                name: float(value)
                for name, value in zip(
                    ("N2", "CO2", "H2"),
                    final_gas_composition,
                )
            },
            "final_gas_Z_factor": float(final_gas_z),
            "final_gas_density_kg_m3": float(final_gas_density),
        },
        "model_notes": [
            "Uniform Cartesian grid; pressure is solved with a pressure reference and velocity-derived balanced boundary rates.",
            "Oil/brine/gas saturations use Corey relative permeability and Brooks-Corey capillary potentials.",
            "N2/CO2/H2 are transported in gas and brine, then repartitioned by a local PR/Henry equilibrium flash with component conservation.",
            "Gas volume is EOS-responsive; oil volume adjusts while preserving oil-phase pseudo-component inventories.",
            "Henry solubility is approximate; hydrocarbon gas/oil equilibrium, water vapor, electrolyte speciation, and pressure-equation compressibility are omitted.",
            "Gravity, heterogeneous properties, and well deliverability are omitted.",
            (
                "N2 inlet is pressure-scaled from initial state when initial N2 "
                "pressure is positive; otherwise it uses the initial dissolved "
                "concentration."
            ),
            "Hydrogen recovery includes gas and aqueous x-outflow, not well deliverability.",
            "A lumped first-order sink removes dissolved H2 not otherwise recovered.",
            "Cell chemistry uses the reduced N2Bio kinetic equations without sulfur cycling.",
        ],
    }

