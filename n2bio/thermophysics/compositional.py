"""Local gas/brine compositional flash for reservoir transport."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from ..components import COMPONENTS
from .eos import MixturePREOS, PengRobinsonEOS, R
from .solubility import CO2Solubility, H2Solubility, N2Solubility

_GAS_COMPONENTS = ("N2", "CO2", "H2")
_GAS_EOS = MixturePREOS([COMPONENTS[name] for name in _GAS_COMPONENTS])
_GAS_EOS_PURE = tuple(
    PengRobinsonEOS(COMPONENTS[name]) for name in _GAS_COMPONENTS
)
_BRINE_SOLUBILITY = (N2Solubility(), CO2Solubility(), H2Solubility())


@dataclass(frozen=True)
class GasBrineFlashResult:
    """Equilibrium concentrations and gas/oil saturations for one grid."""

    aqueous_mol_l: np.ndarray
    gas_mol_l: np.ndarray
    gas_saturation: np.ndarray
    oil_saturation: np.ndarray
    gas_mole_fractions: np.ndarray
    max_component_balance_error_mol: float


def _gas_fugacity_coefficients(
    temperature_k: float,
    pressure_pa: np.ndarray,
    composition: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Peng–Robinson gas Z and fugacity coefficients."""
    n_cells = pressure_pa.size
    a_i = np.asarray([eos.a_param(temperature_k) for eos in _GAS_EOS_PURE])
    b_i = np.asarray([eos.b_param for eos in _GAS_EOS_PURE])
    kij = _GAS_EOS.kij
    a_ij = np.sqrt(a_i[:, None] * a_i[None, :]) * (1.0 - kij)

    a_mix = np.sum(composition * (a_ij @ composition), axis=0)
    b_mix = b_i @ composition
    rt = R * temperature_k
    A = a_mix * pressure_pa / rt**2
    B = b_mix * pressure_pa / rt

    cubic_a = B - 1.0
    cubic_b = A - 3.0 * B**2 - 2.0 * B
    cubic_c = -(A * B - B**2 - B**3)
    p = cubic_b - cubic_a**2 / 3.0
    q = 2.0 * cubic_a**3 / 27.0 - cubic_a * cubic_b / 3.0 + cubic_c
    discriminant = (q / 2.0) ** 2 + (p / 3.0) ** 3
    one_root = (
        np.cbrt(-q / 2.0 + np.sqrt(np.maximum(discriminant, 0.0)))
        + np.cbrt(-q / 2.0 - np.sqrt(np.maximum(discriminant, 0.0)))
        - cubic_a / 3.0
    )
    three_root_angle = np.arccos(
        np.clip(
            (3.0 * q / (2.0 * p))
            * np.sqrt(np.maximum(-3.0 / p, 0.0)),
            -1.0,
            1.0,
        )
    )
    three_roots_largest = (
        2.0 * np.sqrt(np.maximum(-p / 3.0, 0.0))
        * np.cos(three_root_angle / 3.0)
        - cubic_a / 3.0
    )
    z_factor = np.where(discriminant >= 0.0, one_root, three_roots_largest)
    invalid = (~np.isfinite(z_factor)) | (z_factor <= B)
    if np.any(invalid):
        raise ValueError("Peng-Robinson gas flash produced an invalid Z factor.")

    sqrt_two = np.sqrt(2.0)
    log_term = np.log(
        (z_factor + (1.0 + sqrt_two) * B)
        / (z_factor + (1.0 - sqrt_two) * B)
    )
    cross_sum = 2.0 * (a_ij @ composition) / a_mix[None, :]
    b_ratio = b_i[:, None] / b_mix[None, :]
    ln_phi = (
        b_ratio * (z_factor[None, :] - 1.0)
        - np.log(z_factor[None, :] - B[None, :])
        - A[None, :]
        / (2.0 * sqrt_two * B[None, :])
        * (cross_sum - b_ratio)
        * log_term[None, :]
    )
    fugacity_coefficients = np.exp(ln_phi)
    if not np.isfinite(fugacity_coefficients).all():
        raise ValueError("Peng-Robinson fugacity coefficients are non-finite.")
    return z_factor, fugacity_coefficients


def flash_gas_brine(
    aqueous_concentrations_mol_l: np.ndarray,
    gas_concentrations_mol_l: np.ndarray,
    pressure_pa: np.ndarray,
    temperature_k: float,
    pore_volume_l: np.ndarray,
    water_saturation: np.ndarray,
    gas_saturation: np.ndarray,
    nacl_mol_l: np.ndarray,
    *,
    residual_oil_saturation: float = 0.01,
    max_iterations: int = 20,
) -> GasBrineFlashResult:
    """Flash N₂/CO₂/H₂ between PR gas and Henry-law brine phases.

    Component inventories are conserved cell by cell. Gas volume is solved
    from the EOS at fixed pressure; the non-water, non-gas volume remains oil.
    A residual oil volume is retained as a physical bound for this reduced
    three-phase model.
    """
    aqueous = np.asarray(aqueous_concentrations_mol_l, dtype=float)
    gas = np.asarray(gas_concentrations_mol_l, dtype=float)
    if aqueous.shape != gas.shape or aqueous.ndim < 2 or aqueous.shape[0] != 3:
        raise ValueError("Aqueous and gas fields must have shape (3, ...).")
    spatial_shape = aqueous.shape[1:]
    pressure = np.broadcast_to(np.asarray(pressure_pa, dtype=float), spatial_shape)
    pore_volume = np.broadcast_to(
        np.asarray(pore_volume_l, dtype=float), spatial_shape
    )
    water_sat = np.broadcast_to(
        np.asarray(water_saturation, dtype=float), spatial_shape
    )
    gas_sat = np.broadcast_to(
        np.asarray(gas_saturation, dtype=float), spatial_shape
    )
    salinity = np.broadcast_to(np.asarray(nacl_mol_l, dtype=float), spatial_shape)
    if (
        not np.isfinite(aqueous).all()
        or not np.isfinite(gas).all()
        or np.any(aqueous < 0.0)
        or np.any(gas < 0.0)
        or not np.isfinite(pressure).all()
        or np.any(pressure <= 0.0)
        or not np.isfinite(pore_volume).all()
        or np.any(pore_volume <= 0.0)
        or not np.isfinite(water_sat).all()
        or np.any((water_sat <= 0.0) | (water_sat >= 1.0))
        or not np.isfinite(gas_sat).all()
        or np.any(gas_sat < 0.0)
        or np.any(water_sat + gas_sat >= 1.0)
        or not np.isfinite(salinity).all()
        or np.any(salinity < 0.0)
        or not 0.0 <= residual_oil_saturation < 1.0
        or max_iterations < 1
    ):
        raise ValueError("Invalid state supplied to gas/brine flash.")

    n_cells = int(np.prod(spatial_shape))
    pressure_flat = pressure.reshape(-1)
    pore_volume_flat = pore_volume.reshape(-1)
    water_sat_flat = water_sat.reshape(-1)
    gas_sat_flat = gas_sat.reshape(-1)
    water_volume_l = pore_volume_flat * water_sat_flat
    max_gas_volume_l = pore_volume_flat * np.maximum(
        1.0 - water_sat_flat - residual_oil_saturation,
        0.0,
    )
    salinity_flat = salinity.reshape(-1)
    aqueous_flat = aqueous.reshape(3, n_cells)
    gas_flat = gas.reshape(3, n_cells)
    gas_volume_initial_l = pore_volume_flat * gas_sat_flat
    total_moles = (
        aqueous_flat * water_volume_l[None, :]
        + gas_flat * gas_volume_initial_l[None, :]
    )
    pressure_bar = pressure_flat / 1.0e5
    henry_constants = np.vstack([
        np.asarray(sol.henry_constant_brine(temperature_k, salinity_flat))
        for sol in _BRINE_SOLUBILITY
    ])
    if not np.isfinite(henry_constants).all() or np.any(henry_constants <= 0.0):
        raise ValueError("Brine Henry constants must be finite and positive.")

    total_moles_sum = np.sum(total_moles, axis=0)
    composition = np.divide(
        gas_flat,
        np.sum(gas_flat, axis=0, keepdims=True),
        out=np.zeros_like(gas_flat),
        where=np.sum(gas_flat, axis=0, keepdims=True) > 0.0,
    )
    no_initial_gas = np.sum(composition, axis=0) == 0.0
    composition[:, no_initial_gas] = np.divide(
        total_moles[:, no_initial_gas],
        total_moles_sum[no_initial_gas][None, :],
        out=np.zeros_like(total_moles[:, no_initial_gas]),
        where=total_moles_sum[no_initial_gas][None, :] > 0.0,
    )
    no_components = total_moles_sum <= 1.0e-30
    composition[0, no_components] = 1.0

    def partition(
        gas_molar_density: np.ndarray,
        fugacity_coefficients: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        dissolved_capacity = (
            water_volume_l[None, :]
            * fugacity_coefficients
            * pressure_bar[None, :]
            / henry_constants
        )
        dissolved_capacity = np.maximum(dissolved_capacity, 1.0e-300)
        def saturation_residual(gas_volume_l: np.ndarray) -> np.ndarray:
            return np.sum(
                total_moles
                / (
                    gas_molar_density[None, :] * gas_volume_l[None, :]
                    + dissolved_capacity
                ),
                axis=0,
            ) - 1.0

        residual_at_zero = saturation_residual(np.zeros(n_cells))
        gas_present = (residual_at_zero > 1.0e-12) & ~no_components
        residual_at_max = saturation_residual(max_gas_volume_l)
        overfilled = gas_present & (residual_at_max > 1.0e-8)
        if np.any(overfilled):
            raise ValueError(
                "Local gas inventory exceeds the EOS pore-volume capacity while "
                "retaining residual oil saturation."
            )
        low = np.zeros(n_cells)
        high = max_gas_volume_l.copy()
        for _ in range(40):
            midpoint = 0.5 * (low + high)
            above_bubble = saturation_residual(midpoint) > 0.0
            low = np.where(gas_present & above_bubble, midpoint, low)
            high = np.where(gas_present & ~above_bubble, midpoint, high)
        gas_volume_l = np.where(gas_present, 0.5 * (low + high), 0.0)
        equilibrium_composition = np.divide(
            total_moles,
            gas_molar_density[None, :] * gas_volume_l[None, :]
            + dissolved_capacity,
            out=np.zeros_like(total_moles),
            where=(
                gas_molar_density[None, :] * gas_volume_l[None, :]
                + dissolved_capacity
            ) > 0.0,
        )
        equilibrium_composition[:, ~gas_present] = 0.0
        return gas_volume_l, equilibrium_composition, gas_present

    gas_volume_l = np.zeros(n_cells)
    gas_present = np.zeros(n_cells, dtype=bool)
    converged = False
    for _ in range(max_iterations):
        z_factor, phi = _gas_fugacity_coefficients(
            temperature_k,
            pressure_flat,
            composition,
        )
        gas_molar_density = pressure_flat / (
            z_factor * R * temperature_k * 1000.0
        )
        gas_volume_l, next_composition, gas_present = partition(
            gas_molar_density,
            phi,
        )
        if not np.any(gas_present):
            converged = True
            break
        composition_change = np.max(
            np.abs(next_composition[:, gas_present] - composition[:, gas_present])
        )
        composition[:, gas_present] = next_composition[:, gas_present]
        if composition_change < 1.0e-9:
            converged = True
            break
    if not converged:
        raise RuntimeError(
            "Peng-Robinson gas/brine flash failed to converge in "
            f"{max_iterations} iterations."
        )

    z_factor, phi = _gas_fugacity_coefficients(
        temperature_k,
        pressure_flat,
        composition,
    )
    gas_molar_density = pressure_flat / (z_factor * R * temperature_k * 1000.0)
    gas_volume_l, equilibrium_composition, gas_present = partition(
        gas_molar_density,
        phi,
    )
    if np.any(gas_present):
        composition_change = np.max(
            np.abs(
                equilibrium_composition[:, gas_present]
                - composition[:, gas_present]
            )
        )
        if composition_change > 1.0e-7:
            raise RuntimeError(
                "Peng-Robinson gas/brine flash composition did not converge."
            )
        composition[:, gas_present] = equilibrium_composition[:, gas_present]
        z_factor, phi = _gas_fugacity_coefficients(
            temperature_k,
            pressure_flat,
            composition,
        )
        gas_molar_density = pressure_flat / (
            z_factor * R * temperature_k * 1000.0
        )
        gas_volume_l, equilibrium_composition, gas_present = partition(
            gas_molar_density,
            phi,
        )

    aq_equilibrium_concentration = np.divide(
        equilibrium_composition * phi * pressure_bar[None, :],
        henry_constants,
        out=np.zeros_like(total_moles),
        where=henry_constants > 0.0,
    )
    gas_equilibrium_concentration = (
        equilibrium_composition * gas_molar_density[None, :]
    )
    no_gas = ~gas_present
    aq_equilibrium_concentration[:, no_gas] = np.divide(
        total_moles[:, no_gas],
        water_volume_l[None, no_gas],
        out=np.zeros_like(total_moles[:, no_gas]),
        where=water_volume_l[None, no_gas] > 0.0,
    )
    gas_equilibrium_concentration[:, no_gas] = 0.0
    equilibrium_composition[:, no_gas] = 0.0
    gas_saturation = gas_volume_l / pore_volume_flat
    oil_saturation = 1.0 - water_sat_flat - gas_saturation

    reconstructed_moles = (
        aq_equilibrium_concentration * water_volume_l[None, :]
        + gas_equilibrium_concentration * gas_volume_l[None, :]
    )
    mass_balance_error = float(np.max(np.abs(reconstructed_moles - total_moles)))
    balance_scale = max(1.0, float(np.max(total_moles)))
    if mass_balance_error > 1.0e-8 * balance_scale:
        raise RuntimeError(
            "Local EOS flash failed component conservation "
            f"(maximum error {mass_balance_error:.3e} mol)."
        )
    return GasBrineFlashResult(
        aqueous_mol_l=aq_equilibrium_concentration.reshape(aqueous.shape),
        gas_mol_l=gas_equilibrium_concentration.reshape(gas.shape),
        gas_saturation=gas_saturation.reshape(spatial_shape),
        oil_saturation=oil_saturation.reshape(spatial_shape),
        gas_mole_fractions=equilibrium_composition.reshape(aqueous.shape),
        max_component_balance_error_mol=mass_balance_error,
    )
