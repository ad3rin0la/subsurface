"""Molecular gas/oil/brine equilibrium flash for the explicit reservoir slate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.optimize import root

from ..components import (
    COMPONENTS,
    HYDROCARBON_COMPONENT_NAMES,
    pr_binary_interaction_matrix,
)
from .eos import MixturePREOS
from .solubility import CO2Solubility, H2Solubility, N2Solubility

COMPOSITIONAL_COMPONENT_NAMES: Tuple[str, ...] = (
    "N2",
    "CO2",
    "H2",
    *HYDROCARBON_COMPONENT_NAMES,
)
_AQUEOUS_GAS_NAMES = ("N2", "CO2", "H2")
_AQUEOUS_GAS_INDICES = tuple(
    COMPOSITIONAL_COMPONENT_NAMES.index(name) for name in _AQUEOUS_GAS_NAMES
)
_SOLUBILITIES = (N2Solubility(), CO2Solubility(), H2Solubility())


@dataclass(frozen=True)
class ThreePhaseFlashResult:
    """Local component partition and phase-volume closure diagnostics."""

    gas_component_moles: np.ndarray
    oil_component_moles: np.ndarray
    aqueous_component_moles: np.ndarray
    gas_mole_fractions: np.ndarray
    oil_mole_fractions: np.ndarray
    gas_volume_l: float
    oil_volume_l: float
    aqueous_volume_l: float
    gas_saturation: float
    oil_saturation: float
    water_saturation: float
    volume_closure_error_l: float
    component_balance_error_mol: float
    iterations: int
    missing_binary_interactions: Tuple[Tuple[str, str], ...]


def _rachford_rice(z: np.ndarray, k_values: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Solve the isothermal flash vapor fraction and phase compositions."""
    km1 = k_values - 1.0
    at_liquid = float(np.dot(z, km1))
    at_vapor = float(np.dot(z, km1 / k_values))
    if at_liquid <= 0.0:
        beta = 0.0
    elif at_vapor >= 0.0:
        beta = 1.0
    else:
        low, high = 0.0, 1.0
        for _ in range(80):
            beta = 0.5 * (low + high)
            residual = float(np.sum(z * km1 / (1.0 + beta * km1)))
            if residual > 0.0:
                low = beta
            else:
                high = beta
        beta = 0.5 * (low + high)
    oil = z / (1.0 + beta * km1)
    gas = k_values * oil
    oil_sum = float(np.sum(oil))
    gas_sum = float(np.sum(gas))
    if oil_sum > 0.0:
        oil /= oil_sum
    if gas_sum > 0.0:
        gas /= gas_sum
    return beta, oil, gas


def _solve_gas_oil_equilibrium(
    z: np.ndarray,
    initial_k: np.ndarray,
    eos: MixturePREOS,
    temperature_k: float,
    pressure_pa: float,
    tolerance: float,
):
    """Solve PR fugacity equality for the local gas/oil phase split."""
    initial_beta, initial_oil, initial_gas = _rachford_rice(z, initial_k)
    if initial_beta == 0.0:
        oil_x = z
        phi_oil = eos.fugacity_coefficients(
            temperature_k, pressure_pa, oil_x, phase="liquid"
        )
        gas_x = initial_k * oil_x
        gas_x /= np.sum(gas_x)
        fugacity_bar = phi_oil * oil_x * (pressure_pa / 1.0e5)
        return initial_beta, oil_x, gas_x, initial_k, fugacity_bar
    if initial_beta == 1.0:
        gas_x = z
        phi_gas = eos.fugacity_coefficients(
            temperature_k, pressure_pa, gas_x, phase="gas"
        )
        oil_x = gas_x / initial_k
        oil_x /= np.sum(oil_x)
        fugacity_bar = phi_gas * gas_x * (pressure_pa / 1.0e5)
        return initial_beta, oil_x, gas_x, initial_k, fugacity_bar

    def residual(log_k: np.ndarray) -> np.ndarray:
        k_values = np.exp(np.clip(log_k, -27.0, 27.0))
        _, oil_x, gas_x = _rachford_rice(z, k_values)
        phi_oil = eos.fugacity_coefficients(
            temperature_k, pressure_pa, oil_x, phase="liquid"
        )
        phi_gas = eos.fugacity_coefficients(
            temperature_k, pressure_pa, gas_x, phase="gas"
        )
        return log_k - np.log(phi_oil / phi_gas)

    solved = root(
        residual,
        np.log(initial_k),
        method="hybr",
        options={"xtol": max(tolerance * 0.1, 1.0e-10), "maxfev": 300},
    )
    log_k = np.clip(solved.x, -27.0, 27.0)
    k_values = np.exp(log_k)
    beta, oil_x, gas_x = _rachford_rice(z, k_values)
    phi_gas = eos.fugacity_coefficients(
        temperature_k, pressure_pa, gas_x, phase="gas"
    )
    fugacity_bar = phi_gas * gas_x * (pressure_pa / 1.0e5)
    residual_norm = float(np.max(np.abs(residual(log_k))))
    if not solved.success and residual_norm > max(tolerance, 1.0e-7):
        raise RuntimeError(
            "PR gas/oil flash did not converge "
            f"(max log-K residual {residual_norm:.3e})."
        )
    if residual_norm > max(tolerance, 1.0e-7):
        raise RuntimeError(
            "PR gas/oil flash did not converge "
            f"(max log-K residual {residual_norm:.3e})."
        )
    return beta, oil_x, gas_x, k_values, fugacity_bar


def flash_three_phase(
    total_component_moles: np.ndarray,
    pressure_pa: float,
    temperature_k: float,
    aqueous_volume_l: float,
    pore_volume_l: float,
    nacl_mol_l: float = 0.0,
    *,
    max_iterations: int = 80,
    tolerance: float = 1.0e-7,
) -> ThreePhaseFlashResult:
    """Equilibrate explicit molecular inventories across gas, oil, and brine.

    Gas/oil equilibrium uses a Peng--Robinson EOS with available ChemSep PR
    and AGA/ISO interaction data. N2, CO2, and H2 partition into brine using
    fugacity-corrected Henry correlations. Hydrocarbon water solubility is
    neglected and therefore remains a documented limitation.

    The flash is local and isothermal. ``volume_closure_error_l`` is the
    fluid-volume mismatch against the supplied pore volume; a global reservoir
    solve must drive this to zero rather than renormalizing phase volumes.
    """
    inventory = np.asarray(total_component_moles, dtype=float)
    n_components = len(COMPOSITIONAL_COMPONENT_NAMES)
    if inventory.shape != (n_components,):
        raise ValueError(
            f"Component inventory must have shape ({n_components},)."
        )
    if (
        not np.isfinite(inventory).all()
        or np.any(inventory < 0.0)
        or not np.isfinite(pressure_pa)
        or pressure_pa <= 0.0
        or not np.isfinite(temperature_k)
        or temperature_k <= 0.0
        or not np.isfinite(aqueous_volume_l)
        or aqueous_volume_l < 0.0
        or not np.isfinite(pore_volume_l)
        or pore_volume_l <= 0.0
        or not np.isfinite(nacl_mol_l)
        or nacl_mol_l < 0.0
        or max_iterations < 1
        or tolerance <= 0.0
    ):
        raise ValueError("Invalid state supplied to three-phase flash.")

    all_components = [COMPONENTS[name] for name in COMPOSITIONAL_COMPONENT_NAMES]
    kij_all, missing_interactions = pr_binary_interaction_matrix(
        list(COMPOSITIONAL_COMPONENT_NAMES)
    )
    total = float(np.sum(inventory))
    gas_moles = np.zeros(n_components)
    oil_moles = np.zeros(n_components)
    gas_x = np.zeros(n_components)
    oil_x = np.zeros(n_components)
    gas_x_active = np.zeros(0)
    oil_x_active = np.zeros(0)
    if total > 0.0:
        active_indices = np.flatnonzero(inventory > max(total * 1.0e-14, 1.0e-30))
        active_names = [COMPOSITIONAL_COMPONENT_NAMES[i] for i in active_indices]
        components = [all_components[i] for i in active_indices]
        kij = kij_all[np.ix_(active_indices, active_indices)]
        eos = MixturePREOS(components, kij)
        active_inventory = inventory[active_indices]
        aqueous_active = np.zeros(active_indices.size)
        active_aqueous_gas = [
            active_names.index(name)
            for name in _AQUEOUS_GAS_NAMES
            if name in active_names
        ]
        aqueous_models = [
            _SOLUBILITIES[_AQUEOUS_GAS_NAMES.index(active_names[index])]
            for index in active_aqueous_gas
        ]
        # Wilson K-values provide a deterministic initial split; fugacity
        # equality updates them to the PR equilibrium.
        critical_temperatures = np.asarray([c.Tc for c in components])
        critical_pressures = np.asarray([c.Pc for c in components])
        omegas = np.asarray([c.omega for c in components])
        k_values = critical_pressures / pressure_pa * np.exp(
            5.373 * (1.0 + omegas) * (1.0 - critical_temperatures / temperature_k)
        )
        k_values = np.clip(k_values, 1.0e-12, 1.0e12)
        converged = False
        phase_error = float("inf")

        for iteration in range(1, max_iterations + 1):
            available = np.maximum(active_inventory - aqueous_active, 0.0)
            available_total = float(np.sum(available))
            if available_total <= 1.0e-30:
                gas_moles.fill(0.0)
                oil_moles.fill(0.0)
                break
            z = available / available_total
            beta, oil_x, gas_x, k_values, fugacity_bar = _solve_gas_oil_equilibrium(
                z, k_values, eos, temperature_k, pressure_pa, tolerance
            )

            dissolved = np.zeros(active_indices.size)
            pressure_bar = pressure_pa / 1.0e5
            for species_index, model in zip(active_aqueous_gas, aqueous_models):
                concentration = fugacity_bar[species_index] / model.henry_constant_brine(
                    temperature_k, nacl_mol_l
                )
                dissolved[species_index] = min(
                    active_inventory[species_index],
                    aqueous_volume_l * concentration,
                )

            dissolved_error = float(
                np.max(np.abs(dissolved - aqueous_active))
                / max(total, 1.0e-20)
            )
            if dissolved_error < tolerance:
                aqueous_active = dissolved
                converged = True
                break
            aqueous_active = 0.5 * aqueous_active + 0.5 * dissolved
        if not converged and available_total > 1.0e-30:
            raise RuntimeError("Gas/oil/brine flash did not converge.")
        available = np.maximum(active_inventory - aqueous_active, 0.0)
        available_total = float(np.sum(available))
        if available_total > 1.0e-30:
            z = available / available_total
            beta, oil_x, gas_x = _rachford_rice(z, k_values)
            gas_moles[active_indices] = available_total * beta * gas_x
            oil_moles[active_indices] = available_total * (1.0 - beta) * oil_x
        gas_x_active = gas_x
        oil_x_active = oil_x
        aqueous_moles = np.zeros(n_components)
        aqueous_moles[active_indices] = aqueous_active
        gas_x_full = np.zeros(n_components)
        oil_x_full = np.zeros(n_components)
        gas_x_full[active_indices] = gas_x
        oil_x_full[active_indices] = oil_x
        gas_x = gas_x_full
        oil_x = oil_x_full
    else:
        aqueous_moles = np.zeros(n_components)

    gas_total = float(np.sum(gas_moles))
    oil_total = float(np.sum(oil_moles))
    gas_volume_l = 0.0
    oil_volume_l = 0.0
    if gas_total > 0.0:
        gas_volume_l = (
            gas_total
            * eos.volume(temperature_k, pressure_pa, gas_x_active, phase="gas")
            * 1000.0
        )
    if oil_total > 0.0:
        oil_volume_l = (
            oil_total
            * eos.volume(temperature_k, pressure_pa, oil_x_active, phase="liquid")
            * 1000.0
        )
    total_fluid_volume_l = gas_volume_l + oil_volume_l + aqueous_volume_l
    if total_fluid_volume_l > 0.0:
        gas_saturation = gas_volume_l / total_fluid_volume_l
        oil_saturation = oil_volume_l / total_fluid_volume_l
        water_saturation = aqueous_volume_l / total_fluid_volume_l
    else:
        gas_saturation = oil_saturation = water_saturation = 0.0
    balance_error = float(
        np.max(np.abs(inventory - gas_moles - oil_moles - aqueous_moles))
    )
    return ThreePhaseFlashResult(
        gas_component_moles=gas_moles,
        oil_component_moles=oil_moles,
        aqueous_component_moles=aqueous_moles,
        gas_mole_fractions=gas_x,
        oil_mole_fractions=oil_x,
        gas_volume_l=gas_volume_l,
        oil_volume_l=oil_volume_l,
        aqueous_volume_l=aqueous_volume_l,
        gas_saturation=gas_volume_l / pore_volume_l,
        oil_saturation=oil_volume_l / pore_volume_l,
        water_saturation=aqueous_volume_l / pore_volume_l,
        volume_closure_error_l=total_fluid_volume_l - pore_volume_l,
        component_balance_error_mol=balance_error,
        iterations=iteration if total > 0.0 else 0,
        missing_binary_interactions=missing_interactions,
    )
