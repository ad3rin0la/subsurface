import numpy as np
import pytest

from n2bio.thermophysics.three_phase import (
    COMPOSITIONAL_COMPONENT_NAMES,
    flash_three_phase,
)


def test_three_phase_pr_flash_conserves_each_component_and_closes_partitions():
    inventory = np.zeros(len(COMPOSITIONAL_COMPONENT_NAMES))
    for name, amount in {
        "N2": 0.1,
        "CO2": 0.02,
        "H2": 0.01,
        "methane": 0.2,
        "n-butane": 0.3,
        "toluene": 0.1,
    }.items():
        inventory[COMPOSITIONAL_COMPONENT_NAMES.index(name)] = amount

    result = flash_three_phase(
        inventory,
        pressure_pa=150.0e5,
        temperature_k=358.15,
        aqueous_volume_l=0.7,
        pore_volume_l=1.0,
        nacl_mol_l=0.5,
    )

    assert result.component_balance_error_mol < 1e-10
    assert (
        result.gas_component_moles
        + result.oil_component_moles
        + result.aqueous_component_moles
    ) == pytest.approx(inventory, rel=1e-8, abs=1e-12)
    assert result.gas_volume_l > 0.0
    assert result.oil_volume_l > 0.0
    assert result.aqueous_volume_l == pytest.approx(0.7)
    assert np.isfinite(result.volume_closure_error_l)
    assert result.missing_binary_interactions


def test_three_phase_flash_rejects_mismatched_component_vector():
    with pytest.raises(ValueError, match="shape"):
        flash_three_phase(np.ones(3), 150.0e5, 358.15, 0.7, 1.0)


def test_three_phase_flash_allows_gas_phase_appearance_and_oil_disappearance():
    inventory = np.zeros(len(COMPOSITIONAL_COMPONENT_NAMES))
    for name, amount in {"N2": 0.1, "H2": 0.02, "methane": 0.8}.items():
        inventory[COMPOSITIONAL_COMPONENT_NAMES.index(name)] = amount

    result = flash_three_phase(
        inventory,
        pressure_pa=10.0e5,
        temperature_k=358.15,
        aqueous_volume_l=0.1,
        pore_volume_l=1.0,
        nacl_mol_l=0.1,
    )

    assert result.gas_volume_l > 0.0
    assert result.oil_volume_l == 0.0
    assert result.component_balance_error_mol < 1e-10
