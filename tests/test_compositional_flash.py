import numpy as np
import pytest

from n2bio.components import COMPONENTS
from n2bio.thermophysics.compositional import (
    _gas_fugacity_coefficients,
    flash_gas_brine,
)
from n2bio.thermophysics.eos import MixturePREOS
from n2bio.thermophysics.solubility import (
    CO2Solubility,
    H2Solubility,
    N2Solubility,
    dissolved_N2,
)


def test_vectorized_peng_robinson_matches_scalar_mixture_eos():
    temperature = 358.15
    pressures = np.asarray((80.0e5, 150.0e5))
    compositions = np.asarray(((0.2, 0.7), (0.7, 0.2), (0.1, 0.1)))
    z_values, phi_values = _gas_fugacity_coefficients(
        temperature,
        pressures,
        compositions,
    )
    eos = MixturePREOS([COMPONENTS[name] for name in ("N2", "CO2", "H2")])

    for cell, pressure in enumerate(pressures):
        composition = compositions[:, cell]
        assert z_values[cell] == pytest.approx(
            eos.Z_factor(temperature, pressure, composition, phase="gas"),
            rel=1e-12,
        )
        assert phi_values[:, cell] == pytest.approx(
            eos.fugacity_coefficients(
                temperature,
                pressure,
                composition,
                phase="gas",
            ),
            rel=1e-12,
        )


def test_gas_brine_flash_conserves_components_and_equalizes_fugacity():
    temperature = 358.15
    pressure_pa = 150.0e5
    pressure_bar = pressure_pa / 1.0e5
    initial_composition = np.asarray((0.7, 0.2, 0.1))
    z_factor, _ = _gas_fugacity_coefficients(
        temperature,
        np.asarray((pressure_pa,)),
        initial_composition[:, None],
    )
    gas_density_mol_l = pressure_pa / (z_factor[0] * 8.314 * temperature * 1000.0)
    aqueous = np.asarray((0.01, 0.005, 0.002)).reshape(3, 1, 1, 1)
    gas = (initial_composition * gas_density_mol_l * 1.0).reshape(3, 1, 1, 1)
    pore_volume_l = np.ones((1, 1, 1))
    water_saturation = np.full((1, 1, 1), 0.7)
    gas_saturation = np.full((1, 1, 1), 0.05)
    salinity = np.full((1, 1, 1), 0.5)
    initial_totals = (
        aqueous * pore_volume_l[None, ...] * water_saturation[None, ...]
        + gas * pore_volume_l[None, ...] * gas_saturation[None, ...]
    )

    result = flash_gas_brine(
        aqueous,
        gas,
        np.full((1, 1, 1), pressure_pa),
        temperature,
        pore_volume_l,
        water_saturation,
        gas_saturation,
        salinity,
    )

    final_totals = (
        result.aqueous_mol_l
        * pore_volume_l[None, ...]
        * water_saturation[None, ...]
        + result.gas_mol_l
        * pore_volume_l[None, ...]
        * result.gas_saturation[None, ...]
    )
    assert result.max_component_balance_error_mol < 1e-12
    assert final_totals == pytest.approx(initial_totals, rel=1e-9, abs=1e-12)
    assert result.gas_saturation.item() > 0.0
    assert result.oil_saturation.item() >= 0.05

    gas_composition = result.gas_mole_fractions[:, 0, 0, 0]
    _, phi = _gas_fugacity_coefficients(
        temperature,
        np.asarray((pressure_pa,)),
        gas_composition[:, None],
    )
    henry = np.asarray([
        sol.henry_constant_brine(temperature, 0.5)
        for sol in (N2Solubility(), CO2Solubility(), H2Solubility())
    ])
    equilibrium_aqueous = gas_composition * phi[:, 0] * pressure_bar / henry
    assert result.aqueous_mol_l[:, 0, 0, 0] == pytest.approx(
        equilibrium_aqueous,
        rel=1e-7,
    )


def test_undersaturated_components_flash_entirely_into_brine():
    aqueous = np.full((3, 2, 1, 1), 1.0e-8)
    gas = np.zeros_like(aqueous)
    water = np.full((2, 1, 1), 0.7)
    result = flash_gas_brine(
        aqueous,
        gas,
        np.full((2, 1, 1), 150.0e5),
        358.15,
        np.ones((2, 1, 1)),
        water,
        np.zeros_like(water),
        np.full_like(water, 0.5),
    )

    assert np.all(result.gas_saturation == 0.0)
    assert np.all(result.gas_mol_l == 0.0)
    assert result.aqueous_mol_l == pytest.approx(aqueous)


def test_supersaturated_brine_nucleates_a_gas_phase_conservatively():
    aqueous = np.full((3, 1, 1, 1), 0.2)
    result = flash_gas_brine(
        aqueous,
        np.zeros_like(aqueous),
        np.full((1, 1, 1), 150.0e5),
        358.15,
        np.ones((1, 1, 1)),
        np.full((1, 1, 1), 0.7),
        np.zeros((1, 1, 1)),
        np.full((1, 1, 1), 0.5),
    )
    initial_moles = aqueous * 0.7
    final_moles = (
        result.aqueous_mol_l * 0.7
        + result.gas_mol_l * result.gas_saturation[None, ...]
    )

    assert result.gas_saturation.item() > 0.0
    assert final_moles == pytest.approx(initial_moles, rel=1e-8, abs=1e-12)


def test_nitrogen_henry_model_matches_reference_solubility_range():
    cases = (
        (298.15, 1.0, 0.0, 6.5e-4),
        (323.15, 1.0, 0.0, 5.5e-4),
        (353.15, 10.0, 0.0, 5.0e-3),
        (353.15, 10.0, 0.5, 4.6e-3),
        (373.15, 100.0, 0.5, 4.0e-2),
    )
    for temperature, pressure, salinity, expected in cases:
        assert dissolved_N2(
            temperature,
            pressure,
            salinity,
        ) == pytest.approx(expected, rel=0.1)


@pytest.mark.parametrize(
    ("model", "reference_solubility", "temperature_coefficient"),
    (
        (CO2Solubility(), 3.4e-2, 2300.0),
        (H2Solubility(), 7.8e-4, 530.0),
    ),
)
def test_co2_h2_henry_parameters_match_sander_2023(
    model,
    reference_solubility,
    temperature_coefficient,
):
    reference_temperature = 298.15
    assert 1.0 / model.henry_constant_molar(reference_temperature) == pytest.approx(
        reference_solubility,
        rel=1e-12,
    )
    expected_solubility = reference_solubility * np.exp(
        temperature_coefficient
        * (1.0 / 323.15 - 1.0 / reference_temperature)
    )
    actual_solubility = 1.0 / model.henry_constant_molar(323.15)
    assert actual_solubility == pytest.approx(expected_solubility, rel=1e-12)
