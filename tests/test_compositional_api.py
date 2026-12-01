import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from n2bio.components import HYDROCARBON_COMPONENT_NAMES
from n2bio.thermophysics.three_phase import COMPOSITIONAL_COMPONENT_NAMES
from n2bio.thermophysics.three_phase import flash_three_phase
from n2bio_gui.backend import main


def _grid(value=1.0):
    return [[[value, value], [value, value]], [[value, value], [value, value]]]


def _request(**overrides):
    values = {
        "nx": 2,
        "ny": 2,
        "nz": 2,
        "component_moles": {
            **{name: _grid(0.0) for name in HYDROCARBON_COMPONENT_NAMES},
            "methane": _grid(0.2),
            "N2": _grid(0.1),
        },
        "water_volume_l": _grid(0.7),
        "component_well_rates_mol_h": {"H2": _grid(0.01)},
    }
    values.update(overrides)
    return main.Compositional3DRequest(**values)


def test_compositional_api_expands_explicit_species_to_solver_order(monkeypatch):
    captured = {}

    def fake_solver(component_moles, water_volume_l, **kwargs):
        captured["component_moles"] = component_moles
        captured["water_volume_l"] = water_volume_l
        captured["kwargs"] = kwargs
        return {"ok": True}

    monkeypatch.setattr(main, "simulate_compositional_reservoir_3d", fake_solver)

    result = main.run_compositional_3d(
        _request(
            porosity_volume=_grid(0.12),
            permeability_volume_mD=_grid(25.0),
        )
    )

    assert result == {"ok": True}
    components = captured["component_moles"]
    assert components.shape == (len(COMPOSITIONAL_COMPONENT_NAMES), 2, 2, 2)
    assert components[COMPOSITIONAL_COMPONENT_NAMES.index("methane"), 0, 0, 0] == 0.2
    assert components[COMPOSITIONAL_COMPONENT_NAMES.index("N2"), 0, 0, 0] == 0.1
    assert captured["kwargs"]["component_well_rates_mol_h"][
        COMPOSITIONAL_COMPONENT_NAMES.index("H2"), 0, 0, 0
    ] == 0.01
    assert captured["kwargs"]["permeability_m2"] == pytest.approx(50 * 9.869233e-16)
    assert captured["kwargs"]["porosity"][0, 0, 0] == pytest.approx(0.12)
    assert captured["kwargs"]["permeability_m2"][0, 0, 0] == pytest.approx(
        25 * 9.869233e-16
    )


def test_compositional_api_rejects_bad_grid_shape_and_unknown_components():
    with pytest.raises(HTTPException) as bad_shape:
        main.run_compositional_3d(_request(water_volume_l=[[[0.7]]]))
    assert bad_shape.value.status_code == 422
    assert "shape" in bad_shape.value.detail

    with pytest.raises(HTTPException) as unknown_component:
        main.run_compositional_3d(
            _request(
                component_moles={
                    **{name: _grid(0.0) for name in HYDROCARBON_COMPONENT_NAMES},
                    "HC_ali": _grid(0.2),
                }
            )
        )
    assert unknown_component.value.status_code == 422
    assert "HC_ali" in unknown_component.value.detail

    with pytest.raises(HTTPException) as missing_component:
        main.run_compositional_3d(
            _request(
                component_moles={
                    name: _grid(0.0)
                    for name in HYDROCARBON_COMPONENT_NAMES[:-1]
                }
            )
        )
    assert missing_component.value.status_code == 422
    assert "p-xylene" in missing_component.value.detail


def test_compositional_api_runs_solver_and_returns_json():
    amounts = {
        "N2": 0.1,
        "CO2": 0.02,
        "H2": 0.01,
        "methane": 0.2,
        "n-butane": 0.3,
    }
    inventory = [amounts.get(name, 0.0) for name in COMPOSITIONAL_COMPONENT_NAMES]
    flash = flash_three_phase(
        inventory,
        150.0e5,
        358.15,
        0.7,
        1.0,
        0.5,
    )
    porosity = (0.7 + flash.gas_volume_l + flash.oil_volume_l) / 1000.0
    payload = {
        "nx": 2,
        "ny": 2,
        "nz": 2,
        "length_x_m": 2.0,
        "length_y_m": 2.0,
        "length_z_m": 2.0,
        "porosity": porosity,
        "initial_pressure_bar": 150.0,
        "temperature_C": 85.0,
        "salinity_mol_L": 0.5,
        "duration_h": 1.0,
        "dt_h": 1.0,
        "component_moles": {
            **{name: _grid(0.0) for name in HYDROCARBON_COMPONENT_NAMES},
            **{name: _grid(amount) for name, amount in amounts.items()},
        },
        "water_volume_l": _grid(0.7),
        "n_snapshots": 2,
    }

    response = TestClient(main.app).post("/api/compositional/run", json=payload)

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["grid"]["shape_zyx"] == [2, 2, 2]
    assert result["component_names"] == list(COMPOSITIONAL_COMPONENT_NAMES)
    assert len(result["snapshots"]) == 2
