import numpy as np
import pytest
from fastapi.testclient import TestClient

from n2bio.geology import (
    characterize_property_ensemble,
    ingest_geoscience_files,
    parse_grdecl,
    parse_production_history_csv,
    parse_surface_csv,
)
from n2bio.geophysics import bootstrap_property_inversion
from n2bio_gui.backend.main import app


def test_surface_and_production_history_ingestion():
    surface = parse_surface_csv(
        b"x,y,z\n0,0,100\n1,0,101\n0,1,102\n",
        "top.csv",
    )
    assert surface["kind"] == "surface"
    assert surface["point_count"] == 3
    assert surface["bounds"]["z"] == [100.0, 102.0]

    history = parse_production_history_csv(
        b"date,well,oil_rate,gas_rate\n2025-01,A-1,12.5,300\n",
        "history.csv",
    )
    assert history["records"][0]["well"] == "A-1"
    assert history["records"][0]["oil_rate"] == 12.5
    assert history["rate_columns"]["gas_rate"] == "gas_rate"


def test_grdecl_corner_point_grid_and_properties():
    coord = " ".join(str(value) for value in range(36))
    zcorn = " ".join(str(value) for value in range(16))
    model = parse_grdecl(
        (
            f"DIMENS 2 1 1 /\nCOORD {coord} /\nZCORN {zcorn} /\n"
            "ACTNUM 2*1 /\nPORO 0.1 0.2 /\nPERMX 100 200 /\n"
        ).encode(),
        "model.grdecl",
    )
    assert model["dimensions_xyz"] == [2, 1, 1]
    assert model["geometry"]["format"] == "corner_point"
    assert model["geometry"]["active_cell_count"] == 2
    assert model["properties"]["poro"] == [[[0.1, 0.2]]]
    assert model["properties"]["permx"] == [[[100.0, 200.0]]]


def test_segy_import_reconstructs_regular_inline_crossline_volume(tmp_path):
    segyio = pytest.importorskip("segyio")
    spec = segyio.spec()
    spec.sorting = segyio.TraceSortingFormat.INLINE_SORTING
    spec.format = 1
    spec.samples = range(4)
    spec.ilines = [10, 20]
    spec.xlines = [100, 200]
    path = tmp_path / "small.sgy"
    with segyio.create(str(path), spec) as segy:
        trace_index = 0
        for inline in spec.ilines:
            for crossline in spec.xlines:
                segy.header[trace_index] = {
                    segyio.TraceField.INLINE_3D: inline,
                    segyio.TraceField.CROSSLINE_3D: crossline,
                }
                segy.trace[trace_index] = np.full(
                    4, trace_index + 1, dtype=np.float32
                )
                trace_index += 1
    result = ingest_geoscience_files(
        [("small.sgy", path.read_bytes())]
    )["files"][0]
    assert result["grid_shape_zyx"] == [4, 2, 2]
    assert result["amplitude_volume_zyx"][0] == [[1.0, 2.0], [3.0, 4.0]]


def test_bootstrap_attribute_property_volumes_are_reproducible():
    attribute = np.arange(27, dtype=float).reshape((3, 3, 3))
    ties = [
        {"cell_zyx": [0, 0, 0], "properties": {"porosity": 0.1}},
        {"cell_zyx": [1, 1, 1], "properties": {"porosity": 0.2}},
        {"cell_zyx": [2, 2, 2], "properties": {"porosity": 0.3}},
    ]
    first = bootstrap_property_inversion(
        attribute, ties, n_realizations=8, random_seed=4,
        thresholds={"porosity": 0.2},
    )
    second = bootstrap_property_inversion(
        attribute, ties, n_realizations=8, random_seed=4,
        thresholds={"porosity": 0.2},
    )
    volume = first["property_volumes"]["porosity"]
    assert len(volume["realizations"]) == 8
    assert np.asarray(volume["mean"]).shape == (3, 3, 3)
    assert np.asarray(first["property_probability_volumes"]["porosity"]["probability"]).shape == (3, 3, 3)
    assert volume["mean"] == second["property_volumes"]["porosity"]["mean"]


def test_property_ensemble_returns_suitability_and_connected_fractures():
    porosity = np.full((2, 2, 2), 0.15)
    permeability = np.full((2, 2, 2), 10.0)
    fracture = np.zeros((2, 2, 2))
    fracture[:, 0, 0] = 1.0
    active = np.ones((2, 2, 2))
    active[1, 1, 1] = 0.0
    result = characterize_property_ensemble(
        {
            "porosity": porosity,
            "permeability_md": permeability,
            "fracture_probability": fracture,
            "actnum": active,
        },
        uncertainty={"porosity": 0.01, "permeability_md": 1.0},
        n_realizations=6,
        random_seed=1,
        suitability_criteria={"porosity": [0.1, 0.2]},
        fracture_indicator="fracture_probability",
    )
    assert len(result["property_ensemble"]["porosity"]["realizations"]) == 6
    assert np.asarray(result["biological_suitability"]["probability"]).shape == (2, 2, 2)
    assert np.asarray(
        result["fracture_connectivity"]["probability_largest_connected_cluster"]
    ).shape == (2, 2, 2)
    assert result["biological_suitability"]["probability"][0][0][0] == 1.0
    assert result["biological_suitability"]["probability"][1][1][1] == 0.0


def test_geoscience_api_ingests_multiple_files_and_characterizes_grid():
    client = TestClient(app)
    ingestion = client.post(
        "/api/geoscience/ingest",
        files=[
            ("files", ("surface.csv", b"x,y,z\n0,0,1\n1,0,1\n0,1,1\n", "text/csv")),
            ("files", ("production.csv", b"date,oil_rate\n2025-01,10\n", "text/csv")),
        ],
    )
    assert ingestion.status_code == 200, ingestion.text
    assert ingestion.json()["file_count"] == 2

    characterize = client.post(
        "/api/geology/characterize",
        json={
            "mean_properties": {
                "porosity": np.full((2, 2, 2), 0.15).tolist(),
                "permeability_md": np.full((2, 2, 2), 10).tolist(),
                "fracture_probability": np.zeros((2, 2, 2)).tolist(),
            },
            "uncertainty": {},
            "n_realizations": 2,
            "random_seed": 12,
            "suitability_criteria": {"porosity": [0.1, 0.2]},
        },
    )
    assert characterize.status_code == 200, characterize.text
    assert characterize.json()["n_realizations"] == 2


def test_geophysics_api_returns_well_calibrated_realizations():
    attribute = np.arange(27, dtype=float).reshape((3, 3, 3))
    payload = {
        "seismic_attribute": attribute.tolist(),
        "well_ties": [
            {"cell_zyx": [0, 0, 0], "properties": {"porosity": 0.1}},
            {"cell_zyx": [1, 1, 1], "properties": {"porosity": 0.2}},
            {"cell_zyx": [2, 2, 2], "properties": {"porosity": 0.3}},
        ],
        "n_realizations": 4,
        "random_seed": 4,
        "thresholds": {"porosity": 0.2},
    }

    response = TestClient(app).post("/api/geophysics/invert", json=payload)

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["grid_shape_zyx"] == [3, 3, 3]
    assert len(result["property_volumes"]["porosity"]["realizations"]) == 4
    assert "not wave-equation" in result["limitations"][0]


def test_ingestion_rejects_malformed_grid_and_missing_well_tie_variation():
    with pytest.raises(ValueError, match="COORD"):
        parse_grdecl(b"DIMENS 1 1 1 /\nCOORD 1 2 3 /\n")
    with pytest.raises(ValueError, match="no variation"):
        bootstrap_property_inversion(
            np.ones((2, 2, 2)),
            [
                {"cell_zyx": [0, 0, 0], "properties": {"porosity": 0.1}},
                {"cell_zyx": [0, 0, 1], "properties": {"porosity": 0.2}},
                {"cell_zyx": [1, 0, 0], "properties": {"porosity": 0.3}},
            ],
            n_realizations=2,
        )
