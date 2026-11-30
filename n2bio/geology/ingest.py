"""Import common well, seismic, surface, grid, and production data formats."""

from __future__ import annotations

import csv
import io
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

_MAX_UPLOAD_BYTES = 50 * 1024 * 1024
_MAX_GRID_CELLS = 100_000
_GRDECL_ARRAYS = {
    "ACTNUM", "PORO", "PERMX", "PERMY", "PERMZ", "SWAT", "SGAS",
    "SOIL", "NTG", "SATNUM", "ROCKNUM",
}


def _as_text(content: bytes, filename: str) -> str:
    if len(content) > _MAX_UPLOAD_BYTES:
        raise ValueError(f"{filename} exceeds the 50 MiB upload limit.")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{filename} is not valid UTF-8 text.") from exc


def _read_numeric_csv(
    content: bytes,
    filename: str,
) -> Tuple[List[str], List[Dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(_as_text(content, filename)))
    if not reader.fieldnames:
        raise ValueError(f"{filename} is empty or has no CSV header.")
    rows = [dict(row) for row in reader]
    return list(reader.fieldnames), rows


def _normal_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def parse_surface_csv(content: bytes, filename: str = "surface.csv") -> Dict[str, Any]:
    """Read an XYZ surface table and return points and a regular-grid summary."""
    headers, rows = _read_numeric_csv(content, filename)
    aliases = {_normal_name(header): header for header in headers}
    x_key = next((aliases[k] for k in ("x", "x_m", "easting") if k in aliases), None)
    y_key = next((aliases[k] for k in ("y", "y_m", "northing") if k in aliases), None)
    z_key = next((aliases[k] for k in ("z", "z_m", "depth", "tvd") if k in aliases), None)
    if not (x_key and y_key and z_key):
        raise ValueError("Surface CSV requires x, y, and z/depth columns.")
    points = []
    for row_number, row in enumerate(rows, start=2):
        try:
            point = [float(row[key]) for key in (x_key, y_key, z_key)]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{filename} row {row_number} has invalid XYZ values.") from exc
        if not np.isfinite(point).all():
            raise ValueError(f"{filename} row {row_number} has non-finite XYZ values.")
        points.append(point)
    if len(points) < 3:
        raise ValueError("A geological surface requires at least three XYZ points.")
    array = np.asarray(points, dtype=float)
    return {
        "kind": "surface",
        "filename": filename,
        "columns": {"x": x_key, "y": y_key, "z": z_key},
        "point_count": len(points),
        "bounds": {
            "x": [float(array[:, 0].min()), float(array[:, 0].max())],
            "y": [float(array[:, 1].min()), float(array[:, 1].max())],
            "z": [float(array[:, 2].min()), float(array[:, 2].max())],
        },
        "points_xyz": array.tolist(),
    }


def parse_production_history_csv(
    content: bytes,
    filename: str = "production.csv",
) -> Dict[str, Any]:
    """Read well production history without changing source rate units."""
    headers, rows = _read_numeric_csv(content, filename)
    aliases = {_normal_name(header): header for header in headers}
    time_key = next(
        (aliases[k] for k in ("date", "datetime", "time", "period") if k in aliases),
        None,
    )
    if time_key is None:
        raise ValueError("Production history requires a date, datetime, time, or period column.")
    well_key = next(
        (aliases[k] for k in ("well", "well_name", "well_id") if k in aliases),
        None,
    )
    rate_aliases = {
        "oil_rate": ("oil_rate", "qo", "oil", "oil_production"),
        "gas_rate": ("gas_rate", "qg", "gas", "gas_production"),
        "water_rate": ("water_rate", "qw", "water", "water_production"),
    }
    rates = {
        canonical: next((aliases[k] for k in candidates if k in aliases), None)
        for canonical, candidates in rate_aliases.items()
    }
    if not any(rates.values()):
        raise ValueError("Production history requires at least one oil, gas, or water rate column.")
    parsed_rows = []
    for row_number, row in enumerate(rows, start=2):
        record: Dict[str, Any] = {
            "time": (row.get(time_key) or "").strip(),
            "well": (row.get(well_key) or "").strip() if well_key else None,
        }
        if not record["time"]:
            raise ValueError(f"{filename} row {row_number} has an empty time value.")
        for canonical, source_key in rates.items():
            if source_key is None:
                continue
            value = (row.get(source_key) or "").strip()
            try:
                parsed = float(value)
            except ValueError as exc:
                raise ValueError(
                    f"{filename} row {row_number} has an invalid {canonical}."
                ) from exc
            if not np.isfinite(parsed):
                raise ValueError(f"{filename} row {row_number} has non-finite rates.")
            record[canonical] = parsed
        parsed_rows.append(record)
    return {
        "kind": "production_history",
        "filename": filename,
        "row_count": len(parsed_rows),
        "records": parsed_rows,
        "rate_columns": {key: value for key, value in rates.items() if value is not None},
    }


def _expand_grdecl_values(text: str, keyword: str) -> List[float]:
    match = re.search(
        rf"(?is)(?:^|\s){re.escape(keyword)}\s+(.*?)/",
        text,
    )
    if not match:
        return []
    values: List[float] = []
    for token in match.group(1).split():
        repeat = re.fullmatch(r"(\d+)\*(.*)", token)
        if repeat:
            count, raw = int(repeat.group(1)), repeat.group(2)
            if count > _MAX_GRID_CELLS * 8:
                raise ValueError(f"{keyword} repeat count exceeds the supported limit.")
            if not raw:
                raise ValueError(
                    f"{keyword} contains a default-valued repeat; specify values explicitly."
                )
        else:
            count, raw = 1, token
        try:
            number = float(raw.replace("D", "E").replace("d", "e"))
        except ValueError as exc:
            raise ValueError(f"Invalid numeric value in GRDECL {keyword}: {raw}") from exc
        values.extend([number] * count)
    return values


def parse_grdecl(content: bytes, filename: str = "grid.grdecl") -> Dict[str, Any]:
    """Parse common corner-point GRDECL geometry and cell-property arrays."""
    text = _as_text(content, filename)
    text = re.sub(r"--[^\n]*", " ", text)
    dims_values = _expand_grdecl_values(text, "DIMENS")
    if len(dims_values) < 3:
        raise ValueError("GRDECL must contain DIMENS with nx, ny, nz.")
    if any(not value.is_integer() for value in dims_values[:3]):
        raise ValueError("GRDECL DIMENS values must be integers.")
    nx, ny, nz = (int(value) for value in dims_values[:3])
    n_cells = nx * ny * nz
    if min(nx, ny, nz) < 1 or n_cells > _MAX_GRID_CELLS:
        raise ValueError(f"GRDECL grid has unsupported dimensions {nx}x{ny}x{nz}.")

    arrays: Dict[str, List[float]] = {}
    for keyword in ("COORD", "ZCORN", *_GRDECL_ARRAYS):
        values = _expand_grdecl_values(text, keyword)
        if values:
            arrays[keyword] = values
    properties: Dict[str, Any] = {}
    for keyword in _GRDECL_ARRAYS:
        values = arrays.get(keyword)
        if values is None:
            continue
        if len(values) != n_cells:
            raise ValueError(
                f"GRDECL {keyword} has {len(values)} values; expected {n_cells}."
            )
        if not np.isfinite(values).all():
            raise ValueError(f"GRDECL {keyword} contains non-finite values.")
        properties[keyword.lower()] = np.asarray(values, dtype=float).reshape(
            (nz, ny, nx)
        ).tolist()

    geometry: Dict[str, Any] = {"format": "corner_point"}
    expected_coord = 6 * (nx + 1) * (ny + 1)
    expected_zcorn = 8 * n_cells
    if "COORD" in arrays:
        if len(arrays["COORD"]) != expected_coord:
            raise ValueError(
                f"GRDECL COORD has {len(arrays['COORD'])} values; "
                f"expected {expected_coord} for DIMENS."
            )
        geometry["coord"] = arrays["COORD"]
    if "ZCORN" in arrays:
        if len(arrays["ZCORN"]) != expected_zcorn:
            raise ValueError(
                f"GRDECL ZCORN has {len(arrays['ZCORN'])} values; "
                f"expected {expected_zcorn} for DIMENS."
            )
        geometry["zcorn"] = arrays["ZCORN"]
    if not {"coord", "zcorn"}.issubset(geometry):
        geometry["format"] = "corner_point_incomplete"
    if "actnum" in properties:
        geometry["active_cell_count"] = int(np.sum(np.asarray(properties["actnum"]) > 0))
    else:
        geometry["active_cell_count"] = n_cells
    return {
        "kind": "corner_point_grid",
        "filename": filename,
        "dimensions_xyz": [nx, ny, nz],
        "shape_zyx": [nz, ny, nx],
        "cell_count": n_cells,
        "geometry": geometry,
        "properties": properties,
        "property_names": sorted(properties),
        "coordinate_units": "as supplied by GRDECL; not inferred",
    }


def _parse_las_curves(content: bytes, filename: str) -> Dict[str, Any]:
    text = _as_text(content, filename)
    section = ""
    curves: List[str] = []
    rows: List[List[float]] = []
    null_value = -9999.25
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("~"):
            section = stripped[1:2].upper()
        elif section == "C":
            match = re.match(r"([A-Z0-9_]+)\s*\.", stripped, re.IGNORECASE)
            if match:
                curves.append(match.group(1).upper())
        elif section == "A":
            try:
                rows.append([float(token) for token in stripped.split()])
            except ValueError as exc:
                raise ValueError(f"{filename} contains a non-numeric LAS data row.") from exc
    if not curves or not rows:
        raise ValueError(f"{filename} must contain LAS ~C curves and ~A data.")
    width = max(len(row) for row in rows)
    matrix = np.full((len(rows), width), np.nan, dtype=float)
    for index, row in enumerate(rows):
        matrix[index, :len(row)] = row
    matrix[matrix == null_value] = np.nan
    names = curves[:matrix.shape[1]]
    data = {
        name: [None if not np.isfinite(value) else float(value) for value in matrix[:, i]]
        for i, name in enumerate(names)
    }
    return {
        "kind": "well_log",
        "filename": filename,
        "curve_names": names,
        "row_count": len(rows),
        "depth_curve": names[0],
        "curves": data,
        "units": "LAS curve units retained in source; not normalized",
    }


def _parse_segy(content: bytes, filename: str) -> Dict[str, Any]:
    try:
        import segyio
    except ImportError as exc:
        raise ImportError(
            "SEG-Y import requires the optional geoscience dependencies; "
            "install with `pip install -e '.[geoscience]'`."
        ) from exc
    with tempfile.NamedTemporaryFile(suffix=Path(filename).suffix or ".sgy") as temp:
        temp.write(content)
        temp.flush()
        try:
            with segyio.open(temp.name, "r", ignore_geometry=True) as segy:
                traces = np.asarray(segy.trace.raw[:], dtype=np.float32)
                if traces.size > _MAX_GRID_CELLS:
                    raise ValueError(
                        "SEG-Y exceeds the 100,000-sample API import limit; "
                        "prepare a spatial subset before upload."
                    )
                sample_axis = np.asarray(segy.samples, dtype=float)
                inlines = np.asarray(
                    segy.attributes(segyio.TraceField.INLINE_3D)[:], dtype=int
                )
                crosslines = np.asarray(
                    segy.attributes(segyio.TraceField.CROSSLINE_3D)[:], dtype=int
                )
        except Exception as exc:
            if isinstance(exc, ValueError):
                raise
            raise ValueError(f"Could not read SEG-Y '{filename}': {exc}") from exc
    result = {
        "kind": "seismic_volume",
        "filename": filename,
        "trace_count": int(traces.shape[0]),
        "sample_count": int(traces.shape[1]),
        "sample_axis": sample_axis.tolist(),
        "trace_shape": list(traces.shape),
        "inline_numbers": inlines.tolist(),
        "crossline_numbers": crosslines.tolist(),
        "attribute_definition": "raw SEG-Y amplitudes; no inversion performed",
    }
    inline_values = np.unique(inlines)
    crossline_values = np.unique(crosslines)
    if (
        inline_values.size * crossline_values.size == traces.shape[0]
        and len(set(zip(inlines.tolist(), crosslines.tolist()))) == traces.shape[0]
    ):
        volume = np.empty(
            (traces.shape[1], inline_values.size, crossline_values.size),
            dtype=np.float32,
        )
        inline_index = {value: index for index, value in enumerate(inline_values)}
        crossline_index = {value: index for index, value in enumerate(crossline_values)}
        for trace_index, (inline, crossline) in enumerate(zip(inlines, crosslines)):
            volume[:, inline_index[inline], crossline_index[crossline]] = traces[trace_index]
        result["grid_shape_zyx"] = list(volume.shape)
        result["inline_axis"] = inline_values.tolist()
        result["crossline_axis"] = crossline_values.tolist()
        result["amplitude_volume_zyx"] = volume.tolist()
    else:
        result["grid_shape_zyx"] = None
        result["trace_amplitude"] = traces.tolist()
        result["notes"] = [
            "Trace headers do not define a complete regular inline/crossline grid."
        ]
    return result


def _parse_tabular_well_log(content: bytes, filename: str) -> Dict[str, Any]:
    headers, rows = _read_numeric_csv(content, filename)
    raw: Dict[str, List[Any]] = {name: [] for name in headers}
    for row_number, row in enumerate(rows, start=2):
        for name in headers:
            value = (row.get(name) or "").strip()
            try:
                numeric = float(value)
            except ValueError:
                raw[name].append(value or None)
                continue
            raw[name].append(float(numeric) if np.isfinite(numeric) else None)
    return {
        "kind": "well_log",
        "filename": filename,
        "curve_names": headers,
        "row_count": len(rows),
        "curves": raw,
    }


def ingest_geoscience_files(
    files: Iterable[Tuple[str, bytes]],
) -> Dict[str, Any]:
    """Dispatch uploaded files to LAS, SEG-Y, surface, GRDECL, or history readers."""
    if not files:
        raise ValueError("At least one geoscience file is required.")
    imported = []
    for filename, content in files:
        suffix = Path(filename).suffix.lower()
        if suffix == ".las":
            parsed = _parse_las_curves(content, filename)
        elif suffix in (".sgy", ".segy"):
            parsed = _parse_segy(content, filename)
        elif suffix in (".grdecl", ".inc", ".data"):
            parsed = parse_grdecl(content, filename)
        elif suffix in (".csv", ".txt"):
            headers, _ = _read_numeric_csv(content, filename)
            normalized = {_normal_name(header) for header in headers}
            if normalized.intersection({"date", "datetime", "time", "period"}) and normalized.intersection(
                {"oil_rate", "qo", "oil", "gas_rate", "qg", "gas", "water_rate", "qw", "water"}
            ):
                parsed = parse_production_history_csv(content, filename)
            elif normalized.intersection({"x", "x_m", "easting"}) and normalized.intersection(
                {"y", "y_m", "northing"}
            ) and normalized.intersection({"z", "z_m", "depth", "tvd"}):
                parsed = parse_surface_csv(content, filename)
            else:
                parsed = _parse_tabular_well_log(content, filename)
        else:
            raise ValueError(
                f"Unsupported geoscience format '{suffix}' for '{filename}'. "
                "Supported: LAS, SEG-Y, CSV/XYZ, and GRDECL."
            )
        imported.append(parsed)
    return {
        "files": imported,
        "file_count": len(imported),
        "input_formats": sorted({entry["kind"] for entry in imported}),
        "notes": [
            "Imported well measurements are not automatically spatially interpolated.",
            "SEG-Y amplitudes are not seismic impedance or lithology without calibration.",
            "GRDECL geometry and properties retain source units.",
        ],
    }
