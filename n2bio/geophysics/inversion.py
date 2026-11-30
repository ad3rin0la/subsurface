"""Bootstrap seismic-attribute calibration for probabilistic property volumes."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from scipy import ndimage

_LOG_PROPERTIES = {
    "permeability",
    "permeability_md",
    "permx",
    "permy",
    "permz",
}
_MAX_GRID_CELLS = 100_000


def bootstrap_property_inversion(
    seismic_attribute: np.ndarray,
    well_ties: Sequence[Mapping[str, Any]],
    *,
    n_realizations: int = 50,
    random_seed: Optional[int] = None,
    thresholds: Optional[Mapping[str, float]] = None,
    correlation_length_cells: float = 1.0,
) -> Dict[str, Any]:
    """Bootstrap attribute-to-log regressions into property volumes.

    Well ties must provide a cell index ``cell_zyx`` and a ``properties``
    mapping. This is a calibrated linear attribute transform, not a
    wave-equation seismic inversion or a substitute for rock-physics analysis.
    """
    attribute = np.asarray(seismic_attribute, dtype=float)
    if attribute.ndim != 3 or not np.isfinite(attribute).all():
        raise ValueError("Seismic attribute must be a finite 3D [z, y, x] volume.")
    if attribute.size > _MAX_GRID_CELLS:
        raise ValueError("Seismic attribute volume exceeds 100,000 cells.")
    if not isinstance(n_realizations, int) or not 2 <= n_realizations <= 100:
        raise ValueError("n_realizations must be between 2 and 100.")
    if not np.isfinite(correlation_length_cells) or correlation_length_cells < 0.0:
        raise ValueError("correlation_length_cells must be finite and non-negative.")
    if len(well_ties) < 3:
        raise ValueError("At least three well ties are required for calibration.")

    tied_values: Dict[str, List[tuple]] = {}
    for tie_index, tie in enumerate(well_ties):
        index = tie.get("cell_zyx")
        if not isinstance(index, (list, tuple)) or len(index) != 3:
            raise ValueError(f"Well tie {tie_index} requires cell_zyx=[z, y, x].")
        if any(not isinstance(i, int) for i in index):
            raise ValueError(f"Well tie {tie_index} has non-integer cell indices.")
        if any(i < 0 or i >= attribute.shape[axis] for axis, i in enumerate(index)):
            raise ValueError(f"Well tie {tie_index} falls outside the seismic volume.")
        measured_properties = tie.get("properties")
        if not isinstance(measured_properties, Mapping):
            raise ValueError(f"Well tie {tie_index} requires a properties mapping.")
        attr_value = float(attribute[tuple(index)])
        for name, value in measured_properties.items():
            numeric = float(value)
            if not np.isfinite(numeric):
                raise ValueError(f"Well tie {tie_index} property '{name}' is not finite.")
            if name in _LOG_PROPERTIES and numeric <= 0.0:
                raise ValueError(
                    f"Well tie {tie_index} property '{name}' must be positive."
                )
            tied_values.setdefault(str(name), []).append((attr_value, numeric))

    if attribute.size * n_realizations * len(tied_values) > 1_000_000:
        raise ValueError(
            "Requested bootstrap output exceeds one million property samples; "
            "reduce grid size or realization count."
        )
    rng = np.random.default_rng(random_seed)
    results: Dict[str, Any] = {}
    probability_volumes: Dict[str, Any] = {}
    for name, pairs in tied_values.items():
        if len(pairs) < 3:
            raise ValueError(
                f"Property '{name}' needs at least three measured well ties."
            )
        x = np.asarray([pair[0] for pair in pairs], dtype=float)
        y = np.asarray([pair[1] for pair in pairs], dtype=float)
        if np.ptp(x) <= np.finfo(float).eps * max(1.0, float(np.max(np.abs(x)))):
            raise ValueError(
                f"Property '{name}' cannot be calibrated: tied seismic attributes "
                "have no variation."
            )
        log_space = name in _LOG_PROPERTIES
        response = np.log(y) if log_space else y
        design = np.column_stack((np.ones(x.size), x))
        coefficients, *_ = np.linalg.lstsq(design, response, rcond=None)
        residuals = response - design @ coefficients
        residual_sigma = float(
            np.sqrt(np.sum(residuals**2) / max(1, x.size - 2))
        )

        predictions = np.empty((n_realizations, *attribute.shape), dtype=float)
        for realization in range(n_realizations):
            sample = rng.integers(0, x.size, size=x.size)
            bootstrap_design = design[sample]
            bootstrap_response = response[sample]
            fitted, *_ = np.linalg.lstsq(
                bootstrap_design, bootstrap_response, rcond=None
            )
            prediction = fitted[0] + fitted[1] * attribute
            noise_sigma = residual_sigma
            if noise_sigma > 0.0:
                noise = rng.normal(size=attribute.shape)
                if correlation_length_cells > 0.0:
                    noise = ndimage.gaussian_filter(
                        noise,
                        sigma=correlation_length_cells,
                        mode="nearest",
                    )
                noise_std = float(np.std(noise))
                if noise_std > 0.0:
                    noise = (noise - float(np.mean(noise))) / noise_std
                prediction = prediction + noise_sigma * noise
            if log_space:
                prediction = np.exp(np.clip(prediction, -50.0, 50.0))
            if name.lower() in {"porosity", "phi", "phie"}:
                prediction = np.clip(prediction, 0.0, 1.0)
            predictions[realization] = prediction

        results[name] = {
            "mean": np.mean(predictions, axis=0).tolist(),
            "standard_deviation": np.std(predictions, axis=0, ddof=1).tolist(),
            "realizations": predictions.tolist(),
            "n_realizations": n_realizations,
            "tie_count": len(pairs),
            "calibration_residual_standard_deviation": residual_sigma,
        }
        if thresholds and name in thresholds:
            threshold = float(thresholds[name])
            if not np.isfinite(threshold):
                raise ValueError(f"Threshold for '{name}' must be finite.")
            probability_volumes[name] = {
                "threshold": threshold,
                "operator": ">",
                "probability": np.mean(predictions > threshold, axis=0).tolist(),
            }

    if not results:
        raise ValueError("No tied property values were supplied for calibration.")
    return {
        "grid_shape_zyx": list(attribute.shape),
        "property_volumes": results,
        "property_probability_volumes": probability_volumes,
        "method": "well-tied linear seismic-attribute bootstrap with correlated residual noise",
        "correlation_length_cells": correlation_length_cells,
        "limitations": [
            "This is not wave-equation seismic inversion.",
            "Linear attribute-property relationships require validation against independent wells.",
            "Uncertainty reflects bootstrap ties and regression residuals, not full geological uncertainty.",
        ],
    }
