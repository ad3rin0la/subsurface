"""Stochastic 3D property, connectivity, and biological screening volumes."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

_MAX_GRID_CELLS = 16_384


def _property_volume(
    value: Any,
    shape: Tuple[int, int, int],
    name: str,
) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full(shape, float(array))
    if array.shape != shape:
        raise ValueError(f"Property '{name}' must have shape {shape}.")
    if not np.isfinite(array).all():
        raise ValueError(f"Property '{name}' contains non-finite values.")
    return array


def _draw_realization(
    name: str,
    mean: np.ndarray,
    standard_deviation: np.ndarray,
    rng: np.random.Generator,
    correlation_length_cells: float,
) -> np.ndarray:
    if np.any(standard_deviation < 0.0):
        raise ValueError(f"Uncertainty for '{name}' must be non-negative.")
    if correlation_length_cells > 0.0:
        noise = ndimage.gaussian_filter(
            rng.normal(size=mean.shape),
            sigma=correlation_length_cells,
            mode="nearest",
        )
        noise_std = float(np.std(noise))
        if noise_std > 0.0:
            noise = (noise - float(np.mean(noise))) / noise_std
    else:
        noise = rng.normal(size=mean.shape)
    normalized_name = name.lower()
    if normalized_name in {"permeability", "permeability_md", "permx", "permy", "permz"}:
        if np.any(mean <= 0.0):
            raise ValueError(f"Mean permeability '{name}' must be positive.")
        relative_variance = (standard_deviation / mean) ** 2
        log_sigma = np.sqrt(np.log1p(relative_variance))
        log_mean = np.log(mean) - 0.5 * log_sigma**2
        return np.exp(log_mean + log_sigma * noise)
    realization = mean + standard_deviation * noise
    if normalized_name in {"porosity", "phi", "phie", "swat", "sw", "sgas", "soil"}:
        realization = np.clip(realization, 0.0, 1.0)
    return realization


def characterize_property_ensemble(
    mean_properties: Mapping[str, Any],
    *,
    uncertainty: Optional[Mapping[str, Any]] = None,
    n_realizations: int = 20,
    random_seed: Optional[int] = None,
    suitability_criteria: Optional[Mapping[str, Sequence[float]]] = None,
    fracture_indicator: str = "fracture_probability",
    fracture_threshold: float = 0.5,
    correlation_length_cells: float = 1.0,
) -> Dict[str, Any]:
    """Generate bounded geological realizations and probability maps.

    Suitability is the fraction of realizations satisfying caller-supplied
    property windows. It is a screening probability, not a calibrated
    microbial viability probability. Fracture connectivity is estimated from
    the largest 6-neighbour connected component of a thresholded indicator,
    or the high-permeability tail when no fracture indicator is supplied.
    """
    if not mean_properties:
        raise ValueError("At least one mean property volume is required.")
    if not isinstance(n_realizations, int) or not 2 <= n_realizations <= 50:
        raise ValueError("n_realizations must be between 2 and 50.")
    if (
        not np.isfinite(fracture_threshold)
        or not np.isfinite(correlation_length_cells)
        or correlation_length_cells < 0.0
    ):
        raise ValueError(
            "fracture threshold must be finite and correlation length non-negative."
        )
    first = np.asarray(next(iter(mean_properties.values())), dtype=float)
    if first.ndim != 3:
        raise ValueError("Property volumes must be 3D arrays ordered [z, y, x].")
    shape = first.shape
    n_cells = int(np.prod(shape))
    if n_cells > _MAX_GRID_CELLS:
        raise ValueError("Characterization grid exceeds 16,384 cells.")
    means = {
        name: _property_volume(value, shape, name)
        for name, value in mean_properties.items()
    }
    if n_cells * n_realizations * len(means) > 1_000_000:
        raise ValueError(
            "Requested ensemble output exceeds one million property samples; "
            "reduce grid size, property count, or realization count."
        )
    uncertainties = uncertainty or {}
    stds = {
        name: _property_volume(uncertainties.get(name, 0.0), shape, f"{name} uncertainty")
        for name in means
    }
    active_mask = np.ones(shape, dtype=bool)
    if "actnum" in means:
        if not np.isin(means["actnum"], (0.0, 1.0)).all():
            raise ValueError("ACTNUM must contain only 0 or 1 values.")
        if np.any(stds["actnum"] != 0.0):
            raise ValueError("ACTNUM is a mask and cannot have stochastic uncertainty.")
        active_mask = means["actnum"] > 0.0
    criteria = suitability_criteria or {}
    if not criteria:
        raise ValueError("At least one explicit suitability criterion is required.")
    normalized_criteria: Dict[str, Tuple[float, float]] = {}
    for name, bounds in criteria.items():
        if name not in means:
            raise ValueError(f"Suitability property '{name}' has no mean volume.")
        if len(bounds) != 2:
            raise ValueError(f"Suitability criterion '{name}' must be [minimum, maximum].")
        low, high = float(bounds[0]), float(bounds[1])
        if not np.isfinite([low, high]).all() or low > high:
            raise ValueError(f"Suitability bounds for '{name}' are invalid.")
        normalized_criteria[name] = (low, high)

    rng = np.random.default_rng(random_seed)
    realizations = {name: [] for name in means}
    suitability_count = np.zeros(shape, dtype=np.int32)
    connectivity_count = np.zeros(shape, dtype=np.int32)
    connectivity_fraction = []
    structure = ndimage.generate_binary_structure(3, 1)

    for _ in range(n_realizations):
        realization = {
            name: _draw_realization(
                name,
                means[name],
                stds[name],
                rng,
                correlation_length_cells,
            )
            for name in means
        }
        for name, volume in realization.items():
            realizations[name].append(volume)
        suitable = active_mask.copy()
        for name, (low, high) in normalized_criteria.items():
            suitable &= (realization[name] >= low) & (realization[name] <= high)
        suitability_count += suitable

        if fracture_indicator in realization:
            fracture_cells = realization[fracture_indicator] >= fracture_threshold
        elif "permeability_md" in realization:
            fracture_cells = realization["permeability_md"] >= np.quantile(
                realization["permeability_md"], 0.9
            )
        elif "permeability" in realization:
            fracture_cells = realization["permeability"] >= np.quantile(
                realization["permeability"], 0.9
            )
        elif "permx" in realization:
            fracture_cells = realization["permx"] >= np.quantile(
                realization["permx"], 0.9
            )
        else:
            raise ValueError(
                "Provide a fracture indicator or permeability volume to estimate connectivity."
            )
        fracture_cells &= active_mask
        labels, component_count = ndimage.label(fracture_cells, structure=structure)
        if component_count:
            counts = np.bincount(labels.ravel())
            counts[0] = 0
            largest_label = int(np.argmax(counts))
            largest_cluster = labels == largest_label
            connectivity_count += largest_cluster
            connectivity_fraction.append(
                float(np.sum(largest_cluster) / max(1, np.sum(fracture_cells)))
            )
        else:
            connectivity_fraction.append(0.0)

    ensemble: Dict[str, Any] = {}
    for name, samples in realizations.items():
        stack = np.asarray(samples)
        ensemble[name] = {
            "mean": np.mean(stack, axis=0).tolist(),
            "standard_deviation": np.std(stack, axis=0, ddof=1).tolist(),
            "realizations": stack.tolist(),
        }
    return {
        "grid_shape_zyx": list(shape),
        "n_realizations": n_realizations,
        "seed": random_seed,
        "correlation_length_cells": correlation_length_cells,
        "property_ensemble": ensemble,
        "biological_suitability": {
            "probability": (suitability_count / n_realizations).tolist(),
            "criteria": {
                name: [bounds[0], bounds[1]]
                for name, bounds in normalized_criteria.items()
            },
            "interpretation": (
                "Fraction of geological realizations inside user-defined "
                "screening windows; not a calibrated microbial viability probability."
            ),
        },
        "fracture_connectivity": {
            "probability_largest_connected_cluster": (
                connectivity_count / n_realizations
            ).tolist(),
            "mean_largest_cluster_fraction": float(np.mean(connectivity_fraction)),
            "method": (
                "six-neighbour connected components of a thresholded fracture "
                "indicator; otherwise top-decile permeability proxy"
            ),
            "indicator": fracture_indicator if fracture_indicator in means else None,
            "threshold": fracture_threshold if fracture_indicator in means else None,
        },
        "limitations": [
            "Uncertainty uses an isotropic Gaussian correlation proxy, not a variogram-conditioned geological model.",
            "Suitability windows require laboratory or field viability calibration.",
            "Connectivity is a thresholded grid proxy, not a discrete-fracture network model.",
        ],
    }
