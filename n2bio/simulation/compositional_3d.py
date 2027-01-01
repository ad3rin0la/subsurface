"""Fully implicit 3D compositional gas/oil/brine reservoir simulation."""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from ..components import pr_binary_interaction_matrix
from ..thermophysics.three_phase import (
    COMPOSITIONAL_COMPONENT_NAMES,
    ThreePhaseFlashResult,
    flash_three_phase,
)


def _grid_edges(shape: Tuple[int, int, int]):
    ids = np.arange(np.prod(shape)).reshape(shape)
    return (
        (ids[:, :, :-1].ravel(), ids[:, :, 1:].ravel(), 0),
        (ids[:, :-1, :].ravel(), ids[:, 1:, :].ravel(), 1),
        (ids[:-1, :, :].ravel(), ids[1:, :, :].ravel(), 2),
    )


def _jacobian_pattern(shape: Tuple[int, int, int], n_variables: int):
    n_cells = int(np.prod(shape))
    block_size = n_variables
    pattern = lil_matrix((n_cells * block_size, n_cells * block_size), dtype=np.int8)
    neighbors = [set((cell,)) for cell in range(n_cells)]
    for left, right, _ in _grid_edges(shape):
        for a, b in zip(left, right):
            neighbors[a].add(b)
            neighbors[b].add(a)
    for cell, adjacent in enumerate(neighbors):
        row_slice = slice(cell * block_size, (cell + 1) * block_size)
        for neighbor in adjacent:
            col_slice = slice(
                neighbor * block_size,
                (neighbor + 1) * block_size,
            )
            pattern[row_slice, col_slice] = 1
    return pattern.tocsr()


def _phase_state(
    component_moles: np.ndarray,
    pressure_pa: np.ndarray,
    water_volume_l: np.ndarray,
    pore_volume_l: np.ndarray,
    temperature_k: float,
    salinity_mol_l: float,
) -> Tuple[list[ThreePhaseFlashResult], np.ndarray]:
    n_components = len(COMPOSITIONAL_COMPONENT_NAMES)
    n_cells = pressure_pa.size
    flashes = []
    for cell in range(n_cells):
        flashes.append(
            flash_three_phase(
                component_moles[:, cell],
                float(pressure_pa[cell]),
                temperature_k,
                float(water_volume_l[cell]),
                float(pore_volume_l[cell]),
                salinity_mol_l,
            )
        )
    phases = np.zeros((3, n_cells))
    for cell, flash in enumerate(flashes):
        phases[:, cell] = (
            flash.water_saturation,
            flash.oil_saturation,
            flash.gas_saturation,
        )
    return flashes, phases


def simulate_compositional_reservoir_3d(
    initial_component_moles: np.ndarray,
    initial_water_volume_l: np.ndarray,
    *,
    nx: int,
    ny: int,
    nz: int,
    length_x_m: float,
    length_y_m: float,
    length_z_m: float,
    porosity: Union[float, np.ndarray],
    permeability_m2: Union[float, np.ndarray],
    initial_pressure_bar: float,
    temperature_k: float,
    salinity_mol_l: float,
    duration_h: float,
    dt_h: float,
    component_well_rates_mol_h: Optional[np.ndarray] = None,
    water_well_rates_l_h: Optional[np.ndarray] = None,
    water_viscosity_pa_s: float = 5.0e-4,
    oil_viscosity_pa_s: float = 5.0e-3,
    gas_viscosity_pa_s: float = 1.0e-5,
    rock_compressibility_pa_inv: float = 0.0,
    max_nonlinear_evaluations: int = 80,
    max_timestep_retries: int = 8,
    n_snapshots: int = 2,
    backend: str = "fully_implicit",
    volume_well_rates_m3_h: Optional[np.ndarray] = None,
    eos_max_relative_volume_error: float = 0.05,
    snapshot_mode: str = "full",
    reaction_rates=None,
    implicit_tolerance: float = 1e-9,
    adaptive_hypervoxels: bool = False,
    recursive_pressure: bool = False,
    community_fba=None,
) -> Dict[str, object]:
    """Advance a compositional reservoir with fully implicit component balances.

    Primary unknowns per cell are pressure, total moles of each molecular
    component, and water-phase volume. Every nonlinear residual evaluation
    performs a local PR gas/oil plus Henry-brine flash. Component fluxes use
    phase-specific upwinding, Corey relative permeabilities, and capillary
    phase potentials. The nonlinear solve uses sparse finite-difference
    Jacobian structure and backward Euler time discretization.

    The current well interface supplies explicit component and water rates
    (positive for injection, negative for production); all external faces are
    closed. With backend="implicit_reactive", reaction_rates is a pure
    callable (end_time_h, moles, pressure_Pa, water_L, phase_moles) returning
    signed mol/h shaped (components, flattened cells). Phase moles have axes
    (component, water/oil/gas, cell). Each nonlinear iterate reevaluates
    the source. The caller is responsible for chemical stoichiometry.
    This backend uses a pressure correction and checks the original coupled
    equations at convergence. No full component Jacobian is constructed.
    """
    reactive = backend == "implicit_reactive"
    if backend not in ("fully_implicit", "eos_split", "implicit_reactive"):
        raise ValueError("invalid compositional backend")
    if not reactive and (adaptive_hypervoxels or recursive_pressure or community_fba is not None):
        raise ValueError("coupling options require implicit_reactive")
    if reaction_rates is not None and not reactive:
        raise ValueError("reaction_rates requires implicit_reactive")
    if reactive:
        from ..scaling.implicit import solve, pressure_update
        if volume_well_rates_m3_h is not None or snapshot_mode != "full":
            raise ValueError("implicit_reactive requires component/water rates and full snapshots")
        if not np.isfinite(implicit_tolerance) or not 0 < implicit_tolerance < 1:
            raise ValueError("invalid implicit tolerance")
        if not isinstance(max_nonlinear_evaluations,int):
            raise ValueError("integer iteration budget required")
    if backend == "eos_split":
        # The large-grid backend executes the SAME native PR/Henry flash but
        # operator-splits it from pressure and conservative transport. Explicit
        # opt-in prevents a silent downgrade of the fully implicit equations.
        from ..scaling.eos import ReflashingCompositionalTransport

        shape = (nz, ny, nx)
        if any(not isinstance(dim, int) or dim < 1 for dim in shape):
            raise ValueError("Grid dimensions must be positive integers")
        if not np.isfinite(duration_h) or duration_h <= 0 or dt_h <= 0:
            raise ValueError("duration_h and dt_h must be positive")
        if n_snapshots < 2 or max_timestep_retries < 0:
            raise ValueError("invalid snapshot count or timestep retries")
        if snapshot_mode not in ("full", "totals"):
            raise ValueError("snapshot_mode must be 'full' or 'totals'")
        n_cells = nx * ny * nz
        ncomp = len(COMPOSITIONAL_COMPONENT_NAMES)
        initial = np.asarray(initial_component_moles, float)
        water = np.asarray(initial_water_volume_l, float)
        if initial.shape != (ncomp, *shape) or water.shape != shape:
            raise ValueError("component moles or water volume grid shape invalid")
        inventory = initial.reshape((ncomp, n_cells)).copy()
        q = (np.zeros(n_cells) if volume_well_rates_m3_h is None else
             np.asarray(volume_well_rates_m3_h, float).reshape(-1))
        injection = (np.zeros_like(inventory)
                     if component_well_rates_mol_h is None else
                     np.asarray(component_well_rates_mol_h, float).reshape(inventory.shape))
        water_inj = (np.zeros(n_cells) if water_well_rates_l_h is None else
                     np.asarray(water_well_rates_l_h, float).reshape(-1))
        if (q.shape != (n_cells,) or water_inj.shape != (n_cells,)
            or np.any(~np.isfinite(q)) or np.any(~np.isfinite(water_inj))
            or np.any(water_inj < 0) or np.any(~np.isfinite(injection))
            or np.any(injection < 0)):
            raise ValueError("eos_split only accepts nonnegative chemical/water"
                             " injection; production follows phase-specific wells")
        if np.any(injection > 0) and volume_well_rates_m3_h is None:
            raise ValueError("eos_split component injection requires "
                             "volume_well_rates_m3_h")
        if (rock_compressibility_pa_inv <= 0 and
            (np.any(q) or np.any(injection) or np.any(water_inj))):
            raise ValueError("eos_split wells require an explicitly specified "
                             "positive rock_compressibility_pa_inv; storage "
                             "cannot be inferred from incomplete EOS coupling")
        # For a closed, uniform no-flow benchmark, a positive storage floor
        # regularizes pressure without changing constant-state dynamics.
        pressure_storage = (rock_compressibility_pa_inv
                            if rock_compressibility_pa_inv > 0 else 1e-12)
        pressure = np.full(n_cells, initial_pressure_bar * 1e5)
        engine = ReflashingCompositionalTransport(
            shape, (length_z_m/nz, length_y_m/ny, length_x_m/nx),
            porosity, permeability_m2, inventory, pressure, water,
            temperature_k, salinity_mol_l,
            rock_compressibility_pa_inv=pressure_storage,
            max_relative_volume_error=eos_max_relative_volume_error,
            viscosities_pa_s=(water_viscosity_pa_s, oil_viscosity_pa_s,
                              gas_viscosity_pa_s))
        initial_totals = inventory.sum(axis=1)
        recovered = np.zeros(ncomp)
        net_injected = np.zeros(ncomp)
        rejected = 0
        eos_calls = engine.eos_diagnostics.unique_flashes
        volume_error = engine.eos_diagnostics.maximum_relative_volume_error
        maximum_balance = 0.
        h2_idx = COMPOSITIONAL_COMPONENT_NAMES.index("H2")

        def take_snapshot(t):
            data = dict(time_h=float(t),
                        recovered_H2_mol=float(recovered[h2_idx]))
            if snapshot_mode == "full":
                data.update(
                    pressure_bar=(pressure/1e5).reshape(shape).tolist(),
                    water_volume_l=engine.aqueous_volume_l.reshape(shape).tolist(),
                    S_w=engine.sat[0].reshape(shape).tolist(),
                    S_o=engine.sat[1].reshape(shape).tolist(),
                    S_g=engine.sat[2].reshape(shape).tolist(),
                    component_moles=inventory.reshape((ncomp, *shape)).tolist())
            else:
                data["component_total_moles"] = inventory.sum(axis=1).tolist()
                data["mean_pressure_bar"] = float(pressure.mean()/1e5)
            return data

        snapshots = [take_snapshot(0.)]
        clock = 0.
        for target in np.linspace(0., duration_h, n_snapshots)[1:]:
            while clock < target-1e-12:
                step = min(dt_h, target-clock)
                for retry in range(max_timestep_retries+1):
                    try:
                        next_mol, next_pressure, produced, diag = engine.advance(
                            inventory, pressure, step,
                            volume_sources_m3_h=q,
                            injection_mol_h=injection,
                            water_injection_l_h=water_inj)
                        break
                    except (RuntimeError, ValueError):
                        if retry == max_timestep_retries:
                            raise
                        rejected += 1
                        step *= 0.5
                inventory, pressure = next_mol, next_pressure
                recovered += produced
                net_injected += injection.sum(axis=1)*step
                eos_calls += diag["eos_unique_flashes"]
                volume_error = max(volume_error,
                                   diag["eos_max_relative_volume_error"])
                maximum_balance = max(maximum_balance, diag["max_abs_balance_mol"])
                clock += step
            snapshots.append(take_snapshot(target))
        residual = inventory.sum(axis=1)+recovered-initial_totals-net_injected
        return dict(
            grid={"shape_zyx": list(shape)},
            component_names=list(COMPOSITIONAL_COMPONENT_NAMES),
            snapshots=snapshots,
            metrics=dict(
                initial_component_moles=initial_totals.tolist(),
                final_component_moles=inventory.sum(axis=1).tolist(),
                recovered_component_moles=recovered.tolist(),
                net_component_well_moles=(net_injected-recovered).tolist(),
                max_abs_component_balance_mol=float(np.max(np.abs(residual))),
                max_step_balance_mol=maximum_balance,
                max_relative_volume_closure=volume_error,
                native_eos_flash_calls=eos_calls,
                rejected_timestep_attempts=rejected,
                pressure_storage_pa_inv=pressure_storage),
            thermodynamics=dict(
                eos="native Peng-Robinson gas/oil, fugacity Henry brine",
                coupling="Dynamic EOS each macrostep; operator split, "
                         "not fully implicit, with explicit volume-closure checks",
                aqueous_hydrocarbon_solubility="not modeled",
                electrolyte_activities="NaCl-equivalent approximation only"))
    shape = (nz, ny, nx)
    if any(not isinstance(value, int) or value < 2 for value in (nx, ny, nz)):
        raise ValueError("A 3D reservoir requires nx, ny, nz >= 2.")
    n_cells = nx * ny * nz
    n_components = len(COMPOSITIONAL_COMPONENT_NAMES)
    if n_cells > 64 and not reactive:
        raise ValueError(
            "The legacy fully implicit EOS solver is limited to 64 cells; "
            "select backend='implicit_reactive' for coupled pressure correction or "
            "select backend=\'eos_split\' for native re-equilibrated large-grid "
            "transport (not a fully implicit equivalent)."
        )
    component_moles = np.asarray(initial_component_moles, dtype=float)
    water_volume_l = np.asarray(initial_water_volume_l, dtype=float)
    if component_moles.shape != (n_components, *shape):
        raise ValueError(
            f"Initial component moles must have shape ({n_components}, {nz}, {ny}, {nx})."
        )
    if water_volume_l.shape != shape:
        raise ValueError(f"Initial water volume must have shape {shape}.")
    if (
        not np.isfinite(component_moles).all()
        or np.any(component_moles < 0.0)
        or not np.isfinite(water_volume_l).all()
        or np.any(water_volume_l <= 0.0)
    ):
        raise ValueError("Initial component inventories and water volumes must be finite and non-negative.")
    scalar_values = (
        length_x_m,
        length_y_m,
        length_z_m,
        initial_pressure_bar,
        temperature_k,
        duration_h,
        dt_h,
        water_viscosity_pa_s,
        oil_viscosity_pa_s,
        gas_viscosity_pa_s,
        max_nonlinear_evaluations,
    )
    if any(not np.isfinite(value) or value <= 0.0 for value in scalar_values):
        raise ValueError("Grid, rock, fluid, and timestep inputs must be finite and positive.")
    try:
        porosity_field = np.broadcast_to(
            np.asarray(porosity, dtype=float), shape
        ).copy()
        permeability_field = np.broadcast_to(
            np.asarray(permeability_m2, dtype=float), shape
        ).copy()
    except ValueError as exc:
        raise ValueError(
            f"Porosity and permeability must be scalars or match grid shape {shape}."
        ) from exc
    if (
        not np.isfinite(porosity_field).all()
        or np.any(porosity_field <= 0.0)
        or np.any(porosity_field > 1.0)
        or not np.isfinite(permeability_field).all()
        or np.any(permeability_field <= 0.0)
    ):
        raise ValueError(
            "Porosity must be finite in (0, 1] and permeability finite and positive."
        )
    if not np.isfinite(salinity_mol_l) or salinity_mol_l < 0.0:
        raise ValueError("Salinity must be finite and non-negative.")
    if (
        not np.isfinite(rock_compressibility_pa_inv)
        or rock_compressibility_pa_inv < 0.0
    ):
        raise ValueError("Rock compressibility must be finite and non-negative.")
    if not isinstance(n_snapshots, int) or n_snapshots < 2 or n_snapshots > 20:
        raise ValueError("n_snapshots must be between 2 and 20.")
    if not isinstance(max_timestep_retries, int) or max_timestep_retries < 0:
        raise ValueError("max_timestep_retries must be a non-negative integer.")

    if component_well_rates_mol_h is None:
        component_rates = np.zeros_like(component_moles)
    else:
        component_rates = np.asarray(component_well_rates_mol_h, dtype=float)
        if component_rates.shape != component_moles.shape or not np.isfinite(component_rates).all():
            raise ValueError("Component well rates must be finite and match the component grid.")
    if water_well_rates_l_h is None:
        water_rates = np.zeros(shape)
    else:
        water_rates = np.asarray(water_well_rates_l_h, dtype=float)
        if water_rates.shape != shape or not np.isfinite(water_rates).all():
            raise ValueError("Water well rates must be finite and match the grid.")

    dx, dy, dz = length_x_m / nx, length_y_m / ny, length_z_m / nz
    cell_bulk_l = dx * dy * dz * 1000.0
    pore_volume_l = (cell_bulk_l * porosity_field).reshape(n_cells)
    permeability_flat = permeability_field.reshape(n_cells)
    component_moles = component_moles.reshape(n_components, n_cells)
    initial_components = component_moles.copy()
    initial_water_volume_l = water_volume_l.reshape(n_cells)
    water_volume_l = initial_water_volume_l.copy()
    component_rates = component_rates.reshape(n_components, n_cells)
    water_rates = water_rates.reshape(n_cells)
    pressure_reference_pa = initial_pressure_bar * 1.0e5
    pressure_pa = np.full(n_cells, pressure_reference_pa)
    edges = _grid_edges(shape)
    cell_sizes = (dx, dy, dz)
    face_areas = (dy * dz, dx * dz, dx * dy)
    capillary_entry_pa = 1.0e4 * np.sqrt(50.0e-15 / permeability_flat)
    n_primary = n_components + 2
    component_scale = np.maximum(
        np.max(initial_components, axis=1),
        np.max(np.abs(component_rates), axis=1) * dt_h,
    )
    component_scale = np.maximum(component_scale, 1.0e-12)
    hierarchy = None
    community = community_fba.bind(shape) if community_fba is not None else None
    if recursive_pressure:
        from ..scaling.recursive import RecursivePressure
        hierarchy = RecursivePressure(shape)
    if adaptive_hypervoxels:
        from ..scaling.adaptive import partition
    visits = dict(cells=0,regions=0,flashes=0)
    jacobian_pattern = None if reactive else _jacobian_pattern(shape, n_primary)
    reaction_total = np.zeros(n_components)
    peak_closure = peak_residual = 0.
    accepted_steps = 0
    gross_phase_l = np.zeros(3)
    gross_component_mol = np.zeros(n_components)
    if reactive:
        # A newly produced component may start at zero.
        component_scale = np.maximum(component_scale,
                                     initial_components.sum(axis=0).max()*1e-4)

    def flash_all(
        trial_pressure: np.ndarray,
        trial_components: np.ndarray,
        trial_water: np.ndarray,
    ):
        effective_pore_volume = pore_volume_l * (
            1.0 + rock_compressibility_pa_inv
            * (trial_pressure - pressure_reference_pa)
        )
        if np.any(effective_pore_volume <= 0.0):
            raise ValueError("Pressure trial produced non-positive pore volume.")
        if reactive:
            # No rounding. Every distinct trial state receives a native flash.
            states = np.column_stack((trial_pressure,trial_water,effective_pore_volume,
                                      trial_components.T))
            visits["cells"] += len(states)
            if adaptive_hypervoxels:
                reps,expand = np.unique(partition(shape,states.T),return_inverse=True)
                states = states[reps]
            visits["regions"] += len(states)
            unique,ids = np.unique(states,axis=0,return_inverse=True)
            visits["flashes"] += len(unique)
            if adaptive_hypervoxels:
                ids = ids.ravel()[expand.ravel()]
            flashes,sat = _phase_state(unique[:,3:].T,unique[:,0],unique[:,1],
                                       unique[:,2],temperature_k,salinity_mol_l)
            ids = ids.ravel()
            return ([flashes[i] for i in ids],sat[:,ids]),effective_pore_volume
        return _phase_state(
            trial_components,
            trial_pressure,
            trial_water,
            effective_pore_volume,
            temperature_k,
            salinity_mol_l,
        ), effective_pore_volume

    def residual_for_step(
        trial: np.ndarray,
        previous_components: np.ndarray,
        previous_water: np.ndarray,
        step_h: float,
    ) -> np.ndarray:
        trial = trial.reshape(n_cells, n_primary).T
        trial_pressure = trial[0] * pressure_reference_pa
        trial_components = trial[1:1 + n_components] * component_scale[:, None]
        trial_water = trial[-1] * pore_volume_l
        (flashes, phase_saturations), effective_pore_volume = flash_all(
            trial_pressure, trial_components, trial_water
        )
        phase_moles = np.asarray([
            (flash.aqueous_component_moles, flash.oil_component_moles,
             flash.gas_component_moles)
            for flash in flashes
        ]).transpose(2, 1, 0)
        phase_volumes_l = np.asarray([
            (flash.aqueous_volume_l, flash.oil_volume_l, flash.gas_volume_l)
            for flash in flashes
        ]).T
        kr = np.clip(phase_saturations, 0.0, 1.0)
        kr[0] = kr[0] ** 3
        kr[1:] = kr[1:] ** 2
        viscosities = np.asarray(
            (water_viscosity_pa_s, oil_viscosity_pa_s, gas_viscosity_pa_s)
        )
        mobilities = kr / viscosities[:, None]
        capillary = np.zeros((3, n_cells))
        water_eff = np.clip(phase_saturations[0], 1.0e-6, 1.0)
        gas_eff = np.clip(phase_saturations[2], 1.0e-6, 1.0)
        capillary[0] = -np.minimum(
            capillary_entry_pa * water_eff ** -0.5, 1.0e7
        )
        capillary[2] = np.minimum(
            capillary_entry_pa * gas_eff ** -0.5, 1.0e7
        )
        total_component_outflow = np.zeros_like(trial_components)
        water_outflow_l_h = np.zeros(n_cells)
        faces = []
        phase_l_h = np.zeros(3)
        crossing_mol_h = np.zeros(n_components)
        for left, right, axis in edges:
            left_mob = mobilities[:, left]
            right_mob = mobilities[:, right]
            face_mob = np.divide(
                2.0 * left_mob * right_mob,
                left_mob + right_mob,
                out=np.zeros_like(left_mob),
                where=(left_mob + right_mob) > 0.0,
            )
            permeability_face = np.divide(
                2.0 * permeability_flat[left] * permeability_flat[right],
                permeability_flat[left] + permeability_flat[right],
                out=np.zeros_like(permeability_flat[left]),
                where=(permeability_flat[left] + permeability_flat[right]) > 0.0,
            )
            trans = (
                permeability_face
                * face_areas[axis]
                / cell_sizes[axis]
                * face_mob
                * 3600.0
            )
            if reactive:
                faces.append((left,right,1000.*trans.sum(axis=0)))
            potentials = trial_pressure[None, :] + capillary
            phase_rates = -trans * (
                potentials[:, right] - potentials[:, left]
            )
            if reactive:
                phase_l_h += 1000.*abs(phase_rates).sum(axis=1)
            for phase in range(3):
                q = phase_rates[phase]
                left_volume = np.maximum(phase_volumes_l[phase, left], 1.0e-30)
                right_volume = np.maximum(phase_volumes_l[phase, right], 1.0e-30)
                left_density = phase_moles[:, phase, left] / left_volume[None, :] * 1000.0
                right_density = phase_moles[:, phase, right] / right_volume[None, :] * 1000.0
                upwind_density = np.where(q[None, :] >= 0.0, left_density, right_density)
                component_flux = q[None, :] * upwind_density
                if reactive:
                    crossing_mol_h += abs(component_flux).sum(axis=1)
                total_component_outflow[:, left] += component_flux
                total_component_outflow[:, right] -= component_flux
                if phase == 0:
                    water_outflow_l_h[left] += q * 1000.0
                    water_outflow_l_h[right] -= q * 1000.0

        rates = np.zeros_like(trial_components)
        if reaction_rates is not None:
            rates = np.asarray(reaction_rates(current_time+step_h, trial_components.copy(),
                trial_pressure.copy(), trial_water.copy(), phase_moles.copy()),float)
            if rates.shape != trial_components.shape or not np.isfinite(rates).all():
                raise ValueError("invalid reaction rates")
        bio_trial = None
        if community is not None:
            bio_trial = community.evaluate(phase_moles[:,0],trial_water,step_h,
                                            adaptive_hypervoxels,implicit_tolerance)
            rates = rates + bio_trial[0]
        balance = (
            trial_components - previous_components
            + step_h * total_component_outflow
            - step_h * (component_rates + rates)
        ) / component_scale[:, None]
        water_balance = (
            trial_water - previous_water
            + step_h * water_outflow_l_h
            - step_h * water_rates
        ) / pore_volume_l
        volume_error = np.asarray([
            flash.volume_closure_error_l for flash in flashes
        ])
        volume_balance = (
            volume_error
            + trial_water
            - np.asarray([flash.aqueous_volume_l for flash in flashes])
        ) / effective_pore_volume
        residual = np.column_stack((balance.T,water_balance,volume_balance)).ravel()
        if not reactive:
            return residual

        def correction():
            # Approximate partial volumes only in the preconditioner. Acceptance
            # always checks the native, unnormalized EOS volume and all balances.
            dm = -balance*component_scale[:,None]
            dw = -water_balance*pore_volume_l
            totals = phase_moles.sum(axis=0)
            molar = np.divide(phase_volumes_l,totals,out=np.zeros_like(totals),
                              where=totals>0)
            molar[0] = 0.
            weights = np.divide(phase_moles,trial_components[:,None,:],
                out=np.zeros_like(phase_moles),where=trial_components[:,None,:]>0)
            dv = (dm*(weights*molar).sum(axis=1)).sum(axis=0)
            storage = (pore_volume_l*rock_compressibility_pa_inv
                       +phase_volumes_l[2]/trial_pressure)
            dp = pressure_update(trial_pressure,volume_error+dw+dv,storage,faces,step_h,hierarchy)
            # Apply the pressure increment to the same phase face fluxes.
            for left,right,conductance in faces:
                ml,mr = mobilities[:,left],mobilities[:,right]
                mob = np.divide(2*ml*mr,ml+mr,out=np.zeros_like(ml),where=ml+mr>0)
                share = np.divide(mob,mob.sum(axis=0),out=np.zeros_like(mob),
                                  where=mob.sum(axis=0)>0)
                change = share*conductance*(dp[left]-dp[right])*step_h
                dw[left] -= change[0]
                dw[right] += change[0]
                for k in range(3):
                    donor = np.where(potentials[k,left]>=potentials[k,right],left,right)
                    moved = change[k]*phase_moles[:,k,donor]/np.maximum(
                        phase_volumes_l[k,donor],1e-30)
                    dm[:,left] -= moved
                    dm[:,right] += moved
            return np.column_stack((dp/pressure_reference_pa,
                (dm/component_scale[:,None]).T,dw/pore_volume_l)).ravel()
        return residual, correction, (rates, phase_l_h, crossing_mol_h, bio_trial)

    snapshot_times = np.linspace(0.0, duration_h, n_snapshots)
    snapshots = []
    current_time = 0.0
    total_nonlinear_evaluations = 0
    rejected_timestep_attempts = 0
    minimum_accepted_timestep_h = duration_h
    max_balance_error = 0.0
    initial_flash, _ = flash_all(
        pressure_pa, component_moles, water_volume_l
    )
    initial_flashes = initial_flash[0]
    snapshots.append({
        "time_h": 0.0,
        "pressure_bar": (pressure_pa / 1.0e5).reshape(shape).tolist(),
        "water_volume_l": water_volume_l.reshape(shape).tolist(),
        "S_w": np.asarray([f.water_saturation for f in initial_flashes]).reshape(shape).tolist(),
        "S_o": np.asarray([f.oil_saturation for f in initial_flashes]).reshape(shape).tolist(),
        "S_g": np.asarray([f.gas_saturation for f in initial_flashes]).reshape(shape).tolist(),
        "component_moles": component_moles.reshape((n_components, *shape)).tolist(),
        "volume_closure_error_l": np.asarray([
            f.volume_closure_error_l for f in initial_flashes
        ]).reshape(shape).tolist(),
    })

    for target_time in snapshot_times[1:]:
        while current_time < target_time - 1.0e-12:
            proposed_step_h = min(dt_h, target_time - current_time)
            if current_time+proposed_step_h <= current_time:
                raise RuntimeError("timestep below time resolution")
            scaled = np.vstack((
                pressure_pa[None, :] / pressure_reference_pa,
                component_moles / component_scale[:, None],
                water_volume_l[None, :] / pore_volume_l,
            )).T.ravel()
            lower = np.vstack((
                np.full((1, n_cells), 0.2),
                np.zeros((n_components, n_cells)),
                np.full((1, n_cells), 1.0e-8),
            )).T.ravel()
            upper = np.vstack((
                np.full((1, n_cells), 4.0),
                np.full((n_components, n_cells), 1.0e8),
                np.ones((1, n_cells)),
            )).T.ravel()
            if np.any(scaled < lower) or np.any(scaled > upper):
                bad = int(np.flatnonzero((scaled < lower) | (scaled > upper))[0])
                raise ValueError(
                    "Initial nonlinear state violates variable bounds at "
                    f"index {bad}: {scaled[bad]:.6g} not in "
                    f"[{lower[bad]:.6g}, {upper[bad]:.6g}]."
                )

            step_h = proposed_step_h
            updated = None
            last_failure = ""
            for retry in range(max_timestep_retries + 1):
                try:
                    if reactive:
                        def evaluate(x):
                            return residual_for_step(x,component_moles,water_volume_l,step_h)
                        x,it,norm,ledger = solve(scaled,evaluate,lower,upper,
                            max_nonlinear_evaluations,implicit_tolerance)
                        updated = x.reshape(n_cells,n_primary).T
                        total_nonlinear_evaluations += it
                        peak_residual = max(peak_residual,norm)
                        accepted_rates, phase_l_h, crossing_mol_h, bio_trial = ledger
                        if community is not None:
                            community.commit(bio_trial,step_h)
                        reaction_total += step_h*accepted_rates.sum(axis=1)
                        gross_phase_l += step_h*phase_l_h
                        gross_component_mol += step_h*crossing_mol_h
                        break
                    initial_residual = residual_for_step(
                        scaled,
                        component_moles,
                        water_volume_l,
                        step_h,
                    )
                    total_nonlinear_evaluations += 1
                    if np.max(np.abs(initial_residual)) <= 1.0e-10:
                        updated = scaled.reshape(n_cells, n_primary).T
                        break

                    solved = least_squares(
                        residual_for_step,
                        scaled,
                        args=(component_moles, water_volume_l, step_h),
                        bounds=(lower, upper),
                        jac_sparsity=jacobian_pattern,
                        tr_solver="lsmr",
                        x_scale="jac",
                        ftol=1.0e-8,
                        xtol=1.0e-8,
                        gtol=1.0e-8,
                        max_nfev=max_nonlinear_evaluations,
                    )
                    total_nonlinear_evaluations += solved.nfev
                    residual_norm = float(np.max(np.abs(solved.fun)))
                    if not solved.success or residual_norm > 1.0e-6:
                        last_failure = (
                            f"{solved.message}; max scaled residual="
                            f"{residual_norm:.3e}"
                        )
                    else:
                        updated = solved.x.reshape(n_cells, n_primary).T
                        break
                except (RuntimeError, ValueError, FloatingPointError) as exc:
                    last_failure = str(exc)

                if retry < max_timestep_retries:
                    rejected_timestep_attempts += 1
                    step_h *= 0.5

            if updated is None:
                raise RuntimeError(
                    "Fully implicit compositional step failed to converge "
                    f"at t={current_time:.6g} h after "
                    f"{max_timestep_retries} timestep reductions "
                    f"(last attempted dt={step_h:.6g} h): {last_failure}"
                )

            minimum_accepted_timestep_h = min(
                minimum_accepted_timestep_h, step_h
            )
            pressure_pa = updated[0] * pressure_reference_pa
            component_moles = updated[1:1 + n_components] * component_scale[:, None]
            water_volume_l = updated[-1] * pore_volume_l
            step_flash, effective_pore_volume = flash_all(
                pressure_pa, component_moles, water_volume_l
            )
            flashes = step_flash[0]
            max_balance_error = max(
                max_balance_error,
                max(f.component_balance_error_mol for f in flashes),
            )
            accepted_steps += 1
            peak_closure = max(peak_closure,float(np.max(np.abs([
                f.volume_closure_error_l for f in flashes])/effective_pore_volume)))
            if current_time+step_h <= current_time:
                raise RuntimeError("retry below time resolution")
            current_time += step_h

        final_flashes = flash_all(
            pressure_pa,
            component_moles,
            water_volume_l,
        )[0][0]
        snapshots.append({
            "time_h": float(target_time),
            "pressure_bar": (pressure_pa / 1.0e5).reshape(shape).tolist(),
            "water_volume_l": water_volume_l.reshape(shape).tolist(),
            "S_w": np.asarray([f.water_saturation for f in final_flashes]).reshape(shape).tolist(),
            "S_o": np.asarray([f.oil_saturation for f in final_flashes]).reshape(shape).tolist(),
            "S_g": np.asarray([f.gas_saturation for f in final_flashes]).reshape(shape).tolist(),
            "component_moles": component_moles.reshape((n_components, *shape)).tolist(),
            "volume_closure_error_l": np.asarray([
                f.volume_closure_error_l for f in final_flashes
            ]).reshape(shape).tolist(),
        })

    missing_pairs = []
    _, missing = pr_binary_interaction_matrix(list(COMPOSITIONAL_COMPONENT_NAMES))
    missing_pairs = [list(pair) for pair in missing]
    final_total = np.sum(component_moles, axis=1)
    return {
        "grid": {"shape_zyx": [nz, ny, nx]},
        "component_names": list(COMPOSITIONAL_COMPONENT_NAMES),
        "snapshots": snapshots,
        "metrics": {
            "community_fba": community.report() if community is not None else None,
            "eos_work": visits if reactive else None,
            "recursive_pressure": (dict(levels=hierarchy.sizes, builds=hierarchy.builds,
                                        solves=hierarchy.solves) if hierarchy else None),
            "accepted_steps": accepted_steps,
            "peak_relative_volume_closure": peak_closure,
            "net_reaction_moles": reaction_total.tolist(),
            "gross_face_volume_l_water_oil_gas": gross_phase_l.tolist() if reactive else None,
            "gross_face_component_mol": gross_component_mol.tolist() if reactive else None,
            "max_abs_component_balance_mol": float(np.max(abs(final_total-
                initial_components.sum(axis=1)-duration_h*component_rates.sum(axis=1)
                -reaction_total))),
            "water_balance_l": float(water_volume_l.sum()-initial_water_volume_l.sum()
                                     -duration_h*water_rates.sum()),
            "peak_accepted_scaled_residual": peak_residual if reactive else None,
            "initial_component_moles": np.sum(initial_components, axis=1).tolist(),
            "final_component_moles": final_total.tolist(),
            "net_component_well_moles": (
                np.sum(component_rates, axis=1) * duration_h
            ).tolist(),
            "max_local_flash_balance_error_mol": max_balance_error,
            "nonlinear_function_evaluations": total_nonlinear_evaluations,
            "rejected_timestep_attempts": rejected_timestep_attempts,
            "minimum_accepted_timestep_h": minimum_accepted_timestep_h,
            "max_final_volume_closure_error_l": float(np.max(np.abs([
                flash.volume_closure_error_l for flash in final_flashes
            ]))),
        },
        "thermodynamics": {
            "eos": "Peng-Robinson (gas/oil) with fugacity-corrected Henry brine",
            "henry_reference": "Sander 2023; Fernández-Prini et al. 2003",
            "henry_high_pressure_applicability": (
                "Not validated; dilute-water references are extrapolated using "
                "EOS fugacity. No quantitative uncertainty bounds are available."
            ),
            "brine_salting_out": (
                "Setschenow estimates; reservoir-brine calibration and "
                "quantitative uncertainty bounds are unavailable."
            ),
            "interaction_parameter_sources": [
                "ChemSep PR interaction data",
                "AGA/ISO natural-gas interaction matrix",
            ],
            "uncalibrated_binary_interactions": missing_pairs,
            "missing_binary_interaction_fallback": (
                "kij=0; explicit numerical fallback, not calibrated"
            ),
            "hydrocarbon_aqueous_partitioning": "not modeled",
            "capillary_model": (
                "Empirical Corey mobility and saturation-dependent capillary "
                "potentials; entry-pressure scale is a permeability heuristic, "
                "not a calibrated rock-type correlation."
            ),
        },
    }
