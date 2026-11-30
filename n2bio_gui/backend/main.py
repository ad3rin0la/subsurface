"""
N2Bio GUI Backend — FastAPI server
===================================
Wraps the n2bio Python package and exposes REST endpoints for the
single-page dashboard.

Endpoints
---------
POST /api/run              – Run a single batch simulation
POST /api/sweep            – Parameter sweep over one variable
POST /api/compare          – Run multiple named scenarios and compare
POST /api/reservoir/run    – Run coupled 3D reservoir transport and biology
POST /api/microbial-transport/run – Simulate 3D inoculum transport and biological sweep
POST /api/geoscience/ingest – Import LAS, SEG-Y, surfaces, GRDECL, and history
POST /api/geophysics/invert – Bootstrap seismic-attribute property volumes
POST /api/geology/characterize – Generate property and suitability ensembles
GET  /api/defaults         – Return default KineticParameters + ReservoirConditions
POST /api/upload-conditions– Parse an uploaded field-data file → ReservoirConditions
POST /api/geo/parse        – Parse an uploaded geo/well-log file → depth profiles
"""

from __future__ import annotations

import csv as _csv_module
import io as _io
import sys
import os
import re as _re_module
import traceback
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Allow running from any working directory
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from n2bio.kinetics.parameters import KineticParameters, ReservoirConditions
from n2bio.simulation.state import BiologicalState
from n2bio.simulation.solver import N2BioBatchSolver
from n2bio.simulation.lifecycle import LifecyclePhase
from n2bio.simulation.reservoir_3d import simulate_reservoir_3d
from n2bio.simulation.compositional_3d import simulate_compositional_reservoir_3d
from n2bio.components import HYDROCARBON_COMPONENT_NAMES
from n2bio.thermophysics.three_phase import COMPOSITIONAL_COMPONENT_NAMES
from n2bio.transport.microbial import simulate_microbial_transport_3d

# ---------------------------------------------------------------------------
app = FastAPI(title="N2Bio GUI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class KineticParamsIn(BaseModel):
    mu_max: float = 0.08
    K_N2: float = 5.0e-5
    K_S: float = 5.0e-4
    Y: float = 0.07
    b_decay: float = 0.005
    K_I_H2: float = 0.3
    K_I_NH4: float = 0.1
    r_nit_max: float = 1.0
    k_ali: float = 4.167e-4
    k_arom: float = 2.083e-5
    K_I_arom: float = 5.0e-4
    f_arom0: float = 0.15
    Y_HC_H2: float = 0.35
    K_N_fixed: float = 5.0e-6
    Y_N: float = 0.14


class ReservoirCondIn(BaseModel):
    temperature_C: float = 85.0
    pressure: float = 150.0
    pH: float = 7.0
    salinity_NaCl: float = 0.5
    porosity: float = 0.15
    permeability_mD: float = 50.0


class InitialStateIn(BaseModel):
    N2_aq: float = 5.0e-4
    CO2_aq: float = 0.005
    H2_aq: float = 0.0
    NH4_aq: float = 1.0e-7
    HC_ali: float = 4.25e-3
    HC_arom: float = 0.75e-3
    NaCl_aq: float = 0.5
    X: float = 0.005
    P_N2: float = 100.0
    P_CO2: float = 5.0
    P_H2: float = 0.01
    P_total: float = 150.0


class RunRequest(BaseModel):
    params: KineticParamsIn = Field(default_factory=KineticParamsIn)
    conditions: ReservoirCondIn = Field(default_factory=ReservoirCondIn)
    initial: InitialStateIn = Field(default_factory=InitialStateIn)
    t_end_hours: float = 3000.0
    n_points: int = 400
    label: Optional[str] = None


class SweepRequest(BaseModel):
    base_params: KineticParamsIn = Field(default_factory=KineticParamsIn)
    base_conditions: ReservoirCondIn = Field(default_factory=ReservoirCondIn)
    base_initial: InitialStateIn = Field(default_factory=InitialStateIn)
    sweep_param: str  # e.g. "mu_max", "K_I_H2", "f_arom0", "temperature_C"
    sweep_values: List[float]
    t_end_hours: float = 3000.0
    n_points: int = 300


class CompareRequest(BaseModel):
    scenarios: List[RunRequest]


class MicrobialTransportRequest(BaseModel):
    nx: int = Field(default=20, ge=2, le=100)
    ny: int = Field(default=10, ge=2, le=100)
    nz: int = Field(default=6, ge=2, le=100)
    length_x_m: float = Field(default=1000.0, gt=0.0)
    length_y_m: float = Field(default=500.0, gt=0.0)
    length_z_m: float = Field(default=60.0, gt=0.0)
    porosity: float = Field(default=0.15, gt=0.0, le=1.0)
    water_saturation: float = Field(default=0.8, gt=0.0, le=1.0)
    duration_h: float = Field(default=720.0, gt=0.0, le=8760.0)
    dt_h: float = Field(default=6.0, gt=0.0)
    darcy_velocity_x_m_per_h: float = Field(default=0.05, ge=0.0)
    darcy_velocity_y_m_per_h: float = Field(default=0.0, ge=0.0)
    darcy_velocity_z_m_per_h: float = Field(default=0.0, ge=0.0)
    inoculum_concentration_g_L: float = Field(default=0.005, ge=0.0)
    injection_duration_h: float = Field(default=72.0, ge=0.0)
    attachment_rate_h: float = Field(default=0.01, ge=0.0)
    detachment_rate_h: float = Field(default=0.001, ge=0.0)
    growth_rate_h: float = Field(default=0.0, ge=0.0)
    decay_rate_h: float = Field(default=0.005, ge=0.0)
    dispersion_m2_per_h: float = Field(default=0.01, ge=0.0)
    biomass_threshold_g_L: float = Field(default=0.001, ge=0.0)
    n_snapshots: int = Field(default=8, ge=2, le=50)
    injection_mode: Literal["continuous", "wag"] = "continuous"
    wag_cycle_h: float = Field(default=48.0, gt=0.0)
    wag_water_fraction: float = Field(default=0.5, gt=0.0, le=1.0)
    foam_mobility_reduction_factor: float = Field(default=1.0, ge=1.0)


class Reservoir3DRequest(BaseModel):
    params: KineticParamsIn = Field(default_factory=KineticParamsIn)
    conditions: ReservoirCondIn = Field(default_factory=ReservoirCondIn)
    initial: InitialStateIn = Field(default_factory=InitialStateIn)
    nx: int = Field(default=20, ge=2, le=100)
    ny: int = Field(default=10, ge=2, le=100)
    nz: int = Field(default=6, ge=2, le=100)
    length_x_m: float = Field(default=1000.0, gt=0.0)
    length_y_m: float = Field(default=500.0, gt=0.0)
    length_z_m: float = Field(default=60.0, gt=0.0)
    water_saturation: float = Field(default=0.8, gt=0.0, lt=1.0)
    gas_saturation: float = Field(default=0.05, ge=0.0, lt=1.0)
    injection_gas_fraction: float = Field(default=0.2, ge=0.0, le=1.0)
    darcy_velocity_x_m_per_h: float = Field(default=0.05, ge=0.0)
    darcy_velocity_y_m_per_h: float = Field(default=0.0, ge=0.0)
    darcy_velocity_z_m_per_h: float = Field(default=0.0, ge=0.0)
    injection_P_N2_bar: float = Field(default=100.0, ge=0.0)
    duration_h: float = Field(default=720.0, gt=0.0, le=8760.0)
    dt_h: float = Field(default=6.0, gt=0.0)
    dispersion_m2_per_h: float = Field(default=0.01, ge=0.0)
    n_snapshots: int = Field(default=7, ge=2, le=20)


class Compositional3DRequest(BaseModel):
    nx: int = Field(default=2, ge=2, le=4)
    ny: int = Field(default=2, ge=2, le=4)
    nz: int = Field(default=2, ge=2, le=4)
    length_x_m: float = Field(default=100.0, gt=0.0)
    length_y_m: float = Field(default=100.0, gt=0.0)
    length_z_m: float = Field(default=20.0, gt=0.0)
    porosity: float = Field(default=0.15, gt=0.0, le=1.0)
    permeability_mD: float = Field(default=50.0, gt=0.0)
    porosity_volume: Optional[List[List[List[float]]]] = None
    permeability_volume_mD: Optional[List[List[List[float]]]] = None
    initial_pressure_bar: float = Field(default=150.0, gt=0.0)
    temperature_C: float = Field(default=85.0, gt=-273.15)
    salinity_mol_L: float = Field(default=0.5, ge=0.0)
    duration_h: float = Field(default=24.0, gt=0.0, le=8760.0)
    dt_h: float = Field(default=1.0, gt=0.0)
    component_moles: Dict[str, List[List[List[float]]]]
    water_volume_l: List[List[List[float]]]
    component_well_rates_mol_h: Dict[str, List[List[List[float]]]] = Field(
        default_factory=dict
    )
    water_well_rates_l_h: Optional[List[List[List[float]]]] = None
    max_timestep_retries: int = Field(default=8, ge=0, le=12)
    n_snapshots: int = Field(default=2, ge=2, le=20)


class SeismicInversionRequest(BaseModel):
    seismic_attribute: List[List[List[float]]]
    well_ties: List[Dict[str, Any]]
    n_realizations: int = Field(default=50, ge=2, le=100)
    random_seed: Optional[int] = None
    thresholds: Dict[str, float] = Field(default_factory=dict)
    correlation_length_cells: float = Field(default=1.0, ge=0.0, le=20.0)


class GeologicalCharacterizationRequest(BaseModel):
    mean_properties: Dict[str, Any]
    uncertainty: Dict[str, Any] = Field(default_factory=dict)
    n_realizations: int = Field(default=20, ge=2, le=50)
    random_seed: Optional[int] = None
    suitability_criteria: Dict[str, List[float]]
    fracture_indicator: str = "fracture_probability"
    fracture_threshold: float = 0.5
    correlation_length_cells: float = Field(default=1.0, ge=0.0, le=20.0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PHASE_LABELS = {
    0: "Inoculation Lag",
    1: "N₂ Fixation Bootstrap",
    2: "Peak Production",
    3: "HC Depletion",
    4: "Biological Senescence",
}

PHASE_COLORS = {
    0: "#4a5568",
    1: "#2b6cb0",
    2: "#276749",
    3: "#c05621",
    4: "#702459",
}


def _build_kinetic_params(p: KineticParamsIn) -> KineticParameters:
    kp = KineticParameters()
    for field in p.model_fields:
        setattr(kp, field, getattr(p, field))
    return kp


def _build_reservoir_cond(c: ReservoirCondIn) -> ReservoirConditions:
    return ReservoirConditions(
        temperature=c.temperature_C + 273.15,
        pressure=c.pressure,
        pH=c.pH,
        salinity_NaCl=c.salinity_NaCl,
        porosity=c.porosity,
        permeability=c.permeability_mD * 1e-15,
    )


def _build_initial_state(s: InitialStateIn, cond: ReservoirConditions) -> BiologicalState:
    return BiologicalState(
        N2_aq=s.N2_aq,
        CO2_aq=s.CO2_aq,
        H2_aq=s.H2_aq,
        NH4_aq=s.NH4_aq,
        HC_ali=s.HC_ali,
        HC_arom=s.HC_arom,
        NaCl_aq=s.NaCl_aq,
        X=s.X,
        P_N2=s.P_N2,
        P_CO2=s.P_CO2,
        P_H2=s.P_H2,
        P_total=s.P_total,
        T=cond.temperature,
        pH=cond.pH,
    )


def _run_one(req: RunRequest) -> Dict[str, Any]:
    kp = _build_kinetic_params(req.params)
    rc = _build_reservoir_cond(req.conditions)
    s0 = _build_initial_state(req.initial, rc)

    solver = N2BioBatchSolver(kp, rc, s0)
    sol, phases = solver.solve_with_lifecycle(
        t_end_hours=req.t_end_hours,
        n_points=req.n_points,
    )

    t = sol.t.tolist()
    y = sol.y

    # y indices: 0=N2_aq, 1=H2_aq, 2=NH4_aq, 3=HC_ali, 4=HC_arom, 5=X, 6=cum_H2
    f_arom = np.where(
        (y[3] + y[4]) > 1e-12,
        y[4] / (y[3] + y[4]),
        req.params.f_arom0,
    ).tolist()

    phase_int = [int(p) for p in phases]

    # Compute rates at each time point for diagnostic panel
    rates_mu = []
    for i in range(len(t)):
        state = BiologicalState(
            N2_aq=float(y[0, i]),
            H2_aq=float(y[1, i]),
            NH4_aq=float(y[2, i]),
            HC_ali=float(y[3, i]),
            HC_arom=float(y[4, i]),
            X=float(y[5, i]),
            P_N2=s0.P_N2,
            P_CO2=s0.P_CO2,
            P_H2=float(y[1, i]) * 15.0,
            P_total=s0.P_total,
            T=s0.T,
            pH=s0.pH,
        )
        rates = solver.compute_rates(state)
        rates_mu.append(rates.get("mu [h-1]", 0.0))

    # Summary metrics
    cum_H2_final = float(y[6, -1])
    X_max = float(np.max(y[5]))
    peak_H2_rate = float(np.max(np.gradient(y[6], sol.t)))
    NH4_final = float(y[2, -1])

    # Phase span segments for timeline
    phase_spans = []
    if phase_int:
        cur_phase = phase_int[0]
        cur_start = t[0]
        for i in range(1, len(phase_int)):
            if phase_int[i] != cur_phase:
                phase_spans.append({
                    "phase": cur_phase,
                    "label": PHASE_LABELS[cur_phase],
                    "color": PHASE_COLORS[cur_phase],
                    "t_start": cur_start,
                    "t_end": t[i],
                })
                cur_phase = phase_int[i]
                cur_start = t[i]
        phase_spans.append({
            "phase": cur_phase,
            "label": PHASE_LABELS[cur_phase],
            "color": PHASE_COLORS[cur_phase],
            "t_start": cur_start,
            "t_end": t[-1],
        })

    return {
        "label": req.label or "Simulation",
        "t": t,
        "N2_aq": y[0].tolist(),
        "H2_aq": y[1].tolist(),
        "NH4_aq": y[2].tolist(),
        "HC_ali": y[3].tolist(),
        "HC_arom": y[4].tolist(),
        "X": y[5].tolist(),
        "cum_H2": y[6].tolist(),
        "f_arom": f_arom,
        "mu": rates_mu,
        "phases": phase_int,
        "phase_spans": phase_spans,
        "metrics": {
            "cum_H2_mmol_L": cum_H2_final * 1000,
            "X_max_mg_L": X_max * 1000,
            "peak_H2_rate_umol_L_h": peak_H2_rate * 1e6,
            "NH4_final_mmol_L": NH4_final * 1000,
            "t_end_h": req.t_end_hours,
            "max_phase": max(phase_int) if phase_int else 0,
        },
    }


# ---------------------------------------------------------------------------
# Routes — simulation
# ---------------------------------------------------------------------------

@app.get("/api/defaults")
def get_defaults():
    kp = KineticParameters()
    rc = ReservoirConditions()
    return {
        "params": {f: getattr(kp, f) for f in KineticParamsIn.model_fields},
        "conditions": {
            "temperature_C": rc.temperature_C,
            "pressure": rc.pressure,
            "pH": rc.pH,
            "salinity_NaCl": rc.salinity_NaCl,
            "porosity": rc.porosity,
            "permeability_mD": rc.permeability * 1e15,
        },
        "initial": {f: getattr(InitialStateIn(), f) for f in InitialStateIn.model_fields},
        "param_meta": _PARAM_META,
    }


@app.post("/api/run")
def run_simulation(req: RunRequest):
    try:
        return _run_one(req)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


@app.post("/api/sweep")
def run_sweep(req: SweepRequest):
    results = []
    for val in req.sweep_values:
        p_dict = req.base_params.model_dump()
        c_dict = req.base_conditions.model_dump()
        i_dict = req.base_initial.model_dump()

        if req.sweep_param in p_dict:
            p_dict[req.sweep_param] = val
        elif req.sweep_param in c_dict:
            c_dict[req.sweep_param] = val
        elif req.sweep_param in i_dict:
            i_dict[req.sweep_param] = val
        else:
            raise HTTPException(status_code=400, detail=f"Unknown sweep param: {req.sweep_param}")

        run_req = RunRequest(
            params=KineticParamsIn(**p_dict),
            conditions=ReservoirCondIn(**c_dict),
            initial=InitialStateIn(**i_dict),
            t_end_hours=req.t_end_hours,
            n_points=req.n_points,
            label=f"{req.sweep_param}={val:.3g}",
        )
        try:
            results.append(_run_one(run_req))
        except Exception as e:
            results.append({"label": f"{req.sweep_param}={val:.3g}", "error": str(e)})

    return {
        "sweep_param": req.sweep_param,
        "sweep_values": req.sweep_values,
        "results": results,
    }


@app.post("/api/compare")
def compare_scenarios(req: CompareRequest):
    results = []
    for i, scenario in enumerate(req.scenarios):
        if not scenario.label:
            scenario.label = f"Scenario {i+1}"
        try:
            results.append(_run_one(scenario))
        except Exception as e:
            results.append({"label": scenario.label, "error": str(e)})
    return {"scenarios": results}


@app.post("/api/microbial-transport/run")
def run_microbial_transport(req: MicrobialTransportRequest):
    if req.nx * req.ny * req.nz > 20_000:
        raise HTTPException(
            status_code=422,
            detail="The 3D structured grid cannot exceed 20,000 cells.",
        )
    try:
        return simulate_microbial_transport_3d(
            nx=req.nx,
            ny=req.ny,
            nz=req.nz,
            length_x_m=req.length_x_m,
            length_y_m=req.length_y_m,
            length_z_m=req.length_z_m,
            porosity=req.porosity,
            water_saturation=req.water_saturation,
            inoculum_concentration_g_L=req.inoculum_concentration_g_L,
            injection_duration_h=req.injection_duration_h,
            duration_h=req.duration_h,
            dt_h=req.dt_h,
            darcy_velocity_x_m_per_h=req.darcy_velocity_x_m_per_h,
            darcy_velocity_y_m_per_h=req.darcy_velocity_y_m_per_h,
            darcy_velocity_z_m_per_h=req.darcy_velocity_z_m_per_h,
            attachment_rate_h=req.attachment_rate_h,
            detachment_rate_h=req.detachment_rate_h,
            growth_rate_h=req.growth_rate_h,
            decay_rate_h=req.decay_rate_h,
            dispersion_m2_per_h=req.dispersion_m2_per_h,
            biomass_threshold_g_L=req.biomass_threshold_g_L,
            n_snapshots=req.n_snapshots,
            injection_mode=req.injection_mode,
            wag_cycle_h=req.wag_cycle_h,
            wag_water_fraction=req.wag_water_fraction,
            foam_mobility_reduction_factor=req.foam_mobility_reduction_factor,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/reservoir/run")
def run_reservoir_3d(req: Reservoir3DRequest):
    if req.nx * req.ny * req.nz > 20_000:
        raise HTTPException(
            status_code=422,
            detail="The 3D reservoir grid cannot exceed 20,000 cells.",
        )
    try:
        params = _build_kinetic_params(req.params)
        conditions = _build_reservoir_cond(req.conditions)
        initial = _build_initial_state(req.initial, conditions)
        return simulate_reservoir_3d(
            params,
            conditions,
            initial,
            nx=req.nx,
            ny=req.ny,
            nz=req.nz,
            length_x_m=req.length_x_m,
            length_y_m=req.length_y_m,
            length_z_m=req.length_z_m,
            darcy_velocity_x_m_per_h=req.darcy_velocity_x_m_per_h,
            darcy_velocity_y_m_per_h=req.darcy_velocity_y_m_per_h,
            darcy_velocity_z_m_per_h=req.darcy_velocity_z_m_per_h,
            water_saturation=req.water_saturation,
            gas_saturation=req.gas_saturation,
            injection_gas_fraction=req.injection_gas_fraction,
            injection_P_N2_bar=req.injection_P_N2_bar,
            duration_h=req.duration_h,
            dt_h=req.dt_h,
            dispersion_m2_per_h=req.dispersion_m2_per_h,
            n_snapshots=req.n_snapshots,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/compositional/run")
def run_compositional_3d(req: Compositional3DRequest):
    if req.nx * req.ny * req.nz > 64:
        raise HTTPException(
            status_code=422,
            detail="The fully implicit compositional solver is limited to 64 cells.",
        )
    expected_shape = (req.nz, req.ny, req.nx)
    unknown = (
        set(req.component_moles)
        | set(req.component_well_rates_mol_h)
    ) - set(COMPOSITIONAL_COMPONENT_NAMES)
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown molecular components: {', '.join(sorted(unknown))}.",
        )
    missing_hydrocarbons = set(HYDROCARBON_COMPONENT_NAMES) - set(
        req.component_moles
    )
    if missing_hydrocarbons:
        raise HTTPException(
            status_code=422,
            detail=(
                "Provide an explicit [z][y][x] inventory for every molecular "
                "hydrocarbon, using zero arrays for absent species. Missing: "
                f"{', '.join(name for name in HYDROCARBON_COMPONENT_NAMES if name in missing_hydrocarbons)}."
            ),
        )

    def component_grid(values: Dict[str, List[List[List[float]]]]) -> np.ndarray:
        arrays = {
            name: np.asarray(grid, dtype=float)
            for name, grid in values.items()
        }
        if any(array.shape != expected_shape for array in arrays.values()):
            raise ValueError(
                f"Every component array must have shape {expected_shape}."
            )
        return np.stack([
            arrays.get(name, np.zeros(expected_shape))
            for name in COMPOSITIONAL_COMPONENT_NAMES
        ])

    try:
        water_volume_l = np.asarray(req.water_volume_l, dtype=float)
        if water_volume_l.shape != expected_shape:
            raise ValueError(
                f"Water volume array must have shape {expected_shape}."
            )
        component_rates = component_grid(req.component_well_rates_mol_h)
        water_rates = (
            None
            if req.water_well_rates_l_h is None
            else np.asarray(req.water_well_rates_l_h, dtype=float)
        )
        if water_rates is not None and water_rates.shape != expected_shape:
            raise ValueError(
                f"Water well-rate array must have shape {expected_shape}."
            )
        porosity = req.porosity
        if req.porosity_volume is not None:
            porosity = np.asarray(req.porosity_volume, dtype=float)
            if porosity.shape != expected_shape:
                raise ValueError(
                    f"Porosity volume must have shape {expected_shape}."
                )
        permeability_mD = req.permeability_mD
        if req.permeability_volume_mD is not None:
            permeability_mD = np.asarray(
                req.permeability_volume_mD, dtype=float
            )
            if permeability_mD.shape != expected_shape:
                raise ValueError(
                    f"Permeability volume must have shape {expected_shape}."
                )
        return simulate_compositional_reservoir_3d(
            component_grid(req.component_moles),
            water_volume_l,
            nx=req.nx,
            ny=req.ny,
            nz=req.nz,
            length_x_m=req.length_x_m,
            length_y_m=req.length_y_m,
            length_z_m=req.length_z_m,
            porosity=porosity,
            permeability_m2=permeability_mD * 9.869233e-16,
            initial_pressure_bar=req.initial_pressure_bar,
            temperature_k=req.temperature_C + 273.15,
            salinity_mol_l=req.salinity_mol_L,
            duration_h=req.duration_h,
            dt_h=req.dt_h,
            component_well_rates_mol_h=component_rates,
            water_well_rates_l_h=water_rates,
            max_timestep_retries=req.max_timestep_retries,
            n_snapshots=req.n_snapshots,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Routes — field-data file upload
# ---------------------------------------------------------------------------

# Canonical field names for geo depth-profile data
_GEO_FIELD_ALIASES: Dict[str, str] = {
    # Depth
    "depth": "depth", "depth_m": "depth", "md": "depth", "tvd": "depth", "dept": "depth",
    # Porosity
    "porosity": "porosity", "phi": "porosity", "phie": "porosity", "poro": "porosity",
    "total_porosity": "porosity", "effective_porosity": "porosity", "core_porosity": "porosity",
    # Permeability [mD]
    "permeability": "permeability", "perm": "permeability", "k": "permeability",
    "kh": "permeability", "kair": "permeability", "core_permeability": "permeability",
    "permeability_md": "permeability",
    # Water saturation
    "sw": "sw", "water_saturation": "sw", "s_water": "sw", "swi": "sw", "sw_log": "sw",
    # HC fractions [mol/L]
    "hc_ali": "hc_ali", "hc_aliphatic": "hc_ali", "aliphatic": "hc_ali", "c_ali": "hc_ali",
    "hc_arom": "hc_arom", "hc_aromatic": "hc_arom", "aromatic": "hc_arom", "c_arom": "hc_arom",
    # Scalar reservoir conditions (also parseable from geo files)
    "temperature": "temperature", "temp": "temperature", "bht": "temperature",
    "temperature_c": "temperature",
    "pressure": "pressure", "pressure_bar": "pressure", "res_pressure": "pressure",
}

_GEO_KEY_FIELDS = ("depth", "porosity", "permeability", "sw", "hc_ali", "hc_arom",
                   "temperature", "pressure")


def _geo_norm_key(s: str) -> str:
    s = s.strip().lower()
    s = _re_module.sub(r"[\s\-/\\]+", "_", s)
    s = _re_module.sub(r"[^a-z0-9_]", "", s)
    s = _re_module.sub(r"_+", "_", s).strip("_")
    return s


def _geo_resolve(col: str) -> Optional[str]:
    return _GEO_FIELD_ALIASES.get(_geo_norm_key(col))


@app.post("/api/upload-conditions")
async def upload_conditions(
    file: UploadFile = File(...),
    depth_min: Optional[float] = None,
    depth_max: Optional[float] = None,
    aggregation: str = "median",
):
    """
    Parse an uploaded field-data file (CSV, LAS, JSON, Excel, YAML) using
    n2bio.io and return the extracted reservoir conditions in GUI units.

    Returns
    -------
    {
        "conditions": { temperature_C, pressure, pH, salinity_NaCl,
                        porosity, permeability_mD },
        "warnings":   [ ... ],
        "missing":    [ ... ]
    }
    """
    import warnings as _warnings_mod
    from n2bio.io import ConditionsBuilder

    filename = file.filename or "data"
    contents = await file.read()

    # Wrap bytes in a named BytesIO so load_field_data can detect the extension
    buf = _io.BytesIO(contents)
    buf.name = filename  # type: ignore[attr-defined]

    depth_interval = (
        (depth_min, depth_max)
        if depth_min is not None and depth_max is not None
        else None
    )

    caught_warnings: List[str] = []
    try:
        with _warnings_mod.catch_warnings(record=True) as w:
            _warnings_mod.simplefilter("always")
            cond = ConditionsBuilder.from_file(
                buf,
                depth_interval=depth_interval,
                aggregation=aggregation,
                warn_missing=True,
                warn_unusual=True,
            )
            caught_warnings = [str(warning.message) for warning in w]
    except Exception as e:
        raise HTTPException(
            status_code=422,
            detail=f"Could not parse '{filename}': {e}",
        )

    # Re-inspect to get the list of missing fields (without building again)
    buf2 = _io.BytesIO(contents)
    buf2.name = filename  # type: ignore[attr-defined]
    try:
        info = ConditionsBuilder.inspect_file(buf2)
        missing = info.get("missing", [])
    except Exception:
        missing = []

    return {
        "conditions": {
            "temperature_C":  round(cond.temperature - 273.15, 2),
            "pressure":       round(cond.pressure, 2),
            "pH":             round(cond.pH, 2),
            "salinity_NaCl":  round(cond.salinity_NaCl, 4),
            "porosity":       round(cond.porosity, 4),
            "permeability_mD": round(cond.permeability * 1e15, 2),
        },
        "warnings": caught_warnings,
        "missing":  missing,
    }


@app.post("/api/geo/parse")
async def geo_parse(file: UploadFile = File(...)):
    """
    Parse an uploaded well-log / geo-data file and return depth-indexed
    column arrays for the Geological Data dashboard view.

    Supported formats: .csv, .tsv, .txt, .las, .json

    Returns
    -------
    {
        "filename":  str,
        "format":    "csv" | "las" | "json",
        "n_rows":    int,
        "columns":   [str, ...],
        "mapping":   { canonical_name: original_column_name },
        "data":      { depth, porosity, permeability, sw, hc_ali, hc_arom, ... },
        "raw_data":  { col_name: [float | null, ...] }
    }
    """
    import json as _json

    filename = file.filename or "data"
    ext = Path(filename).suffix.lower()
    contents = await file.read()

    try:
        text = contents.decode("utf-8-sig", errors="replace")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Cannot decode file: {exc}")

    columns: List[str] = []
    raw_data: Dict[str, List] = {}
    fmt = ext.lstrip(".")

    # ---- CSV / TSV ----
    if ext in (".csv", ".tsv", ".txt"):
        delim = "\t" if ext == ".tsv" else ","
        reader = _csv_module.DictReader(_io.StringIO(text), delimiter=delim)
        if not reader.fieldnames:
            raise HTTPException(
                status_code=422, detail="CSV appears empty or has no header row."
            )
        columns = list(reader.fieldnames)
        raw_data = {c: [] for c in columns}
        for row in reader:
            for col in columns:
                v = (row.get(col) or "").strip()
                try:
                    raw_data[col].append(float(v))
                except (ValueError, TypeError):
                    raw_data[col].append(None)
        fmt = "csv"

    # ---- LAS 2.0 ----
    elif ext == ".las":
        current_section = ""
        curve_names: List[str] = []
        null_value = -9999.25
        data_rows: List[List[float]] = []

        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("~"):
                current_section = stripped[1:2].upper()
                continue
            if current_section == "C":
                m = _re_module.match(r"([A-Z0-9_]+)\s*\.", stripped, _re_module.IGNORECASE)
                if m:
                    curve_names.append(m.group(1).strip().upper())
            elif current_section == "A":
                nums = []
                for tok in stripped.split():
                    try:
                        nums.append(float(tok))
                    except ValueError:
                        pass
                if nums:
                    data_rows.append(nums)

        if not curve_names or not data_rows:
            raise HTTPException(
                status_code=422,
                detail="Could not find curve definitions (~C) or data (~A) in LAS file.",
            )

        max_cols = max(len(r) for r in data_rows)
        arr = np.array(
            [r + [np.nan] * (max_cols - len(r)) for r in data_rows],
            dtype=float,
        )
        arr[arr == null_value] = np.nan

        columns = curve_names[: arr.shape[1]]
        for i, c in enumerate(columns):
            if i < arr.shape[1]:
                raw_data[c] = [
                    None if np.isnan(v) else float(v) for v in arr[:, i]
                ]
        fmt = "las"

    # ---- JSON ----
    elif ext == ".json":
        try:
            jdata = _json.loads(text)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid JSON: {exc}")

        if isinstance(jdata, dict):
            for key in ("data", "logs", "curves", "records"):
                if key in jdata and isinstance(jdata[key], dict):
                    jdata = jdata[key]
                    break

        for k, v in (jdata.items() if isinstance(jdata, dict) else {}.items()):
            if isinstance(v, list):
                columns.append(k)
                raw_data[k] = v
        fmt = "json"

    else:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unsupported extension '{ext}' for geo parsing. "
                "Supported: .csv, .tsv, .las, .json"
            ),
        )

    n_rows = max((len(v) for v in raw_data.values()), default=0)

    # Build canonical → original column mapping
    mapping: Dict[str, str] = {}
    for col in columns:
        canonical = _geo_resolve(col)
        if canonical and canonical not in mapping:
            mapping[canonical] = col

    def get_mapped(canon: str) -> List:
        orig = mapping.get(canon)
        return raw_data.get(orig, []) if orig else []

    data = {k: get_mapped(k) for k in _GEO_KEY_FIELDS if get_mapped(k)}
    clean_mapping = {k: v for k, v in mapping.items() if k in _GEO_KEY_FIELDS}

    return {
        "filename": filename,
        "format":   fmt,
        "n_rows":   n_rows,
        "columns":  columns,
        "mapping":  clean_mapping,
        "data":     data,
        "raw_data": raw_data,
    }


@app.post("/api/geoscience/ingest")
async def ingest_geoscience(files: List[UploadFile] = File(...)):
    """Ingest multiple well, seismic, surface, GRDECL, and history files."""
    from n2bio.geology import ingest_geoscience_files

    try:
        if not files or len(files) > 20:
            raise ValueError("Upload between 1 and 20 geoscience files per request.")
        uploaded = []
        total_bytes = 0
        for file in files:
            filename = file.filename or "upload"
            content = await file.read()
            total_bytes += len(content)
            if total_bytes > 50 * 1024 * 1024:
                raise ValueError("Combined geoscience uploads exceed 50 MiB.")
            uploaded.append((filename, content))
        return ingest_geoscience_files(uploaded)
    except (ImportError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/geophysics/invert")
def invert_seismic_properties(req: SeismicInversionRequest):
    """Create bootstrapped property volumes from seismic attributes and well ties."""
    from n2bio.geophysics import bootstrap_property_inversion

    try:
        return bootstrap_property_inversion(
            np.asarray(req.seismic_attribute, dtype=float),
            req.well_ties,
            n_realizations=req.n_realizations,
            random_seed=req.random_seed,
            thresholds=req.thresholds,
            correlation_length_cells=req.correlation_length_cells,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/geology/characterize")
def characterize_geology(req: GeologicalCharacterizationRequest):
    """Generate property ensembles, connectivity, and biological screening maps."""
    from n2bio.geology import characterize_property_ensemble

    try:
        return characterize_property_ensemble(
            req.mean_properties,
            uncertainty=req.uncertainty,
            n_realizations=req.n_realizations,
            random_seed=req.random_seed,
            suitability_criteria=req.suitability_criteria,
            fracture_indicator=req.fracture_indicator,
            fracture_threshold=req.fracture_threshold,
            correlation_length_cells=req.correlation_length_cells,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Parameter metadata (for GUI sliders/inputs)
# ---------------------------------------------------------------------------

_PARAM_META = {
    # Growth kinetics
    "mu_max":     {"label": "μ_max", "unit": "h⁻¹", "min": 0.001, "max": 0.5,   "step": 0.001, "scale": "linear", "group": "Growth"},
    "K_N2":       {"label": "K_N₂",  "unit": "mol/L","min": 1e-6,  "max": 1e-3,  "step": None,  "scale": "log",    "group": "Growth"},
    "K_S":        {"label": "K_S",   "unit": "mol/L","min": 1e-5,  "max": 1e-2,  "step": None,  "scale": "log",    "group": "Growth"},
    "Y":          {"label": "Y",     "unit": "g VSS/g COD","min": 0.01,"max": 0.5,"step": 0.01, "scale": "linear", "group": "Growth"},
    "b_decay":    {"label": "b_decay","unit":"h⁻¹",  "min": 0.0001,"max": 0.05,  "step": 0.0001,"scale":"linear",  "group": "Growth"},
    # Nitrogenase
    "K_I_H2":     {"label": "K_I,H₂","unit": "atm",  "min": 0.01,  "max": 2.0,   "step": 0.01,  "scale": "linear", "group": "Nitrogenase"},
    "K_I_NH4":    {"label": "K_I,NH₄","unit":"mol/L", "min": 0.001, "max": 1.0,   "step": 0.001, "scale": "linear", "group": "Nitrogenase"},
    "r_nit_max":  {"label": "r_nit,max","unit":"mol N₂/g VSS/h","min":0.01,"max":5.0,"step":0.01,"scale":"linear","group":"Nitrogenase"},
    # HC degradation
    "k_ali":      {"label": "k_ali", "unit": "h⁻¹",  "min": 1e-5,  "max": 1e-2,  "step": None,  "scale": "log",    "group": "HC Degradation"},
    "k_arom":     {"label": "k_arom","unit": "h⁻¹",  "min": 1e-6,  "max": 1e-3,  "step": None,  "scale": "log",    "group": "HC Degradation"},
    "K_I_arom":   {"label": "K_I,arom","unit":"mol/L","min": 1e-5,  "max": 1e-2,  "step": None,  "scale": "log",    "group": "HC Degradation"},
    "f_arom0":    {"label": "f_arom₀","unit": "-",    "min": 0.0,   "max": 0.8,   "step": 0.01,  "scale": "linear", "group": "HC Degradation"},
    "Y_HC_H2":    {"label": "Y_HC→H₂","unit":"mol H₂/g COD","min":0.05,"max":0.8,"step":0.01,"scale":"linear","group":"HC Degradation"},
    # NH4 biosynthesis
    "K_N_fixed":  {"label": "K_N,fixed","unit":"mol/L","min":1e-7, "max":1e-4,   "step": None,  "scale": "log",    "group": "Nitrogen"},
    "Y_N":        {"label": "Y_N",  "unit": "g N/g VSS","min":0.05,"max":0.3,   "step": 0.005, "scale": "linear", "group": "Nitrogen"},
}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8765, reload=True)
