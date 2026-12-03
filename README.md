# TOUGHREACT-N2Bio

**A Framework for Simulating Subsurface Biological Hydrogen Production**
via Nitrogen Fixation and Hydrocarbon Degradation Under Multiphase Flow Conditions

Extending CO2Bio (Shabani & Vilcáez, 2019) to N₂-Based Biotic Reservoir Systems

---

## Overview

N2Bio is a scientific Python framework for simulating coupled multiphase flow, geochemistry, and biological kinetics in depleted petroleum reservoirs under N₂ injection. The target application is *in-situ* biological H₂ production by a thermophilic, diazotrophic chassis organism (*Thermotoga* sp. expressing the FS406-22 *nif* cluster).

The framework is modelled on the TOUGHREACT-CO2Bio module (Shabani & Vilcáez, 2019) and extends it in three critical ways:

| Feature | CO2Bio | N2Bio v2 |
|---|---|---|
| Injected gas | CO₂ | **N₂** (direct nitrogenase substrate) |
| H₂ directionality | consumed intermediate | **obligate product** (two sources) |
| Hydrocarbon role | passive electron donor | **active**: HC_ali powers the system; HC_arom inhibits nitrogenase |
| N limitation | not modelled | **central feature**: N₂ injection relieves reservoir N-limitation |

The residual hydrocarbon pool in a depleted reservoir acts as the electron donor that powers nitrogen fixation, while nitrogen fixation unlocks that same HC pool as a growth substrate — a mutually enabling positive feedback unique to this system.

---

## Installation

```bash
git clone https://github.com/anabaena/subsurface.git
cd subsurface
pip install -e .
```

**Requirements:** Python ≥ 3.8, numpy ≥ 1.24, scipy ≥ 1.10, matplotlib ≥ 3.7, cvxpy ≥ 1.4

---

## Quick Start

```python
from n2bio import N2BioSimulation

# Default batch reactor: 85°C, 150 bar, 0.5 mol/kg NaCl
sim = N2BioSimulation.default_batch()
sol, phases = sim.run(t_end_hours=3000)

# Phase transitions
for i, ph in enumerate(phases):
    if i == 0 or phases[i] != phases[i-1]:
        print(f"t={sol.t[i]:.0f} h  Phase {int(ph)}: {ph.name}")

# Cumulative H₂ produced
print(f"Final cumulative H₂: {sol.y[6,-1]*1e6:.2f} μmol/L")
```

Custom conditions:

```python
from n2bio import N2BioSimulation, KineticParameters, ReservoirConditions, BiologicalState

params = KineticParameters(f_arom0=0.25, k_ali=8e-4)  # high aromatics, fast ali degradation
sim = N2BioSimulation.default_batch(T_C=90.0, P_bar=200.0, HC_total=8.0e-3)
sol, phases = sim.run(t_end_hours=5000)
```

---

## Module Structure

```
n2bio/
├── components.py           Component definitions (N₂, CO₂, H₂, NH₃, HC_ali, HC_arom, …)
├── thermophysics/
│   ├── eos.py              Peng-Robinson EOS (pure + mixture), fugacity, departure enthalpy
│   ├── solubility.py       Approximate Henry's law gas solubility in NaCl brine
│   ├── compositional.py    Local PR gas / Henry-law brine flash with component balance
│   ├── three_phase.py      Local PR gas/oil + Henry-brine equilibrium flash
│   └── viscosity.py        Friction-theory viscosity (Quiñones-Cisneros model) + Wilke mixing
├── kinetics/
│   ├── parameters.py       KineticParameters and ReservoirConditions dataclasses
│   ├── monod.py            Triple co-limitation Monod growth (HC_ali × NH₄⁺ × N₂)
│   ├── nitrogenase.py      Nitrogenase rate with H₂ and aromatic inhibition
│   └── hc_degradation.py   Two-pool HC model (aliphatic fermentation + aromatic inhibition)
├── geochemistry/
│   └── speciation.py       NH₃/NH₄⁺ acid-base speciation (Van't Hoff temperature correction)
├── transport/
│   ├── grid.py             1D IFDM grid (Narasimhan & Witherspoon 1976)
│   ├── flow.py             Multiphase Darcy flow, Brooks-Corey relative permeability
│   └── microbial.py        3D aqueous inoculum transport, retention, and colonization
├── simulation/
│   ├── state.py            BiologicalState dataclass (full ODE state vector)
│   ├── lifecycle.py        Lifecycle phase classifier (Phase 0–4)
│   ├── solver.py           N2BioBatchSolver — stiff BDF ODE integration
│   └── reservoir_3d.py     Reduced 3D aqueous transport + cell-local kinetics
│   └── compositional_3d.py Fully implicit 3D compositional gas/oil/brine solver
├── geology/
│   ├── ingest.py           LAS, SEG-Y, surfaces, GRDECL, and history readers
│   └── characterization.py Geological realizations and probability volumes
├── geophysics/
│   └── inversion.py        Well-tied seismic-attribute bootstrap
├── fba/
│   ├── manifold_fba.py     Matrix manifold FBA core (Grassmann · Stiefel · SPD)
│   └── bridge.py           BiologicalState → CommunityState unit-conversion bridge
└── verification/
    ├── stage1_thermo.py    PR EOS density, viscosity, and N₂ solubility benchmarks
    ├── stage2_flow.py      Multiphase flow and IFDM grid verification
    ├── stage3_kinetics.py  Monod, nitrogenase, HC degradation kinetic checks
    └── stage4_hc.py        Full batch lifecycle and H₂ yield quantitative verification
```

### 3D microbial inoculum transport and biological sweep

The transport module includes a structured 3D Cartesian-grid screening model
for microbial inoculum delivery through water-filled pore space. It tracks
suspended and attached biomass, directional advection/dispersion,
attachment/detachment, and optional growth and decay. WAG cycles can switch
aqueous injection on and off, and the model reports thresholded colonized pore
volume as biological sweep efficiency.

```python
from n2bio import simulate_microbial_transport_3d

result = simulate_microbial_transport_3d(
    nx=20, ny=10, nz=6,
    length_x_m=1000.0, length_y_m=500.0, length_z_m=60.0,
    porosity=0.15,
    water_saturation=0.8,
    inoculum_concentration_g_L=0.005,
    injection_duration_h=72.0,
    duration_h=30 * 24,
    dt_h=6.0,
    darcy_velocity_x_m_per_h=0.05,
    injection_mode="wag",
    wag_cycle_h=48.0,
    wag_water_fraction=0.5,
    foam_mobility_reduction_factor=1.0,
)
print(result["metrics"]["biological_sweep_efficiency"])
```

The dashboard exposes this as **Microbial Sweep 3D** and the API as
`POST /api/microbial-transport/run`. Cells are advected in the aqueous phase;
nitrogen gas is not assumed to carry bacteria. The foam mobility reduction
factor is currently an empirical dispersivity proxy, not a gas-foam flow or
phase-behavior model. This first 3D version uses a regular grid with uniform
properties; it does not yet import Petrel/ECLIPSE corner-point geometry or
heterogeneous property volumes. Growth, retention, dispersivity, and the
biomass cutoff must be calibrated to organism-specific core-flood data before
predictive field use. It does not yet couple biomass to hydrogen-generation
kinetics, permeability damage, or compositional multiphase flow.

### Geological ingestion and spatial characterization APIs

The geoscience workflow is exposed separately from the legacy single-file
well-log view. The dashboard's **Geological Data** tab includes a multi-file
project upload; characterization and inversion can then be called through
their documented API endpoints:

- `POST /api/geoscience/ingest` accepts multiple multipart files: LAS well
  logs, SEG-Y volumes, XYZ/CSV surfaces, GRDECL grids, and production-history
  CSVs. LAS curves and production records retain their source units;
  GRDECL `DIMENS`, `COORD`, `ZCORN`, `ACTNUM`, `PORO`, `PERMX/Y/Z`, `SWAT`,
  `SGAS`, `SOIL`, `NTG`, `SATNUM`, and `ROCKNUM` are supported. Standard SEG-Y
  import uses the optional `segyio` dependency (`pip install -e
  '.[geoscience]'`) and requires trace headers to describe a regular
  inline/crossline cube to emit `amplitude_volume_zyx`.
- `POST /api/geophysics/invert` bootstraps calibrated property volumes from a
  3D seismic attribute volume and at least three indexed well ties per
  property. It returns individual realizations, ensemble mean/standard
  deviation, and optional per-cell exceedance-probability volumes.
- `POST /api/geology/characterize` samples multiple 3D property realizations
  from mean and uncertainty volumes, computes probability of meeting
  caller-supplied suitability windows, and estimates largest-cluster
  connectivity from a fracture indicator or high-permeability proxy.

All cell volumes use `[z][y][x]` order. The compositional solver API accepts
optional `porosity_volume` and `permeability_volume_mD` arrays, so spatial
property volumes can be applied without changing its scalar-property request
or the older `/api/reservoir/run` behavior. Uploaded log/surface data are not
automatically interpolated into a grid; seismic-to-property mapping requires
explicit well ties. The inversion is a bootstrap linear attribute calibration,
not wave-equation inversion. GRDECL coordinates and properties retain their
supplied units. Production records retain source rate units and are not yet
converted into well controls.

These are ensemble/screening tools, not field-calibrated biological
probabilities. The ensemble uses a configurable isotropic Gaussian
correlation-length proxy, not a variogram-conditioned geological model.
Suitability probabilities mean the
fraction of realizations inside user-provided property windows; microbial
viability requires lab/field calibration data. Fracture connectivity is a
6-neighbour grid heuristic, not a discrete-fracture network. Request and
response limits are bounded to protect memory use.

### 3D reservoir transport and microbial production

The reservoir simulator and dashboard use a uniform Cartesian 3D grid with
`(z, y, x)` cell arrays. Its three-phase flow model solves a sparse pressure
equation with Corey relative permeabilities and Brooks-Corey capillary
potentials, advances water/oil/gas saturations, and transports phase-associated
species alongside cell-local microbial reactions. At each step, a conservative
cell-local flash repartitions N₂, CO₂, and H₂ between PR-EOS gas and
Henry-law brine at the local pressure and temperature. Gas volume is updated
from the flash and remaining oil volume is adjusted while conserving the
tracked hydrocarbon pseudo-component amounts.

```python
from n2bio import (
    BiologicalState,
    KineticParameters,
    ReservoirConditions,
    simulate_reservoir_3d,
)

result = simulate_reservoir_3d(
    KineticParameters(),
    ReservoirConditions(),
    BiologicalState(
        N2_aq=5e-4, NH4_aq=1e-4, HC_ali=4.25e-3,
        HC_arom=0.75e-3, X=0.005, P_N2=100,
    ),
    nx=20, ny=10, nz=6,
    length_x_m=1000, length_y_m=500, length_z_m=60,
    darcy_velocity_x_m_per_h=0.05,
    duration_h=720, dt_h=6,
)
print(result["metrics"])
```

The dashboard's **Reservoir 3D** view calls `POST /api/reservoir/run` and
displays XY depth slices and XZ sections over time. Requested Darcy velocities
are treated as targets and adaptively reduced when calculated pressure would
fall below 50% of the reference reservoir pressure (with a 1 bar minimum).
The model remains a prototype: it assumes uniform porosity, permeability,
initial saturations, and properties; omits gravity, well controls, and
heterogeneous/Petrel grid properties; and treats gas/brine transfer as
instantaneous local equilibrium. HC_ali and HC_arom remain nonvolatile
oil-phase pseudo-components; oil/gas equilibrium, water vapor, electrolyte
speciation, and high-pressure brine PVT are not modeled. Henry correlations
are approximate and need reservoir-specific calibration. Reported H₂ recovery
is gas plus aqueous x-boundary outflow, not validated well deliverability.
Calibrate the flow, transport, thermodynamics, and kinetics before predictive
use.

### Fully implicit 3D compositional solver (API)

`POST /api/compositional/run` is a separate, higher-cost simulator endpoint;
the existing **Reservoir 3D** dashboard continues to use the reduced model
above. This solver uses the 3D Cartesian grid as its common spatial framework,
with pressure, each explicit component's total moles, and aqueous volume as
cell unknowns. Backward-Euler component and water balances are coupled to
cell-local Peng–Robinson gas/oil equilibrium, fugacity-corrected Henry
partitioning for N₂/CO₂/H₂, capillary potentials, Corey relative
permeabilities, and closed-boundary finite-volume transport. Component and
water well-rate arrays provide signed cell sources (positive injection,
negative production); the solver does not yet impose pressure/rate well
controls or couple microbial reaction kinetics.

The explicit inventory has 16 species in the exact order returned as
`component_names`: N₂, CO₂, H₂, methane, ethane, propane, n-butane, n-pentane,
n-hexane, n-heptane, n-octane, benzene, toluene, o-xylene, m-xylene, p-xylene.
Every request must provide a cell array for all 13 molecular hydrocarbons,
using explicit zero arrays for absent species. Hydrocarbon species stay
explicit in the EOS; no aggregate oil surrogate or inferred split from
`HC_ali` / `HC_arom` is performed. Callers construct any microbial source
rates externally.

Request example (each nested array is ordered `[z][y][x]`; `component_moles`
values are mol/cell, `water_volume_l` is L/cell, and rate arrays are per hour):

```json
{
  "nx": 2, "ny": 2, "nz": 2,
  "length_x_m": 2, "length_y_m": 2, "length_z_m": 2,
  "porosity": 0.02, "permeability_mD": 50,
  "initial_pressure_bar": 150, "temperature_C": 85,
  "salinity_mol_L": 0.5, "duration_h": 1, "dt_h": 1,
  "component_moles": {
    "N2": [[[0.1, 0.1], [0.1, 0.1]], [[0.1, 0.1], [0.1, 0.1]]],
    "methane": [[[0.2, 0.2], [0.2, 0.2]], [[0.2, 0.2], [0.2, 0.2]]],
    "ethane": [[[0, 0], [0, 0]], [[0, 0], [0, 0]]],
    "propane": [[[0, 0], [0, 0]], [[0, 0], [0, 0]]],
    "n-butane": [[[0, 0], [0, 0]], [[0, 0], [0, 0]]],
    "n-pentane": [[[0, 0], [0, 0]], [[0, 0], [0, 0]]],
    "n-hexane": [[[0, 0], [0, 0]], [[0, 0], [0, 0]]],
    "n-heptane": [[[0, 0], [0, 0]], [[0, 0], [0, 0]]],
    "n-octane": [[[0, 0], [0, 0]], [[0, 0], [0, 0]]],
    "benzene": [[[0, 0], [0, 0]], [[0, 0], [0, 0]]],
    "toluene": [[[0, 0], [0, 0]], [[0, 0], [0, 0]]],
    "o-xylene": [[[0, 0], [0, 0]], [[0, 0], [0, 0]]],
    "m-xylene": [[[0, 0], [0, 0]], [[0, 0], [0, 0]]],
    "p-xylene": [[[0, 0], [0, 0]], [[0, 0], [0, 0]]]
  },
  "water_volume_l": [[[0.7, 0.7], [0.7, 0.7]], [[0.7, 0.7], [0.7, 0.7]]],
  "component_well_rates_mol_h": {},
  "n_snapshots": 2
}
```

For reproducible input preparation, use the exported
`COMPOSITIONAL_COMPONENT_NAMES` list. Grids are currently limited to 64 cells;
larger simulations require solver performance work. Hydrocarbon critical
properties are linked to NIST Chemistry WebBook entries in
`n2bio/components.py`. Pure-water CO₂/H₂ Henry references follow Sander (2023)
and Fernández-Prini et al. (2003), but salting-out corrections remain
screening estimates and the high-pressure brine extrapolation is unvalidated;
the API reports this limitation rather than assigning a numerical confidence
interval unsupported by data. Hydrocarbon aqueous partitioning is omitted.
Available PR binary interactions are sourced from
ChemSep and AGA/ISO; missing pairs are assumed zero only as an explicit
fallback and are returned in `thermodynamics.uncalibrated_binary_interactions`.
The capillary potential is an empirical saturation function with a
permeability-based entry-pressure heuristic, not a calibrated rock-type
correlation; run sensitivity cases with independently justified parameters
before interpreting forecasts.
Hydrocarbon dissolution in water, electrolyte speciation, gravity, imported
corner-point grids, microbial coupling, and validated field-well recovery are
not yet represented. This endpoint is a research prototype, not a calibrated
field forecasting tool. Nonlinear updates are bounded; on nonlinear or local
flash failure, the solver rejects the step and halves its timestep up to eight
times by default. Exhausted retries raise a convergence error; no partial or
success-shaped result is returned. `metrics` reports rejected attempts and
the smallest accepted timestep.

---

## Biological Lifecycle Phases

The coupled N₂-fixation / HC-fermentation system passes through five phases in a depleted reservoir:

| Phase | Name | Dominant process | Key state |
|---|---|---|---|
| 0 | Inoculation lag | Cell attachment; no fixed N | [NH₄⁺] ≪ K_N_fixed; μ ≈ 0 |
| 1 | N₂ fixation bootstrap | Nitrogenase active; [NH₄⁺] accumulates | r_HC increasing; f_arom low |
| 2 | Peak production | Max biomass; both H₂ pathways at capacity | P_H₂ near K_I_H₂ threshold |
| 3 | HC depletion / aromatic inhibition | HC_ali exhausted; f_arom rising | r_nit declining |
| 4 | Biological senescence | Electron donors exhausted; X decaying | H₂ → 0 |

---

## Component System (9 components)

| Component | Phase(s) | Role |
|---|---|---|
| N₂ | Gas + aqueous | **Primary** injected substrate; nitrogenase feedstock |
| CO₂ | Gas + aqueous | Present as EOR gas / metabolite |
| H₂ | Gas + aqueous | Obligate product of nitrogenase; also from dark fermentation |
| NH₃/NH₄⁺ | Aqueous | Co-product of fixation; biosynthesis substrate |
| HC_ali | Aqueous + adsorbed | Aliphatic pool; electron donor; fermented by Thermotoga |
| HC_arom | Aqueous + adsorbed | Aromatic pool; inhibits nitrogenase at elevated concentrations |
| H₂O | Liquid | Formation brine solvent |
| NaCl | Aqueous/solid | Salinity; Setschenow salting-out of gases |

Primary variable vector: `[P, X_NaCl, Z_N₂, Z_CO₂, Z_H₂, Z_NH₃, C_HC_ali, C_HC_arom, T]`

---

## Metabolic and community FBA (`n2bio.fba`)

The hand-built four-guild networks in `manifold_fba.py` are reduced teaching
models. They are useful for lifecycle demonstrations and regression fixtures,
but they are not genome-scale organism reconstructions.

### SBML multi-organism models

`community.py` loads and validates SBML-FBC models through COBRApy's
`validate_sbml_model` pipeline, captures model metadata and grouped validation
messages, namespaces each organism's intracellular network, and
maps declared extracellular metabolites into one mass-balanced community pool.
Source boundary reactions are replaced with community-level environment
exchanges. Cross-feeding and competition are therefore constraints inside one
joint optimization problem.

The dependency is pinned to OpenCOBRA/cobrapy commit
`327e9b6a744db452862b70f848e7818dca22641d` so installations use the reviewed
upstream implementation reproducibly.

```python
from n2bio.fba import (
    build_community_model,
    load_sbml_organism,
    solve_community,
)

diazotroph = load_sbml_organism(
    "models/diazotroph.xml",
    organism_id="diazotroph",
    biomass_reaction="BIOMASS_DIAZO",
)
methanogen = load_sbml_organism(
    "models/methanogen.xml",
    organism_id="methanogen",
    biomass_reaction="BIOMASS_METH",
)

community = build_community_model(
    [diazotroph, methanogen],
    metabolite_mapping={
        "h2_e": "h2",
        "co2_e": "co2",
        "ch4_e": "ch4",
    },
    medium={
        "h2": (-10.0, 1000.0),
        "co2": (-10.0, 1000.0),
        "ch4": (0.0, 1000.0),
    },
    minimum_growth={"diazotroph": 0.01, "methanogen": 0.01},
)
solution = solve_community(community)
```

`fixed_abundances` adds SteadyCom-style biomass-contribution ratios. The
`solve_cooperative_tradeoff` helper retains a requested fraction of maximum
community productivity and then maximizes the weakest member. For changing
extracellular pools, `simulate_dynamic_community` performs finite-pool dynamic
FBA with biomass updates for a fixed-composition community.

Grassmann and SPD analysis should use declared shared coordinates. The SBML
API provides `aligned_exchange_flux_matrix` and `aligned_flux_covariance` for
repeated solutions in a caller-specified metabolite order.

### Reservoir-cell coupling

`cell.py` loads SBML-FBC or COBRA JSON members from a JSON manifest. Each
reservoir solute is mapped to an exact organism exchange reaction. Unmapped
substrates remain closed. A cell step constrains joint community uptake by the
available mol/L inventory, permits same-step cross-feeding, and returns signed
solute rates in mol/L/hour. Mobile and attached biomass are tracked separately
in gDW/L while both contribute to the cell's fixed composition.

```python
from n2bio.fba import (
    ReservoirCellState,
    load_configured_organisms,
    load_species_manifest,
    solve_reservoir_cell,
)

species = load_species_manifest("models/species.json")
organisms = load_configured_organisms(species)
state = ReservoirCellState(
    solutes={"glucose": 0.002, "acetate": 0.0},
    mobile_biomass={"producer": 0.03, "consumer": 0.04},
    attached_biomass={"producer": 0.02, "consumer": 0.01},
    temperature_c=35.0,
    ph=7.2,
    total_ammonia_n=0.01,
)
result = solve_reservoir_cell(species, organisms, state, dt_hours=0.25)
state = result.state
```

The manifest requires `organism_id`, `model_path`, `biomass_reaction`, and an
`exchanges` object mapping canonical reservoir names to exact reaction IDs.
Optional `cardinal_temperatures_c` and `ammonia_response` fields activate
temperature selection and NH3-dependent ATP-maintenance or MCR bounds. These
adjustments are clipped to each source model's native reaction bounds.

### Fracture–matrix reactions and production economics

`simulate_fracture_matrix` advances dissolved solutes in fixed water volumes.
Prescribe water flow along fractures in L/h and matrix–fracture exchange
conductance in L/h. Injection, production, and fracture flow must balance in
each compartment. Each step transports solutes, equilibrates the enabled mineral
assemblage, then solves the local community FBA problem. Biomass stays in its
assigned cell. Decrease `dt_h` to check sensitivity to this splitting order.

The following closed-inventory H₂ recovery example uses illustrative volumes,
rates, a concentration-product Ksp, and economic assumptions.

```python
from n2bio import simulate_fracture_matrix
from n2bio.economics import EconomicTerms, ProductionCase, evaluate_project
from n2bio.fba import ReservoirCellState
from n2bio.geochemistry.minerals import BinaryMineral
from n2bio.simulation.fracture_matrix import ExchangeLink, FractureFlow, WaterBoundary

empty = ReservoirCellState({}, {})
history = simulate_fracture_matrix(
    cells={"rock": ReservoirCellState({"H2_aq": 0.001}, {}),
           "inlet": empty, "outlet": empty},
    water_l={"rock": 10, "inlet": 1, "outlet": 1},
    links=[ExchangeLink("rock", "inlet", conductance_l_h=0.5)],
    fracture_flows=[FractureFlow("inlet", "outlet", rate_l_h=1)],
    wells={"inlet": WaterBoundary(inflow_l_h=1, outflow_l_h=0, feed_mol_l={}),
           "outlet": WaterBoundary(inflow_l_h=0, outflow_l_h=1, feed_mol_l={})},
    minerals=[BinaryMineral("calcite", "Ca_aq", "CO3_aq", ksp=1e-6)],
    solid_mol={"rock": {"calcite": 0.002}},
    dt_h=0.25, steps=96,
)
recovered_mol = history["snapshots"][-1]["recovered_H2_mol"]
assert 0 < recovered_mol < 0.01
economics = evaluate_project(ProductionCase(history, EconomicTerms(h2_usd_kg=3.0)))
```

To enable FBA, pass `community=load_species_manifest(path)` and supply
biomass under the manifest organism IDs in the relevant cells. Use `H2_aq`
for a mapped dissolved-hydrogen exchange. Mineral definitions use free-ion
concentrations, one mole of each ion per mole of solid, and a user-supplied
effective Ksp. A zero initial solid amount permits precipitation. Competing
phases can share ions. Temperature, pH and the optional ammonia-response input
are prescribed. Salinity-dependent activities, porosity feedback and
pressure-calculated fracture flows remain outside this compartment model.

`evaluate_project` also accepts the snapshots from `simulate_reservoir_3d`
through `ProductionCase`. Revenue uses changes in cumulative recovered H₂.
Set the sales fraction, processing cost per recovered kg, hourly operating
cost, initial capital and effective annual discount rate in `EconomicTerms`.
Incremental oil barrels and additional costs can be supplied per interval.
`rank_projects(cases, capital_budget_usd=...)` compares supplied cases on the
same time horizon and returns eligible case names and NPVs in descending
order. Include a zero-investment case when deferral is an option.

### Reduced four-guild demonstration

The `fba` subpackage adds constraint-based stoichiometric modelling of the full
four-guild reduced model on three Riemannian manifolds, complementing the
kinetic ODE model with steady-state flux analysis.

### Geometric enhancements over standard LP-FBA

| Manifold | Role |
|---|---|
| **Grassmann Gr(k, n)** | Each guild's null space is a point on Gr(k, n). Geodesic distance between guilds quantifies metabolic complementarity. The lifecycle trajectory is a geodesic path across phases. |
| **Stiefel V_{n,k}** | Orthonormal null-space bases live on V_{n,k}. Riemannian gradient descent stays in null(S) exactly — no LP re-projection needed. |
| **SPD Sym⁺(n)** | Regularized exchange-flux second moments live on Sym⁺(n). Repeated aligned samples support covariance analysis. |

### Guilds and exchange metabolites

| Guild | Chassis | Primary reaction |
|---|---|---|
| 0 Diazotroph | *Thermotoga* | N₂ fixation + dark fermentation |
| 1 Hydrogenotroph | Methanogen | H₂ + CO₂ → CH₄ |
| 2 SRB | Sulfate reducer | H₂/HC + SO₄²⁻ → H₂S |
| 3 Aromatic degrader | HC degrader | HC_arom detoxification |

Exchange pool (9 shared metabolites): N₂_aq, NH₄, H₂_aq, CO₂_aq, HC_ali, SO₄, H₂S, HC_arom, CH₄.

### Quick start — standalone FBA

```python
import numpy as np
from n2bio.fba import CommunityState, run_community_fba, lifecycle_scan

# Single phase (Phase 2 — peak production)
state = CommunityState(
    biomass_fractions=np.array([0.55, 0.20, 0.15, 0.10]),
    NH4_conc=2.0, SO4_conc=1.0,
    H2_partial_pressure=0.20, HC_arom_conc=0.25,
    lifecycle_phase=2,
)
result = run_community_fba(state, use_manifold=True)

from n2bio.fba import print_community_report
print_community_report(result, state)

# Full lifecycle scan (Phases 0 → 4)
scan = lifecycle_scan(n_phases=5, use_manifold=True)
from n2bio.fba import print_lifecycle_summary
print_lifecycle_summary(scan)
```

### Bridge from kinetic simulation

```python
from n2bio import N2BioSimulation
from n2bio.fba import run_community_fba
from n2bio.fba.bridge import state_to_community

sim = N2BioSimulation.default_batch()
sol, phases = sim.run(t_end_hours=3000)

# Find first Phase-2 snapshot and run FBA on it
idx = next(i for i, p in enumerate(phases) if int(p) == 2)
from n2bio.simulation.state import BiologicalState
bio = BiologicalState.from_array(sol.y[:, idx], sim.conditions)
community_state = state_to_community(bio, lifecycle_phase=2, SO4_conc_mM=1.0)
result = run_community_fba(community_state)
```

### N-S coupling in the FBA layer

`_exchange_bounds_from_state` encodes the same N–S competition that drives the
kinetic model:

```
# Diazotroph: nitrogenase flux capped by H₂ and HC_arom inhibition
nit_max = 10 × K_I_H₂/(K_I_H₂ + P_H₂) × K_I_arom/(K_I_arom + [HC_arom])

# SRB: dissimilatory SO₄ pool reduced as NH₄ drives OAS synthesis
SO₄_available = SO₄_total × (1 − 0.65 × NH₄/(K_OAS + NH₄))
```

---

## Key Kinetic Equations

**Complete growth rate (triple co-limitation):**

```
μ = μ_max × [HC_ali]/(K_S + [HC_ali]) × [NH₄⁺]/(K_N_fixed + [NH₄⁺]) × [N₂]_aq/(K_N₂ + [N₂]_aq)
```

**Nitrogenase rate with dual inhibition:**

```
r_nit = r_nit_max × [N₂]_aq/(K_N₂ + [N₂]_aq) × K_I_H₂/(K_I_H₂ + P_H₂) × K_I_arom/(K_I_arom + [HC_arom]_aq)
```

**HC pool evolution:**

```
d[HC_ali]/dt  = −k_ali  × [HC_ali]  × X    (fermentative consumption)
d[HC_arom]/dt = −k_arom × [HC_arom] × X    (slow thermolytic transformation)
f_arom        = [HC_arom] / ([HC_ali] + [HC_arom])   (computed dynamically per cell)
```

**Total H₂ production (two sources):**

```
r_H₂_total = r_nit × X  +  k_ali × [HC_ali] × X × Y_HC→H₂
              ↑ nitrogenase      ↑ dark fermentation (Thauer limit)
```

---

## Running Tests

```bash
# Unit tests
python -m pytest tests/ -v

# Individual test suites
python tests/test_eos.py
python tests/test_kinetics.py
python tests/test_lifecycle.py

# Verification stages
python -m n2bio.verification.stage1_thermo
python -m n2bio.verification.stage2_flow
python -m n2bio.verification.stage3_kinetics
python -m n2bio.verification.stage4_hc
```

---

## Examples

```bash
# Batch reactor (well-mixed single cell)
python examples/batch_reactor.py

# With plots (requires matplotlib)
python examples/batch_reactor.py --plot

# 1D reservoir column (operator-split transport + reaction)
python examples/reservoir_1d.py --plot
```

---

## Verification Strategy (5 Stages)

| Stage | Approach | Target accuracy |
|---|---|---|
| 1 | PR EOS vs NIST REFPROP; N₂ solubility vs Battino (1982) | < 2% density; < 5% viscosity |
| 2 | IFDM flow vs analytical solution; mass balance closure | Saturation fronts within 3% |
| 3 | Monod / nitrogenase / HC kinetics at theoretical limits | Machine precision for analytical tests |
| 4 | Batch reactor H₂ yield vs Thermotoga CSTR data | < 15% cumulative H₂ error |
| 5 | Field-scale mass balance and phase-lifecycle ordering | < 0.01% mass balance error |

---

## Key Parameters

| Parameter | Default | Description |
|---|---|---|
| `mu_max` | 0.08 h⁻¹ | Max diazotrophic growth rate |
| `K_N2` | 0.05 mmol/L | N₂ half-saturation constant |
| `K_S` | 0.5 mmol/L | HC_ali half-saturation constant |
| `K_I_H2` | 0.3 atm | H₂ inhibition on nitrogenase |
| `K_I_arom` | 0.5 mmol/L | Aromatic HC inhibition on nitrogenase |
| `k_ali` | 0.01 d⁻¹ | Aliphatic HC first-order degradation rate |
| `k_arom` | 0.0005 d⁻¹ | Aromatic HC transformation rate |
| `f_arom0` | 0.15 | Initial aromatic fraction of HC pool |
| `Y_HC_H2` | 0.35 mol H₂/g COD | Thermotoga dark fermentation H₂ yield |

---

## References

**Primary framework:**
- Shabani, B. & Vilcáez, J. (2019). TOUGHREACT-CO2Bio. *J. Nat. Gas Sci. Eng.* 63, 85–94.

**HC degradation and N fixation:**
- Knowles, R., Wishart, C. & Sargeant, E.I. (1977). *Environment Research* 13(3), 422–432.
- Foght, J. (2010). In *Handbook of Hydrocarbon and Lipid Microbiology*, pp. 1661–1668. Springer.
- Pradhan, N. et al. (2021). *Bioresource Technology* 332, 125127.


**Thermophysical:**
- Peng, D.-Y. & Robinson, D.B. (1976). *Ind. Eng. Chem. Fundam.* 15, 59–64.
- Fernandez-Prini, R. et al. (2003). *J. Phys. Chem. Ref. Data* 32, 903–916.
- Quiñones-Cisneros, S.E. et al. (2000, 2001). *Fluid Phase Equilibria* 169, 249–276; 178, 1–16.

---

*ANABAENA — TOUGHREACT-N2Bio Framework v2.0 — Confidential*
