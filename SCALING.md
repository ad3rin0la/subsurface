# N2Bio scalable compositional transport and genome-scale community FBA

This branch adds two complementary *experimental* field-scale backends while preserving the original fully implicit Peng--Robinson/Henry `n2bio/simulation/compositional_3d.py` and COBRApy `n2bio/fba/community.py` / `n2bio/fba/cell.py` reference implementations.

## Physical solver (`n2bio.scaling.compositional`)

`SparseCompositionalTransport` accepts spatial rock arrays and a molecular component inventory, computes a sparse Cartesian pressure solve (conjugate gradients + Jacobi preconditioning), then conservative three-phase upwind transport with CFL-controlled subcycling, explicit composition of production wells, and mass-balance certificates. Phase state can be initialized from the existing `flash_three_phase` using `partition_from_flash`.

**Boundary:** This original `SparseCompositionalTransport` class is still frozen-phase/operator-split. For EOS-reflashing dynamics use the new `ReflashingCompositionalTransport` or the public compositional API `backend='eos_split'` below. Neither mode is equivalent to the fully implicit EOS solver.

```python
from n2bio.scaling import PhaseState, SparseCompositionalTransport
import numpy as np
s = SparseCompositionalTransport((2, 50, 100), (1, 1, 1), .2, 1e-13,
       PhaseState(np.array([[0,0,0.3],[0,0,0],[1,1,.7]]), np.array([.25,0,.75])))
inv = np.ones((3, s.n))
inv_new, p_new, recovered, report = s.advance(inv, np.full(s.n, 15e6), 0.1)
assert report['max_abs_balance_mol'] < 1e-7
```


## Dynamic native EOS re-equilibration and >64-cell API

`n2bio.scaling.eos.ReflashingCompositionalTransport` now evaluates the **existing actual** Peng–Robinson gas/oil and fugacity-corrected Henry brine flash **before and after every macro timestep**. It reconstructs phase-component fractions, phase saturations and sparse phase mobilities from the updated pressure and composition. Repeated **exactly identical** cell states are flashed only once; no approximate clustering or change of thermodynamics is used. Water-volume transport uses the same water-phase Darcy flux and production split.

`simulate_compositional_reservoir_3d(..., backend='eos_split')` explicitly selects this sparse backend and accepts more than 64 cells. The previous `backend='fully_implicit'` remains the default and retains its 64-cell resource guard. The EOS-split path is **not fully implicit** and does **not** solve simultaneous pressure/phase/volume closure. It fails rather than silently accepting pore-fluid volume mismatch larger than `eos_max_relative_volume_error`. A mismatch can arise because the pressure equation currently uses a simplified compressibility storage term rather than derivatives of EOS fluid volumes; timestep reduction cannot always fix this. Full-physics field-scale pressure/volume Newton–Krylov coupling remains a separate development objective.

```python
from n2bio.simulation.compositional_3d import simulate_compositional_reservoir_3d
# Pass chemically consistent 16-component inventories and water volumes with
# initial EOS closure, grid geometry and rock properties.
result = simulate_compositional_reservoir_3d(
    inventory, water_l, nx=5, ny=5, nz=5,
    length_x_m=5., length_y_m=5., length_z_m=5.,
    porosity=porosity, permeability_m2=50e-15,
    initial_pressure_bar=150., temperature_k=358.15,
    salinity_mol_l=0.5, duration_h=1., dt_h=0.1,
    backend='eos_split', snapshot_mode='totals',
    eos_max_relative_volume_error=0.01)
print(result['metrics']['native_eos_flash_calls'])
```

The `eos_split` well interface requires a volumetric well source in m³/h (positive injection, negative production), with nonnegative injected molecular species in mol/h and separately injected water in L/h. Produced composition is calculated from local phase inventories. This differs deliberately from the fully implicit rate interface; negative species-specific well rates are rejected to avoid double-counting production. For positive chemical injection the volumetric source is mandatory. An operator must verify consistency of the injection fluid density and surface mass balance. Brine salting-out and missing PR binary interactions remain incompletely calibrated, and aqueous hydrocarbon partitioning is absent.

Large uniform-grid flash reuse is an exact-state numerical benchmark, **not** proof of efficient EOS evaluation for 100,000 unique heterogeneous cells. PR/Henry flashes still run in Python per unique local thermodynamic state. The current scaling approach should not be used for field production forecasts without calibration and pressure-volume convergence tests.

## FBA (`n2bio.fba.scalable`)

`ScalableCommunityFBA.from_community(community, uptake_ceiling_flux=1000.)` compiles the **existing** COBRApy/optlang community model's linear objective, individual variable bounds, all stoichiometric, abundance and custom linear constraints into SciPy sparse matrices. The runtime adds finite-inventory uptake bounds for each reservoir cell, solves exact distinct uptake environments with HiGHS and broadcasts their results to repeated cells. Thus it retains SBML as the metabolic source of truth, and does not duplicate individual organism networks. Results contain exchange/growth fluxes and equality, inequality and inventory violation certificates.

Example:

```python
from n2bio.fba.scalable import ScalableCommunityFBA
batch = ScalableCommunityFBA.from_community(existing_community_model)
# rows follow batch.lp.exchange_names, columns are reservoir cells
result = batch.solve_cells(solute_concentrations_mol_l,
                           total_biomass_gdw_l, dt_h=1., max_unique=10000)
```

**Boundary:** This does not yet provide an in-place mutable LP or GPU FBA. Exactly identical uptake-limit vectors share solves, with no uncontrolled approximation; 100k entirely different cell environments would still require 100k LP solves, and `max_unique` rejects workloads exceeding the explicit budget. Biomass community fractions, thermodynamic/enzyme constraints, temperature response and ATP maintenance must be present in the *compiled* community model; rebuilding is required when these change. The uptake ceiling is an explicit modeling assumption (default 1000 mmol/gDW/h); specify a defensible limit or incorporate measured transporter limits. No claim of verified anaerobic methane oxidation is made. COBRApy integration testing requires the community extra and a curated model.

## Tests and benchmarks

`pytest -q tests/test_scaling.py tests/test_eos_scaling.py`. Tests cover closed-system conservation, injection and production, nonnegative inventories, FBA exact-equivalent uptake limits, LP reuse at 100k cells, 10k-cell pressure/transport and invalid phase allocations. Run the optional 100k-cell physical benchmark with a flat pressure initialization as a **numerical smoke test**, not an EOS validation:

```python
from n2bio.scaling import PhaseState, SparseCompositionalTransport
import numpy as np
s = SparseCompositionalTransport((4, 100, 250), (1,1,1), .2, 1e-13,
    PhaseState(np.array([[.1,0,.3],[0,1,0],[.9,0,.7]]), np.array([.25,.25,.5])))
nnew, pnew, recovered, report = s.advance(np.ones((3,s.n)), np.full(s.n,15e6), .1)
print(report)
```

## Next production integration

1. Accelerate per-unique-state native EOS flashes and calibrate the thermodynamic temperature, pressure and brine validity envelope; the local reflash/error certificate now exists.
2. Build a fully implicit component-pressure sparse Newton-Krylov/CPR formulation (beyond the currently fixed phase fractions).
3. Replace exact-only FBA state matching with certified active-set/regime reuse, with local LP fallback and explicit error budgets; benchmark a curated iLJ478 and a mixed community.
4. Couple FBA exchange to phase-specific dissolved inventories and biomass elemental growth/decay; validate lab brine and core-flood data.
5. Benchmark full 10k/100k-cell *coupled EOS+genome-scale* performance and production KPIs. No such full-physics result is claimed here.

## Reproducible 16-component benchmark

Run `PYTHONPATH=. python examples/scaling_benchmark.py --cells 10000 100000` to print JSON including timings, component balance, pressure span and unique LP solves. This exercises sixteen transported components and eight distinct toy FBA LPs, and is **not** a full multicomponent nonlinear EOS or a validated genome-scale metabolic benchmark.

## Adaptive conservative source/EOS coupling

`n2bio.scaling.AdaptiveEOSCoupler` wraps
`ReflashingCompositionalTransport` for a **closed-boundary**, isothermal
simulation. A caller supplies an existing source model (not a new FBA model)
and explicit element matrices in mol element/mol fluid component and
mol element/g dry biomass. The callback receives the current inventories,
freshly flashed aqueous component moles and trial timestep. Its net rates
must conserve every declared element per cell across fluid, species-specific
biomass and a separate retained-material ledger. The integrator rejects
nonconservative rates, negative inventories and net uptake exceeding the
available aqueous inventory rather than clipping those sources.

The driver reuses the native phase split and sparse transport, estimates local
temporal error by comparing a full step to two half steps (including aqueous
volume), accepts the finer result, and restores phase/water state on rejection.
A failing call restores the starting internal flow state. The callback must
be deterministic and must not have side effects. The biomass/retained pools
are immobile here; any decay products must be supplied by the callback.
The caller is responsible for complete element matrices (including any other
tracked pools), correct rate units and physical source provenance. A net uptake
check does not constrain gross simultaneous uptake/secretion by individual
organisms.

### Measured smoke benchmarks (Python 3.12, NumPy 2.3.5, SciPy 1.17.0)

Run: `PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python examples/coupled_benchmark.py`.

| Metric | 10,000 cells | 100,000 cells |
|---|---:|---:|
| Grid (z,y,x) | 10×20×50 | 20×50×100 |
| Initial distinct fluid/EOS states | 8 | 8 |
| Setup, seconds | 0.422 | 0.851 |
| Coupled advance, seconds | 27.536 | 69.453 |
| Simulated duration, hours | 0.1 | 0.1 |
| Accepted/rejected macrosteps | 5 / 3 | 5 / 3 |
| Max relative declared tracer ledger residual | 3.29e-16 | 2.63e-16 |
| Max absolute component balance, mol | 5.14e-11 | 2.98e-9 |
| Max accepted-trial relative pore-volume error | 0 | 0 |

These runs contain spatial variation in permeability, porosity, fluid
composition, and two synthetic immobile biomass inventories. The pressure is
uniform; Darcy flux and fluid source rates are zero. The synthetic decay ledger
is NOT a biological experiment, genome-scale FBA, or a complete chemical
element matrix. The 240 counted transport flash evaluations per run exclude
rejected trials and the extra source-state flashes. Exact-state reuse is
substantial; this is not a 100k distinct-state flowing reservoir benchmark.
Timings are wall-clock measurements on the local execution environment with no
hardware normalization. A small native EOS test separately exercises changing
aqueous composition and reflash; another test exercises nonzero pressure-driven
transport using the artificial flash fixture.

### Verification and gaps

The local environment lacks cvxpy and COBRApy, so the standard package imports
and full regression suite could not run. Focused tests were executed with
ordinary Python namespace imports pointing to the actual checked-out numerical
modules, bypassing only the eager top-level and simulation/FBA package
initializers; no numerical module was mocked by that harness. The normal CI
suite imports the package and includes the new tests automatically.

This is a source-model interface, not a direct adapter for `community.py`,
`cell.py`, or `scalable.py`. It does **not** remove the legacy fully implicit
64-cell limit, solve simultaneous pressure/volume closure, implement well
operations, transport microbial species, or calibrate source kinetics. EOS
volume-closure failures cause timestep reduction, not pressure correction.
A heterogeneous flowing 100k distinct-state EOS/FBA benchmark, validated
biological source mapping, and coupled pressure-volume nonlinear solve remain
open development work.

## Flowing heterogeneous gas/brine benchmark

Run `OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python examples/flowing_benchmark.py`.
The opt-in GasBrineTransport subclass uses the same PR parameters, interaction
matrix and brine Henry correlations as the scalar flash. Each cell has its own
initial pressure, composition, permeability and water volume. The three rows
are N2, H2 and methane. Positive methane and the supercritical all-vapor Wilson
branch are required. Methane dissolution is omitted as in the scalar model.
Use the existing three-phase backend for oil or other components.

Measured local wall times for 0.025 h of closed flow, excluding setup.
Both grids accepted three steps and rejected one. Net methane redistribution
is half the sum of absolute cell inventory changes, excluding recirculation.

| Cells | Setup s | Advance s | Pressure span kPa | Net methane redistributed mol | Peak relative volume mismatch |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.054 | 1.036 | 99.95 → 19.53 | 794.15 | 0.000962 |
| 100,000 | 0.519 | 9.842 | 100.00 → 23.82 | 7,980.13 | 0.000977 |

Maximum final relative N/H/C ledger imbalance was 1.87e-16 or less.
The synthetic callback transfers dissolved N2 and material from two declining
immobile biomass pools to retained inventories. Only declared elements are
audited. Brine water is tracked separately. There is no community LP solve,
well operation or biological calibration. Pressure uses split storage with
a 0.002 relative volume rejection threshold. These measurements do not
establish long-time accuracy or performance for oil-bearing reservoirs.
The unit tests compare 15 states to the native scalar flash.

## Persistent recursive pressure solver

Call `hierarchy = flow.enable_recursive_pressure()` on a sparse, reflashing or gas/brine flow instance before advancing. The default solver is unchanged. Inspect `hierarchy.last`, `hierarchy.solves` and `hierarchy.builds` for diagnostics. Counters include trial solves.

* Compose extensive inventories with `hierarchy.compose(moles, level=1)`. Partial blocks at boundaries preserve totals.
* Compress the pressure equation using Galerkin projection on nested 2×2×2 blocks.
* Correct fine-grid residuals with symmetric multigrid and conjugate gradients. Check the final residual against the original system.
* Inherit the caller's pressure for each trial. Reuse the spatial hierarchy and reuse the numerical preconditioner only when the CSR structure and values match exactly. Retries always start from the supplied pressure.

Run `OPENBLAS_NUM_THREADS=1 python -m examples.recursive_pressure`. Local medians of three cold solves including hierarchy setup, fixed phase fractions and heterogeneous permeability, relative residual tolerance 1e-9.

| Cells | Step h | Default s | Recursive s |
|---:|---:|---:|---:|
| 10,000 | 0.025 | 0.00541 | 0.01019 |
| 10,000 | 10 | 0.02244 | 0.02215 |
| 100,000 | 0.025 | 0.06245 | 0.06830 |
| 100,000 | 10 | 0.51790 | 0.17097 |

The largest pointwise difference from baseline was 0.017 Pa or less. These are pressure-only tests. Timesteps here characterize matrix conditioning and do not establish coupled timestep accuracy. Fixed geometric blocks accelerate pressure correction only. EOS, transport and biological inventories remain on the fine grid. No adaptive spatial refinement or PERC dependency is introduced.

## Adaptive gas/brine regions, temporal reuse, LP caching and device pressure

Use `from n2bio.scaling.adaptive import AdaptiveGasBrineTransport` with the same arguments as GasBrineTransport. Spatial partitioning recursively merges neighboring blocks according to pressure, water, pore volume and component amounts. Each transport subcycle checks concentration inputs again. All face transfers and inventories remain fine-grid. The pressure grid stays fixed.

* Defaults `spread=0., drift=0., refresh_every=4` share identical inputs. The phase calculation runs on a slower clock for unchanged regions. Age counts completed flow advances including accepted half steps. The coupler restores phase history on rollback. Source callbacks stay on the original schedule.
* Positive spread or drift allows approximation. These are input thresholds, with no guaranteed production accuracy. Volume mismatch triggers a fresh full calculation for approximate states. Validate against exact mode before use.
* ScalableCommunityFBA now retains 256 exact successful LP outputs across calls per instance. Pass `cache_size=0` to disable. Coefficient changes invalidate entries. Inspect cache_hits and lp_solves. The unique_lps field still counts distinct environments. Community compilation and species ratios remain caller responsibilities.
* `flow.enable_recursive_pressure(backend="cupy")` requests optional CUDA pressure operators. Install a compatible CuPy build separately. The hierarchy, sparse products, coarse inverse and CG vectors reside on device during the solve. Host flow transfers matrix and vectors on entry and retrieves pressure on exit. DevicePressure.solve_device returns a device array. NumPy parity tests passed locally. CUDA hardware was unavailable.

Run `OPENBLAS_NUM_THREADS=1 python -m examples.adaptive_regions` for single closed 0.01 h steps excluding initialization. Local isolated numerical imports, exact defaults, distinct pressures in the continuous case. Each adaptive run evaluated N fresh phase states versus 2N baseline.

| Cells | Case | Baseline s | Adaptive s |
|---:|---|---:|---:|
| 10,000 | layered | 0.106 | 0.157 |
| 10,000 | continuous | 0.103 | 0.093 |
| 100,000 | layered | 1.347 | 1.233 |
| 100,000 | continuous | 1.342 | 1.211 |

Max absolute component difference was below 1.5e-13 mol. Single-run timings include partition overhead and exclude FBA, GPU and wells. Use repeated measurements on the intended workload before selecting a backend.

## Three-phase adaptive reuse, biological subcycling and bounded LP clustering

* Use `AdaptiveThreePhaseTransport` from `n2bio.scaling.adaptive` with the native 16-component ReflashingCompositionalTransport inputs. It shares exact sibling states, reuses unchanged phase partitions, and recomputes changed regions. Time-invariant temperature and salinity are assumed. Reused diagnostics conservatively include the previous maximum. The scalar oil flash still handles each distinct changed state.
* Set `biology_dt_h` on AdaptiveEOSCoupler to limit the biological interval independently within each trial. Each source substep updates inventories and reevaluates aqueous availability before transport. The accepted half steps report their total biology_steps. This is split subcycling with fixed pressure during the source stage. The default retains one source evaluation per trial.
* Pass `cluster_width` (uptake flux units) and `objective_atol` (absolute objective units, default zero) to ScalableCommunityFBA.solve_cells. For a fixed LP, componentwise tight and loose uptake bounds enclose member feasible sets. Reuse the feasible tight solution only when both endpoints solve and the objective gap is within tolerance. Otherwise solve individual environments subject to max_unique. Positive gaps yield approximate status. Inspect clustered_cells and max_objective_gap. Objective bounds do not bound alternative flux distributions. Leave clustering disabled for flux-sensitive runs unless independently validated.
* A toy test with 100,000 distinct uptake limits above the same saturating bound uses two endpoint LPs and preserves the optimum. This does not measure genome-scale performance.
* The gas/brine backend skips partitioning on an exact whole-state hit and directly computes fine-grid concentrations on exact grids up to 16,384 cells. Run `OPENBLAS_NUM_THREADS=1 python -m examples.adaptive_regions` for six alternating-order comparisons per case. Median local isolated-import step times on 10,000 layered cells were 0.212 s baseline and 0.168 s adaptive. The continuous case took 0.234 s and 0.193 s respectively. Setup is excluded. Timings vary with hardware.

## Fully implicit reactive oil/gas/brine transport

Call `simulate_compositional_reservoir_3d(..., backend="implicit_reactive", reaction_rates=source, implicit_tolerance=1e-9)`. The legacy default and split modes are unchanged. The new mode supports grids above 64 cells and requires full snapshots. Component and water wells use signed fixed rates. Volumetric well controls are unsupported.

The pure callback receives end time (h), inventories (mol), pressure (Pa), water (L), and phase moles (component × water/oil/gas × flattened cell). Return signed mol/h with inventory shape. Supply balanced chemistry and avoid side effects because trial rates are reevaluated. Only accepted steps contribute to reaction and gross internal face totals. Gross face transfer can count the same material multiple times and is distinct from well recovery.

A matrix-free pressure correction uses gas and rock storage, phase mobilities and approximate partial volumes. Nonlinear iterations reflash the native EOS and evaluate backward Euler balances, reaction, capillary flux and pressure-dependent pore volume together. Acceptance checks every scaled equation. Failed trials halve the step. Positive gas or rock storage is needed for pressure correction. Highly stiff kinetics or phase transitions can prevent convergence. Exact repeated states share flashes. Many distinct oil flashes remain expensive.

### Thirty-day timestep refinement

Run `OPENBLAS_NUM_THREADS=1 python -m examples.implicit_reactive`. The manufactured 6×6×2 case uses two mirrored slabs, balanced water injection/withdrawal, methane and oil-phase xylene isomer transfer. This tests a synthetic rate law and uncalibrated rock properties. No genome-scale FBA or field data enter the case.

| Step h | Steps | Converted mol | Final pressure span Pa | Peak relative closure | Max component error mol |
|---:|---:|---:|---:|---:|---:|
| 120 | 6 | 1.949592 | 85.25 | 2.62e-11 | 1.51e-14 |
| 60 | 12 | 1.955088 | 75.90 | 1.28e-10 | 8.51e-12 |
| 30 | 24 | 1.957852 | 71.02 | 9.73e-10 | 2.77e-11 |

All three runs completed without rejection. The finest run moved 0.01581 L water, 1.368e-6 L oil and 0.01006 L gas across internal faces. Conversion changed by 0.14% between the last two runs. The pressure span changed by 4.89 Pa (6.9% of the finest span), so pressure differences need further refinement. Residual convergence alone does not bound temporal accuracy. This case does not demonstrate field-scale throughput.

## Integrated implicit community runs

Use the existing public simulator with a fixed-abundance CommunityModel from n2bio.fba.community. Supply total immobile biomass in grams dry weight per cell (scalar or z,y,x grid), plus an explicit map of every environment exchange name to a distinct EOS component. The adapter rejects unmapped exchanges. Only N2, H2 and CO2 currently partition into the aqueous phase. Extra dissolved metabolites require an extended state.

```python
from n2bio.scaling.implicit_community import ImplicitCommunity
from n2bio.simulation.compositional_3d import simulate_compositional_reservoir_3d

bio = ImplicitCommunity.from_community(community, exchange_map, biomass_gdw)
result = simulate_compositional_reservoir_3d(
    **grid_inputs, backend="implicit_reactive",
    adaptive_hypervoxels=True, recursive_pressure=True, community_fba=bio)
```

The nonlinear residual reevaluates aqueous availability and exact community LP solutions at trial pressure, composition and water volume. A local iteration solves backward Euler biomass growth at fixed species ratios. Exchange rates use trial gDW and mmol-to-mol conversion. Additional reaction_rates are additive and must exclude the same exchanges. Only accepted steps update the biomass and community ledger. Infeasible LPs and unconverged growth trigger step reduction. LP and work counters include rejected trials.

Exact spatial blocks refine independently for EOS inputs and LP inputs. Face balances stay on the original mesh. A recursive Galerkin V-cycle preconditions the matrix-free pressure correction. It assembles a sparse pressure matrix only, with no full coupled Jacobian. Planar symmetry recovery requires a fresh linear residual check. Diagnostics appear in metrics.community_fba, metrics.eos_work and metrics.recursive_pressure.

Run `OPENBLAS_NUM_THREADS=1 python -m examples.implicit_community` to compare against unaccelerated implicit FBA. For larger cases call run(side=50,depth=50) and run(side=250,depth=100). These use four x-columns, two 0.25 h timesteps and a manufactured two-growth-row LP. They test coupling and inventory accounting, without genome-scale validation, elemental calibration, evolving species ratios or independent biomass transport.
