# Inventory-based coupled stepping

Use this API directly or through the opt-in simulation drivers below. Run
`python -m unittest discover -s tests -p test_inventory.py` from the repository
root for complete examples and `python -m benchmarks.inventory_batch` for a
best-case repeated-LP benchmark. That benchmark times only community rates.

## Starting a simulation

```python
import numpy as np
from n2bio.inventory import Reservoir, State, SLATE, WATER

# Columns N, C, H, O in SLATE order
atoms = ([[2,0,0,0], [0,1,0,2], [0,0,2,0]]
         + [[0,i,2*i+2,0] for i in range(1,9)]
         + [[0,i,2*i-6,0] for i in [6,7,8,8,8]] + [[0,0,2,1]])
field = Reservoir([1,1], 1e7, 320, [[0,1]], [1e-14],
                  [.001,.003,.00002], atoms)
m = np.zeros((2,len(SLATE)))
m[:, -1] = WATER
state = State(m, [1e7,1e7])
feed = np.zeros_like(m)
feed[0, 0] = .1
out = np.zeros((2,3))
out[1, 0] = 1e-5
for _ in range(2):
    result = field.step(state, 1., feed, out)
    state = result.state
    print(state.pa, result.errors)
```

Each step solves the backward Euler mole balances and pore-volume closure
together via Newton-Krylov. State.mol is the sole stored component inventory.
Pressure is an algebraic unknown. Use result.state only after success.
On nonlinear failure try a shorter step. Inspect invalid phase, mapping,
elemental or infeasible LP errors before retrying. Step returns per-cell
injected, produced and transformed amounts in mol over this step. Sum these
arrays over time for cumulative reports. Production is measured upstream of
surface separation. Relative balance errors use a floor of one mol and
volume closure is relative to pore volume. Tiny negative trial amounts
are projected to zero for the flash and accepted only within tolerance
after rechecking balances.

## Inputs and scope

* Supply reference pore volumes in m³, pressure in Pa, temperature in K,
  undirected cell pairs once each, face permeability times area over
  distance in m³, viscosities in Pa s and nonnegative atom counts by component.
  The rock compressibility is in 1/Pa. Phase order is brine, oil, gas.
* Injection is a cell by component matrix in mol/s. Withdrawal is cell by
  phase at reservoir conditions in m³/s. Aggregate completion rates before
  calling step. This interface does not calculate well bottom-hole pressures.
* The native three-phase flash gets the native slate plus water volume
  derived from water moles. Append nonvolatile aqueous solutes after H2O.
  Their partial volumes are neglected. Salinity is prescribed in mol/L.
  Flow uses quadratic relative permeability, horizontal upwinding, no
  diffusion, gravity or capillarity. Use wet cells for aqueous reactions.
* Pass biology=community(members, biomass, bounds). Each member supplies
  internal stoichiometry, signed external stoichiometry and objective weights.
  The bounds callback must operate independently per row of aqueous mol/m³,
  returning finite lower/upper rates per biomass per second. Fixed biomass
  scales those rates. Members share a net aqueous exchange constraint that
  allows within-step cross-feeding. Use from_guilds with explicit exchange
  projections and unit conversion for existing GuildModel inputs. Include
  every elemental sink in the inventory. Unbalanced growth models will fail
  the audit. For dynamic biomass and explicit SBML mapping see below.
* Compression groups exactly equal joint inputs per operator. Flash and LP
  caches persist on the field and community respectively. Fluxes are mapped
  to components before expansion. The optional SVD predictor is separate. Use
  compress=False for an independent full-row evaluation. Heterogeneous
  runs may pay sorting overhead without savings. HiGHS solves distinct LPs
  serially. Dense bounds and nonlinear vectors still scale with cell count.
* On Reservoir.step, cuda=True requires CuPy and a working CUDA device. Only transport, well
  and exchange contractions use CuPy. Data moves to and from host. Flash,
  optimization, grouping and nonlinear iteration remain on CPU.

## Driver integration and controls

* In simulate_compositional_reservoir_3d, pass inventory_options={} to use the
  inventory solver above 64 cells. The default remains the original solver.
  Existing signed rates are converted from mol/h and L/h. The inventory
  result contains state, array snapshots, injected_mol and produced_mol.
  This path uses the horizontal model above, with no legacy capillary
  correction or automatic retries. Supply positive rock compressibility
  for liquid-only cases with net injection or withdrawal.
* n2bio.field.simulate_inventory(field, reservoir, state, end, dt, streams)
  consumes existing multi-completion well schedules in hours, bar, L/h.
  Every control computes a common BHP subject to the rate target and pressure
  limit during each nonlinear evaluation. Completions cannot reverse flow.
  Each streams entry maps a well name to (feed mol/m³, produced phase fractions).
  Pass the initialized SI reservoir and state separately. Field carrier pools,
  storage and plant allocation are not converted.
* Direct schedule.run takes seconds and yields (time, Step). Use schedule.Well
  for one completion with a BHP in Pa, limits in mol/s for injectors or m³/s
  for producers and productivity per Pa. Streams are normalized component or
  phase fractions. Steps split at each start and stop.
* Pass predictor=compression.predict.Predictor(tolerance=1e-4) to run or step.
  An SVD of the cell-by-variable scaled update adds modes until the maximum
  entrywise reconstruction error meets tolerance. Its factors predict only
  the next initial guess. The full residual controls nonlinear correction
  and the normal field audit always applies. This does not reduce the
  dimension of the Krylov solver. Reuse one predictor per trajectory.

## SBML and dynamic biomass

fba.sbml.load accepts trusted XML or gzipped static SBML L3 FBC v2 with
explicit exchanges, finite parameter bounds and a linear objective. It does
not implement general SBML rules, events, kinetic laws or gene regulation.
Call network.bind(width, exchange, factor, close=...) for each organism.
exchange maps exact SBML reaction IDs to dictionaries of signed component
yields. Explicitly map or close all single-species boundary reactions.
Map biomass formation and verify multi-species drains as well. Supply factor
to convert native rates to the chosen SI units (e.g. 1/3600000 for mmol/h
to mol/s). Convert biomass yields consistently with the biomass pool units.
assemble(bound_models, biomass, chunk=128) returns a community rate function.
It maximizes the summed objectives under shared net availability. Chunking
bounds dense LP memory. Distinct LPs use CPU HiGHS.

For growing biomass, append a mobile and an attached column per member,
with matching elemental counts per inventory unit. Supply
biology=Dynamic(pairs, attach, detach, lambda b: assemble(models,b)) from
inventory.biomass. The factory receives current trial biomass including both
pools. Map growth to a biomass column in each model. First-order attachment
and detachment rates are per second. Attached material stays out of phase
advection and withdrawal. The flash represents it in the aqueous bookkeeping
block at zero partial volume. Do not use dry cells. No empirical organism
or field calibration is supplied.

## Verification and compute scope

Run from the repository root with OPENBLAS_NUM_THREADS=1.

* python -m benchmarks.inventory_field --cold runs one implicit step from
  zero increments on 10k and 100k connected periodic cells. Alternating
  nitrogen/water injection and water withdrawal drive transport. Two
  small isomerization LPs share a substrate. Omitting --cold uses a two-cell
  symmetry predictor. Both run the full field residual and audits. These
  are repeated environments with brine and dissolved gas, not a heterogeneous
  producing oil field or a genome-scale timing.
* python -m benchmarks.inventory_sbml PATH compares a standalone native LP
  to duplicate members sharing abundant diagnostic pools. It tests matrix
  import and objective consistency, not physical exchange mapping.
* backends.device.advance keeps arrays on the device over all steps with
  cuda=True. This separate reduced explicit path assumes prescribed carrier
  volumes and fluxes, linear equilibrium, and a single capacity-limited
  isomerization LP. Supply stable time steps and consistent carrier flows.
  cuda=False runs the same equations with NumPy. For Peng–Robinson
  equilibrium and sparse LPs use native_step below.

### Local CPU validation

Cold start on the synthetic field above, one second of simulated time, one
run per size. Wall times exclude setup. Other processes shared this host.

| Cells | Seconds | Maximum cell residual | Field component residual | Element residual |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 1.97 | 8.66e-12 | 2.24e-9 | 1.63e-11 |
| 100,000 | 26.71 | 6.33e-15 | 5.08e-10 | 3.23e-11 |

An earlier 100k cold run failed the field check at 1.39e-6. The solver now
refines the nonlinear solution if aggregate component residuals exceed the
field tolerance before the final audit. The acceptance tolerance remains 1e-8.
With the user-supplied iLJ478 model, 570 species rows and 652 reactions, the
native objective was 0.228406792 and two identical copies gave 0.456813584
in the diagnostic test. The model itself is not distributed here.

## Native device solver and operator compression

Call field.native_step(state, dt, injection=feed, withdrawal=out, lp=lp,
reference=reference, cuda=True) to execute an implicit step. The API takes
the same SI inventories and prescribed rates as step. Use cuda=False for
the identical NumPy/SciPy equations. No automatic device fallback occurs.
Pass lp=None for flow alone. Use fba.sbml.native_lp(bound_models, biomass)
to pack sparse internal balances, signed exchange matrix, objective and
absolute flux bounds. CPU initialization via fba.sbml.prepare_reference(lp)
is optional. It solves one relaxed LP per unique bounds vector and returns
primal and dual initial values. The batched primal-dual solver checks actual
availability, internal residuals, and dual gaps before accepting a solution.
A cold start on the mapped two-member iLJ478 LP exceeded the feasibility
tolerance after 30,000 iterations. With the reference, the CPU equations
passed at 1e-10, with an intracellular residual of 8.61e-13. Restrictive
caps can invalidate the reference and require further iterations. Failed
certificates raise an exception.

The native implementation uses batched PR cubic roots, Rachford–Rice
partitioning, fugacity iteration and Henry dissolution. A damped pressure
iteration uses gas and rock storage plus a face-mobility diagonal. It
supports uniform temperature and prescribed uniform salinity, fixed biomass
over the step, prescribed well rates, and the native flash slate. Supply
positive rock compressibility for liquid-only pressure solves. The existing
CPU Krylov solver remains available for scheduled controls and dynamic
biomass. Device arrays stay resident within the solve, with convergence
scalar synchronization and host conversion for final audits. CUDA hardware
was unavailable for the local validation. Test on a CUDA host with CuPy
using python -m unittest discover -s tests -p test_native_inventory.py
and python -m benchmarks.inventory_certificate PATH --cuda.

For operator compression, supply community(..., operator_tol=epsilon,
atoms=atoms). The truncated exchange matrix restores the elemental
projection and uses the Frobenius residual times flux norm to bound output
error. Excess error or infeasible uptake triggers exact evaluation.
Supply transport_tol to field.step for a common reduced basis for face
and production operators. It compares every flux against the original
contraction and restores inaccurate rows before conservative scattering.
This validation costs an extra contraction. No speedup is claimed.
These tolerances apply locally, not to accumulated production forecasts.

## Mapped field test

Run OPENBLAS_NUM_THREADS=1 python -m benchmarks.inventory_mapped PATH
with iLJ478.xml.gz. The model is not included. Two fixed-biomass copies
share water, H₂, CO₂, acetate, protons and maltose in mol. The second copy
has half the native maltose uptake bound. Growth, sinks, demands and other
boundary exchanges are closed. The benchmark maximizes H₂ exchange and
checks N, C, H and O. There is no hydrocarbon conversion, pH feedback or
growth calibration. This is a numerical test, not a field yield forecast.

The periodic ring has eight repeating positions, variable pore volume,
transmissibility, temperature, salinity and biomass, and independent seeded
initial maltose amounts. Equal biomass classes reuse a relaxed HiGHS
solution only if it is feasible locally. Limited cells get a new LP. This
is not one independent genome-scale solve per cell. One CPU run, including
model loading and one implicit second, gave the following results.

| Cells | Seconds | H₂ transformed (mol) | Component error | Element error |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 2.27 | 0.88477 | 3.08e-12 | 3.08e-12 |
| 100,000 | 17.41 | 8.84767 | 2.76e-11 | 2.07e-12 |

## Legacy entry points

The six existing drivers use Amounts to manage extensive values while
retaining their public output units. Batch BDF advances amounts at the
specified volume_l and returns concentrations plus sol.amounts. Fracture
transport solves all solutes as a block and checks inventory before
reactions. Microbial transport uses grams in mobile and attached stores.
The screening grid uses pre-transport phase volumes to form inventories
and post-transport volumes to recover concentrations. Field screening
retains mmol and tracer amounts. The original compositional path packs
accepted water and component moles together. These adapters retain their
own physical models and solvers. Select inventory_options or
simulate_inventory explicitly for the common implicit reservoir equations.

## Repository MAG comparison

The model collection lives on codex/reservoir-mag-sbml. Run this from the
repository root to materialize that pinned data in a temporary directory.
Read the collection README and applicable notices before use. The benchmark
does not redistribute SBML files. The BiGG-derived collection is for research
under the terms documented in that branch.

```bash
git fetch origin codex/reservoir-mag-sbml
root=$(mktemp -d)
git archive 9e5cc3a0e7a6c7e7c0e896d85fce2b849a450b8b data/community_fba | tar -x -C "$root"
OPENBLAS_NUM_THREADS=1 python -m benchmarks.repository_sbml \
    --root "$root/data/community_fba" --sizes 10000 100000 --report results.json
```

The runner checks manifest SHA-256 values and exchange stoichiometry, formula
and charge. The three site groups are kept separate. Each gets the same
total fixed biomass as inventory_mapped, divided equally among included
models. The screen closes biomass and unmapped boundary reactions. It
maximizes H₂ release with a common synthetic maltose uptake ceiling of
2.794 mmol/gDW/h and permits water uptake. It rejects models with positive
H₂ flux when maltose uptake is closed or with elemental or charge residuals
above 1e-7. Zero-flux members remain in their site group. These are screens
of one solution per condition, not certification of all feasible fluxes.

The joint LP uses the same component inventory for all members. Each of
four biomass classes has a cached solution. The field step checks local
availability before reusing a solution and fails if substrate is insufficient.
The test stops at one simulated second. Times in results exclude model
parsing, screening and cohort LP initialization. Reported hydrogen is
transformed inventory in mol, before any production or competing sink.

The separate methane-objective comparison checks iMTD22IC against its
original version under the same CO₂/H₂/water/CH₄ boundary. The two files
represent one reference strain. It is not added to the three sites. Report
screen fluxes and the reference vector are in model flux units, assumed
mmol/gDW/h. The reference vector follows SLATE, acetate, proton, maltose.

These inventories test numerical coupling. Multiple drafts reach the same
stoichiometric ceiling, including drafts assigned to methanogens. A higher
total here reflects the fraction of equal-weight models that attain that
ceiling. It cannot establish biological function, site productivity or a
recoverable hydrogen yield. The original open-medium LP and SBML integrity
checks do not rule out internally unbalanced pathways.
