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
* cuda=True requires CuPy and a working CUDA device. Only transport, well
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
  cuda=False runs the same equations with NumPy. Neither the full Peng–Robinson
  flash nor genome-scale optimization runs on GPU.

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
