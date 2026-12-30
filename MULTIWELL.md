# Multi-well screening

Run `python -m examples.multiwell_field` and `python -m pytest tests/test_field.py`
from the repository root. This standalone Python API uses one slightly
compressible carrier. It does not run the compositional EOS or the dashboard.

## Inputs

Use Field with zero-based cell indices, initial pressure (bar), stored volume
(L), storage coefficient (L/bar), undirected connections listed once (L/h/bar),
and component inventories (mmol). Supply N2 even for a shut-in study. Map each
well to one or more (cell, effective conductance) pairs in L/h/bar. Derive these
from completions or test data externally. Each Control takes effect at its start
hour and persists until replaced. Positive rates inject, negative produce and
zero shuts in. Before the first control the well is closed. Rates are carrier
L/h, **never standard gas rates**. Use consistent pressure datums.

## One step

1. Split at all control changes. Solve storage plus the grid transmissibility
   Laplacian implicitly. Eliminate pressure, then minimize the quadratic
   hydraulic dissipation potential minus available pressure work over
   nonnegative completion rate magnitudes. Its Hessian is the signed pressure
   response plus inverse completion conductance. Constraints cap well rates,
   fresh plus stored N2 and total produced carrier. The optimality conditions
   enforce a common flowing pressure per well with one-way completions.
   Allocation favors hydraulic headroom. No crossflow, gravity or tubing losses.
2. Advect all pools and passive injector tags with backward Euler. Optional
   blocks are one integer label per cell. Project to constant concentration
   per block, split blocks failing the fine equation residual and fall back to
   the full solve as needed. Pressure stays full resolution.
3. Optional community uses simulate_dynamic_community with fixed abundances,
   gDW per cell, mmol/gDW/h fluxes and every environmental exchange mapped
   to a pool by exact name. Biomass is immobile. Identical concentrations
   and biomass densities share one solve per step. Check time-step convergence.
   Reaction accounting measures pool changes, not elemental closure.
4. Recovered N2 enters an unlimited tank for the next interval at the specified
   recycle fraction. Reuse precedes fresh purchases. Cash credits non-N2
   recovered amounts at supplied prices and charges fresh and processing costs.
   Assume full recovery of priced solutes. No separator physics or capital costs.

## Interpreting reports

Rates are signed interval averages. Produced and injected amounts are interval
totals. Sum connectivity matrices (injector rows, producer columns in registry
order) and divide active rows by cumulative injected mmol for tracer fractions.
Tags are passive equivalents. Recycled feed is tagged anew. Biological consumption
can make these differ from chemical N2 recovery. Balance columns follow pool
order then tracer order. Tank and remaining tracer are end inventories.

best_plan ranks a supplied dictionary of alternative Fields by discounted
operating margin. Use identical initial states and vary schedules for a fair
comparison. match_history fits two global positive multipliers to weighted
pressure and signed-rate observations by zero-based report index. Use independent
holdout data. A full-rank local fit does not establish field identifiability.

The synthetic line benchmark checks three hourly steps with 20 wells and
10,000 cells against unreduced transport. It has no biology. Dense completion
response, per-well tracer arrays and retained snapshots limit scale. Reduced
equation count does not guarantee speedup. Validate against interference,
tracer and production data before interpreting field performance.
