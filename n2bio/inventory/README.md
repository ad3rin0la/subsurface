# Inventory-based coupled stepping

Use this opt-in API alongside the legacy simulation drivers. Run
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
  the audit. Biomass growth and automatic SBML mapping are outside this API.
* Compression groups exactly equal joint inputs per operator. Flash and LP
  caches persist on the field and community respectively. Fluxes are mapped
  to components before expansion. No approximate ranks are assumed. Use
  compress=False for an independent full-row evaluation. Heterogeneous
  runs may pay sorting overhead without savings. HiGHS solves distinct LPs
  serially. Dense bounds and nonlinear vectors still scale with cell count.
* cuda=True requires CuPy and a working CUDA device. Only transport, well
  and exchange contractions use CuPy. Data moves to and from host. Flash,
  optimization, grouping and nonlinear iteration remain on CPU.
