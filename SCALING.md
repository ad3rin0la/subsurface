# N2Bio scalable compositional transport and genome-scale community FBA

This branch adds two complementary *experimental* field-scale backends while preserving the original fully implicit Peng--Robinson/Henry `n2bio/simulation/compositional_3d.py` and COBRApy `n2bio/fba/community.py` / `n2bio/fba/cell.py` reference implementations.

## Physical solver (`n2bio.scaling.compositional`)

`SparseCompositionalTransport` accepts spatial rock arrays and a molecular component inventory, computes a sparse Cartesian pressure solve (conjugate gradients + Jacobi preconditioning), then conservative three-phase upwind transport with CFL-controlled subcycling, explicit composition of production wells, and mass-balance certificates. Phase state can be initialized from the existing `flash_three_phase` using `partition_from_flash`.

**Boundary:** This is a frozen-phase/operator-split model. It does *not* update its PR/Henry equilibrium with pressure and composition during the advance, solve the full 16-component nonlinear flash, satisfy EOS pore-volume closure, handle gravity/capillarity or calculate pressure-dependent well injectivity. Its 100k-cell benchmark is not a validation of the fully implicit compositional simulator.

```python
from n2bio.scaling import PhaseState, SparseCompositionalTransport
import numpy as np
s = SparseCompositionalTransport((2, 50, 100), (1, 1, 1), .2, 1e-13,
       PhaseState(np.array([[0,0,0.3],[0,0,0],[1,1,.7]]), np.array([.25,0,.75])))
inv = np.ones((3, s.n))
inv_new, p_new, recovered, report = s.advance(inv, np.full(s.n, 15e6), 0.1)
assert report['max_abs_balance_mol'] < 1e-7
```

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

`pytest -q tests/test_scaling.py`. Tests cover closed-system conservation, injection and production, nonnegative inventories, FBA exact-equivalent uptake limits, LP reuse at 100k cells, 10k-cell pressure/transport and invalid phase allocations. Run the optional 100k-cell physical benchmark with a flat pressure initialization as a **numerical smoke test**, not an EOS validation:

```python
from n2bio.scaling import PhaseState, SparseCompositionalTransport
import numpy as np
s = SparseCompositionalTransport((4, 100, 250), (1,1,1), .2, 1e-13,
    PhaseState(np.array([[.1,0,.3],[0,1,0],[.9,0,.7]]), np.array([.25,.25,.5])))
nnew, pnew, recovered, report = s.advance(np.ones((3,s.n)), np.full(s.n,15e6), .1)
print(report)
```

## Next production integration

1. Implement thermodynamic phase refresh with vectorized/batched PR/Henry calculations, valid temperature/salinity envelope and local flash error certificate.
2. Build a fully implicit component-pressure sparse Newton-Krylov/CPR formulation (beyond the currently fixed phase fractions).
3. Replace exact-only FBA state matching with certified active-set/regime reuse, with local LP fallback and explicit error budgets; benchmark a curated iLJ478 and a mixed community.
4. Couple FBA exchange to phase-specific dissolved inventories and biomass elemental growth/decay; validate lab brine and core-flood data.
5. Benchmark full 10k/100k-cell *coupled EOS+genome-scale* performance and production KPIs. No such full-physics result is claimed here.

## Reproducible 16-component benchmark

Run `python examples/scaling_benchmark.py --cells 10000 100000` to print JSON including timings, component balance, pressure span and unique LP solves. This exercises sixteen transported components and eight distinct toy FBA LPs, and is **not** a full multicomponent nonlinear EOS or a validated genome-scale metabolic benchmark.
