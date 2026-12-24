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
