# Hypervoxels for compositional transport and community FBA

A hypervoxel groups fine cells for a local calculation. The fine grid still
owns every component inventory and face flux. The first version uses contiguous
blocks in flattened grid order. These may cross row boundaries and carry no
independent geological meaning.

## Running the baseline

From the repository root, run the same closed case twice.

    PYTHONPATH=. python examples/coupled_benchmark.py
    PYTHONPATH=. python examples/coupled_benchmark.py --hypervoxel

Both runs cover 10,000 and 100,000 cells. Compare advance time, accepted and
rejected steps, volume error and balance. Eight repeated compositions, uniform
pressure and a synthetic tracer transfer make this a bookkeeping test.
The source column count includes retries and half steps. It measures callback
input volume. It cannot establish an LP speedup. For cheap vectorized sources
the grouping overhead can outweigh all savings.

## Exact local evaluation

Pass HypervoxelSource(source, block_size=4096) from n2bio.scaling.hypervoxel
as the source argument of AdaptiveEOSCoupler. Each trial groups byte-identical
pressure, fluid, aqueous inventory, biomass and retained inventory within
each block. It evaluates one column per group and scatters back to original
order. No groups survive a callback. The coupler still checks per-cell
element balance, uptake against aqueous availability, positivity and global
balance including produced components.

Use only a deterministic column-local source with identical model and fixed
parameters everywhere. Spatially varying external salinity, species models,
cell volumes or well controls require separate homogeneous partitions or the
original callback. Keep transport on the existing face graph. An FBA callback
can use n2bio.fba.scalable for exact LP reuse by constraint RHS within a
fixed template. No metabolic conversion is implied by grouping alone.

## Measuring shared spatial rank

For one aligned block, collect channel-by-cell matrices for phase responses,
geochemical rates and biological exchange. Use the same cell order throughout.
For face data use signed divergence on cells before constructing snapshots.

    from n2bio.scaling.hypervoxel import joint_modes
    fields = dict(flow=divergence, chemistry=mineral_rates, biology=exchange)
    modes, coefficients = joint_modes(fields, tolerance=1e-4)
    reconstructed_exchange = coefficients["biology"] @ modes

Each field contributes unit Frobenius norm unless zero. Split channels with
different units into separate fields or nondimensionalize first. The right
singular vectors of the stacked normalized matrices supply shared spatial
modes. Choose the shortest prefix whose discarded energy in each field is
at most tolerance squared, up to roundoff. Compare storage r(n + sum m)
with sum of independent ranks times their respective (n + m), for n cells
and m rows per field. Include basis construction time. Use bounded blocks
because the diagnostic computes a dense thin SVD. This is snapshot analysis,
not an accelerated operator evaluation.

## Requirements for approximate evolution

1. Partition by connectivity and phase regime. Preserve a single signed flux
   on each interface and sum inventories exactly on split or merge.
2. Fit modes to coupled residuals and Jacobian actions. Restrict reaction
   increments to the elemental null space. Verify FBA feasibility, objective
   gap and exchange variability locally. Fall back on phase or active-set changes.
3. Compare full, independently reduced and joint trajectories on held-out
   flowing cases with changing well controls. Record peak memory, wall time,
   ranks, fallback frequency and local balance. Test temporal basis reuse
   separately from spatial refinement and pressure preconditioning.
4. Target 1% cumulative error per well and field for surface H2 recovery,
   stock-tank oil and net N2 reaction consumption. Distinguish injection,
   production and change in stored N2. Use a stated absolute tolerance near
   zero. Require relative elemental closure within 1e-6 with declared scales
   and reject negative inventories. These targets remain unverified.

Bounded rank, near-linear runtime and output error control remain research
questions. A low snapshot residual alone does not establish any of them.
