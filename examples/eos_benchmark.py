"""Native PR/Henry EOS reflash performance smoke test.

All grid cells start in one *exactly repeated* equilibrium state, so one
local EOS calculation is reused per stage. This explicitly does NOT measure
100,000 unique EOS flashes or a fully implicit multiphase field solve.
Run with: PYTHONPATH=. python examples/eos_benchmark.py --cells 125 100000
"""
from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
from n2bio.scaling import ReflashingCompositionalTransport
from n2bio.thermophysics.three_phase import (
    COMPOSITIONAL_COMPONENT_NAMES, flash_three_phase)


def run(n_cells: int):
    shape = (1, 1, n_cells)
    base = np.zeros(len(COMPOSITIONAL_COMPONENT_NAMES))
    for name, amount in {
        "N2": .1, "CO2": .02, "H2": .01,
        "methane": .2, "n-butane": .3
    }.items():
        base[COMPOSITIONAL_COMPONENT_NAMES.index(name)] = amount
    p = np.full(n_cells, 150e5)
    temp = 358.15
    ref = flash_three_phase(base, 150e5, temp, .7, 1., .5)
    porosity = (.7 + ref.gas_volume_l + ref.oil_volume_l)/1000.
    inventory = np.broadcast_to(
        base[:, None], (len(base), n_cells)).copy()

    start = perf_counter()
    solver = ReflashingCompositionalTransport(
        shape, (1., 1., 1.), porosity, 50e-15, inventory, p,
        .7, temp, .5, max_relative_volume_error=1e-5)
    initialization_s = perf_counter()-start
    start = perf_counter()
    after, pnext, recovered, report = solver.advance(inventory, p, .1)
    advancing_s = perf_counter()-start
    return dict(
        cells=n_cells, components=len(base), setup_s=initialization_s,
        advance_s=advancing_s, eos_flashes_at_initialization=1,
        eos_flashes_during_step=report["eos_unique_flashes"],
        eos_volume_error_relative=report["eos_max_relative_volume_error"],
        component_balance_mol=float(np.max(np.abs(
            after.sum(axis=1)+recovered-inventory.sum(axis=1)))),
        pressure_span_pa=float(np.ptp(pnext)),
        physics=report["physics"],
        state_diversity="one exactly repeated 16-component state; "
                        "NOT 100k unique thermodynamic states",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", type=int, nargs="+",
                        default=[125, 100000])
    args = parser.parse_args()
    for cells in args.cells:
        if cells < 2:
            parser.error("at least two cells are required")
        print(json.dumps(run(cells), sort_keys=True))
