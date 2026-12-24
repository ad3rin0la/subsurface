"""Reproducible N2Bio field-scale *reduced-physics* performance smoke test.

`python examples/scaling_benchmark.py --cells 10000 100000`

The pressure + 16-component split transport benchmark uses frozen gas phase
fractions. The batched FBA benchmark uses a two-variable *toy* LP with eight
repeated environments, not a genome-scale iLJ478 reconstruction.
"""
from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from n2bio.scaling import PhaseState, SparseCompositionalTransport
from n2bio.fba.scalable import LPTemplate, ScalableCommunityFBA


def run(n_cells: int):
    n_comp = 16
    fractions = np.zeros((3, n_comp))
    fractions[2] = 1.
    shape = (1, 1, n_cells)
    t0 = perf_counter()
    solver = SparseCompositionalTransport(shape, (1, 1, 1), .2, 1e-13,
                PhaseState(fractions, np.array([.25, 0, .75])))
    setup_s = perf_counter() - t0
    p = np.full(n_cells, 15e6)
    inv = np.ones((n_comp, n_cells))
    q = np.zeros(n_cells)
    q[0] = 1e-7
    q[-1] = -1e-7
    t0 = perf_counter()
    updated, pnext, recovered, conservation = solver.advance(inv, p, .1, volume_sources_m3_h=q)
    physical_s = perf_counter() - t0
    template = LPTemplate(
        c=np.array([0., 1.]), bounds=((-10., 100.), (0., 100.)),
        eq=csr_matrix([[1., 1.]]), rhs_eq=np.array([0.]),
        ub=csr_matrix((0, 2)), rhs_ub=np.empty(0),
        exchange_rows=csr_matrix([[1., 0.]]), exchange_names=('substrate',),
        growth_rows=csr_matrix([[0., 1.]]), growth_names=('toy',))
    fba = ScalableCommunityFBA(template)
    concentrations = np.array([.001, .002, .003, .004, .005, .006, .007, .008])[np.arange(n_cells)%8][None, :]
    t0 = perf_counter()
    fba_result = fba.solve_cells(concentrations, np.ones(n_cells), 1.)
    fba_s = perf_counter() - t0
    return dict(cells=n_cells, components=n_comp, setup_s=setup_s,
                compositional_advance_s=physical_s, fba_batch_s=fba_s,
                unique_fba_lps=fba_result.unique_lps,
                maximum_component_balance_mol=conservation['max_abs_balance_mol'],
                maximum_fba_eq_residual=fba_result.max_equality_residual,
                sum_recovered_mol=float(recovered.sum()),
                pressure_span_pa=float(np.ptp(pnext)),
                physics=conservation['physics'],
                fba_model='two-variable toy LP; NOT genome-scale')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cells', type=int, nargs='+', default=[10000, 100000])
    args = parser.parse_args()
    for cells in args.cells:
        if cells < 2:
            raise SystemExit('--cells requires at least two cells')
        print(json.dumps(run(cells), sort_keys=True))
