"""Synthetic line benchmark. Run python -m examples.multiwell_field from repo root."""
from time import perf_counter

import numpy as np

from n2bio.field import Control, Field, Plant, Well, simulate


def benchmark(n=10000):
    wells = tuple(Well(f"W{j}", ((int(i), 1.),),
                       (Control(0, 1 if j % 2 == 0 else -1, 15 if j % 2 == 0 else 5),))
                  for j, i in enumerate(np.linspace(0, n-1, 20)))
    field = Field(np.full(n, 10.), np.full(n, 20.), np.ones(n),
                  tuple((i, i+1, 1.) for i in range(n-1)), wells,
                  {"N2": np.zeros(n), "H2": np.ones(n)})
    plant = Plant(fresh=16, concentration=2, recycle=.8, capacity=9)
    runs = []
    for flag in (False, True):
        start = perf_counter()
        rows = simulate(field, plant, 3, 1, blocks=np.arange(n)//10, compress=flag)
        print(flag, perf_counter()-start, [r["transport_cells"] for r in rows],
              max(abs(r["balance"]).max() for r in rows))
        runs.append(rows)
    for full, reduced in zip(*runs):
        for key in field.pools:
            np.testing.assert_allclose(full["pools"][key], reduced["pools"][key],
                                       atol=1e-10, rtol=1e-10)


if __name__ == "__main__":
    benchmark()
