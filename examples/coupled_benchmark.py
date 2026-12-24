"""Heterogeneous three-dimensional, closed-reservoir coupling smoke benchmark.

Native mode uses eight repeated thermodynamic facies, uniform pressure (no
Darcy flux), varying rock permeability and synthetic immobile inventory decay.
It is not a unique-state flash or real metabolic/community FBA benchmark.
Run: PYTHONPATH=. python examples/coupled_benchmark.py
"""
import argparse
import json
from time import perf_counter
import numpy as np
from n2bio.scaling import (AdaptiveEOSCoupler, CoupledState, ExchangeRates,
                           ReflashingCompositionalTransport)
from n2bio.thermophysics.three_phase import (
    COMPOSITIONAL_COMPONENT_NAMES, flash_three_phase)


def run(n, hypervoxel=False):
    shape = {10000:(10,20,50), 100000:(20,50,100)}[n]
    names = COMPOSITIONAL_COMPONENT_NAMES
    base = np.zeros(len(names))
    for name, amount in {"N2":.1,"CO2":.02,"H2":.01,
                          "methane":.2,"n-butane":.3}.items():
        base[names.index(name)] = amount
    temp, pres = 358.15, 150e5
    facies = np.arange(n) % 8
    factors = 1.+np.arange(8)*.03
    mixtures = base[:,None]*factors
    mixtures[names.index("CO2")] *= 1.+np.arange(8)*.05
    water = .7*factors
    phi = np.array([(water[i]+(f:=flash_three_phase(
        mixtures[:,i],pres,temp,water[i],1.,.5)).gas_volume_l+
        f.oil_volume_l)/1000. for i in range(8)])
    fluid = mixtures[:,facies]
    p = np.full(n,pres)
    start=perf_counter()
    flow = ReflashingCompositionalTransport(shape,(1.,1.,1.),
        phi[facies].reshape(shape), (50e-15*factors[facies]).reshape(shape),
        fluid,p,water[facies].reshape(shape),temp,.5,
        max_relative_volume_error=1e-5)
    setup=perf_counter()-start
    # Synthetic bookkeeping unit: one conserved tracer element. No claim of
    # biological stoichiometry or dry mass calibration.
    ef = np.zeros((1,len(names)))
    eb = np.array([[1.,2.]])
    biomass = np.vstack((factors[facies], factors[facies]*.5))
    def source(s, aq, dt):
        loss = -np.array([[.1],[.2]])*s.biomass
        return ExchangeRates(np.zeros_like(aq),loss,-eb@loss)
    if hypervoxel:
        from n2bio.scaling.hypervoxel import HypervoxelSource
        source = HypervoxelSource(source)
    coupler = AdaptiveEOSCoupler(flow,ef,eb,source,rtol=1e-3)
    state=CoupledState(fluid,p,biomass,np.zeros((1,n)))
    start=perf_counter()
    final,prod,report=coupler.advance(state,.1,.1)
    elapsed=perf_counter()-start
    if hypervoxel:
        report.update(source_columns=source.requested, evaluated=source.evaluated)
    return dict(cells=n, shape=shape, initial_unique_eos=8, setup_s=setup,
                advance_s=elapsed, pressure_span_pa=float(np.ptp(final.pressure)),
                max_component_balance_mol=float(np.max(abs(
                    final.fluid.sum(axis=1)+prod-state.fluid.sum(axis=1)))),
                **report)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cells",nargs="+",type=int,choices=[10000,100000],
                        default=[10000,100000])
    parser.add_argument("--hypervoxel", action="store_true")
    args = parser.parse_args()
    for n in args.cells:
        print(json.dumps(run(n, args.hypervoxel), sort_keys=True), flush=True)
