"""Closed flowing PR gas/brine benchmark with synthetic conservative exchange."""
import json
from time import perf_counter
import numpy as np
from n2bio.scaling import AdaptiveEOSCoupler, CoupledState, ExchangeRates
from n2bio.scaling.gas_brine import GasBrineTransport, gas_brine_flash


def run(shape):
    n = int(np.prod(shape))
    rng = np.random.default_rng(431)
    p = rng.uniform(14.95e6,15.05e6,n)
    mol = rng.uniform(.9,1.1,(3,n))*np.array([[100.],[20.],[250.]])
    water = rng.uniform(100,140,n)
    k = rng.uniform(1e-15,5e-15,shape)
    start = perf_counter()
    _, gas = gas_brine_flash(mol,p,water,358.15,.5)
    phi = ((water+gas)/1000).reshape(shape)
    f = GasBrineTransport(shape,(1.,1.,1.),phi,k,mol,p,water.reshape(shape),
                          358.15,.5,max_relative_volume_error=.002)
    # Rows N, H, C. Two synthetic biomass pools with illustrative mol/g.
    ef = np.array([[2,0,0],[0,2,4],[0,0,1.]])
    eb = np.array([[.01,.02],[.04,.06],[.03,.04]])
    state = CoupledState(mol,p,rng.uniform(.5,1.5,(2,n)),np.zeros((3,n)))
    def exchange(s,aq,dt):
        df = np.zeros_like(aq)
        df[0] = -.002*aq[0]
        db = -np.array([[.1],[.2]])*s.biomass
        return ExchangeRates(df,db,-ef@df-eb@db)
    driver = AdaptiveEOSCoupler(f,ef,eb,exchange,rtol=.001,atol=1e-7)
    setup = perf_counter()-start
    start = perf_counter()
    final,_,report = driver.advance(state,.025,.025)
    elapsed = perf_counter()-start
    initial = driver.elements(state).sum(axis=1)
    residual = abs(driver.elements(final).sum(axis=1)-initial)/initial
    moved = .5*abs(final.fluid[2]-mol[2]).sum()
    if (moved <= 0 or np.ptp(final.pressure) >= np.ptp(p)
            or residual.max() > 1e-9 or not np.isfinite(residual).all()
            or not np.all(final.biomass < state.biomass)):
        raise RuntimeError("flow, ledger or biomass check failed")
    return dict(cells=n,setup_s=setup,advance_s=elapsed,
                unique_pressures=np.unique(p).size,
                methane_net_redistribution_mol=float(moved),
                pressure_span_pa=[float(np.ptp(x)) for x in (p,final.pressure)],
                relative_NHC_residual=residual.tolist(),**report)


if __name__ == "__main__":
    for grid in ((10,20,50),(20,50,100)):
        print(json.dumps(run(grid)),flush=True)
