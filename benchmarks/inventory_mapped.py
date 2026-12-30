"""Fixed-biomass FBC reference case in heterogeneous aqueous cells."""
import argparse
from time import perf_counter
import numpy as np
from n2bio.inventory import Reservoir, State, SLATE, WATER, community
from n2bio.inventory.fba.sbml import load

# Native gases/oil/water followed by acetate, proton, maltose. N C H O.
ATOMS = np.array([[2,0,0,0],[0,1,0,2],[0,0,2,0]]
                 + [[0,i,2*i+2,0] for i in range(1,9)]
                 + [[0,i,2*i-6,0] for i in [6,7,8,8,8]]
                 + [[0,0,2,1],[0,2,3,2],[0,0,1,0],[0,12,22,11]])


def mapped(path):
    model = load(path)
    names = dict(ac=len(SLATE), h=len(SLATE)+1, malt=len(SLATE)+2,
                 co2=SLATE.index('CO2'), h2=SLATE.index('H2'), h2o=SLATE.index('H2O'))
    mapping = {'R_EX_'+key+'_e':{col:1.} for key,col in names.items()}
    close = [name for i,name in enumerate(model.ids)
             if name not in mapping and (model.S.getcol(i).nnz<=1 or model.objective[i])]
    model.objective[:] = 0.
    model.objective[model.ids.index('R_EX_h2_e')] = 1.
    member, limits = model.bind(len(ATOMS),mapping,1/3.6e6,close)
    alternate = limits.copy()
    alternate[model.ids.index('R_EX_malt_e'),0] *= .5
    return [member,member], [limits,alternate]


def sources(path, biomass):
    members, limits = mapped(path)
    classes, labels = np.unique(biomass,axis=0,return_inverse=True)
    labels = labels.ravel()
    fn = community(members,classes,lambda c:limits,operator_tol=1e-12, atoms=ATOMS)
    ample = np.full((len(classes),len(ATOMS)),100.)
    unconstrained = fn(ample,ample,1.)
    np.testing.assert_allclose(unconstrained,fn(ample,ample,1.,False),atol=1e-13)
    np.testing.assert_allclose(unconstrained@ATOMS,0.,atol=1e-12)
    if np.any(unconstrained[:,2]<=0) or np.any(unconstrained[:,-1]>=0):
        raise ValueError('expected nonzero mapped metabolism')
    def rate(c,available,dt,compress,cuda):
        # An optimum on the relaxed domain stays optimal whenever feasible
        # in a subset. Bound availability at the original relaxed cap.
        result = unconstrained[labels]
        cap = np.minimum(available/dt,100.)
        limited = np.flatnonzero(np.any(result < -cap-1e-14,axis=1))
        for start in range(0,len(limited),64):
            ix = limited[start:start+64]
            local = community(members,biomass[ix],lambda _:limits)
            result[ix] = local(c[ix],cap[ix],1.,compress,cuda)
        return result
    return rate


def case(path,n,rate=None):
    i = np.arange(n)
    if n%8:
        raise ValueError('multiple of eight required')
    pv = 1.+.05*(i%4)
    field = Reservoir(pv,1e7,320.+i%2,np.c_[i,(i+1)%n],1e-14*(1+i%4),
                      [.001,.003,.00002],ATOMS,salt=.1*(i%2))
    m = np.zeros((n,len(ATOMS)))
    m[:,-4] = WATER*pv
    m[:,-1] = np.random.default_rng(2026).uniform(.5,2.,size=n)
    state = State(m,np.full(n,1e7))
    feed = np.zeros_like(m)
    feed[::8,-4] = WATER*.0001
    out = np.zeros((n,3))
    out[4::8,0] = .0001
    start = perf_counter()
    if rate is None:
        rate = sources(path,np.c_[10.+i%4, 5.+i%2])
    step = field.step(state,1.,feed,out,rate)
    elapsed = perf_counter()-start
    produced = step.transformed[:,2].sum()
    assert produced>0 and np.all(step.state.mol[:,-1]>0)
    print(n,elapsed,produced,step.errors,flush=True)
    return dict(seconds=elapsed,hydrogen_mol=float(produced),errors=step.errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('sizes',nargs='*',type=int,default=[10000,100000])
    args = parser.parse_args()
    for n in args.sizes:
        case(args.model,n)
