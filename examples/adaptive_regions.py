"""Time equivalent closed steps on layered and continuously varying grids."""
import numpy as np
from time import perf_counter
from n2bio.scaling.adaptive import AdaptiveGasBrineTransport
from n2bio.scaling.gas_brine import GasBrineTransport, gas_brine_flash


def compare(shape,layered):
    n = int(np.prod(shape))
    rng = np.random.default_rng(431)
    v = (np.indices(shape)[0].ravel()//2/shape[0] if layered else rng.random(n))
    m = np.vstack((100+v,20+v,250+v))
    p = 15e6+5000*v
    water = 100+v
    _,g = gas_brine_flash(m,p,water,358.15,.5)
    args = (shape,(1.,1.,1.),((g+water)/1000).reshape(shape),1e-15,
            m,p,water.reshape(shape),358.15,.5)
    output = {}
    for cls in (GasBrineTransport,AdaptiveGasBrineTransport):
        flow = cls(*args)
        start = perf_counter()
        result = flow.advance(m,p,.01)
        output[cls.__name__] = perf_counter()-start
        if cls is GasBrineTransport:
            ref = result
        else:
            for x,y in zip(ref[:3],result[:3]):
                np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-10)
            output['fresh_cells'] = result[-1]['fresh_eos_cells']
            output['max_mol_error'] = float(abs(ref[0]-result[0]).max())
    return output


if __name__ == "__main__":
    for grid in ((10,20,50),(20,50,100)):
        for layered in (True,False):
            print(grid,layered,compare(grid,layered),flush=True)
