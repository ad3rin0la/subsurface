"""Validate the device LP path with an optional CPU reference basis solution."""
from .inventory_mapped import mapped, ATOMS
from n2bio.inventory.fba.sbml import native_lp,prepare_reference
from n2bio.inventory.backends.native import sparse_lp,backend
import argparse
import numpy as np


def verify(path,cuda):
    models,limits = mapped(path)
    lp = native_lp(list(zip(models,limits)),[[10.,5.],[11.,6.]])
    reference = prepare_reference(lp)
    S,E,c,bounds = lp
    x = sparse_lp(*lp,np.ones((2,len(ATOMS))),cuda=cuda,tol=1e-10,reference=reference)
    if cuda:
        x = backend(True).asnumpy(x)
    np.testing.assert_allclose(x@c,reference[0]@c,atol=1e-10,rtol=0)
    np.testing.assert_allclose(S@x.T,0.,atol=1e-10)
    np.testing.assert_allclose(x@E.T@ATOMS,0.,atol=1e-10)
    print('Objective',x@c,'maximum intracellular residual',abs(S@x.T).max())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('--cuda',action='store_true')
    args = parser.parse_args()
    verify(args.model,args.cuda)
