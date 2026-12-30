import numpy as np
from ..backends.cuda import contract
from ..compression.joint import joint


def divergence(edges, rates, concentration, compress, cuda, operator=None):
    i, j = edges.T
    if operator is not None:
        rows = np.where(rates>=0,i[:,None],j[:,None])
        flux = operator.flux(rates,rows,cuda)
    else:
        donor = np.where(rates[..., None] >= 0, concentration[i], concentration[j])
        k = concentration.shape[-1]
        (q, c), idx = joint(compress, rates, donor.reshape(len(i), 3*k))
        flux = contract('fp,fpk->fk', q, c.reshape(-1, 3, k), cuda=cuda)[idx]
    net = np.zeros_like(concentration[:, 0])
    np.add.at(net, i, -flux)
    np.add.at(net, j, flux)
    return net


def wells(concentration, injection, withdrawal, compress, cuda, operator=None):
    n, _, k = concentration.shape
    if operator is not None:
        return injection, operator.flux(withdrawal,np.arange(n)[:,None],cuda)
    (src, q, c), idx = joint(compress, injection, withdrawal, concentration.reshape(n, 3*k))
    sink = contract('ip,ipk->ik', q, c.reshape(-1, 3, k), cuda=cuda)
    return src[idx], sink[idx]
