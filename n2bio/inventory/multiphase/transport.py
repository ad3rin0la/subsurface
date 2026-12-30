import numpy as np
from ..backends.cuda import contract
from ..compression.joint import joint


def divergence(edges, rates, concentration, compress, cuda):
    i, j = edges.T
    donor = np.where(rates[..., None] >= 0, concentration[i], concentration[j])
    k = concentration.shape[-1]
    (q, c), idx = joint(compress, rates, donor.reshape(len(i), 3*k))
    flux = contract('fp,fpk->fk', q, c.reshape(-1, 3, k), cuda=cuda)[idx]
    net = np.zeros_like(concentration[:, 0])
    np.add.at(net, i, -flux)
    np.add.at(net, j, flux)
    return net


def wells(concentration, injection, withdrawal, compress, cuda):
    n, _, k = concentration.shape
    (src, q, c), idx = joint(compress, injection, withdrawal, concentration.reshape(n, 3*k))
    sink = contract('ip,ipk->ik', q, c.reshape(-1, 3, k), cuda=cuda)
    return src[idx], sink[idx]
