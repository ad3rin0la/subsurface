"""Resident reduced model for NumPy or CuPy. Prescribed carrier volumes and flux.
Single irreversible isomerization LP, max v subject to substrate and capacity.
"""
import numpy as np


def advance(mol, volumes, ratios, edges, rates, injection, withdrawal,
            capacity, atoms, dt, steps, *, cuda=True, tol=1e-8):
    """Last two components are substrate and product. SI rates, fixed geometry."""
    if cuda:
        import cupy as xp
    else:
        xp = np
    if not isinstance(steps, int) or steps < 1 or not np.isfinite([dt,tol]).all() or min(dt,tol)<=0:
        raise ValueError('invalid integration controls')
    m, vol, K, q, src, sink, bound, A = [
        xp.asarray(x,dtype=xp.float64) for x in
        (mol, volumes, ratios, rates, injection, withdrawal, capacity, atoms)]
    e = xp.asarray(edges)
    n,k = m.shape
    if (e.dtype.kind not in 'iu' or e.shape != (len(e),2) or k < 2
            or vol.shape != (n,3) or K.shape != (3,k) or q.shape != (len(e),3)
            or src.shape != m.shape or sink.shape != vol.shape or bound.shape != (n,)
            or A.ndim != 2 or A.shape[0] != k or bool(xp.any((e<0)|(e>=n)))
            or not bool(xp.all(A[-1]==A[-2])) or bool(xp.any(A.sum(axis=1)==0))):
        raise ValueError('invalid device model')
    for x in (m,vol,K,src,sink,bound,A):
        if bool(xp.any(~xp.isfinite(x)|(x<0))):
            raise ValueError('invalid device input')
    denom = vol@K
    if bool(xp.any(denom<=0)):
        raise ValueError('undefined partition')
    i,j = e.T
    initial = m.sum(axis=0)
    external = xp.zeros_like(initial)
    worst = xp.asarray(0.)
    for _ in range(steps):
        c = m[:,None,:]*K/denom[:,None,:]
        flux = (q[...,None]*xp.where(q[...,None]>=0,c[i],c[j])).sum(axis=1)
        wells = src-(sink[...,None]*c).sum(axis=1)
        external += dt*wells.sum(axis=0)
        net = wells.copy()
        xp.add.at(net,i,-flux)
        xp.add.at(net,j,flux)
        m = m+dt*net
        worst = xp.minimum(worst,m.min())
        v = xp.minimum(dt*bound, m[:,-2]*vol[:,0]*K[0,-2]/denom[:,-2])
        m[:,-2] -= v
        m[:,-1] += v
        error = xp.max(xp.abs((m.sum(axis=0)-initial-external)@A)/xp.maximum(1.,initial@A))
        worst = xp.minimum(worst,-error)
    if not bool(xp.isfinite(worst)) or float(worst) < -tol or bool(xp.any(m<0)):
        raise RuntimeError('device conservation or positivity failure')
    return m
