"""Compress a flux-to-component operator, preserving declared linear invariants."""
import numpy as np
from ..backends.cuda import contract


class Operator:
    def __init__(self, matrix, atol, atoms=None):
        a = np.asarray(matrix, float)
        if a.ndim != 2 or not np.isfinite(atol) or atol < 0 or not np.isfinite(a).all():
            raise ValueError('invalid operator')
        u,s,v = np.linalg.svd(a, full_matrices=False)
        # Preserve the action on every elemental observable, including when
        # only a subset of the input flux space is element-balanced.
        if atoms is None:
            basis = np.empty((len(a),0))
        else:
            basis = np.asarray(atoms, float)
            if basis.ndim != 2 or len(basis)!=len(a):
                raise ValueError('invalid elemental map')
            basis = np.linalg.svd(basis, full_matrices=False)[0][:,:np.linalg.matrix_rank(basis)]
        self.full = None
        for r in range(len(s)+1):
            if r and s[r-1] > atol and r < len(s) and s[r] > atol:
                continue
            l = u[:,:r]*s[:r]
            correction = basis.T@(a-l@v[:r])
            left = np.column_stack((l,basis))
            right = np.vstack((v[:r],correction))
            error = np.linalg.norm(a-left@right,ord='fro')
            if error <= atol and left.size+right.size < a.size:
                self.left,self.right = left,right
                self.error,self.rank = error,right.shape[0]
                return
        self.full,self.error,self.rank = a.copy(),0.,min(a.shape)

    def apply(self, x, cuda=False):
        if self.full is not None:
            return contract('nr,kr->nk', x,self.full,cuda=cuda)
        if cuda:
            import cupy as cp
            return cp.asnumpy((cp.asarray(x)@cp.asarray(self.right).T)@cp.asarray(self.left).T)
        return (x@self.right.T)@self.left.T


class Transport:
    """Common component basis for the face and production rate operators."""
    def __init__(self, concentration, atol):
        if not np.isfinite(atol) or atol<0:
            raise ValueError('invalid transport tolerance')
        n,p,k = concentration.shape
        a = concentration.reshape(n*p,k)
        u,s,v = np.linalg.svd(a,full_matrices=False)
        self.left = self.right = None
        self.rank = len(s)
        for r in range(1,len(s)):
            if r*(n*p+k) >= a.size:
                break
            if np.linalg.norm(s[r:]) <= atol:
                self.left = (u[:,:r]*s[:r]).reshape(n,p,r)
                self.right = v[:r].copy()
                self.rank = r
                break
        self.c = concentration
        self.atol = atol

    def flux(self, rates, rows, cuda):
        def gather(a):
            return a[rows,np.arange(a.shape[1])]
        if self.left is None:
            return contract('fp,fpk->fk',rates,gather(self.c),cuda=cuda)
        low = contract('fp,fpr->fr',rates,gather(self.left),cuda=cuda)
        values = low@self.right
        # Audit each signed face before scattering, including near-zero
        # components where a small error could reverse an upwind flux.
        exact = contract('fp,fpk->fk',rates,gather(self.c),cuda=cuda)
        reject = ((abs(values-exact)>self.atol) | (np.sign(values)!=np.sign(exact))).any(1)
        values[reject] = exact[reject]
        return values
