"""CuPy-resident recursive pressure operators. NumPy mode for parity tests."""
import numpy as np
from .recursive import RecursivePressure


class DevicePressure(RecursivePressure):
    def __init__(self,shape,coarse_limit=32,*,backend="cupy"):
        super().__init__(shape,coarse_limit)
        if backend == "cupy":
            import cupy as xp
            import cupyx.scipy.sparse as sparse
            import cupyx.scipy.sparse.linalg as linalg
        elif backend == "numpy":
            import numpy as xp
            import scipy.sparse as sparse
            import scipy.sparse.linalg as linalg
        else:
            raise ValueError("expected numpy or cupy")
        self.xp, self.sparse, self.linalg = xp,sparse,linalg
        self.transfers = [sparse.csr_matrix(p) for p in self.transfers]

    def compose(self,inventories,level=1):
        x = self.xp.asarray(inventories,dtype=float)
        if x.shape[-1] != self.sizes[0] or not 0 <= level < len(self.sizes):
            raise ValueError("invalid inventory shape or level")
        out = x.reshape(-1,self.sizes[0]).T
        for p in self.transfers[:level]:
            out = p.T @ out
        return out.T.reshape(x.shape[:-1]+(self.sizes[level],))

    def correct(self,levels):
        d = [(2/3)/a.diagonal() for a in levels[:-1]]
        inverse = self.xp.linalg.inv(levels[-1].toarray())
        def cycle(i,r):
            if i == len(d):
                return inverse @ r
            p,a = self.transfers[i],levels[i]
            x = d[i]*r
            x += p @ cycle(i+1,p.T @ (r-a @ x))
            return x+d[i]*(r-a @ x)
        return self.linalg.LinearOperator(levels[0].shape,
                    matvec=lambda r: cycle(0,r),dtype=np.float64)

    def solve_device(self,matrix,rhs,previous,rtol=1e-9,maxiter=2000):
        xp = self.xp
        a = self.sparse.csr_matrix(matrix)
        b,x = xp.asarray(rhs,dtype=float),xp.asarray(previous,dtype=float)
        pre = self.correct(self.compress(a))
        self.builds += 1
        kwargs = dict(x0=x.copy(),M=pre,maxiter=maxiter,atol=0.)
        try:
            y,code = self.linalg.cg(a,b,rtol=rtol*.5,**kwargs)
        except TypeError:
            y,code = self.linalg.cg(a,b,tol=rtol*.5,**kwargs)
        err = float(xp.linalg.norm(b-a@y))/max(float(xp.linalg.norm(b)),1e-300)
        if code or not np.isfinite(err) or err > rtol or bool(xp.any(y <= 0)):
            raise RuntimeError("device pressure solve failed")
        self.solves += 1
        self.last = dict(relative_residual=err,level_sizes=tuple(self.sizes))
        return y

    def solve(self,*args,**kwargs):
        y = self.solve_device(*args,**kwargs)
        return y if self.xp is np else self.xp.asnumpy(y)
