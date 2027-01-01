"""Pressure Schur approximation for coupled backward Euler residuals."""
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg


def pressure_update(p, volume_defect, storage, faces, dt):
    """Solve a matrix-free pressure correction. Inputs use litres, Pa and hours."""
    diagonal = storage.copy()
    for left,right,t in faces:
        diagonal[left] += dt*t
        diagonal[right] += dt*t
    if np.any(diagonal <= 0) or not np.any(storage > 0):
        raise RuntimeError("pressure correction requires fluid or rock storage")

    def apply(x):
        out = storage*x
        for left,right,t in faces:
            flux = dt*t*(x[left]-x[right])
            out[left] += flux
            out[right] -= flux
        return out

    shape = (p.size,p.size)
    op = LinearOperator(shape,matvec=apply,dtype=float)
    # Storage scaling preserves planar symmetry on grids with fewer faces
    # on the boundary. Switch to Jacobi for high face/storage contrasts.
    scale = storage if np.all(diagonal <= 100*storage) else diagonal
    pre = LinearOperator(shape,matvec=lambda x:x/scale,dtype=float)
    try:
        dp,code = cg(op,volume_defect,M=pre,rtol=1e-9,atol=0.)
    except TypeError:
        dp,code = cg(op,volume_defect,M=pre,tol=1e-9,atol=0.)
    if code or not np.isfinite(dp).all():
        raise RuntimeError("pressure correction failed")
    return dp


def solve(initial, evaluate, lower, upper, limit, tol):
    """Picard/Schur iteration. Only the full fine-grid residual permits acceptance."""
    x = initial.copy()
    for iteration in range(1,limit+1):
        residual, correction, rates = evaluate(x)
        norm = float(np.max(abs(residual)))
        if not np.isfinite(norm):
            raise RuntimeError("nonfinite coupled residual")
        if norm <= tol:
            return x, iteration, norm, rates
        dx = correction()
        alpha = 1.
        while alpha >= 2**-16:
            y = x + alpha*dx
            if np.all((y >= lower) & (y <= upper)):
                break
            alpha *= .5
        else:
            raise RuntimeError("no admissible coupled update")
        x = y
    raise RuntimeError(f"coupled residual {norm:.3g} after {limit} iterations")
