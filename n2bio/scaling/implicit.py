"""Pressure Schur approximation for coupled backward Euler residuals."""
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg


def pressure_update(p, volume_defect, storage, faces, dt, hierarchy=None):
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
    if hierarchy is not None:
        from scipy.sparse import coo_matrix, diags
        left,right,t = (np.concatenate(x) for x in zip(*faces))
        off = coo_matrix((-dt*t,(left,right)),shape=shape).tocsr()
        pre = hierarchy.preconditioner((diags(diagonal)+off+off.T).tocsr())
        hierarchy.solves += 1
    try:
        dp,code = cg(op,volume_defect,M=pre,rtol=1e-9,atol=0.)
    except TypeError:
        dp,code = cg(op,volume_defect,M=pre,tol=1e-9,atol=0.)
    if code or not np.isfinite(dp).all():
        raise RuntimeError("pressure correction failed")
    if hierarchy is not None:
        # Roundoff in the V-cycle can break plane symmetry and defeat exact
        # flash sharing. Accept a plane average only after checking A dp = b.
        bound = 1e-9*np.linalg.norm(volume_defect)
        for axis in range(3):
            field = dp.reshape(hierarchy.shape)
            candidate = np.broadcast_to(field.mean(axis=axis,keepdims=True),
                                        field.shape).ravel()
            if np.linalg.norm(apply(candidate)-volume_defect) <= bound:
                dp = candidate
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
