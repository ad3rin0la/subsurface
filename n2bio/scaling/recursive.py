"""Persistent geometric aggregation for structured finite-volume pressure."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg, splu


class RecursivePressure:
    """Reuse spatial transfers. Inherit pressure from the caller's time level.

    Each column of P represents one 2x2x2 block (truncated at boundaries).
    P.T sums extensive quantities. P prolongs intensive corrections.
    """
    def __init__(self, shape, coarse_limit=32):
        if len(shape) != 3 or min(shape) < 1 or coarse_limit < 1:
            raise ValueError("positive grid dimensions and coarse limit required")
        self.shape = tuple(shape)
        self.transfers = []
        self.sizes = [int(np.prod(shape))]
        while self.sizes[-1] > coarse_limit:
            parent = tuple((k+1)//2 for k in shape)
            z, y, x = np.ogrid[tuple(slice(k) for k in shape)]
            ids = ((z//2*parent[1]+y//2)*parent[2]+x//2).ravel()
            n, m = ids.size, int(np.prod(parent))
            self.transfers.append(csr_matrix(
                (np.ones(n), ids, np.arange(n+1)), shape=(n,m)))
            self.sizes.append(m)
            shape = parent
        self.last = {}
        self.solves = 0
        self._matrix = self._pre = None
        self.builds = 0

    def compose(self, inventories, level=1):
        """Sum (..., cells) extensive inventories through the requested level."""
        a = np.asarray(inventories, float)
        if a.shape[-1] != self.sizes[0] or not 0 <= level <= len(self.transfers):
            raise ValueError("invalid cell count or level")
        flat = a.reshape(-1,self.sizes[0])
        for transfer in self.transfers[:level]:
            flat = (transfer.T @ flat.T).T
        return flat.reshape(a.shape[:-1]+(self.sizes[level],))

    def compress(self, matrix):
        # Recompute Galerkin operators when mobility or timestep changes.
        levels = [matrix]
        for transfer in self.transfers:
            levels.append((transfer.T @ levels[-1] @ transfer).tocsr())
        return levels

    def correct(self, levels):
        """Symmetric V-cycle for CG with matched damped Jacobi sweeps."""
        inverse = [(2/3)/a.diagonal() for a in levels[:-1]]
        direct = splu(levels[-1].tocsc())

        def cycle(i, rhs):
            if i == len(self.transfers):
                return direct.solve(rhs)
            a, p, d = levels[i], self.transfers[i], inverse[i]
            x = d*rhs
            x += p @ cycle(i+1, p.T @ (rhs-a @ x))
            return x+d*(rhs-a @ x)

        return LinearOperator(levels[0].shape, matvec=lambda r: cycle(0,r),
                              dtype=float)

    def preconditioner(self, matrix):
        cached = self._matrix
        if cached is None or not all(
                np.array_equal(getattr(matrix, k), getattr(cached, k))
                for k in ("indptr", "indices", "data")):
            fresh = matrix.copy()
            self._pre = self.correct(self.compress(fresh))
            self._matrix = fresh
            self.builds += 1
        return self._pre

    def solve(self, matrix, rhs, previous, rtol, maxiter):
        # Inherit only caller-owned pressure, including on adaptive retries.
        residual = rhs-matrix @ previous
        norm = np.linalg.norm(rhs)
        target = rtol*norm
        iterations = 0

        def count(_):
            nonlocal iterations
            iterations += 1

        result = previous.copy()
        if np.linalg.norm(residual) > target:
            pre = self.preconditioner(matrix)
            kwargs = dict(M=pre, maxiter=maxiter, callback=count, atol=.5*target)
            try:
                delta, code = cg(matrix, residual, rtol=0., **kwargs)
            except TypeError:  # SciPy 1.10/1.11
                delta, code = cg(matrix, residual, tol=0., **kwargs)
            if code:
                raise RuntimeError(f"recursive pressure CG failed ({code})")
            result += delta
        error = np.linalg.norm(rhs-matrix @ result)
        if (not np.isfinite(error) or error > target or np.any(result <= 0)):
            raise RuntimeError("recursive pressure residual or positivity failed")
        self.solves += 1
        self.last = dict(level_sizes=tuple(self.sizes), iterations=iterations,
                         relative_residual=float(error/max(norm,1e-300)))
        return result
