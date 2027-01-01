"""Adaptive octree evaluation of gas/brine phase and transport coefficients."""
import numpy as np
from .gas_brine import GasBrineTransport, gas_brine_flash, NAMES
from ..components import COMPONENTS
from .eos import EOSDiagnostics
from .compositional import PhaseState


def partition(shape, fields, tolerance=0.):
    """Return representative cell IDs. Merge only complete homogeneous siblings."""
    if not np.isfinite(tolerance) or tolerance < 0 or tolerance >= 1:
        raise ValueError("invalid relative spread")
    n = int(np.prod(shape))
    values = np.asarray(fields, float)
    if values.ndim != 2 or values.shape[1] != n or not np.isfinite(values).all():
        raise ValueError("invalid hypervoxel fields")
    lo = hi = values.reshape((-1,)+tuple(shape))
    reps = np.arange(n).reshape(shape)
    nodes = []
    while reps.size > 1:
        slices = tuple(slice(None,None,2) for _ in shape)
        parent = reps[slices]
        for axis in range(1,4):
            starts = np.arange(0,lo.shape[axis],2)
            lo = np.minimum.reduceat(lo, starts, axis=axis)
            hi = np.maximum.reduceat(hi, starts, axis=axis)
        merge = np.all(hi-lo <= tolerance*np.maximum(abs(lo),abs(hi)),axis=0)
        nodes.append((reps,merge))
        reps = parent
    for children,merge in reversed(nodes):
        inherited = np.where(merge,reps,-1)
        for axis in range(3):
            inherited = np.repeat(inherited,2,axis=axis)
        ids = inherited[tuple(slice(k) for k in children.shape)]
        reps = np.where(ids >= 0,ids,children)
    return reps.ravel()


class AdaptiveGasBrineTransport(GasBrineTransport):
    """Compress phase coefficients while retaining conservative fine-grid faces.

    Exact matching by default. Positive spread permits approximate spatial
    sharing. A separate drift threshold permits bounded-age temporal reuse.
    Only completed advances can seed the next call.
    """
    def __init__(self,*args,spread=0.,drift=0.,refresh_every=4,**kwargs):
        if not 0 <= drift < 1 or not isinstance(refresh_every,int) or refresh_every < 1:
            raise ValueError("invalid refresh settings")
        self.spread, self.drift, self.period = spread, drift, refresh_every
        self.history = self.pending = None
        self.evaluations = self.reused = 0
        if kwargs.get("flash_fn") is not None:
            raise ValueError("requires native gas/brine flash")
        super().__init__(*args,**kwargs)
        self.history = self.pending

    def _equilibrate(self,mol,pressure):
        n = self._water_l.size
        m = np.asarray(mol,float).reshape(3,n)
        p = np.asarray(pressure,float).reshape(n)
        if np.any(m < 0) or np.any(m[2] <= 0) or np.any(p <= 0):
            raise ValueError("invalid gas/brine state")
        for name in NAMES:
            c = COMPONENTS[name]
            if (self._temperature_k <= c.Tc or p.max() >= c.Pc*np.exp(
                    5.373*(1+c.omega)*(1-c.Tc/self._temperature_k))):
                raise ValueError("outside gas-only envelope")
        fields = np.vstack((p,self._water_l,self._pore_l,m))
        ids = partition(self._flash_shape,fields,self.spread)
        reps, inv = np.unique(ids,return_inverse=True)
        inv = inv.ravel()
        old = self.history
        reuse = np.zeros(len(reps),bool)
        coeff = np.empty((4,len(reps)))
        anchors = fields[:,reps].copy()
        age = np.zeros(len(reps),int)
        if old is not None:
            prev, previous_coeff, previous_age = old
            allowed = self.drift*np.abs(prev[:,reps])
            reuse = (np.all(abs(anchors-prev[:,reps]) <= allowed,axis=0)
                     & (previous_age[reps]+1 < self.period))
            selected = reps[reuse]
            anchors[:,reuse] = prev[:,selected]
            age[reuse] = previous_age[selected]+1
            coeff[:,reuse] = previous_coeff[:,selected]
        active = reps[~reuse]
        if active.size:
            aq, gas = gas_brine_flash(m[:,active],p[active],self._water_l[active],
                                      self._temperature_k,self._salinity_mol_l)
            coeff[:3,~reuse] = np.divide(aq,m[:,active],out=np.zeros_like(aq),
                                          where=m[:,active]>0)
            coeff[3,~reuse] = gas/(m[:,active]-aq).sum(axis=0)
        expanded = coeff[:,inv]
        frac = np.zeros((3,3,n))
        frac[0] = expanded[:3]
        frac[2] = 1-frac[0]
        gas_l = expanded[3]*(m*frac[2]).sum(axis=0)
        volume = gas_l+self._water_l
        mismatch = float(np.max(abs(volume-self._pore_l)/self._pore_l))
        self.evaluations += active.size
        self.reused += int(reuse.sum())
        if not np.isfinite(mismatch) or mismatch > self._volume_tol:
            self.pending = None
            if self.spread or self.drift:
                self.evaluations += n
                return super()._equilibrate(m,p)
            raise RuntimeError("gas/brine volume closure exceeds tolerance")
        self.pending = (anchors[:,inv], expanded, age[inv])
        sat = np.vstack((self._water_l,np.zeros(n),gas_l))/volume
        err = np.max(abs(m*frac[0]+m*frac[2]-m))
        return PhaseState(frac,sat), EOSDiagnostics(int(active.size),mismatch,float(err))

    def compressed_concentration(self, inv, phase, volume):
        # Recheck the partition on every subcycle because upwinding can
        # separate cells that shared a flash at the start of the step.
        if not np.any(volume):
            return np.zeros_like(inv)
        fields = np.vstack((inv,self.frac[phase],volume))
        ids = partition(self.shape,fields,self.spread)
        reps, inverse = np.unique(ids,return_inverse=True)
        mass = inv[:,reps]*self.frac[phase][:,reps]
        conc = np.divide(mass,volume[reps],out=np.zeros_like(mass),
                         where=volume[reps]>0)
        self.transport_regions = len(reps)
        return conc[:,inverse.ravel()]

    def advance(self,*args,**kwargs):
        count, hits = self.evaluations, self.reused
        result = super().advance(*args,**kwargs)
        self.history = self.pending
        result[-1].update(fresh_eos_cells=self.evaluations-count,
                          inherited_regions=self.reused-hits)
        return result
