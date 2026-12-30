"""Batched device kernels. Only convergence scalars synchronize in inner loops."""
import numpy as np
from ...components import COMPONENTS, pr_binary_interaction_matrix
from ...thermophysics.three_phase import _SOLUBILITIES
from ..multiphase.flash import SLATE, W, WATER


def backend(cuda):
    if cuda:
        import cupy
        return cupy
    return np


class Flash:
    """Isothermal, uniform-salinity Peng-Robinson / Henry equilibrium."""
    def __init__(self, temp, salt, cuda=True):
        xp = self.xp = backend(cuda)
        if not np.isfinite([temp,salt]).all() or temp<=0 or salt<0:
            raise ValueError('temperature or salinity')
        tc,pc,w = np.array([(COMPONENTS[n].Tc,COMPONENTS[n].Pc,COMPONENTS[n].omega)
                            for n in SLATE[:W]]).T
        kij,_ = pr_binary_interaction_matrix(list(SLATE[:W]))
        alpha = (1+(.37464+1.54226*w-.26992*w*w)*(1-np.sqrt(temp/tc)))**2
        a = .45724*alpha*(tc/temp)**2/pc
        self.a = xp.asarray(np.sqrt(np.outer(a,a))*(1-kij))
        self.b = xp.asarray(.07780*tc/temp/pc)
        self.K = xp.asarray(pc*np.exp(5.373*(1+w)*(1-tc/temp)))
        self.h = xp.asarray([s.henry_constant_brine(temp,salt) for s in _SOLUBILITIES])
        self.rt = 8.314*temp

    def phase(self,x,p,gas):
        xp = self.xp
        mix = x@self.a
        A = p*(mix*x).sum(1,keepdims=True)
        B = p*(x@self.b)[:,None]
        # Depressed cubic, retaining only physical roots above B.
        b = B-1
        c = A-3*B**2-2*B
        d = B**3+B**2-A*B
        u = c-b*b/3
        v = d+2*b**3/27-b*c/3
        disc = (v/2)**2+(u/3)**3
        root = xp.sqrt(xp.maximum(0.,disc))
        single = xp.cbrt(-v/2+root)+xp.cbrt(-v/2-root)-b/3
        t = xp.sqrt(xp.maximum(1e-40,-u/3))
        angle = xp.arccos(xp.clip(-v/(2*t**3),-1,1))/3
        roots = 2*t*xp.cos(angle+xp.arange(3)*(2*np.pi/3))-b/3
        multi = roots.max(1,keepdims=True) if gas else xp.where(
            roots>B,roots,xp.inf).min(1,keepdims=True)
        z = xp.where(disc>0,single,multi)
        if bool(xp.any((z<=B)|~xp.isfinite(z))):
            raise RuntimeError('no physical PR root')
        ratio = p*self.b/B
        delta = np.sqrt(2.)
        logphi = (ratio*(z-1)-xp.log(z-B)
                  -(2*p*mix-A*ratio)/(2*delta*B)
                  *xp.log((z+(1+delta)*B)/(z+(1-delta)*B)))
        return logphi, z*self.rt/p

    def __call__(self,m,p,tol=1e-9,iterations=120):
        xp = self.xp
        p = xp.asarray(p,dtype=float).reshape(-1,1)
        m = xp.asarray(m,dtype=float)
        if (m.ndim!=2 or len(m)!=len(p) or m.shape[1]<=W or
                bool(xp.any((p<=0)|~xp.isfinite(p))) or bool(xp.any((m<0)|~xp.isfinite(m)))):
            raise ValueError('invalid inventory or pressure')
        total = m[:,:W]
        water = m[:,W:W+1]/WATER
        aq = xp.zeros_like(total)
        k = xp.clip(self.K/p,1e-12,1e12)
        for _ in range(iterations):
            remaining = total-aq
            size = remaining.sum(1,keepdims=True)
            z = remaining/xp.maximum(size,1e-100)
            z[:,0] += (size[:,0]==0)
            lo, hi = xp.zeros_like(p), xp.ones_like(p)
            liquid = (z*(k-1)).sum(1,keepdims=True)<=0
            vapor = (z*(1-1/k)).sum(1,keepdims=True)>=0
            two = ~(liquid|vapor)
            if bool(xp.any(two)):
                for __ in range(48):
                    beta = (lo+hi)/2
                    pos = (z*(k-1)/(1-beta+beta*k)).sum(1,keepdims=True)>0
                    lo,hi = xp.where(pos,beta,lo),xp.where(pos,hi,beta)
            beta = xp.where(liquid,0.,xp.where(vapor,1.,(lo+hi)/2))
            x = z/(1-beta+beta*k)
            y = k*x
            x /= x.sum(1,keepdims=True)
            y /= y.sum(1,keepdims=True)
            l,vl = self.phase(x,p,False)
            g,vg = self.phase(y,p,True)
            fug = xp.where(liquid,x*xp.exp(l),y*xp.exp(g))*p/1e5
            target = xp.minimum(total[:,:3],water*1000*fug[:,:3]/self.h)
            diff = target-aq[:,:3]
            change = xp.where(two & (z>0),l-g-xp.log(k),0.)
            error = xp.maximum(xp.max(abs(diff)/xp.maximum(total.sum(1,keepdims=True),1e-20)),
                               xp.max(abs(change)))
            if float(error)<=tol:
                break
            aq[:,:3] += .5*diff
            k = xp.exp(xp.clip(xp.log(k)+.7*change,-27,27))
        else:
            raise RuntimeError('device flash failed to converge')
        # A fully dissolved cell must not retain a ghost gas flux.
        dissolved = (target==total[:,:3]).all(1) & (total[:,3:]==0).all(1)
        aq[dissolved] = total[dissolved]
        size[dissolved] = 0.
        phase = xp.zeros((len(m),3,m.shape[1]))
        phase[:,0,W:] = m[:,W:]
        phase[:,0,:W] = aq
        phase[:,1,:W] = size*(1-beta)*x
        phase[:,2,:W] = size*beta*y
        if bool(xp.any((water[:,0]==0)&(m[:,W+1:]!=0).any(1))):
            raise ValueError('aqueous tracer in dry cell')
        if not bool(xp.allclose(phase.sum(1),m,atol=1e-10,rtol=1e-8)):
            raise RuntimeError('device flash balance')
        return phase,xp.concatenate((water,size*(1-beta)*vl,size*beta*vg),axis=1)


def sparse_lp(S,E,obj,bounds,cap,*,cuda=True,tol=1e-8,iterations=30000,reference=None):
    """Box-constrained batched primal-dual LP with a dual upper-bound check."""
    xp = backend(cuda)
    if cuda:
        import cupyx.scipy.sparse as sp
    else:
        import scipy.sparse as sp
    def matrix(x):
        if not hasattr(x,'tocsr'):
            x = xp.asarray(x,dtype=float)
        return sp.csr_matrix(x,dtype=float)
    S,E = matrix(S),matrix(E)
    A = sp.vstack([S,-E],format='csr')
    bounds,cap,c = [xp.asarray(v,dtype=float) for v in (bounds,cap,obj)]
    n,r = len(cap),len(c)
    if bounds.shape!=(n,r,2) or cap.shape!=(n,E.shape[0]) or bool(xp.any(cap<0)):
        raise ValueError('invalid LP dimensions or capacities')
    lo,hi = bounds[:,:,0],bounds[:,:,1]
    if bool(xp.any(lo>hi)) or not bool(xp.all(xp.isfinite(bounds))):
        raise ValueError('finite ordered bounds required')
    b = xp.concatenate((xp.zeros((n,S.shape[0])),cap),axis=1)
    step = .95/xp.maximum(1.,xp.asarray(abs(A).sum(axis=0)).ravel())
    dual = .95/xp.maximum(1.,xp.asarray(abs(A).sum(axis=1)).ravel())
    step,dual = xp.asarray(step).ravel(),xp.asarray(dual).ravel()
    x = xp.clip(xp.zeros_like(lo),lo,hi)
    y = xp.zeros_like(b)
    if reference is not None:
        start,multipliers = [xp.asarray(z,dtype=float) for z in reference]
        if start.shape != x.shape or multipliers.shape != y.shape:
            raise ValueError('incompatible LP reference')
        x = xp.clip(start,lo,hi)
        y = multipliers.copy()
        y[:,S.shape[0]:] = xp.maximum(0.,y[:,S.shape[0]:])
    extrap = x
    for i in range(iterations):
        y += dual*((A@extrap.T).T-b)
        y[:,S.shape[0]:] = xp.maximum(0.,y[:,S.shape[0]:])
        reduced = c-(A.T@y.T).T
        new = xp.clip(x+step*reduced,lo,hi)
        extrap,x = 2*new-x,new
        if i%25==0:
            residual = (A@x.T).T-b
            residual[:,:S.shape[0]] = abs(residual[:,:S.shape[0]])
            upper = (b*y).sum(1)+xp.maximum(lo*reduced,hi*reduced).sum(1)
            if float(xp.maximum(xp.max(residual),xp.max(abs(upper-x@c))))<=tol:
                return x
    raise RuntimeError(f'LP failed certificate: residual {float(xp.max(residual))}, gap {float(xp.max(abs(upper-x@c)))}')


def implicit(field, old, dt, injection=None, withdrawal=None, lp=None, *,
             cuda=True, tol=1e-8, iterations=150, reference=None):
    """Device-resident damped Picard iteration with a pressure Schur diagonal.

    LP tuple = (S, E, objective, absolute bounds in mol/s). Pressure and mol
    are iterated together. No unverified state is returned on iteration limits.
    """
    from ..coupling.conservative import Step
    from ..multiphase.state import State
    from ..validation.conservation import audit, check
    if not (np.all(field.temp==field.temp[0]) and np.all(field.salt==field.salt[0])):
        raise ValueError('native flash requires uniform temperature and salinity')
    if not np.isfinite([dt,tol]).all() or min(dt,tol)<=0:
        raise ValueError('invalid integration controls')
    xp = backend(cuda)
    host = xp.asnumpy if cuda else np.asarray
    flash = Flash(field.temp[0],field.salt[0],cuda)
    n,k = old.mol.shape
    if (n,k)!=(field.n,len(field.atoms)):
        raise ValueError('incompatible field')
    def controls(a,width):
        x = xp.zeros((n,width)) if a is None else xp.asarray(a,dtype=float)
        if x.shape!=(n,width) or bool(xp.any((x<0)|~xp.isfinite(x))):
            raise ValueError('invalid control rates')
        return x
    feed,out = dt*controls(injection,k),controls(withdrawal,3)
    i,j = xp.asarray(field.edges).T
    pv0,ref,mu,t,m0,p = map(xp.asarray,(field.pv,field.ref,field.mu,field.trans,old.mol,old.pa))
    m = m0.copy()
    if lp is not None:
        S,E,obj,bounds = lp
        if reference is not None:
            reference = tuple(xp.asarray(a,dtype=float) for a in reference)
        if cuda:
            import cupyx.scipy.sparse as sp
            S = sp.csr_matrix(S if hasattr(S,'tocsr') else xp.asarray(S,dtype=float))
        exchange = xp.asarray(E.toarray() if hasattr(E,'toarray') else E,dtype=float)
        E = sp.csr_matrix(exchange) if cuda else exchange
        obj,bounds = xp.asarray(obj,dtype=float),xp.asarray(bounds,dtype=float)
    for _ in range(iterations):
        pv = pv0*xp.exp(field.cr*(p-ref))
        phase,vol = flash(m,p,tol=min(1e-10,tol*.01))
        c = phase/xp.maximum(vol[:,:,None],1e-100)
        dp = (p[i]-p[j])[:,None]
        mobil = (vol/pv[:,None])**2/mu
        conduct = t[:,None]*xp.where(dp>=0,mobil[i],mobil[j])
        flux = (dt*conduct[:,:,None]*dp[:,:,None]*xp.where(
            dp[:,:,None]>=0,c[i],c[j])).sum(axis=1)
        flow = xp.zeros_like(m)
        xp.add.at(flow,i,-flux)
        xp.add.at(flow,j,flux)
        produced = dt*(out[:,:,None]*c).sum(axis=1)
        pool = m0+flow+feed-produced
        source = xp.zeros_like(m)
        if lp is not None:
            fraction = phase[:,0]/xp.maximum(m,1e-100)
            fraction[:,W:] = 1.
            v = sparse_lp(S,E,obj,bounds,xp.maximum(pool,0.)*fraction/dt,
                          cuda=cuda,tol=min(1e-10,tol*.01),reference=reference)
            source = dt*(v@exchange.T)
        balance = pool+source-m
        volume_error = vol.sum(1)-pv
        error = xp.maximum(xp.max(abs(balance)/xp.maximum(1.,m0)),
                           xp.max(abs(volume_error)/pv))
        error = xp.maximum(error,xp.max(abs(balance.sum(0))/xp.maximum(1.,m0.sum(0))))
        if float(error)<=tol*.2:
            if bool(xp.any((out>0)&(vol==0))):
                raise RuntimeError('withdrawal from absent phase')
            state = State(host(m),host(p))
            f,a,b,r = map(host,(flow,feed,produced,source))
            errors = audit(old.mol,state.mol,f,a,b,r,field.atoms,tol)
            errors['volume'] = check(host(volume_error/pv),1.,'volume',tol)
            return Step(state,host(phase),host(vol),a,b,r,errors)
        # Approximate dV/dp with gas and rock storage plus face mobility.
        # Include the water increment before updating the pressure iterate.
        diagonal = field.cr*pv+vol[:,2]/p
        xp.add.at(diagonal,i,dt*conduct.sum(1))
        xp.add.at(diagonal,j,dt*conduct.sum(1))
        correction = (volume_error+balance[:,W]/WATER)/xp.maximum(diagonal,1e-30)
        p = p+xp.clip(.65*correction,-.25*p,.25*p)
        m = xp.maximum(0.,m+.65*balance)
    raise RuntimeError('native nonlinear solve failed, reduce timestep')
