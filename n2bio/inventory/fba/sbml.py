"""Sparse SBML L3 FBC v2 importer for static stoichiometries and bounds."""
from dataclasses import dataclass
import gzip
import xml.etree.ElementTree as ET
import numpy as np
from scipy.sparse import coo_matrix
from .community import community

F = '{http://www.sbml.org/sbml/level3/version1/fbc/version2}'


@dataclass
class Network:
    ids: tuple
    S: object
    limits: np.ndarray
    objective: np.ndarray

    def bind(self, width, exchange, factor, close=()):
        """Map reaction IDs to signed external yields {component_index: yield}.
        Explicitly close or map each single-species boundary reaction.
        """
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError('invalid unit conversion')
        E = np.zeros((width, len(self.ids)))
        limits = self.limits.copy()*factor
        for name in close:
            j = self.ids.index(name)
            if not limits[j,0] <= 0 <= limits[j,1] or name in exchange:
                raise ValueError('cannot close '+name)
            limits[j] = 0.
        for name, yields in exchange.items():
            j = self.ids.index(name)
            for index, coefficient in yields.items():
                if not 0 <= index < width or not np.isfinite(coefficient):
                    raise ValueError('invalid mapping')
                E[index,j] = coefficient
        boundary = self.S.getnnz(axis=0) <= 1
        missing = boundary & limits.any(axis=1) & ~E.any(axis=0)
        if missing.any():
            raise ValueError('unmapped boundary '+self.ids[np.flatnonzero(missing)[0]])
        return (self.S, E, self.objective), limits


def load(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rb') as stream:
        model = ET.parse(stream).getroot().find('{*}model')
    if model is None or any(model.find('{*}'+tag) is not None for tag in
                            ('listOfRules','listOfEvents','listOfInitialAssignments')):
        raise ValueError('requires static SBML FBC model')
    species = model.findall('{*}listOfSpecies/{*}species')
    if any(s.get('boundaryCondition') in ('true','1') for s in species):
        raise ValueError('use explicit exchange reactions')
    rows = {s.attrib['id']: i for i,s in enumerate(species)}
    params = {p.attrib['id']: float(p.attrib['value'])
              for p in model.findall('{*}listOfParameters/{*}parameter')}
    rxns = model.findall('{*}listOfReactions/{*}reaction')
    ids = tuple(r.attrib['id'] for r in rxns)
    if not ids or len(set(ids)) != len(ids) or len(rows) != len(species):
        raise ValueError('missing or duplicate identifiers')
    obj = model.find(F+'listOfObjectives')
    if obj is None:
        raise ValueError('missing FBC v2 objective')
    active = next(o for o in obj if o.get(F+'id') == obj.attrib[F+'activeObjective'])
    objective = np.zeros(len(ids))
    for x in active.iter(F+'fluxObjective'):
        objective[ids.index(x.attrib[F+'reaction'])] += float(x.attrib[F+'coefficient'])
    if active.attrib[F+'type'] == 'minimize':
        objective *= -1
    i, j, v, bounds = [], [], [], []
    for col, r in enumerate(rxns):
        bounds.append([params[r.attrib[F+side+'FluxBound']] for side in ('lower','upper')])
        for side, sign in [('Reactants',-1),('Products',1)]:
            for s in r.findall('{*}listOf'+side+'/{*}speciesReference'):
                if s.find('{*}stoichiometryMath') is not None:
                    raise ValueError('static stoichiometry required')
                i.append(rows[s.attrib['species']])
                j.append(col)
                v.append(sign*float(s.get('stoichiometry','1')))
    matrix = coo_matrix((v,(i,j)),shape=(len(rows),len(ids))).tocsr()
    matrix.eliminate_zeros()
    limits = np.asarray(bounds)
    if not all(np.isfinite(x).all() for x in (limits, objective, matrix.data)) or (
            limits[:,0] > limits[:,1]).any():
        raise ValueError('invalid model data')
    return Network(ids, matrix, limits, objective)


def assemble(bound_models, biomass, chunk=128):
    """Chunk cells so dense bounds scale with chunk size, not field size."""
    members, limits = zip(*bound_models)
    biomass = np.asarray(biomass, float)
    if not isinstance(chunk,int) or chunk < 1:
        raise ValueError('invalid chunk size')
    def rate(c, pool, dt, compress=True, cuda=False):
        if biomass.shape != (len(c),len(members)):
            raise ValueError('biomass dimensions')
        result = np.empty_like(pool, dtype=float)
        for start in range(0,len(c),chunk):
            sl = slice(start,start+chunk)
            fn = community(members, biomass[sl], lambda _: limits)
            result[sl] = fn(c[sl],pool[sl],dt,compress,cuda)
        return result
    return rate


def native_lp(bound_models, biomass):
    """Pack bound SBML models for Reservoir.native_step(lp=...)."""
    from scipy.sparse import block_diag
    from .tensor import weighted
    members, limits = zip(*bound_models)
    internal, exchange, objectives = zip(*members)
    return (block_diag(internal,format='csr'),np.hstack(exchange),
            np.concatenate(objectives),weighted(limits,biomass))


def prepare_reference(lp):
    """Optional CPU initialization, once per distinct set of absolute bounds.

    Optimize the relaxed community without substrate caps. The device must
    certify feasibility and optimality under the actual caps before reuse.
    """
    from scipy.optimize import linprog
    S,E,c,bounds = lp
    rows,labels = np.unique(bounds.reshape(len(bounds),-1),axis=0,return_inverse=True)
    primal,dual = [],[]
    for row in rows:
        sol = linprog(-c,A_eq=S,b_eq=np.zeros(S.shape[0]),bounds=row.reshape(-1,2),
                      method='highs',options={'primal_feasibility_tolerance':1e-10,
                                              'dual_feasibility_tolerance':1e-10})
        if not sol.success:
            raise RuntimeError(sol.message)
        primal.append(sol.x)
        dual.append(np.r_[-sol.eqlin.marginals,np.zeros(E.shape[0])])
    return np.stack(primal)[labels.ravel()],np.stack(dual)[labels.ravel()]
