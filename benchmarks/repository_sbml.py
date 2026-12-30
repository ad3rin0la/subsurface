"""Research-only comparison of the repository's distinct MAG cohorts."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linprog
from n2bio.inventory import SLATE, community
from n2bio.inventory.fba.sbml import load, F
from .inventory_mapped import ATOMS, case

ROOT = Path('data/community_fba')
EX = {'ac': (len(SLATE),'C2H3O2',-1), 'h':(len(SLATE)+1,'H',1),
      'malt':(len(SLATE)+2,'C12H22O11',0), 'co2':(1,'CO2',0),
      'h2':(2,'H2',0), 'h2o':(SLATE.index('H2O'),'H2O',0),
      'ch4':(SLATE.index('methane'),'CH4',0)}


def catalog(root):
    for directory,name in [('filicudi','manifest.csv'),('alaska_hu2016','model_manifest.csv')]:
        with (root/directory/name).open() as stream:
            for row in csv.DictReader(stream):
                yield (row.get('source_sample','Filicudi'),row['accession'],
                       root/directory/row['model_file'],
                       row.get('model_sha256',row.get('sbml_gzip_sha256')))
    ref = root/'reference_models'
    info = json.loads((ref/'manifest.json').read_text())
    for key in ('original','community'):
        yield 'reference',key,ref/info[key+'_file'],info[key+'_sha256']


def bind(path,digest,reference):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f'checksum mismatch for {path}')
    model = load(path)
    with gzip.open(path,'rb') as stream:
        doc = ET.parse(stream)
    species = {x.get('id'):x for x in doc.iterfind('.//{*}species')}
    reactions = {x.get('id'):x for x in doc.iterfind('.//{*}reaction')}
    mapping = {}
    for key,(col,formula,charge) in EX.items():
        if reference and key not in ('ch4','h2','h2o','co2'):
            continue
        name = 'R_EX_'+key+'_e'
        if name not in reactions:
            continue
        refs = reactions[name].findall('{*}listOfReactants/{*}speciesReference')
        if len(refs)!=1 or float(refs[0].get('stoichiometry','1'))!=1 or reactions[name].findall(
                '{*}listOfProducts/{*}speciesReference'):
            raise ValueError(f'nonstandard exchange {name}')
        sp = species[refs[0].get('species')]
        if sp.get(F+'chemicalFormula')!=formula or sp.get(F+'charge')!=str(charge):
            raise ValueError(f'{path} {name} formula/charge mismatch')
        mapping[name] = {col:1.}
    close = [model.ids[i] for i in np.flatnonzero((model.S.getnnz(axis=0)<=1)
             |(model.objective!=0)) if model.ids[i] not in mapping]
    model.objective[:] = 0.
    model.objective[model.ids.index('R_EX_ch4_e' if reference else 'R_EX_h2_e')] = 1.
    member, limits = model.bind(len(ATOMS),mapping,1.,close)
    for name in mapping:
        j = model.ids.index(name)
        if name=='R_EX_malt_e':
            limits[j,0] = max(limits[j,0],-2.794)
        elif name!='R_EX_h2o_e' and not (reference and name in ('R_EX_co2_e','R_EX_h2_e')):
            limits[j,0] = max(limits[j,0],0.)
    return member,limits


def screen(member,limits,reference=False):
    S,E,c = member
    def solve(bounds):
        r = linprog(-c,A_eq=S,b_eq=np.zeros(S.shape[0]),bounds=bounds)
        if not r.success:
            raise RuntimeError(r.message)
        return E@r.x
    v = solve(limits)
    closed = limits.copy()
    feed = E[2] if reference else E[-1]
    uptake = feed>0
    closed[feed<0,1] = np.minimum(closed[feed<0,1],0.)
    closed[uptake,0] = np.maximum(closed[uptake,0],0.)
    col = SLATE.index('methane') if reference else 2
    blank = solve(closed)[col]
    error = max(abs(v@ATOMS).max(),abs(v[-2]-v[-3]))
    status = 'excluded' if max(error,abs(blank))>1e-7 else ('active' if v[col]>1e-8 else 'zero')
    return status,v,blank,error


def cohorts(root):
    groups,records,refs = {},[],{}
    for group,key,path,digest in catalog(root):
        ref = group=='reference'
        member,limits = bind(path,digest,ref)
        status,v,blank,error = screen(member,limits,ref)
        records.append(dict(group=group,model=key,status=status,
                            hydrogen=float(v[2]),blank_objective=float(blank),balance=float(error)))
        if status!='excluded':
            if ref:
                refs[key] = v
            else:
                groups.setdefault(group,[]).append((member,limits/3.6e6))
        print(group,key,status,round(v[2],6),round(blank,6),round(error,6),flush=True)
    np.testing.assert_allclose(refs['original'],refs['community'],atol=1e-7)
    return groups,records,refs['community']


def prepare(members):
    models,limits = zip(*members)
    # Equal shares with total gDW per cell matched to inventory_mapped.
    biomass = np.full((4,len(models)),1./len(models))*np.array([15,17,17,19])[:,None]
    fn = community(models,biomass,lambda _:limits)
    ample = np.full((4,len(ATOMS)),100.)
    table = fn(ample,ample,1.)
    np.testing.assert_allclose(table@ATOMS,0.,atol=1e-10)
    np.testing.assert_allclose(table[:,-2],table[:,-3],atol=1e-10)
    def rate(c,available,dt,compress,cuda):
        labels = np.arange(len(c))%4
        result = table[labels]
        # Refuse reuse if a relaxed optimum would overdraw any actual pool.
        if np.any(result < -np.minimum(available/dt,100.)-1e-13):
            raise RuntimeError('substrate limitation invalidated cohort cache')
        return result
    return rate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--sizes',type=int,nargs='+',default=[10000,100000])
    parser.add_argument('--report',type=Path)
    args = parser.parse_args()
    groups,records,ref = cohorts(args.root)
    results = []
    for label,members in groups.items():
        start = perf_counter()
        fn = prepare(members)
        print(label,'LP setup',perf_counter()-start,flush=True)
        for n in args.sizes:
            row = case(None,n,rate=fn)
            results.append(dict(group=label,members=len(members),cells=n,**row))
    if args.report:
        args.report.write_text(json.dumps(dict(screen=records,field=results,
                               reference=ref.tolist()),indent=2)+'\n')


if __name__=='__main__':
    main()
