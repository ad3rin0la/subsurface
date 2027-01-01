import numpy as np
from scipy.sparse import csr_matrix
from n2bio.fba.scalable import LPTemplate, ScalableCommunityFBA
from n2bio.scaling.adaptive import AdaptiveThreePhaseTransport
from n2bio.scaling.eos import ReflashingCompositionalTransport
from n2bio.scaling.coupled import AdaptiveEOSCoupler, CoupledState, ExchangeRates
from n2bio.thermophysics.three_phase import COMPOSITIONAL_COMPONENT_NAMES, flash_three_phase


def test_bounds():
    lp = LPTemplate(np.array([0.,1.]),((-10.,100.),(0.,100.)),
        csr_matrix([[1.,1.]]),np.zeros(1),csr_matrix((0,2)),np.empty(0),
        csr_matrix([[1.,0.]]),('substrate',),csr_matrix([[0.,1.]]),('cell',))
    f = ScalableCommunityFBA(lp)
    x = [[.0021,.0022,.0023,.012,.013,0]]
    b = [1,1,1,1,1,0]
    exact = f.solve_cells(x,b,1.)
    z = f.solve_cells(x,b,1.,cluster_width=5.)
    np.testing.assert_allclose(z.objectives,exact.objectives)
    assert z.clustered_cells == 2
    approx = f.solve_cells(x,b,1.,cluster_width=5.,objective_atol=.21)
    assert approx.clustered_cells == 5 and approx.unique_lps == 4
    assert approx.status[2] == 'approximate' and approx.status[-1] == 'inactive'
    assert np.all(approx.exchange_fluxes+1000*np.array(x)>=0)
    assert np.max(exact.objectives-approx.objectives) <= approx.max_objective_gap
    many = f.solve_cells(np.linspace(.011,.014,100000)[None,:],
                         np.ones(100000),1.,cluster_width=5.,max_unique=2)
    assert many.clustered_cells == 100000 and many.unique_lps == 2
    np.testing.assert_allclose(many.objectives,10.)
    with np.testing.assert_raises(RuntimeError):
        f.solve_cells(x,b,1.,cluster_width=5.,max_unique=4)


def oil():
    n = 8
    m = np.zeros((len(COMPOSITIONAL_COMPONENT_NAMES),n))
    for name,value in [('N2',.1),('methane',.2),('n-octane',.5)]:
        m[COMPOSITIONAL_COMPONENT_NAMES.index(name)] = value
    p = np.full(n,150e5)
    f = flash_three_phase(m[:,0],p[0],358.15,.7,1.,.5)
    assert f.oil_volume_l > 0
    phi = (.7+f.oil_volume_l+f.gas_volume_l)/1000
    return ((2,2,2),(1.,1.,1.),phi,1e-15,m,p,.7,358.15,.5)


def test_three_phase():
    args = oil()
    a = AdaptiveThreePhaseTransport(*args)
    b = ReflashingCompositionalTransport(*args)
    m,p = args[4:6]
    assert a.advance(m,p,.01)[-1]["eos_unique_flashes"] == 0
    q = p.copy()
    q[0] += 50
    phase,d = a._equilibrate(m,q)
    assert d.unique_flashes == 1
    ref,_ = b._equilibrate(m,q)
    np.testing.assert_allclose(phase.fractions,ref.fractions)
    for x,y in zip(a.advance(m,q,.001)[:3],b.advance(m,q,.001)[:3]):
        np.testing.assert_allclose(x,y)


def test_bio_clock():
    args = oil()
    f = AdaptiveThreePhaseTransport(*args)
    m,p = args[4:6]
    steps = []
    def source(s,aq,dt):
        steps.append(dt)
        return ExchangeRates(np.zeros_like(m),-s.biomass,s.biomass)
    driver = AdaptiveEOSCoupler(f,np.ones((1,len(m))),[[1.]],source,
                                biology_dt_h=.0125)
    s = CoupledState(m,p,np.ones((1,8)),np.zeros((1,8)))
    z,_,d = driver.advance(s,.1,.1)
    assert max(steps) <= .0125
    assert d["biology_steps"] == 8 and d["accepted_steps"] == 1
    np.testing.assert_allclose(z.biomass,(1-.0125)**8)
    np.testing.assert_allclose(z.biomass+z.retained,1.)


if __name__ == "__main__":
    test_bounds()
    test_three_phase()
    test_bio_clock()
