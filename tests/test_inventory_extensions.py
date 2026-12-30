import unittest
import numpy as np
from n2bio.inventory import State, SLATE, WATER, community, Reservoir
from n2bio.inventory.biomass import Dynamic
from n2bio.inventory.compression.predict import Predictor
from n2bio.inventory.schedule import Well, run
from n2bio.inventory.backends.device import advance
from n2bio.simulation.compositional_3d import simulate_compositional_reservoir_3d


class Extensions(unittest.TestCase):
    def setUp(self):
        self.k = len(SLATE)+3
        m = np.zeros((2,self.k))
        m[:, -4] = WATER
        m[:, -3:] = [2,1,0]
        self.old = State(m,[1e7]*2)
        self.field = Reservoir([1,1],1e7,320,[],[],[.001,.003,.00002],np.eye(self.k)[
            list(range(self.k-3))+[self.k-3]*3])

    def test_schedule(self):
        weights = tuple(np.eye(self.k)[-4])
        wells = [Well(0,0,.5,1.1e7,1e-5,100,weights,True),
                 Well(1,0,.5,9e6,1e-10,.001,(1,0,0))]
        (t,a), (_,b) = run(self.field,self.old,1,1,wells)
        self.assertEqual(t,.5)
        self.assertTrue(0 < a.injected.sum() < 5.)
        self.assertTrue(a.produced.sum()>0)
        self.assertEqual(b.injected.sum()+b.produced.sum(),0)

    def test_growth(self):
        E = np.zeros((self.k,2))
        E[-3,0], E[-2,1] = -1,1
        def factory(b):
            return community([([[1,-1]],E,[0,1])],b,lambda c: [[[0,.1],[0,.1]]])
        bio = Dynamic([(self.k-2,self.k-1)],.2,.1,factory)
        predictor = Predictor(1e-7)
        a = self.field.step(self.old,1,biology=bio,predictor=predictor)
        b = self.field.step(a.state,1,biology=bio,predictor=predictor)
        np.testing.assert_allclose(b.state.mol[:,-2:].sum(1),1/.9**2)
        self.assertGreater(a.state.mol[0,-1],0)
        self.assertEqual(predictor.factors[1].shape[0],1)
        detached = Dynamic(bio.pairs,0.,.1,factory)
        d = self.field.step(a.state,1,biology=detached)
        self.assertLess(d.state.mol[0,-1],a.state.mol[0,-1])

    def test_rank(self):
        p = Predictor(.01)
        p.update(np.diag([2.,1.,.001]))
        self.assertEqual(p.factors[1].shape[0],2)
        self.assertLessEqual(p.error,p.tolerance)

    def test_grid(self):
        shape = (4,4,5)
        a = simulate_compositional_reservoir_3d(
            np.zeros((len(SLATE)-1,*shape)), np.full(shape,200.),
            nx=5,ny=4,nz=4,length_x_m=5,length_y_m=4,length_z_m=4,
            porosity=.2,permeability_m2=1e-14,initial_pressure_bar=100,
            temperature_k=320,salinity_mol_l=0,duration_h=1,dt_h=1,
            inventory_options={})
        self.assertEqual(len(a['state'].pa),80)

    def test_device_reference(self):
        args = ([[1,0],[0,0]], np.ones((2,3)), np.ones((3,2)), [[0,1]],
                [[.1,0,0]], np.zeros((2,2)), np.zeros((2,3)), [.1,.1], [[1],[1]], 1., 3)
        m = advance(*args,cuda=False)
        self.assertAlmostEqual(m.sum(),1.)
        self.assertGreater(m[1,1],0)
        try:
            import cupy
        except ImportError:
            return
        if cupy.cuda.runtime.getDeviceCount():
            np.testing.assert_allclose(m,advance(*args).get())

    def test_field_schedule(self):
        from n2bio.field import Field, Well as Original, Control, simulate_inventory
        well = Original('I', ((0,1.),(1,2.)), (Control(0,1,110),Control(.0001,0,110)))
        f = Field(np.full(2,100.),np.ones(2),np.ones(2),(),(well,),{})
        stream = np.eye(self.k)[-4]*WATER
        (_,a),(_,b) = simulate_inventory(f,self.field,self.old,.0002,.0002,
                                        {'I':(stream,[1.,0.,0.])})
        self.assertAlmostEqual(a.injected.sum(), .0001*WATER/1000)
        self.assertEqual(b.injected.sum(),0.)

    def test_sbml_coupled(self):
        import tempfile
        from pathlib import Path
        from n2bio.inventory.fba.sbml import load, assemble
        xml = """<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core"
          xmlns:fbc="http://www.sbml.org/sbml/level3/version1/fbc/version2"><model>
          <listOfSpecies><species id="s"/></listOfSpecies>
          <listOfParameters><parameter id="zero" value="0"/><parameter id="one" value="1"/></listOfParameters>
          <listOfReactions>
          <reaction id="u" fbc:lowerFluxBound="zero" fbc:upperFluxBound="one">
          <listOfProducts><speciesReference species="s"/></listOfProducts></reaction>
          <reaction id="v" fbc:lowerFluxBound="zero" fbc:upperFluxBound="one">
          <listOfReactants><speciesReference species="s"/></listOfReactants></reaction>
          </listOfReactions><fbc:listOfObjectives fbc:activeObjective="o">
          <fbc:objective fbc:id="o" fbc:type="maximize"><fbc:listOfFluxObjectives>
          <fbc:fluxObjective fbc:reaction="v" fbc:coefficient="1"/>
          </fbc:listOfFluxObjectives></fbc:objective></fbc:listOfObjectives></model></sbml>"""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'member.xml'
            p.write_text(xml)
            net = load(p)
        with self.assertRaises(ValueError):
            net.bind(self.k,{},1)
        member = net.bind(self.k,{'u':{self.k-3:-1},'v':{self.k-2:1}},.25)
        rate = assemble([member,member],np.ones((2,2)),chunk=1)
        a = self.field.step(self.old,1,biology=rate)
        np.testing.assert_allclose(a.transformed[:,-3],-.5)
