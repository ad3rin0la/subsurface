import unittest
import numpy as np
from n2bio import (N2BioSimulation, simulate_reservoir_3d,
                   simulate_microbial_transport_3d, simulate_compositional_reservoir_3d)
from n2bio.inventory import SLATE
from n2bio.field import Field, Well, Control, Plant, simulate
from n2bio.simulation.fracture_matrix import simulate_fracture_matrix, ExchangeLink
from n2bio.simulation.reservoir_3d import _transport_phase_species
from n2bio.fba.cell import ReservoirCellState


class Legacy(unittest.TestCase):
    grid = dict(nx=2,ny=2,nz=2,length_x_m=2,length_y_m=2,length_z_m=2,
                dt_h=.01,duration_h=.02,n_snapshots=2)

    def test_fracture(self):
        nodes = {'a':ReservoirCellState({'x':1.,'y':2.},{}),
                 'b':ReservoirCellState({}, {})}
        result = simulate_fracture_matrix(nodes,{'a':2.,'b':1.},[ExchangeLink('a','b',1.)],
                                          dt_h=.5,steps=3)
        last = result['snapshots'][-1]['cells']
        for key in ('x','y'):
            self.assertAlmostEqual(2*last['a'].solutes[key]+last['b'].solutes[key],
                                   2*nodes['a'].solutes[key])

    def test_volume_change(self):
        shape = (1,1,1)
        c, _ = _transport_phase_species(np.ones(shape),[np.zeros((1,1,2)),
             np.zeros((1,2,1)),np.zeros((2,1,1))],(1,1,1),1.,0.,0.,
             np.full(shape,.5),np.full(shape,.25))
        np.testing.assert_allclose(c,.5)

    def test_screening(self):
        sim = N2BioSimulation.default_batch()
        self.assertTrue(sim.run(.01,3)[0].success)
        result = simulate_reservoir_3d(sim.params,sim.conditions,sim.initial,
                    darcy_velocity_x_m_per_h=.001,**self.grid)
        self.assertEqual(len(result['snapshots']),2)

    def test_inoculum(self):
        a = simulate_microbial_transport_3d(**self.grid,porosity=.2,water_saturation=.5,
                 inoculum_concentration_g_L=1,injection_duration_h=.02,
                 darcy_velocity_x_m_per_h=.001)
        self.assertGreater(np.sum(a['snapshots'][-1]['mobile_biomass_g_L']),0)

    def test_field(self):
        f = Field(np.full(2,10.),np.full(2,20.),np.ones(2),((0,1,1.),),
                  (Well('I',((0,1.),),(Control(0,20,15),)),
                   Well('P',((1,1.),),(Control(0,-20,5),))),
                  {'N2':np.zeros(2),'H2':np.ones(2)})
        reports = simulate(f,Plant(100,2),1.,.5)
        np.testing.assert_allclose(reports[-1]['balance'],0.,atol=1e-9)

    def test_compositional(self):
        result = simulate_compositional_reservoir_3d(
            np.zeros((len(SLATE)-1,2,2,2)),np.full((2,2,2),200.),**self.grid,
            porosity=.2,permeability_m2=1e-14,initial_pressure_bar=100,
            temperature_k=320,salinity_mol_l=0)
        np.testing.assert_allclose(result['metrics']['final_component_moles'],0.)

    def test_batch_volume(self):
        batch = N2BioSimulation.default_batch()._solver
        a = batch.solve(.1,4)
        b = batch.solve(.1,4,volume_l=10.)
        np.testing.assert_allclose(a.y,b.y,atol=1e-10)
        np.testing.assert_allclose(a.sol(.07),b.sol(.07),atol=1e-10)
        np.testing.assert_allclose(a.amounts*10,b.amounts,atol=1e-9)
