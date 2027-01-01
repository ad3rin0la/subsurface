"""Manufactured fixed-ratio LP for exercising the implicit solver."""
import numpy as np
from scipy.sparse import csr_matrix
from n2bio.fba.scalable import LPTemplate, ScalableCommunityFBA
from n2bio.scaling.implicit_community import ImplicitCommunity
from n2bio.simulation.compositional_3d import simulate_compositional_reservoir_3d
from n2bio.thermophysics.three_phase import COMPOSITIONAL_COMPONENT_NAMES, flash_three_phase


def fixture():
    # Numerical fixture only. Exchange and two growth rows are constrained
    # to fixed ratios, with an artificial yield of 1 g per 100 mmol.
    lp = LPTemplate(np.array([0.,1.,1.]),((-1.,0.),(0.,1.),(0.,1.)),
        csr_matrix([[1.,100.,100.],[0.,3.,-2.]]),np.zeros(2),
        csr_matrix((0,3)),np.empty(0),csr_matrix([[1.,0.,0.]]),("feed",),
        csr_matrix([[0.,1.,0.],[0.,0.,1.]]),("a","b"))
    return ImplicitCommunity(ScalableCommunityFBA(lp),{"feed":"N2"},
                             {"a":.4,"b":.6},.01)


def run(accelerated=True,side=4,dt=.25,community=None,depth=None):
    depth = side if depth is None else depth
    shape = (depth,side,4)
    m = np.zeros((len(COMPOSITIONAL_COMPONENT_NAMES),*shape))
    m[0],m[3] = .1,.2
    f = flash_three_phase(m[:,0,0,0],15e6,358.15,.7,1.,.5)
    wells = np.zeros(shape)
    wells[:,:,:2],wells[:,:,2:] = 1e-5,-1e-5
    return simulate_compositional_reservoir_3d(
        m,np.full(shape,.7),nx=4,ny=side,nz=depth,length_x_m=4.,
        length_y_m=side,length_z_m=depth,
        porosity=(.7+f.gas_volume_l+f.oil_volume_l)/1000,permeability_m2=1e-18,
        initial_pressure_bar=150.,temperature_k=358.15,salinity_mol_l=.5,
        duration_h=.5,dt_h=dt,rock_compressibility_pa_inv=1e-8,
        water_well_rates_l_h=wells,backend="implicit_reactive",
        adaptive_hypervoxels=accelerated,recursive_pressure=accelerated,
        community_fba=fixture() if community is None else community)


if __name__ == "__main__":
    from time import perf_counter
    for accelerated in (False,True):
        start = perf_counter()
        result = run(accelerated,side=6)
        d = result["metrics"]
        bio = d["community_fba"]
        print(accelerated,perf_counter()-start,d["eos_work"],d["recursive_pressure"],
              d["peak_relative_volume_closure"],d["max_abs_component_balance_mol"],
              {k:v for k,v in bio.items() if k!="biomass_gdw"},flush=True)
