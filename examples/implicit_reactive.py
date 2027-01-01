"""Thirty-day manufactured oil/gas/brine case with two mirrored slabs."""
from time import perf_counter
import numpy as np
from n2bio.simulation.compositional_3d import simulate_compositional_reservoir_3d
from n2bio.thermophysics.three_phase import COMPOSITIONAL_COMPONENT_NAMES as names, flash_three_phase


def run(dt=120.,duration=720.,side=6):
    shape = (side,side,2)
    m = np.zeros((len(names),*shape))
    a,b = names.index("p-xylene"),names.index("m-xylene")
    m[names.index("methane")] = 1.
    m[a],m[b] = .4,.01
    f = flash_three_phase(m[:,0,0,0],1e7,358.15,.7,1.,.5)
    assert min(f.gas_volume_l,f.oil_volume_l)>0
    phi = (.7+f.gas_volume_l+f.oil_volume_l)/1000
    wells = np.zeros(shape)
    wells[:,:,0],wells[:,:,1] = 1e-6,-1e-6

    def reaction(time_h,inventory,pressure,water,phases):
        # Manufactured isomer transfer, same formula C8H10. No kinetic calibration.
        rate = np.zeros_like(inventory)
        rate[b] = 1e-4*phases[a,1]
        rate[a] = -rate[b]
        return rate

    return simulate_compositional_reservoir_3d(
        m,np.full(shape,.7),nx=2,ny=side,nz=side,length_x_m=2.,
        length_y_m=side,length_z_m=side,porosity=phi,permeability_m2=1e-19,
        initial_pressure_bar=100.,temperature_k=358.15,salinity_mol_l=.5,
        duration_h=duration,dt_h=dt,rock_compressibility_pa_inv=1e-8,
        water_well_rates_l_h=wells,reaction_rates=reaction,n_snapshots=3,
        backend="implicit_reactive",implicit_tolerance=1e-9)


if __name__ == "__main__":
    for dt in (120.,60.,30.):
        start = perf_counter()
        r = run(dt)
        d = r["metrics"]
        p = np.asarray(r["snapshots"][-1]["pressure_bar"])
        print(dt,perf_counter()-start,d["accepted_steps"],d["rejected_timestep_attempts"],
              d["peak_relative_volume_closure"],d["max_abs_component_balance_mol"],
              d["water_balance_l"],d["net_reaction_moles"][-2],np.ptp(p),d["gross_face_volume_l_water_oil_gas"],flush=True)
