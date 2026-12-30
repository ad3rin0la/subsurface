"""Structured-grid adapter shared with the existing compositional driver."""
import numpy as np
from . import WATER, State, Reservoir
from .schedule import run


def structured(shape, edges, lengths, areas, pv_l, pressure, permeability,
               temperature, salinity, viscosity, cr, components, water,
               component_rates, water_rates, duration, dt, snapshots, options):
    pairs, trans = [], []
    for i, j, axis in edges:
        pairs.append(np.column_stack((i,j)))
        trans.append(2*areas[axis]/lengths[axis]/(1/permeability[i]+1/permeability[j]))
    atoms = ([[2,0,0,0],[0,1,0,2],[0,0,2,0]]
             + [[0,i,2*i+2,0] for i in range(1,9)]
             + [[0,i,2*i-6,0] for i in [6,7,8,8,8]] + [[0,0,2,1]])
    field = Reservoir(pv_l/1000, pressure, temperature, np.vstack(pairs),
                      np.concatenate(trans), viscosity, atoms, salinity, cr)
    state = State(np.c_[components.T, water*WATER/1000], pressure)
    rates = np.c_[component_rates.T, water_rates*WATER/1000]/3600
    history = []
    def save(t, errors):
        history.append(dict(time_h=t/3600, pressure_bar=(state.pa/1e5).reshape(shape),
                            component_moles=state.mol[:,:-1].T.reshape((-1,*shape)),
                            water_volume_l=(state.mol[:,-1]*1000/WATER).reshape(shape),
                            errors=errors))
    save(0., {})
    feed, removed = np.zeros_like(rates), np.zeros_like(rates)
    times = np.linspace(0.,duration*3600,snapshots)
    for start, stop in zip(times, times[1:]):
        for t, result in run(field, state, stop-start, dt*3600, start=start,
                             injection=np.maximum(rates,0.), extraction=np.maximum(-rates,0.),
                             **options):
            state = result.state
            feed += result.injected
            removed += result.produced
        save(stop,result.errors)
    return dict(grid=dict(shape_zyx=list(shape)), snapshots=history, state=state,
                injected_mol=feed, produced_mol=removed)
