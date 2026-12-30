"""Reactive aqueous fracture–matrix compartments with fixed water volumes."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import Mapping, Optional, Sequence

import numpy as np
from ..inventory.amounts import Amounts
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from n2bio.fba.cell import (
    ReservoirCellState, SpeciesConfig, load_configured_organisms, solve_reservoir_cell,
)
from n2bio.geochemistry.minerals import BinaryMineral, equilibrate_assemblage


@dataclass(frozen=True)
class ExchangeLink:
    matrix: str
    fracture: str
    conductance_l_h: float


@dataclass(frozen=True)
class FractureFlow:
    """Prescribed upwind water flow between fracture compartments."""
    upstream: str
    downstream: str
    rate_l_h: float


@dataclass(frozen=True)
class WaterBoundary:
    """Prescribed injection and production rates at a compartment."""
    inflow_l_h: float
    outflow_l_h: float
    feed_mol_l: Mapping[str, float]


def _nonnegative(values, label):
    if any(not isfinite(v) or v < 0 for v in values):
        raise ValueError(f"{label} must be finite and nonnegative")


def simulate_fracture_matrix(
    cells: Mapping[str, ReservoirCellState],
    water_l: Mapping[str, float],
    links: Sequence[ExchangeLink],
    *,
    dt_h: float,
    steps: int,
    fracture_flows: Sequence[FractureFlow] = (),
    wells: Optional[Mapping[str, WaterBoundary]] = None,
    minerals: Sequence[BinaryMineral] = (),
    solid_mol: Optional[Mapping[str, Mapping[str, float]]] = None,
    community: Sequence[SpeciesConfig] = (),
):
    """Exchange dissolved solutes, equilibrate minerals, then advance local FBA.

    Each interval uses a backward-Euler solute balance followed by local
    reactions. Each link transfers G*(C_matrix-C_fracture) mol/h. A configured
    well withdraws produced water at its end-of-transport concentration.
    Mineral phases draw on their named free-ion inventories. Cells with
    configured biomass use the supplied community. Each step returns independent
    cell states and cumulative dissolved production in mol. 'H2_aq' is hydrogen.
    """
    if not cells or set(cells) != set(water_l):
        raise ValueError("Supply one water volume for each cell")
    if not isfinite(dt_h) or dt_h <= 0 or type(steps) is not int or steps < 1:
        raise ValueError("Supply positive finite dt_h and a positive integer number of steps")
    names = list(cells)
    index = {name: i for i, name in enumerate(names)}
    volume = np.array([water_l[name] for name in names], dtype=float)
    if not np.all(np.isfinite(volume) & (volume > 0)):
        raise ValueError("Water volumes must be finite and positive")
    states = dict(cells)
    wells = dict(wells or {})
    solids = {cell: dict(amounts) for cell, amounts in (solid_mol or {}).items()}
    if (set(solids) | set(wells)) - set(names):
        raise ValueError("Mineral and well cells must exist")
    phases = {mineral.name: mineral for mineral in minerals}
    if len(phases) != len(minerals):
        raise ValueError("Mineral names must be unique")
    for amounts in solids.values():
        if set(amounts) - set(phases):
            raise ValueError("Every solid must have a mineral definition")
        _nonnegative(amounts.values(), "Mineral amounts")
    configured_ids = {config.organism_id for config in community}
    if len(configured_ids) != len(community):
        raise ValueError("Duplicate community organism IDs")
    active = set()
    species = set()
    for name, state in states.items():
        species.update(state.solutes)
        _nonnegative(state.solutes.values(), "Solutes")
        for pool in (state.mobile_biomass, state.attached_biomass):
            _nonnegative(pool.values(), "Biomass")
            if any(v > 0 for v in pool.values()):
                if community and set(pool) - configured_ids:
                    raise ValueError("All biomass pools must use configured organism IDs")
                active.add(name)
    for phase in minerals:
        species.update((phase.cation, phase.anion))
    inflow = np.zeros(len(names))
    outflow = np.zeros(len(names))
    for name, well in wells.items():
        _nonnegative((well.inflow_l_h, well.outflow_l_h), "Well rates")
        _nonnegative(well.feed_mol_l.values(), "Feed concentrations")
        inflow[index[name]] = well.inflow_l_h
        outflow[index[name]] = well.outflow_l_h
        species.update(well.feed_mol_l)

    # The diagonal stores accumulation and production. Each interface adds
    # equal and opposite transfer terms to its two cell equations.
    rows, columns, entries = [], [], []
    for link in links:
        if link.matrix not in index or link.fracture not in index or link.matrix == link.fracture:
            raise ValueError("Each link needs two distinct existing cells")
        _nonnegative((link.conductance_l_h,), "Link conductance")
        a, b = index[link.matrix], index[link.fracture]
        g = dt_h * link.conductance_l_h
        rows.extend((a, b, a, b))
        columns.extend((a, b, b, a))
        entries.extend((g, g, -g, -g))
    total_in, total_out = inflow.copy(), outflow.copy()
    for flow in fracture_flows:
        if flow.upstream not in index or flow.downstream not in index or flow.upstream == flow.downstream:
            raise ValueError("Each fracture flow needs two distinct existing cells")
        _nonnegative((flow.rate_l_h,), "Fracture flow")
        a, b = index[flow.upstream], index[flow.downstream]
        total_out[a] += flow.rate_l_h
        total_in[b] += flow.rate_l_h
        rows.extend((a, b))
        columns.extend((a, a))
        entries.extend((dt_h * flow.rate_l_h, -dt_h * flow.rate_l_h))
    if not np.allclose(total_in, total_out, rtol=1e-12, atol=0):
        raise ValueError("Prescribed inflow and outflow must balance in every fixed-volume cell")
    exchange = coo_matrix((entries, (rows, columns)), shape=(len(names), len(names)))
    solve = splu((exchange + diags(volume + dt_h * outflow)).tocsc())
    members = load_configured_organisms(community) if community and active else ()
    produced = {}
    snapshots = []

    def record(step):
        snapshots.append({
            "time_h": step * dt_h,
            "cells": states.copy(),
            "solid_mol": solids.copy(),
            "produced_mol": produced.copy(),
            "recovered_H2_mol": produced.get("H2_aq", 0.0),
        })

    record(0)
    for step in range(1, steps + 1):
        solutes = {name: {} for name in names}
        keys = sorted(species)
        if keys:
            old = Amounts.from_concentration(
                [[states[name].solutes.get(k,0.) for k in keys] for name in names],
                volume[:,None])
            feed = np.zeros_like(old.values)
            for name, well in wells.items():
                feed[index[name]] = [dt_h*well.inflow_l_h*well.feed_mol_l.get(k,0.)
                                     for k in keys]
            rhs = old.advance(feed).values
            concentrations = solve.solve(rhs)
            current = Amounts.from_concentration(concentrations,volume[:,None])
            removed = dt_h*(outflow @ concentrations)
            if not np.allclose(current.values.sum(0)+removed,rhs.sum(0),rtol=1e-9,atol=1e-11):
                raise RuntimeError('fracture transport inventory imbalance')
            for k, q in zip(keys, removed):
                produced[k] = produced.get(k,0.)+float(q)
            for name, row in zip(names,current.concentration(volume[:,None])):
                solutes[name] = dict(zip(keys,map(float,row)))
        for name in names:
            dissolved = solutes[name]
            if name in solids:
                dissolved, solids[name] = equilibrate_assemblage(
                    dissolved, solids[name], phases, water_l[name]
                )
            state = replace(states[name], solutes=dissolved)
            if members and name in active:
                result = solve_reservoir_cell(community, members, state, dt_h)
                if result.status != "optimal":
                    raise RuntimeError(f"FBA returned {result.status} in cell {name!r} at step {step}")
                state = result.state
                species.update(state.solutes)
            states[name] = state
        record(step)
    return {"snapshots": snapshots}

