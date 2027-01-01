"""Optional native COBRApy integration, run when COBRApy is installed."""
import numpy as np
import pytest

cobra = pytest.importorskip('cobra')

from n2bio.fba.cell import (SpeciesConfig, ReservoirCellState,
                            load_configured_organisms, solve_reservoir_cell)
from n2bio.fba.community import build_community_model
from n2bio.fba.scalable import ScalableCommunityFBA


def test_compiled_batch_matches_native_community_cell(tmp_path):
    model = cobra.Model('one_organism')
    feed_e = cobra.Metabolite('feed_e', formula='C', compartment='e')
    feed_c = cobra.Metabolite('feed_c', formula='C', compartment='c')
    uptake = cobra.Reaction('EX_feed', lower_bound=-10, upper_bound=1000)
    uptake.add_metabolites({feed_e: -1})
    transport = cobra.Reaction('UPTAKE', lower_bound=0, upper_bound=1000)
    transport.add_metabolites({feed_e: -1, feed_c: 1})
    growth = cobra.Reaction('BIOMASS', lower_bound=0, upper_bound=1000)
    growth.add_metabolites({feed_c: -1})
    model.add_reactions([uptake, transport, growth])
    model.objective = growth
    path = tmp_path / 'microbe.json'
    cobra.io.save_json_model(model, path)
    configs = (SpeciesConfig('microbe', str(path), {'feed': 'EX_feed'}, biomass_reaction='BIOMASS'),)
    organisms = load_configured_organisms(configs, validate=False)
    state = ReservoirCellState(solutes={'feed': 0.004}, mobile_biomass={'microbe': 1.0})
    native = solve_reservoir_cell(configs, organisms, state, 1.)
    assert native.status == 'optimal'
    community = build_community_model(organisms, metabolite_mapping={'feed_e':'feed'},
                                      fixed_abundances={'microbe': 1.})
    batch = ScalableCommunityFBA.from_community(community, uptake_ceiling_flux=10.)
    assert batch.lp.exchange_names == ('feed',)
    out = batch.solve_cells(np.array([[0.004, 0.002]]), np.ones(2), 1.)
    assert np.all(out.status == 'optimal')
    assert out.objectives[0] == pytest.approx(native.solution.objective_value, rel=1e-7)
    assert out.exchange_fluxes[0, 0] == pytest.approx(native.solution.shared_exchange_fluxes['feed'], rel=1e-7)
    assert out.max_equality_residual < 1e-7

    # Run the compiled community through the actual implicit reservoir driver.
    from n2bio.scaling.implicit_community import ImplicitCommunity
    from examples.implicit_community import run
    config = ImplicitCommunity.from_community(community, {"feed":"N2"}, .0001, uptake_ceiling_flux=1.)
    result = run(side=2,dt=.05,community=config)
    metrics = result["metrics"]
    assert metrics["community_fba"]["net_exchange_mol"]["feed"] < 0
    assert metrics["community_fba"]["lp_solves"] > 0
    assert metrics["max_abs_component_balance_mol"] < 1e-7
