from dataclasses import replace

import numpy as np
import pytest

from n2bio.field import Control, Field, Plant, Well, best_plan, match_history, simulate


def case(t=1., wi=1.):
    return Field(np.full(2, 10.), np.full(2, 20.), np.ones(2),
                 ((0, 1, t),),
                 (Well("I", ((0, wi),), (Control(0, 20, 15),)),
                  Well("P", ((1, wi),), (Control(0, -20, 5),))),
                 {"N2": np.zeros(2), "H2": np.ones(2)})


plant = Plant(100, 2)


def test_interference_and_analytical_bhp():
    r = simulate(case(), plant, 1, 1)[0]
    np.testing.assert_allclose(r["pressure"], [11.25, 8.75])
    assert r["rates"] == pytest.approx({"I": 3.75, "P": -3.75})
    assert r["connectivity"][0, 1] > 0
    isolated = simulate(replace(case(), edges=()), plant, 1, 1)[0]
    assert isolated["rates"]["I"] == pytest.approx(2.5)
    assert isolated["connectivity"].sum() == 0


def test_shared_limits_and_recycling():
    f = case()
    extra = Well("J", ((0, 1.), (1, 1.)), (Control(0, 3, 15),))
    rows = simulate(replace(f, wells=f.wells+(extra,)),
                    Plant(4, 2, recycle=.8, capacity=1), 4, 1)
    assert rows[-1]["reused"] > 0
    for r in rows:
        assert r["fresh"] <= 4 + 1e-7
        assert r["rates"]["P"] >= -1.000001
        assert max(abs(r["balance"])) < 1e-9
    np.testing.assert_allclose(sum(r["injected"] for r in rows),
                               sum(r["connectivity"] for r in rows).sum(axis=1)
                               + rows[-1]["tracer_remaining"], atol=1e-9)
    assert sum(r["fresh"] for r in rows) == pytest.approx(
        rows[-1]["tank"] + rows[-1]["pools"]["N2"].sum()
        + .2*sum(r["produced"]["P"]["N2"] for r in rows))


def test_switch_and_plan():
    f = case()
    w = replace(f.wells[0], schedule=(Control(0, 1, 15), Control(.4, 0, 0),
                                      Control(.7, -1, 5)))
    alt = replace(f, wells=(w,))
    rows = simulate(alt, plant, 1, 1)
    assert [r["rates"]["I"] for r in rows] == pytest.approx([1, 0, -1])
    assert best_plan({"full": f, "alt": alt}, replace(plant, fresh_cost=1),
                     1, 1)[0] == "alt"
    assert best_plan({"full": f, "alt": alt}, replace(plant, prices={"H2": 10}),
                     1, 1)[0] == "full"


def test_calibration():
    data = simulate(case(1.6, .8), plant, 3, 1)
    obs = [(i, key, loc, r[key][loc], .01) for i, r in enumerate(data)
           for key, loc in (("pressure", 0), ("rates", "P"))]
    _, fit = match_history(case(), plant, 3, 1, obs)
    np.testing.assert_allclose(np.exp(fit.x), [1.6, .8], rtol=1e-4)


def test_duplicate():
    with pytest.raises(ValueError):
        simulate(replace(case(), wells=case().wells*2), plant, 1, 1)


def test_grouping(monkeypatch):
    from types import SimpleNamespace
    from n2bio.fba import community

    def step(model, pools, cells, end, dt, volume):
        return SimpleNamespace(statuses=("optimal",), biomass={"x": [cells["x"]]},
                               pools={"N2": [.5*pools["N2"]], "H2": [pools["H2"]]})

    monkeypatch.setattr(community, "simulate_dynamic_community", step)
    model = SimpleNamespace(environment_exchanges={"N2": 1}, biomass_reactions={"x": 1})
    f = replace(case(), edges=(), wells=(Well("S", ((0, 1),), (Control(0, 0, 0),)),),
                pools={"N2": np.ones(2), "H2": np.zeros(2)}, biomass={"x": np.ones(2)})
    fast, slow = [simulate(f, plant, 1, 1, model, flag)[0] for flag in (True, False)]
    assert (fast["community_solves"], slow["community_solves"]) == (1, 2)
    assert fast["reaction"]["N2"] == pytest.approx(-1)
    np.testing.assert_equal(fast["pools"], slow["pools"])


def test_hypervoxel_splits_at_front():
    f = replace(case(), wells=(Well("I", ((0, 1),),
                                    (Control(0, 0, 0), Control(1, 1, 15))),))
    rows = simulate(f, plant, 2, 1, blocks=[0, 0])
    assert [r["transport_cells"] for r in rows] == [1, 2]
    np.testing.assert_allclose(rows[-1]["pools"]["N2"],
                               simulate(f, plant, 2, 1)[-1]["pools"]["N2"])


def test_cobra_field():
    pytest.importorskip("cobra")
    from .test_community_fba import _producer
    from n2bio.fba.community import build_community_model

    model = build_community_model(
        [_producer()], metabolite_mapping={"glc_e": "glucose", "ac_e": "acetate"},
        medium={"glucose": (-1, 1000), "acetate": (0, 1000)},
        fixed_abundances={"producer": 1.0})
    f = replace(case(), pools={"glucose": np.ones(2), "acetate": np.zeros(2),
                               "N2": np.zeros(2)}, biomass={"producer": np.ones(2)})
    r = simulate(f, plant, .1, .1, model)[0]
    assert r["reaction"]["glucose"] < 0
    assert r["reaction"]["acetate"] > 0
    assert np.all(r["biomass"]["producer"] > 1)
