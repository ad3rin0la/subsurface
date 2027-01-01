import numpy as np
from examples.implicit_community import run,fixture


def test_joint_implicit():
    a,b = run(),run(False)
    d = a["metrics"]
    assert d["recursive_pressure"]["solves"] > 0
    assert len(d["recursive_pressure"]["levels"]) > 1
    assert d["eos_work"]["regions"] < d["eos_work"]["cells"]
    assert d["peak_relative_volume_closure"] <= 1e-9
    assert d["max_abs_component_balance_mol"] < 1e-8
    bio = d["community_fba"]
    assert bio["region_visits"] < bio["cell_visits"]
    assert bio["lp_solves"] > 0
    total = .01/(1-.25*.01)**2
    np.testing.assert_allclose(bio["biomass_gdw"]["a"],.4*total)
    np.testing.assert_allclose(bio["biomass_gdw"]["b"],.6*total)
    np.testing.assert_allclose(bio["net_exchange_mol"]["feed"],-64*(total-.01)*.1)
    for key in ("pressure_bar","component_moles","water_volume_l","S_g"):
        np.testing.assert_allclose(a["snapshots"][-1][key],b["snapshots"][-1][key],
                                   rtol=1e-8,atol=1e-10)


def test_retry_no_double_growth(monkeypatch):
    import n2bio.scaling.implicit as backend
    original = backend.solve
    calls = []
    def reject(*args):
        result = original(*args)
        calls.append(True)
        if len(calls)==1:
            raise RuntimeError("forced rejection")
        return result
    monkeypatch.setattr(backend,"solve",reject)
    d = run(side=2,dt=.5)["metrics"]
    assert d["rejected_timestep_attempts"] == 1
    np.testing.assert_allclose(d["community_fba"]["biomass_gdw"]["a"],
                               .004/(1-.25*.01)**2)


def test_bad_mapping():
    config = fixture()
    config.exchange_map.clear()
    with np.testing.assert_raises_regex(ValueError,"map every"):
        run(community=config)


def test_inactive_cells():
    from dataclasses import replace
    config = replace(fixture(),biomass_gdw=0.)
    bio = run(side=2,community=config)["metrics"]["community_fba"]
    assert bio["lp_solves"] == 0
    assert bio["net_exchange_mol"]["feed"] == 0


if __name__ == "__main__":
    test_joint_implicit()
    test_bad_mapping()
    test_inactive_cells()
