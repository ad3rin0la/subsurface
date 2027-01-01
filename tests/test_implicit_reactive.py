import numpy as np
from examples.implicit_reactive import run
from n2bio.scaling.implicit import pressure_update


def test_pressure_correction():
    storage = np.array([1.,2.])
    faces = [(np.array([0]),np.array([1]),np.array([3.]))]
    b = np.array([2.,-1.])
    dp = pressure_update(np.ones(2),b,storage,faces,2.)
    np.testing.assert_allclose(np.array([[7.,-6.],[-6.,8.]])@dp,b)


def test_oil_flow_and_reaction_above_64():
    result = run(60.,120.)
    d = result["metrics"]
    assert d["accepted_steps"] >= 2
    assert d["peak_relative_volume_closure"] <= 1e-9
    assert d["peak_accepted_scaled_residual"] <= 1e-9
    assert d["max_abs_component_balance_mol"] < 1e-7
    assert abs(d["water_balance_l"]) < 1e-7
    assert min(d["gross_face_volume_l_water_oil_gas"]) > 0
    assert d["net_reaction_moles"][-2] > 0
    assert abs(sum(d["net_reaction_moles"])) < 1e-10
    last = result["snapshots"][-1]
    assert np.ptp(last["pressure_bar"]) > 0
    assert np.min(last["component_moles"]) >= 0
    sat = np.array([last[k] for k in ("S_w","S_o","S_g")])
    assert sat.min() > 0
    np.testing.assert_allclose(sat.sum(axis=0),1.,rtol=0,atol=1e-9)


def test_retry_ledger(monkeypatch):
    import n2bio.scaling.implicit as solver
    original = solver.solve
    attempts = []
    def fail_once(*args):
        result = original(*args)
        attempts.append(True)
        if len(attempts)==1:
            raise RuntimeError("reject after trial")
        return result
    monkeypatch.setattr(solver,"solve",fail_once)
    d = run(12.,24.,2)["metrics"]
    assert d["rejected_timestep_attempts"] == 1
    assert d["accepted_steps"] == 3
    assert d["max_abs_component_balance_mol"] < 1e-7


if __name__ == "__main__":
    test_pressure_correction()
    test_oil_flow_and_reaction_above_64()
