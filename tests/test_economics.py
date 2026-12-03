from dataclasses import replace

import pytest

from n2bio.economics import EconomicTerms, ProductionCase, evaluate_project, rank_projects
from tests.test_reservoir_3d import _run_reservoir


def test_discounted_cashflow_differences_recovery_and_accounts_for_full_processing_cost():
    history = {"snapshots": [{"time_h": t, "recovered_H2_mol": m}
                             for t, m in [(0, 0), (4380, 1000), (8760, 1250)]]}
    terms = EconomicTerms(10, 30, 0.001, 2, 0.5, 50, 0.21)
    case = ProductionCase(history, terms, [0, 1], [2, 0])
    result = evaluate_project(case)
    first = 2.016 * 5 - 2.016 * 2 - 4.38 - 2
    second = 0.504 * 5 - 0.504 * 2 + 50 - 4.38
    assert result["npv_usd"] == pytest.approx(-30 + first / 1.1 + second / 1.21)
    assert result["intervals"][1]["sold_h2_kg"] == pytest.approx(0.252)


def test_budgeted_ranking_on_real_3d_output():
    history = _run_reservoir(duration_h=2)
    case = ProductionCase(history, EconomicTerms(h2_usd_kg=1, capex_usd=2))
    cases = {"base": case, "cheap": replace(case, terms=replace(case.terms, capex_usd=1)),
             "expensive": replace(case, terms=replace(case.terms, capex_usd=3))}
    assert [name for name, value in rank_projects(cases, capital_budget_usd=2)] == ["cheap", "base"]
    assert rank_projects(cases, capital_budget_usd=0) == []
    assert sum(x["recovered_h2_kg"] for x in evaluate_project(case)["intervals"]) == pytest.approx(
        history["metrics"]["recovered_H2_mol"] * 0.002016
    )


@pytest.mark.parametrize("times,mols", [([0, 0], [0, 2]), ([0, 1], [0, -1]), ([0, 1], [0, float("nan")])])
def test_invalid_history_rejected(times, mols):
    snaps = [dict(time_h=t, recovered_H2_mol=m) for t, m in zip(times, mols)]
    with pytest.raises(ValueError):
        evaluate_project(ProductionCase({"snapshots": snaps}, EconomicTerms(0)))
