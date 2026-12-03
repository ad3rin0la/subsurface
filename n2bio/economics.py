"""Discounted economics for simulated production histories in constant USD."""

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Optional, Sequence

from n2bio.components import COMPONENTS


@dataclass(frozen=True)
class EconomicTerms:
    h2_usd_kg: float
    capex_usd: float = 0.0
    fixed_opex_usd_h: float = 0.0
    h2_processing_usd_kg_recovered: float = 0.0
    h2_sales_fraction: float = 1.0
    incremental_oil_usd_bbl: float = 0.0
    annual_discount_rate: float = 0.0


@dataclass(frozen=True)
class ProductionCase:
    simulation: Mapping
    terms: EconomicTerms
    incremental_oil_bbl: Optional[Sequence[float]] = None
    other_opex_usd: Optional[Sequence[float]] = None


def _interval_values(values, count, name):
    if values is None:
        return [0.0] * count
    if len(values) != count or any(not isfinite(x) or x < 0 for x in values):
        raise ValueError(f"{name} requires one finite nonnegative value per interval")
    return values


def evaluate_project(case: ProductionCase):
    """Value cumulative recovered H2 and optional measured incremental oil.

    Use an hour-zero, zero-production baseline. All interval revenues and
    operating costs are paid at interval end. Initial capital is paid at zero.
    A year is 365 days. Oil and other costs are interval totals.
    """
    terms = case.terms
    for name, value in vars(terms).items():
        if not isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if terms.h2_sales_fraction > 1:
        raise ValueError("h2_sales_fraction must lie in [0, 1]")
    history = case.simulation["snapshots"]
    if len(history) < 2 or history[0]["time_h"] != 0 or history[0]["recovered_H2_mol"] != 0:
        raise ValueError("Expected zero initial time and recovery, followed by production intervals")
    oil = _interval_values(case.incremental_oil_bbl, len(history) - 1, "incremental_oil_bbl")
    costs = _interval_values(case.other_opex_usd, len(history) - 1, "other_opex_usd")
    ledger = []
    npv = -terms.capex_usd
    for start, end, barrels, cost in zip(history, history[1:], oil, costs):
        time_h = end["time_h"]
        hours = time_h - start["time_h"]
        mol = end["recovered_H2_mol"] - start["recovered_H2_mol"]
        if not isfinite(hours) or hours <= 0 or not isfinite(mol) or mol < 0:
            raise ValueError("Time must increase and cumulative recovery must be finite and nondecreasing")
        recovered_kg = mol * COMPONENTS["H2"].MW / 1000.0
        sold_kg = recovered_kg * terms.h2_sales_fraction
        revenue = sold_kg * terms.h2_usd_kg + barrels * terms.incremental_oil_usd_bbl
        opex = cost + hours * terms.fixed_opex_usd_h + recovered_kg * terms.h2_processing_usd_kg_recovered
        cash = revenue - opex
        discounted = cash * (1.0 + terms.annual_discount_rate) ** (-time_h / 8760.0)
        npv += discounted
        ledger.append(dict(time_h=time_h, recovered_h2_kg=recovered_kg, sold_h2_kg=sold_kg,
                           incremental_oil_bbl=barrels, revenue_usd=revenue, opex_usd=opex,
                           net_cash_usd=cash, discounted_cash_usd=discounted))
    return dict(capex_usd=terms.capex_usd, intervals=ledger, npv_usd=npv)


def rank_projects(cases: Mapping[str, ProductionCase], *, capital_budget_usd=None):
    """Rank eligible alternatives over the same horizon by NPV, then by name."""
    if capital_budget_usd is not None and (not isfinite(capital_budget_usd) or capital_budget_usd < 0):
        raise ValueError("capital_budget_usd must be finite and nonnegative")
    ranking = []
    horizon = None
    for name, case in cases.items():
        result = evaluate_project(case)
        end_h = result["intervals"][-1]["time_h"]
        if horizon is not None and end_h != horizon:
            raise ValueError("Candidate histories must cover the same time horizon")
        horizon = end_h
        if capital_budget_usd is None or case.terms.capex_usd <= capital_budget_usd:
            ranking.append((name, result["npv_usd"]))
    return sorted(ranking, key=lambda item: (-item[1], item[0]))
