"""Same-source K2 software-only community test; not a prediction of physiology.

Isolate extracellular metabolites with incompatible formula/charge across
bacterial and archaeal CarveMe universes rather than silently equating them.
Matching metabolite IDs and composition are screening criteria, not a full
chemical identity audit. Set an actual reservoir medium before scientific use.
"""
from pathlib import Path
from collections import defaultdict
from n2bio.fba.community import (
    DEFAULT_CANONICAL_METABOLITES, DEFAULT_EXTRACELLULAR_COMPARTMENTS,
    _canonical_name, load_sbml_organism, build_community_model, solve_community)
base = Path(__file__).parent / "K2"
accessions = ["GCA_001508055.1", "GCA_001508115.1", "GCA_001508815.1"]
members = [load_sbml_organism(base / (acc + ".xml.gz"), validate=False) for acc in accessions]
groups = defaultdict(list)
for member in members:
    for metabolite in member.model.metabolites:
        if metabolite.compartment in DEFAULT_EXTRACELLULAR_COMPARTMENTS:
            canonical = _canonical_name(metabolite, DEFAULT_CANONICAL_METABOLITES)
            groups[canonical].append((member, metabolite))
conflicts = []
aliases = {}
for key, group in groups.items():
    formulas = {m.formula for _, m in group if m.formula}
    charges = {m.charge for _, m in group if m.charge is not None}
    # Never merge different protonation states. Keep a distinct external
    # pool per member for conflicting or ambiguous cross-universe chemicals.
    if len(formulas) > 1 or len(charges) > 1:
        conflicts.append(key)
        for member, m in group:
            new_id = f"isolated_{member.organism_id}__{m.id}"
            m.id = new_id
            aliases[new_id] = new_id
community = build_community_model(members, metabolite_mapping=aliases)
assert "h2" in community.shared_metabolites
assert len(community.shared_metabolites) > 10
for key, reaction in community.environment_exchanges.items():
    community.model.reactions.get_by_id(reaction).bounds = (0 if key == "o2" or key.endswith("__o2_e") else -10, 1000)
result = solve_community(community)
assert result.status == "optimal", result.status
assert result.objective_value > 0
print("status", result.status, "members", len(members), "reactions",
      len(community.model.reactions), "external pools", len(community.shared_metabolites))
print("isolated conflicting metabolite names:", sorted(conflicts))
print("objective (software smoke test only):", result.objective_value)
