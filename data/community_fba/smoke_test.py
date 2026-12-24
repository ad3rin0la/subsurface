"""Load draft Filicudi GEMs and exercise N2Bio's shared-pool FBA.

The arbitrary exchange bounds are for a software smoke test only, not reservoir
chemistry or an inferred consortium/abundance. No productivity is inferred.
"""
from pathlib import Path
from n2bio.fba.community import load_sbml_organism, build_community_model, solve_community

directory = Path(__file__).parent / "filicudi"
paths = [directory / f"{accession}.xml.gz" for accession in
         ("GCA_041424115.1", "GCA_041424155.1")]
organisms = [load_sbml_organism(path, validate=False) for path in paths]
# No shared inputs unless explicitly opened. Open an artificial rich medium
# solely to exercise LP coupling, with no oxygen uptake.
community = build_community_model(organisms)
assert "h2" in community.shared_metabolites
assert len(community.shared_metabolites) > 10
for name, reaction_id in community.environment_exchanges.items():
    reaction = community.model.reactions.get_by_id(reaction_id)
    reaction.bounds = (0 if name == "o2" else -10, 1000)
solution = solve_community(community)
assert solution.status == "optimal", solution.status
assert solution.objective_value > 0
print("status:", solution.status)
print("members:", len(community.organisms))
print("reactions:", len(community.model.reactions))
print("shared metabolites:", len(community.shared_metabolites))
print("software-only objective:", solution.objective_value)
