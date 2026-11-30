import pytest

from n2bio.components import (
    COMPONENTS,
    HYDROCARBON_COMPONENT_NAMES,
    pr_binary_interaction_matrix,
)


def test_explicit_hydrocarbon_slate_uses_distinct_nist_components():
    assert len(HYDROCARBON_COMPONENT_NAMES) == 13
    assert "HC_ali" not in HYDROCARBON_COMPONENT_NAMES
    assert "HC_arom" not in HYDROCARBON_COMPONENT_NAMES
    assert {"o-xylene", "m-xylene", "p-xylene"} <= set(
        HYDROCARBON_COMPONENT_NAMES
    )
    for name in HYDROCARBON_COMPONENT_NAMES:
        component = COMPONENTS[name]
        assert component.cas
        assert component.property_source.startswith("https://webbook.nist.gov/")
        assert component.Tc > 0.0
        assert component.Pc > 0.0
        assert component.MW > 0.0


def test_pr_interactions_include_sources_and_report_unavailable_pairs():
    names = ["N2", "CO2", "methane", "toluene", "o-xylene"]
    kij, missing = pr_binary_interaction_matrix(names)

    assert kij[0, 1] == pytest.approx(-0.0122)
    assert kij[0, 2] == pytest.approx(0.0289)
    assert kij[1, 3] == pytest.approx(0.1056)
    assert kij[3, 4] == 0.0
    assert ("o-xylene", "toluene") in missing
    with pytest.raises(ValueError, match="unavailable"):
        pr_binary_interaction_matrix(names, require_complete=True)
