"""
components.py
=============
Defines component data for the N2Bio framework: critical properties,
acentric factors, molecular weights, and volume shift parameters for
use with Peng-Robinson EOS.

Components modelled:
  N2, CO2, H2, NH3, H2O, HC_ali (pseudo), HC_arom (pseudo), NaCl, Temperature
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Component:
    """
    Thermodynamic component descriptor.

    Attributes
    ----------
    name : str
        Component identifier string.
    Tc : float
        Critical temperature [K].
    Pc : float
        Critical pressure [Pa].
    omega : float
        Acentric factor [-].
    MW : float
        Molecular weight [g/mol].
    volume_shift : float
        Peneloux volume shift parameter [m³/mol].  Negative values correct
        PR EOS liquid volumes upward (gas volumes are less sensitive).
    formula : str, optional
        Chemical formula for display purposes.
    """
    name: str
    Tc: float           # K
    Pc: float           # Pa
    omega: float        # [-]
    MW: float           # g/mol
    volume_shift: float = 0.0   # m³/mol  (Peneloux correction)
    formula: str = ""
    cas: str = ""
    property_source: str = ""


# ---------------------------------------------------------------------------
# Component library – critical properties from NIST / standard references
# ---------------------------------------------------------------------------

COMPONENTS: Dict[str, Component] = {
    # ---------- light gases ----------
    "N2": Component(
        name="N2",
        Tc=126.19,          # K   (NIST WebBook)
        Pc=33.96e5,         # Pa  (33.96 bar)
        omega=0.037,
        MW=28.014,
        volume_shift=-1.5e-6,    # m³/mol  ~−1.5 cm³/mol (Peneloux gas correction)
        formula="N₂",
    ),
    "CO2": Component(
        name="CO2",
        Tc=304.13,          # K
        Pc=73.77e5,         # Pa  (73.77 bar)
        omega=0.224,
        MW=44.010,
        volume_shift=-2.5e-6,    # m³/mol  ~−2.5 cm³/mol
        formula="CO₂",
    ),
    "H2": Component(
        name="H2",
        Tc=33.14,           # K
        Pc=12.96e5,         # Pa  (12.96 bar)
        omega=-0.216,
        MW=2.016,
        volume_shift=-1.0e-6,    # m³/mol  ~−1.0 cm³/mol
        formula="H₂",
    ),
    # ---------- nitrogen species ----------
    "NH3": Component(
        name="NH3",
        Tc=405.56,          # K
        Pc=113.53e5,        # Pa
        omega=0.252,
        MW=17.031,
        volume_shift=0.0,
        formula="NH₃",
    ),
    # ---------- water ----------
    "H2O": Component(
        name="H2O",
        Tc=647.096,         # K
        Pc=220.64e5,        # Pa  (220.64 bar)
        omega=0.345,
        MW=18.015,
        volume_shift=-1.0e-6,    # m³/mol  ~−1 cm³/mol
        formula="H₂O",
    ),
    # ---------- hydrocarbon pseudo-components ----------
    # HC_ali: aliphatic pool, fermentable (acetate equivalent, C2H4O2)
    "HC_ali": Component(
        name="HC_ali",
        Tc=590.0,           # K  (representative C4 alkane average)
        Pc=38.0e5,          # Pa
        omega=0.200,
        MW=60.052,          # g/mol  (acetic acid as acetate equiv.)
        volume_shift=0.0,
        formula="HC_ali",
    ),
    # HC_arom: aromatic pool, inhibitory (toluene representative)
    "HC_arom": Component(
        name="HC_arom",
        Tc=591.75,          # K  (toluene)
        Pc=41.06e5,         # Pa
        omega=0.264,
        MW=92.141,          # g/mol  (toluene)
        volume_shift=0.0,
        formula="HC_arom",
    ),
    # ---------- salinity pseudo-component ----------
    "NaCl": Component(
        name="NaCl",
        Tc=3400.0,          # K  (fictitious, purely for bookkeeping)
        Pc=1.0e5,
        omega=0.0,
        MW=58.443,
        volume_shift=0.0,
        formula="NaCl",
    ),
}


# Explicit molecular hydrocarbons for compositional reservoir models.
# Critical properties and molecular weights are from the NIST Chemistry
# WebBook; acentric factors are standard literature values. The legacy HC_ali
# and HC_arom entries above remain only for the historical batch-kinetics API.
HYDROCARBON_COMPONENT_NAMES: Tuple[str, ...] = (
    "methane",
    "ethane",
    "propane",
    "n-butane",
    "n-pentane",
    "n-hexane",
    "n-heptane",
    "n-octane",
    "benzene",
    "toluene",
    "o-xylene",
    "m-xylene",
    "p-xylene",
)

_NIST_WEBBOOK = "https://webbook.nist.gov/cgi/cbook.cgi?ID={}&Mask=4"

_MOLECULAR_HYDROCARBONS = (
    # name, CAS, Tc [K], Pc [bar], omega, MW [g/mol], formula, NIST ID
    ("methane", "74-82-8", 190.564, 45.99, 0.01142, 16.043, "CH₄", "C74828"),
    ("ethane", "74-84-0", 305.322, 48.72, 0.0995, 30.070, "C₂H₆", "C74840"),
    ("propane", "74-98-6", 369.830, 42.48, 0.1523, 44.097, "C₃H₈", "C74986"),
    ("n-butane", "106-97-8", 425.12, 37.96, 0.2002, 58.1222, "C₄H₁₀", "C106978"),
    ("n-pentane", "109-66-0", 469.70, 33.70, 0.2510, 72.149, "C₅H₁₂", "C109660"),
    ("n-hexane", "110-54-3", 507.60, 30.25, 0.3013, 86.175, "C₆H₁₄", "C110543"),
    ("n-heptane", "142-82-5", 540.20, 27.40, 0.3490, 100.202, "C₇H₁₆", "C142825"),
    ("n-octane", "111-65-9", 568.70, 24.90, 0.3990, 114.229, "C₈H₁₈", "C111659"),
    ("benzene", "71-43-2", 562.02, 48.95, 0.2120, 78.114, "C₆H₆", "C71432"),
    ("toluene", "108-88-3", 591.75, 41.06, 0.2640, 92.1384, "C₇H₈", "C108883"),
    ("o-xylene", "95-47-6", 630.30, 37.30, 0.3110, 106.165, "C₈H₁₀", "C95476"),
    ("m-xylene", "108-38-3", 617.00, 35.40, 0.3260, 106.165, "C₈H₁₀", "C108383"),
    ("p-xylene", "106-42-3", 616.20, 35.10, 0.3240, 106.165, "C₈H₁₀", "C106423"),
)

for (
    _name,
    _cas,
    _tc,
    _pc_bar,
    _omega,
    _mw,
    _formula,
    _nist_id,
) in _MOLECULAR_HYDROCARBONS:
    COMPONENTS[_name] = Component(
        name=_name,
        Tc=_tc,
        Pc=_pc_bar * 1.0e5,
        omega=_omega,
        MW=_mw,
        formula=_formula,
        cas=_cas,
        property_source=_NIST_WEBBOOK.format(_nist_id),
    )


# ChemSep PR interaction parameters are used where available. AGA/ISO
# natural-gas parameters provide the N2/light-hydrocarbon fallback. Pairs
# absent from both sources are deliberately reported as uncalibrated; a
# zero-valued fallback is a model assumption, not measured PVT data.
_CHEMSEP_PR_KIJ = {
    ("CO2", "N2"): -0.0122,
    ("H2", "N2"): 0.0711,
    ("H2", "CO2"): -0.1622,
    ("methane", "N2"): 0.0289,
    ("ethane", "N2"): 0.0533,
    ("ethane", "methane"): -0.0059,
    ("propane", "N2"): 0.0878,
    ("propane", "methane"): 0.0119,
    ("propane", "ethane"): 0.0011,
    ("n-butane", "N2"): 0.0711,
    ("n-butane", "CO2"): 0.1352,
    ("n-butane", "H2"): -0.3970,
    ("n-pentane", "N2"): 0.1000,
    ("n-pentane", "CO2"): 0.1252,
    ("n-pentane", "n-butane"): 0.0174,
    ("n-hexane", "N2"): 0.1496,
    ("n-hexane", "CO2"): 0.1100,
    ("n-hexane", "H2"): -0.0300,
    ("n-hexane", "n-butane"): -0.0056,
    ("n-heptane", "N2"): 0.1441,
    ("n-heptane", "CO2"): 0.1000,
    ("n-heptane", "n-butane"): 0.0033,
    ("n-heptane", "n-pentane"): 0.0074,
    ("n-heptane", "n-hexane"): -0.0078,
    ("n-octane", "N2"): -0.4000,
    ("n-octane", "n-butane"): 0.0074,
    ("n-octane", "n-pentane"): 0.0,
    ("benzene", "N2"): 0.1641,
    ("benzene", "methane"): 0.0807,
    ("benzene", "ethane"): 0.0322,
    ("benzene", "propane"): 0.0233,
    ("toluene", "CO2"): 0.1056,
    ("toluene", "H2"): -0.5100,
}

# AGA/ISO natural-gas PR matrix values where the ChemSep table has no entry.
_AGA_N2_HC_KIJ = {
    "n-butane": 0.080,
    "n-pentane": 0.092,
    "n-hexane": 0.080,
    "n-heptane": 0.080,
    "n-octane": 0.080,
}


def pr_binary_interaction_matrix(
    component_names: List[str],
    *,
    require_complete: bool = False,
):
    """Return a symmetric PR ``kij`` matrix and uncalibrated pair list.

    ChemSep PR values take precedence. AGA/ISO values fill available
    nitrogen/alkane pairs. All other missing pairs use the conventional zero
    interaction assumption and are returned so callers can surface that
    uncertainty or reject the matrix with ``require_complete=True``.
    """
    import numpy as np

    matrix = np.zeros((len(component_names), len(component_names)), dtype=float)
    missing = []
    for i, first in enumerate(component_names):
        if first not in COMPONENTS:
            raise KeyError(f"Unknown EOS component {first!r}.")
        for j in range(i):
            second = component_names[j]
            pair = (first, second)
            reverse_pair = (second, first)
            value = _CHEMSEP_PR_KIJ.get(pair, _CHEMSEP_PR_KIJ.get(reverse_pair))
            if value is None:
                if "N2" in pair:
                    hydrocarbon = second if first == "N2" else first
                    value = _AGA_N2_HC_KIJ.get(hydrocarbon)
            if value is None:
                missing.append(tuple(sorted(pair)))
                continue
            matrix[i, j] = matrix[j, i] = value
    if require_complete and missing:
        raise ValueError(
            "PR binary interaction data are unavailable for: "
            + ", ".join(f"{first}/{second}" for first, second in missing)
        )
    return matrix, tuple(missing)


class ComponentSystem:
    """
    Tracks the full set of N2Bio components and their phase assignments.

    The 9-component system is:
        0  CO₂
        1  N₂
        2  H₂
        3  NH₄⁺ / NH₃  (total ammonium-N, speciated separately)
        4  HC_ali       (aliphatic HC pool)
        5  HC_arom      (aromatic HC pool)
        6  H₂O
        7  NaCl
        8  Temperature  (carried as a pseudo-component for transport bookkeeping)

    Phase assignments:
        - Gas  phase: CO₂, N₂, H₂  (can also dissolve in brine)
        - Aqueous phase: all components
        - Solid / immobile: HC_ali, HC_arom (treated as dissolved organic carbon
          pools in the aqueous phase for kinetics, but tracked separately)
    """

    COMPONENT_NAMES: List[str] = [
        "CO2", "N2", "H2", "NH3", "HC_ali", "HC_arom", "H2O", "NaCl", "Temperature"
    ]

    GAS_COMPONENTS: List[str] = ["CO2", "N2", "H2"]
    AQUEOUS_COMPONENTS: List[str] = ["CO2", "N2", "H2", "NH3", "HC_ali", "HC_arom",
                                      "H2O", "NaCl"]
    BIOLOGICAL_COMPONENTS: List[str] = ["N2", "NH3", "HC_ali", "HC_arom", "H2"]

    def __init__(self):
        self._components: Dict[str, Component] = {
            k: COMPONENTS[k] for k in self.COMPONENT_NAMES if k in COMPONENTS
        }
        # Temperature is a pseudo-component – use H2O entry as placeholder
        self._components["Temperature"] = Component(
            name="Temperature",
            Tc=0.0, Pc=0.0, omega=0.0, MW=0.0,
            formula="T"
        )

    def __getitem__(self, name: str) -> Component:
        return self._components[name]

    def __contains__(self, name: str) -> bool:
        return name in self._components

    @property
    def gas_components(self) -> List[Component]:
        """Returns Component objects for the gas-phase species."""
        return [COMPONENTS[n] for n in self.GAS_COMPONENTS]

    @property
    def aqueous_components(self) -> List[Component]:
        """Returns Component objects for dissolved species."""
        return [COMPONENTS[n] for n in self.AQUEOUS_COMPONENTS]

    def index(self, name: str) -> int:
        """Returns the index of a component in COMPONENT_NAMES list."""
        return self.COMPONENT_NAMES.index(name)

    def mw(self, name: str) -> float:
        """Molecular weight [g/mol] for the named component."""
        return self._components[name].MW

    def __repr__(self) -> str:
        return (f"ComponentSystem(n={len(self.COMPONENT_NAMES)}, "
                f"components={self.COMPONENT_NAMES})")
