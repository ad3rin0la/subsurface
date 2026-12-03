"""Finite-inventory equilibrium for ideal binary minerals such as calcite and gypsum."""

from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from typing import NamedTuple


@dataclass(frozen=True)
class BinaryMineral:
    """One mole of pure solid releases one mole of each named free aqueous ion."""
    name: str
    cation: str
    anion: str
    ksp: float

    def __post_init__(self):
        if not self.name or not self.cation or not self.anion or self.cation == self.anion:
            raise ValueError("Supply a mineral name and two distinct ion names")
        if not isfinite(self.ksp) or self.ksp <= 0:
            raise ValueError("Supply a positive finite concentration-product Ksp")


class EquilibriumState(NamedTuple):
    cation_mol_l: float
    anion_mol_l: float
    solid_mol: float


def equilibrate_binary(cation_mol_l, anion_mol_l, solid_mol, water_l, ksp):
    """Equilibrate two free ions with a finite solid using a concentration-product Ksp.

    Concentrations are mol/L of water. The caller supplies an effective Ksp
    in (mol/L)^2 for its chemistry. New solid may precipitate without a seed.
    """
    if any(not isfinite(x) or x < 0 for x in (cation_mol_l, anion_mol_l, solid_mol)):
        raise ValueError("Solid and free-ion inventories must be finite and nonnegative")
    if any(not isfinite(x) or x <= 0 for x in (water_l, ksp)):
        raise ValueError("Water volume and Ksp must be finite and positive")

    # The common increment d satisfies (a + d)(b + d) = Ksp.
    a, b = cation_mol_l, anion_mol_l
    root = hypot(a - b, 2 * sqrt(ksp))
    increment = 2 * (ksp - a * b) / (a + b + root)
    if increment > 0 and increment * water_l >= solid_mol:
        increment = solid_mol / water_l
        return EquilibriumState(a + increment, b + increment, 0.0)

    # Recover the smaller equilibrium concentration from the product to
    # preserve precision when precipitation consumes almost all of one ion.
    larger = (root + abs(a - b)) / 2
    smaller = ksp / larger
    a_eq, b_eq = (larger, smaller) if a >= b else (smaller, larger)
    return EquilibriumState(a_eq, b_eq, solid_mol - increment * water_l)


def equilibrate_assemblage(solutes, solid_mol, minerals, water_l):
    """Equilibrate all enabled phases, including competition for shared ions.

    A key in solid_mol enables a phase for this cell even when its inventory
    is zero. Every sweep conserves both ions of each reaction. Require each
    remaining solid to be saturated and exhausted solids to be undersaturated
    or saturated before returning the new state.
    """
    dissolved, amounts = dict(solutes), dict(solid_mol)
    for _ in range(512):
        for name, amount in amounts.items():
            phase = minerals[name]
            a, b = phase.cation, phase.anion
            dissolved[a], dissolved[b], amounts[name] = equilibrate_binary(
                dissolved.get(a, 0), dissolved.get(b, 0), amount, water_l, phase.ksp
            )
        for name, amount in amounts.items():
            phase = minerals[name]
            ratio = dissolved[phase.cation] * dissolved[phase.anion] / phase.ksp
            if ratio > 1 + 1e-9 or (amount > 0 and ratio < 1 - 1e-9):
                break
        else:
            return dissolved, amounts
    raise RuntimeError("Mineral equilibria did not converge within 512 sweeps")
