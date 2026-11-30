"""
thermophysics/solubility.py
============================
Approximate gas solubility in water / NaCl brine using Henry's law.

The correlations use dilute-water reference solubilities with van't Hoff
temperature and Setschenow salting-out corrections. They are screening
approximations, not a substitute for validated high-pressure brine PVT data.

Units:
    T        – Kelvin
    P_gas    – bar
    m_NaCl   – mol/kg (molality)
    kH       – bar (mole-fraction-basis Henry constant)
    [gas]_aq – mol/L dissolved concentration
"""

import numpy as np


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class _GasSolubility:
    """
    Base class for dilute-water Henry-law solubility.

    The reference concentration is in mol/L/bar and the heat of solution
    is negative for exothermic dissolution.
    """

    # To be set by subclass
    _name: str = ""
    _reference_concentration_mol_L_bar: float = 0.0
    _reference_temperature_k: float = 298.15
    _heat_of_solution_j_mol: float = 0.0
    _gas_constant_j_mol_k: float = 8.314462618

    # Setschenow parameters (defaults; subclass may override)
    _lambda_gas_Na: float = 0.0
    _zeta_gas_Na_Cl: float = 0.0

    def henry_constant_pure_water(self, T: float) -> float:
        """
        Henry constant for gas in pure water on mole-fraction basis [bar].

        Parameters
        ----------
        T : float  Temperature [K].

        Returns
        -------
        float  Henry constant kH [bar], mole-fraction basis.
        """
        return self.henry_constant_molar(T) * (1000.0 / 18.015)

    def henry_constant_molar(self, T: float) -> float:
        """
        Henry constant on a volumetric (molar) basis [L·bar/mol].

        Uses ``ln(c/c_ref) = ΔH/R * (1/T_ref - 1/T)`` for dissolved
        concentration before inversion to the Henry constant.

        Parameters
        ----------
        T : float  Temperature [K].

        Returns
        -------
        float  kH [L·bar/mol].
        """
        if not np.isfinite(T) or T <= 0.0:
            raise ValueError("Temperature must be finite and positive.")
        concentration = self._reference_concentration_mol_L_bar * np.exp(
            self._heat_of_solution_j_mol
            / self._gas_constant_j_mol_k
            * (1.0 / self._reference_temperature_k - 1.0 / T)
        )
        return 1.0 / concentration

    def henry_constant_brine(self, T: float, m_NaCl: float) -> float:
        """
        Henry constant in NaCl brine (Setschenow salting-out) [L·bar/mol].

        ln(kH_brine / kH_water) = (λ_gas-Na + ζ_gas-Na-Cl * m_Cl) * m_Na

        For NaCl: m_Na = m_Cl = m_NaCl.

        Parameters
        ----------
        T : float      Temperature [K].
        m_NaCl : float Molality of NaCl [mol/kg].

        Returns
        -------
        float  Henry constant in brine [L·bar/mol].
        """
        kH_w = self.henry_constant_molar(T)
        m_Na = m_NaCl
        m_Cl = m_NaCl
        ln_correction = (self._lambda_gas_Na + self._zeta_gas_Na_Cl * m_Cl) * m_Na
        return kH_w * np.exp(ln_correction)

    def dissolved_concentration(self, T: float, P_gas_bar: float,
                                m_NaCl: float = 0.0) -> float:
        """
        Dissolved gas concentration via Henry's law [mol/L].

        [gas]_aq = P_gas / kH_brine

        Parameters
        ----------
        T : float           Temperature [K].
        P_gas_bar : float   Partial pressure of gas [bar].
        m_NaCl : float      NaCl molality [mol/kg]. Default 0 (pure water).

        Returns
        -------
        float  Dissolved concentration [mol/L].
        """
        kH = self.henry_constant_brine(T, m_NaCl)
        if kH <= 0.0:
            return 0.0
        return P_gas_bar / kH   # (bar) / (L·bar/mol) = mol/L

    def solubility_bar_per_mol_L(self, T: float, m_NaCl: float = 0.0) -> float:
        """
        Return Henry constant for direct use: bar / (mol/L) = L·bar/mol.

        Convenience alias for henry_constant_brine.
        """
        return self.henry_constant_brine(T, m_NaCl)


# ---------------------------------------------------------------------------
# N₂ Solubility
# ---------------------------------------------------------------------------

class N2Solubility(_GasSolubility):
    """
    N₂ solubility in water / NaCl brine.

    Reference solubility is calibrated to the dilute-water verification data
    in ``n2bio.verification.stage1_thermo``. Temperature and salinity
    dependencies are approximate.
    """

    _name = "N2"
    _reference_concentration_mol_L_bar = 6.5e-4
    _heat_of_solution_j_mol = -5000.0
    _lambda_gas_Na = 0.1015
    _zeta_gas_Na_Cl = -0.0009


# ---------------------------------------------------------------------------
# CO₂ Solubility
# ---------------------------------------------------------------------------

class CO2Solubility(_GasSolubility):
    """
    CO₂ solubility in water / NaCl brine.

    Pure-water reference solubility and temperature dependence are converted
    from Sander (2023), citing Fernández-Prini et al. (2003). The retained
    Setschenow coefficients are screening estimates, not calibrated brine data.

    Source: https://doi.org/10.5194/acp-23-10901-2023
    """

    _name = "CO2"
    _reference_concentration_mol_L_bar = 3.4e-2
    _heat_of_solution_j_mol = -8.314462618 * 2300.0
    _lambda_gas_Na = 0.1070
    _zeta_gas_Na_Cl = -0.0020


# ---------------------------------------------------------------------------
# H₂ Solubility
# ---------------------------------------------------------------------------

class H2Solubility(_GasSolubility):
    """
    H₂ solubility in water / NaCl brine.

    Pure-water reference solubility and temperature dependence are converted
    from Sander (2023), citing Fernández-Prini et al. (2003). The retained
    Setschenow coefficients are screening estimates, not calibrated brine data.

    Source: https://doi.org/10.5194/acp-23-10901-2023
    """

    _name = "H2"
    _reference_concentration_mol_L_bar = 7.8e-4
    _heat_of_solution_j_mol = -8.314462618 * 530.0
    _lambda_gas_Na = 0.0920
    _zeta_gas_Na_Cl = -0.0008


# ---------------------------------------------------------------------------
# Convenience module-level functions (backward-compatible API)
# ---------------------------------------------------------------------------

_n2_sol = N2Solubility()
_co2_sol = CO2Solubility()
_h2_sol = H2Solubility()


def henry_constant_N2_pure_water(T: float) -> float:
    """Henry constant for N₂ in pure water [L·bar/mol]."""
    return _n2_sol.henry_constant_molar(T)


def henry_constant_N2_brine(T: float, m_NaCl: float) -> float:
    """Henry constant for N₂ in NaCl brine [L·bar/mol]."""
    return _n2_sol.henry_constant_brine(T, m_NaCl)


def dissolved_N2(T: float, P_N2_bar: float, m_NaCl: float = 0.0) -> float:
    """
    Dissolved N₂ concentration [mol/L].

    Parameters
    ----------
    T : float           Temperature [K].
    P_N2_bar : float    N₂ partial pressure [bar].
    m_NaCl : float      NaCl molality [mol/kg].

    Returns
    -------
    float  [N₂]_aq [mol/L].
    """
    return _n2_sol.dissolved_concentration(T, P_N2_bar, m_NaCl)


def dissolved_CO2(T: float, P_CO2_bar: float, m_NaCl: float = 0.0) -> float:
    """Dissolved CO₂ concentration [mol/L]."""
    return _co2_sol.dissolved_concentration(T, P_CO2_bar, m_NaCl)


def dissolved_H2(T: float, P_H2_bar: float, m_NaCl: float = 0.0) -> float:
    """Dissolved H₂ concentration [mol/L]."""
    return _h2_sol.dissolved_concentration(T, P_H2_bar, m_NaCl)
