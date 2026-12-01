"""
n2bio.transport
===============
Reactive transport sub-package for the N2Bio framework.

Exports
-------
IFDMGrid1D                   : 1D Integral Finite Difference grid.
MultiphaseFlow1D             : 1D two-phase Darcy flow on IFDM grid.
simulate_microbial_transport_3d : 3D aqueous inoculum transport and colonization.
"""

from .grid import IFDMGrid1D
from .flow import MultiphaseFlow1D
from .microbial import simulate_microbial_transport_3d

__all__ = [
    "IFDMGrid1D",
    "MultiphaseFlow1D",
    "simulate_microbial_transport_3d",
]
