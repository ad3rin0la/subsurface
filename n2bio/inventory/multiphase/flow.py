"""Horizontal Darcy faces. Transmissibility includes permeability and geometry."""
import numpy as np
from ..compression.joint import joint


def darcy(pa, saturation, edges, trans, viscosity, compress):
    i, j = edges.T
    (dp, t, left, right), idx = joint(
        compress, (pa[i]-pa[j])[:, None], trans[:, None], saturation[i], saturation[j])
    upstream = np.where(dp >= 0, left, right)
    return (t * dp * upstream**2 / viscosity)[idx]
