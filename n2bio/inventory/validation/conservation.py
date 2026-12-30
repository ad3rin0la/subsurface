import numpy as np


def check(error, scale, name, tol):
    relative = np.abs(error) / np.maximum(1., np.abs(scale))
    if not np.isfinite(relative).all() or np.max(relative) > tol:
        raise RuntimeError(f'{name} residual {np.max(relative):.3g}')
    return float(np.max(relative))


def audit(before, after, flow, feed, produced, reaction, atoms, tol):
    change = after-before
    external = feed-produced
    local = change-flow-external-reaction
    return {
        'local': check(local, before, 'cell inventory', tol),
        'component': check((change-external-reaction).sum(0), before.sum(0),
                           'field inventory', tol),
        'reaction': check(reaction @ atoms, abs(reaction) @ atoms, 'reaction atoms', tol),
        'elements': check((change-external).sum(0) @ atoms,
                          before.sum(0) @ atoms, 'field atoms', tol),
    }
