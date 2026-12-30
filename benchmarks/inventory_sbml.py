"""Check independent LP vs two copies sharing abundant synthetic exchange pools."""
import argparse
import numpy as np
from scipy.optimize import linprog
from n2bio.inventory.fba.sbml import load, assemble


def benchmark(path):
    net = load(path)
    standalone = linprog(-net.objective, A_eq=net.S,
                         b_eq=np.zeros(net.S.shape[0]), bounds=net.limits)
    if not standalone.success:
        raise RuntimeError(standalone.message)
    indices = np.flatnonzero(net.S.getnnz(axis=0)<=1)
    # Diagnostic pools in native flux units, not physical reservoir columns.
    exchange = {net.ids[i]:{j:1.} for j,i in enumerate(indices)}
    for j in np.flatnonzero(net.objective):
        exchange.setdefault(net.ids[j],{})[len(indices)] = net.objective[j]
    width = len(indices)+1
    member = net.bind(width, exchange, 1.)
    pool = np.full((2,width),1e6)
    rate = assemble([member,member], np.ones((2,2)),chunk=1)
    actual = rate(pool,pool,1.)[:,-1]
    np.testing.assert_allclose(actual,-2*standalone.fun,rtol=1e-6,atol=1e-8)
    print(net.S.shape, len(indices), -standalone.fun, actual)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    benchmark(parser.parse_args().model)
