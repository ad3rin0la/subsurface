"""Conservation and batched LP checks for the scalable field backends."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from n2bio.scaling.compositional import PhaseState, SparseCompositionalTransport
from n2bio.fba.scalable import LPTemplate, ScalableCommunityFBA


def grid(nx=10, ny=10, nz=2):
    fractions = np.array([[0., 0., 0.3], [0., 0., 0.], [1., 1., 0.7]])
    saturation = np.array([0.25, 0., 0.75])
    return SparseCompositionalTransport((nz, ny, nx), (1., 1., 1.), 0.2,
        1e-13, PhaseState(fractions, saturation), rock_compressibility_pa_inv=1e-8)


def test_closed_transport_conserves_three_components():
    transport = grid()
    p = np.full(transport.n, 150e5)
    # A small imposed initial pressure difference causes internal, conservative flux.
    p[0] += 200
    n = np.ones((3, transport.n))
    n[0, :transport.n//2] = 3
    nnew, pn, recovered, diagnostics = transport.advance(n, p, 0.25)
    assert np.all(nnew >= 0)
    assert np.all(np.isfinite(pn))
    np.testing.assert_allclose(nnew.sum(axis=1)+recovered, n.sum(axis=1), atol=1e-8)
    assert diagnostics['max_abs_balance_mol'] < 1e-8


def test_positive_well_recovery_and_balance():
    transport = grid()
    n = np.ones((3, transport.n))
    p = np.full(transport.n, 150e5)
    wells = np.zeros(transport.n)
    wells[0] = 1e-7
    wells[-1] = -1e-7
    source = np.zeros_like(n)
    source[0, 0] = 0.0002
    nnew, _, recovered, diagnostics = transport.advance(n, p, 1., volume_sources_m3_h=wells, injection_mol_h=source)
    assert recovered.sum() > 0
    assert diagnostics['max_abs_balance_mol'] < 1e-7
    np.testing.assert_allclose(nnew.sum(axis=1)+recovered,
                               n.sum(axis=1)+source.sum(axis=1), atol=1e-7)


def toy_lp():
    # e + growth = 0, e is net secretion (negative for substrate uptake).
    return LPTemplate(c=np.array([0., 1.]), bounds=((-10., 100.), (0., 100.)),
        eq=csr_matrix([[1., 1.]]), rhs_eq=np.array([0.]),
        ub=csr_matrix((0, 2)), rhs_ub=np.empty(0),
        exchange_rows=csr_matrix([[1., 0.]]), exchange_names=('substrate',),
        growth_rows=csr_matrix([[0., 1.]]), growth_names=('microbe',))


def test_exact_fba_reuse_and_inventory_limits():
    n = 1000
    levels = np.array([0.001, 0.003, 0.005, 0.01])
    pool = levels[np.arange(n)%4][None, :]
    biomass = np.ones(n)
    biomass[-1] = 0
    result = ScalableCommunityFBA(toy_lp()).solve_cells(pool, biomass, 1.)
    assert result.unique_lps == 4
    assert set(result.status) == {'optimal', 'inactive'}
    np.testing.assert_allclose(result.growth_fluxes[0, :-1], pool[0, :-1]*1000, rtol=1e-12)
    np.testing.assert_allclose(result.exchange_fluxes[0, :-1], -pool[0, :-1]*1000, rtol=1e-12)
    assert result.max_equality_residual < 1e-9
    assert result.max_negative_inventory < 1e-9


def test_fba_no_model_per_cell_and_budget_guard():
    s = ScalableCommunityFBA(toy_lp())
    with pytest.raises(RuntimeError, match='unique'):
        s.solve_cells(np.linspace(0.001, 0.009, 50)[None, :], np.ones(50), 1., max_unique=2)


def test_10000_cell_sparse_pressure_and_transport():
    solver = grid(100, 50, 2)
    p = np.full(solver.n, 150e5)
    source = np.zeros(solver.n)
    source[0] = 1e-7
    source[-1] = -1e-7
    n = np.ones((3, solver.n))
    nnew, _, product, diag = solver.advance(n, p, 0.1, volume_sources_m3_h=source)
    assert nnew.shape == (3, 10000)
    assert diag['max_abs_balance_mol'] < 1e-6
    assert product.sum() >= 0


def test_100000_cell_fba_cache():
    nc = 100000
    levels = np.array([0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008])
    pool = levels[np.arange(nc)%8][None, :]
    result = ScalableCommunityFBA(toy_lp()).solve_cells(pool, np.ones(nc), 1.)
    assert result.unique_lps == 8
    assert np.all(result.status == 'optimal')
    assert result.max_equality_residual < 1e-9


def test_invalid_phase_assignment_rejected():
    with pytest.raises(ValueError, match='absent phase'):
        SparseCompositionalTransport((2, 2, 2), (1, 1, 1), 0.2, 1e-13,
            PhaseState(np.ones((3, 1))/3, np.array([1., 0., 0.])))


def test_compile_community_preserves_linear_constraints_and_opens_uptake():
    from n2bio.fba.scalable import compile_community_lp
    from types import SimpleNamespace

    class Var:
        def __init__(self, name, lb, ub):
            self.name, self.lb, self.ub = name, lb, ub

    class Expression:
        def __init__(self, coeff, lb=None, ub=None, direction='max'):
            self.coeff, self.lb, self.ub, self.direction = coeff, lb, ub, direction

        def get_linear_coefficients(self, variables):
            return {v: self.coeff.get(v.name, 0.) for v in variables}

    fwd_ex, rev_ex = Var('xf', 0, 1000), Var('xr', 0, 0)  # closed medium
    fwd_g, rev_g = Var('gf', 0, 1000), Var('gr', 0, 0)
    vars_ = [fwd_ex, rev_ex, fwd_g, rev_g]
    mass = Expression({'xf': -1, 'xr': 1, 'gf': -1, 'gr': 1}, lb=0, ub=0)
    objective = Expression({'gf': 1, 'gr': -1})

    class Reactions:
        def get_by_id(self, name):
            return {'EX': SimpleNamespace(forward_variable=fwd_ex, reverse_variable=rev_ex),
                    'G': SimpleNamespace(forward_variable=fwd_g, reverse_variable=rev_g)}[name]

    model = SimpleNamespace(variables=vars_, constraints=[mass], objective=objective,
                            reactions=Reactions())
    community = SimpleNamespace(model=model, environment_exchanges={'feed': 'EX'},
                                biomass_reactions={'bug': 'G'})
    compiled = compile_community_lp(community, uptake_ceiling_flux=10.)
    assert compiled.bounds[1][1] == 10.
    out = ScalableCommunityFBA(compiled).solve_cells(np.array([[0.002, 0.005]]),
                                                       np.ones(2), 1.)
    np.testing.assert_allclose(out.growth_fluxes[0], [2., 5.])
    assert out.max_equality_residual < 1e-8
