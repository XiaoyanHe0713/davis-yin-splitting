"""Independent numerical checks for correlation calibration and its DYS solver.

Run from this directory with ``python -m unittest -v test_risk``.
"""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import brentq

from problem import RiskProblem, make_problem
from solver import AndersonHistory, solve


def frobenius(a, b):
    return float(np.sum(a * b))


def huber_sum(errors, scale):
    # This form of delta^2 (sqrt(1 + (r/delta)^2) - 1) is stable near zero.
    return np.sum(errors**2 / (1 + np.hypot(1, errors / scale)))


def make_oracle_case(quote):
    """Four identical-variance baskets; solve the entire SDP by symmetry."""
    assets, baskets, mu, scale = 4, 5, 0.12, 0.18
    weights = np.full((baskets, assets), 0.5)
    problem = RiskProblem(weights, np.full(baskets, quote), mu=mu, huber_scale=scale)
    # Permutations preserve the objective and constraints. The unique minimizer
    # thus has a common off-diagonal rho. Its eigenvalues are 1-rho (three
    # times) and 1+3*rho, so this interval describes all feasible such rho.
    low, high = -1 / 3, 1.0

    def derivative(rho):
        error = 1 + 3 * rho - quote
        return 3 * baskets * error / np.hypot(1, error / scale) + 12 * mu * rho

    if derivative(low) >= 0:
        rho = low
    elif derivative(high) <= 0:
        rho = high
    else:
        rho = brentq(derivative, low, high)
    solution = np.eye(assets) + rho * (np.ones((assets, assets)) - np.eye(assets))
    error = 1 + 3 * rho - quote
    optimum = baskets * huber_sum(np.array([error]), scale) + 6 * mu * rho**2
    return problem, solution, optimum


class RiskModelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3103)
        self.problem = make_problem(assets=8, baskets=17, basket_size=4, seed=318)

    def symmetric(self):
        a = self.rng.normal(size=(8, 8))
        return (a + a.T) / 2

    def test_basket_measurements_and_adjoint_include_both_triangles(self):
        p = self.problem
        a = p.basket_weights.toarray()
        # Select a pair that actually co-occurs in the first basket.
        i, j = np.flatnonzero(a[0])[:2]
        x = np.zeros((8, 8))
        x[i, j] = x[j, i] = 1
        assert_allclose(p.measurements(x), 2 * a[:, i] * a[:, j], atol=2e-14)
        x = self.symmetric()
        v = self.rng.normal(size=len(a))
        assert_allclose(p.measurements(x), np.einsum('bi,ij,bj->b', a, x, a), atol=2e-14)
        assert_allclose(p.adjoint(v), a.T @ (v[:, None] * a), atol=2e-14)
        self.assertAlmostEqual(v @ p.measurements(x), frobenius(p.adjoint(v), x), places=12)

    def test_objective_gradient_and_global_lipschitz_bound(self):
        p = self.problem
        a = p.basket_weights.toarray()
        x = self.symmetric()
        d = self.symmetric()
        d /= np.linalg.norm(d)
        eye = np.eye(8)
        off = x - np.diag(np.diag(x))
        errors = np.einsum('bi,ij,bj->b', a, eye + off, a) - p.quotes
        reference = huber_sum(errors, p.huber_scale) + p.mu / 2 * np.linalg.norm(x - eye)**2
        self.assertAlmostEqual(p.objective(x), reference, places=11)
        eps = 4e-6
        slope = (p.objective(x + eps*d) - p.objective(x - eps*d)) / (2*eps)
        self.assertAlmostEqual(slope, frobenius(p.gradient(x), d), places=7)
        assert_allclose(np.diag(p.gradient(x)), p.mu * (np.diag(x) - 1), atol=2e-14)
        # On the full Frobenius space the curvature satisfies H <= mu I + B*B,
        # where B has the off-diagonal parts of a_i a_i^T as its rows.
        b = a[:, :, None] * a[:, None, :]
        b[:, np.arange(8), np.arange(8)] = 0
        sufficient_bound = p.mu + np.linalg.norm(b.reshape(len(a), -1), ord=2)**2
        self.assertGreaterEqual(p.lipschitz + 1e-12, sufficient_bound)
        self.assertTrue(0 < p.step_size < 2 / p.lipschitz)

    def test_projections_and_zero_diagonal_readout(self):
        p = self.problem
        x = self.symmetric()
        diag = p.project_unit_diagonal(x)
        assert_allclose(np.diag(diag), np.ones(8))
        i, j = np.triu_indices(8, k=1)
        assert_allclose(diag[i, j], x[i, j])
        psd = p.project_psd(x)
        self.assertGreaterEqual(np.linalg.eigvalsh(psd).min(), -2e-12)
        self.assertLessEqual(np.linalg.eigvalsh(x - psd).max(), 2e-12)
        self.assertAlmostEqual(frobenius(x - psd, psd), 0, places=11)
        for y in [psd, np.zeros_like(x), np.diag(np.arange(8, dtype=float))]:
            u = p.feasible_readout(y)
            assert_allclose(np.diag(u), np.ones(8), atol=1e-13)
            assert_allclose(u, u.T, atol=1e-13)
            self.assertGreaterEqual(np.linalg.eigvalsh(u).min(), -2e-12)

    def test_projection_normals_and_certificate_bracket_known_optimum(self):
        p, optimum_x, optimum = make_oracle_case(1.8)
        raw = self.rng.normal(size=(4, 4))
        z = (raw + raw.T) / 2
        gamma = p.step_size * 0.8
        step = p.step(z, gamma)
        x, y = step.x, step.y
        normal = (2*x - z - gamma*p.gradient(x) - y) / gamma
        self.assertLessEqual(np.linalg.eigvalsh(normal).max(), 2e-12)
        self.assertAlmostEqual(frobenius(normal, y), 0, places=11)
        assert_allclose(p.gradient(x) + (z - x)/gamma + normal, (x - y)/gamma, atol=2e-13)
        assert_allclose(step.residual, x - y, atol=2e-14)
        self.assertAlmostEqual(p.objective(optimum_x), optimum, places=12)
        c = p.certificate(step, gamma)
        lower = p.objective(x) + frobenius(normal, x) - np.linalg.norm(x-y)**2 / (2*p.mu*gamma**2)
        self.assertAlmostEqual(c['lower_bound'], lower, places=9)
        self.assertAlmostEqual(c['objective'], p.objective(p.feasible_readout(y)), places=11)
        self.assertLessEqual(c['lower_bound'], optimum + 1e-11)
        self.assertGreaterEqual(c['objective'], optimum - 1e-11)


class RiskSolverTests(unittest.TestCase):
    def test_overlapping_signed_baskets_recover_known_rank_three_matrix(self):
        # Manufacture observations from the stationarity condition. This case
        # has unequal correlations, different basket supports, and an active cone.
        rng = np.random.default_rng(309)
        d, count, mu, scale = 5, 30, 0.06, 0.6
        factors = rng.normal(size=(d, 3))
        factors /= np.linalg.norm(factors, axis=1, keepdims=True)
        truth = factors @ factors.T
        _, vectors = np.linalg.eigh(truth)
        cone_normal = -0.1 * vectors[:, :2] @ vectors[:, :2].T
        a = rng.normal(size=(count, d))
        a[np.arange(count), np.arange(count) % d] = 0
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        i, j = np.triu_indices(d, 1)
        target = -cone_normal[i, j] - mu * truth[i, j]
        influence = np.linalg.lstsq((a[:, i]*a[:, j]).T, target, rcond=None)[0]
        self.assertLess(np.max(np.abs(influence)), scale)
        errors = influence / np.sqrt(1 - (influence/scale)**2)
        quotes = np.einsum('bi,ij,bj->b', a, truth, a) - errors
        self.assertGreater(min(quotes), 0)
        p = RiskProblem(a, quotes, mu=mu, huber_scale=scale)
        # The affine normal can cancel any diagonal. Its off-diagonal is zero.
        assert_allclose((p.gradient(truth) + cone_normal)[i, j], 0, atol=2e-13)
        assert_allclose(cone_normal @ truth, 0, atol=2e-13)
        optimum = p.objective(truth)
        for memory in (0, 3):
            with self.subTest(memory=memory):
                cp = solve(p, memory=memory, tolerances=(1e-8,), max_maps=1200).last
                self.assertTrue(cp.passed)
                c = p.certificate(cp.step)
                self.assertLessEqual(c['lower_bound'], optimum + 1e-11)
                self.assertGreaterEqual(c['objective'], optimum - 1e-11)
                assert_allclose(p.feasible_readout(cp.step.y), truth, atol=1e-6)

    def test_type_ii_candidate_on_affine_residual(self):
        ridge = 1e-5
        history = AndersonHistory(memory=2, ridge=ridge)
        matrix = np.array([[0.7, -0.2], [0.1, 0.5]])
        rhs = np.array([0.8, -0.1])
        z0 = np.array([-1.2, -0.6])
        z1 = np.array([0.4, -0.1])
        g0, g1 = matrix @ z0 - rhs, matrix @ z1 - rhs
        history.record(z0, g0)
        history.record(z1, g1)
        trial, model = history.candidate(z1, g1, return_model=True)
        diff = g1 - g0
        shift = z1 - z0
        penalty = ridge * (diff @ diff + shift @ shift)
        coeff = (g1 @ diff) / (diff @ diff + penalty)
        mixed_z = z1 - coeff * (z1 - z0)
        predicted_g = matrix @ mixed_z - rhs
        assert_allclose(model, predicted_g, atol=1e-12)
        assert_allclose(trial, mixed_z - predicted_g, atol=1e-12)

    def test_plain_and_safeguarded_against_independent_optima(self):
        for quote, expected_rank in [(1.8, 4), (6.0, 1)]:
            p, optimum_x, optimum = make_oracle_case(quote)
            self.assertEqual(np.linalg.matrix_rank(optimum_x, tol=1e-9), expected_rank)
            for memory in (0, 3):
                with self.subTest(quote=quote, memory=memory):
                    tol = 1e-9
                    result = solve(p, memory=memory, tolerances=(tol,), max_maps=2500)
                    cp = result.checkpoints[tol]
                    self.assertTrue(cp.passed)
                    verified = p.step(cp.z)
                    assert_allclose(verified.residual, cp.step.residual, atol=2e-13)
                    self.assertAlmostEqual(np.linalg.norm(verified.residual), cp.absolute_residual, places=11)
                    cert = p.certificate(cp.step)
                    actual_x = p.feasible_readout(cp.step.y)
                    assert_allclose(actual_x, optimum_x, atol=2e-6)
                    self.assertGreaterEqual(np.linalg.eigvalsh(actual_x).min(), -2e-12)
                    assert_allclose(np.diag(actual_x), 1, atol=2e-13)
                    self.assertLessEqual(cert['lower_bound'], optimum + 5e-10)
                    self.assertGreaterEqual(cert['objective'], optimum - 5e-10)
                    self.assertLess(cert['absolute_gap'], 2e-7)

    def test_rejected_attempts_keep_the_plain_iterate(self):
        p, _, _ = make_oracle_case(1.8)
        opts = dict(tolerances=(1e-14,), max_maps=4)
        result = solve(p, memory=2, safeguard_scale=0.0, **opts)
        last = result.last
        self.assertGreater(last.rejected, 0)
        self.assertEqual(last.accepted, 0)
        z = p.initial_state()
        for _ in range(last.maps - 1):
            z = z - p.step(z).residual
        assert_allclose(last.z, z, rtol=0, atol=2e-14)


if __name__ == '__main__':
    unittest.main()
