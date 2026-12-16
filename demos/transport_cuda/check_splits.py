"""Reproduce the float64 CPU accuracy checks for the matched transport splittings.

Run from this folder: python check_splits.py --output cpu_split_check.csv
No GPU timing is collected. The two NumPy solvers use the same initial state,
stepsize, palettes and geometric update budgets as the CUDA comparison.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from color_problem import certificate, load_color_problem, round_plan, solve_reference
from dys import solve_drs_numpy, solve_dys_numpy, step_size


SOLVERS = {"DYS": solve_dys_numpy, "matched DRS": solve_drs_numpy}
MU = 4.0
GAP_TOL = 1e-4
MARGINAL_TOL = 1e-3
NEGATIVE_TOL = 1e-6


def verify_one_step():
    """Check a rectangular first step with an independent affine projector."""
    m, n = 3, 5
    a = np.array([.1, .35, .55])
    b = np.array([.1, .3, .25, .2, .15])
    rng = np.random.default_rng(574)
    cost = rng.uniform(0., 1., (m, n))
    # Remove one redundant column equation. Projection of 0 is the unique
    # minimum-norm solution of the remaining full-rank equality system.
    constraints = np.vstack((np.kron(np.eye(m), np.ones((1, n))),
                             np.tile(np.eye(n), (1, m))[:-1]))
    x = np.linalg.lstsq(constraints, np.r_[a, b[:-1]], rcond=None)[0].reshape(m, n)
    gamma = step_size(cost.shape, MU)
    lam = gamma * MU
    v = 2*x - gamma*cost
    expected_dys = np.maximum(v - lam*x, 0.)
    expected_drs = np.maximum(v, 0.) / (1+lam)
    assert np.any(expected_drs > 0.) and np.any(expected_drs == 0.)
    np.testing.assert_allclose(solve_dys_numpy(cost, a, b, MU, 1), expected_dys, atol=1e-14)
    np.testing.assert_allclose(solve_drs_numpy(cost, a, b, MU, 1), expected_drs, atol=1e-14)
    # Orthant clipping is 1-Lipschitz. Since y_DRS=[v-lam*y_DRS]_+, the
    # same-state map difference is at most lam times the size of the DRS move.
    assert np.linalg.norm(expected_dys-expected_drs) <= lam*np.linalg.norm(x-expected_drs) + 1e-14


def verify_small_optima():
    """Solve two independent 2x2 QPs by reducing feasibility to one interval."""
    a = np.array([0.7, 0.3])
    b = np.array([0.55, 0.45])
    mu = 1.2
    # X(t)=H+tS. Its feasible interval is set by the nonnegative entries.
    h = np.array([[0.0, a[0]], [b[0], 1 - a[0] - b[0]]])
    slope = np.array([[1., -1.], [-1., 1.]])
    # The first optimum has four positive entries. The second lies on the boundary.
    for cost, positive in [(np.array([[.21, .19], [.08, .12]]), 4),
                           (np.array([[0., 1.], [1., 0.]]), 3)]:
        t = -np.sum((cost + mu*h) * slope) / (mu * np.sum(slope**2))
        t = np.clip(t, max(0., a[0] + b[0] - 1.), min(a[0], b[0]))
        exact = h + t * slope
        assert np.sum(exact > 1e-12) == positive
        true_value = np.sum(cost * exact) + mu / 2 * np.sum(exact**2)
        reference = solve_reference(cost, a, b, mu)
        assert reference["lower_bound"] <= true_value + 1e-12
        assert true_value <= reference["primal"] + 1e-12
        for solver in SOLVERS.values():
            result = solver(cost, a, b, mu, 257)
            np.testing.assert_allclose(result, exact, rtol=0, atol=2e-11)


def compare_palettes(bins_list, max_budget):
    rows = []
    for bins in bins_list:
        cost, a, b = load_color_problem(bins)[:3]
        m, n = cost.shape
        ref = solve_reference(cost, a, b, MU, maxiter=10000)
        if not -1e-12 <= ref["gap"] < GAP_TOL / 4:
            raise ArithmeticError(f"Insufficiently tight reference at {bins} bins: {ref['gap']}")
        for name, solver in SOLVERS.items():
            for power in range(2, max_budget.bit_length()):
                budget = 2**power
                plan = solver(cost, a, b, MU, budget)
                stats = certificate(plan, cost, a, b, MU, ref["lower_bound"])
                feasible = round_plan(plan, a, b)
                np.testing.assert_allclose(feasible.sum(1), a, atol=1e-13, rtol=0)
                np.testing.assert_allclose(feasible.sum(0), b, atol=1e-13, rtol=0)
                assert feasible.min() >= 0 and stats["gap"] >= -1e-12
                passed = (stats["gap"] <= GAP_TOL and stats["negative_mass"] <= NEGATIVE_TOL
                          and max(stats["row_l1"], stats["col_l1"]) <= MARGINAL_TOL)
                rows.append(dict(backend="NumPy CPU float64", bins=bins, m=m, n=n,
                                 method=name, mu=MU, gamma=step_size(cost.shape, MU),
                                 budget=budget, met_target=passed, gap_tol=GAP_TOL,
                                 marginal_tol=MARGINAL_TOL, negative_mass_tol=NEGATIVE_TOL,
                                 reference_lower_bound=ref["lower_bound"],
                                 reference_gap=ref["gap"], **stats))
                if passed:
                    break
            print(f"{bins} bins, {m} x {n}, {name}: {budget} updates, "
                  f"gap {stats['gap']:.6g}, max marginal L1 "
                  f"{max(stats['row_l1'],stats['col_l1']):.6g}, met target {passed}",
                  flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bins", nargs="+", type=int, default=[6, 10, 16])
    parser.add_argument("--max-budget", type=int, default=8192)
    parser.add_argument("--output", type=Path, default=Path("cpu_split_check.csv"))
    args = parser.parse_args()
    if args.max_budget < 4 or args.max_budget & (args.max_budget - 1):
        parser.error("--max-budget must be a power of two, at least four")
    verify_one_step()
    verify_small_optima()
    rows = compare_palettes(args.bins, args.max_budget)
    with args.output.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
