"""Independent CPU checks for graph-regularized color transport."""

import numpy as np
from scipy.optimize import minimize

from color_problem import round_plan
from graph_model import (certificate, lipschitz, make_problem, value_gradient,
                         _marginal_constraints)


def dys_step(z, problem, mu, lam, delta, gamma):
    _, a, b, *_ = problem
    r = (a - z.sum(axis=1)) / b.size
    c = (b - z.sum(axis=0)) / a.size
    x = z + r[:, None] + c - r.mean()
    _, grad, _ = value_gradient(x, problem, mu, lam, delta)
    plan = np.maximum(2*x - z - gamma*grad, 0)
    return z + plan - x, plan


def run_checks():
    mu, delta = 4.0, 0.05
    problem = make_problem(5, 4, k=2)
    cost, a, b, *_ = problem
    rng = np.random.default_rng(574)
    x = rng.normal(0, 0.1, size=cost.shape)
    d = rng.normal(size=cost.shape)
    d /= np.linalg.norm(d)
    constraints = _marginal_constraints(len(a), len(b)).toarray()
    rhs = np.r_[a, b[:-1]]
    start = np.outer(a, b)
    for lam in (0.0, 0.1):
        value, grad, roughness = value_gradient(x, problem, mu, lam, delta)
        eps = 1e-6
        plus = value_gradient(x + eps*d, problem, mu, lam, delta)[0]
        minus = value_gradient(x - eps*d, problem, mu, lam, delta)[0]
        assert abs((plus-minus)/(2*eps) - np.vdot(grad, d)) < 3e-8
        if not lam:
            assert np.allclose(value, (cost*x).sum() + mu/2*np.sum(x*x))
            assert np.allclose(grad, cost + mu*x)
        assert roughness > 0
        bound = lipschitz(problem, mu, lam, delta)
        grad2 = value_gradient(x + d, problem, mu, lam, delta)[1]
        assert np.linalg.norm(grad2-grad) <= bound * np.linalg.norm(d)

        # Independent dense optimizer over nonnegativity and all nonredundant
        # marginal equations. The finite-difference check above verifies its Jacobian.
        def smooth(flat):
            f, g, _ = value_gradient(flat.reshape(cost.shape), problem, mu, lam, delta)
            return f, g.ravel()

        sol = minimize(smooth, start.ravel(), jac=True, method="SLSQP",
                       constraints=[dict(type="eq", fun=lambda p: constraints@p-rhs,
                                         jac=lambda p: constraints)],
                       bounds=[(0, None)]*cost.size, options=dict(ftol=1e-14, maxiter=400))
        assert sol.success, sol.message
        reference = round_plan(sol.x.reshape(cost.shape), a, b)
        optimum = value_gradient(reference, problem, mu, lam, delta)[0]

        z = np.zeros_like(cost)
        for steps in range(1, 8193):
            z, plan = dys_step(z, problem, mu, lam, delta, 1.8/bound)
            if steps % 64 == 0:
                cert = certificate(plan, problem, mu, lam, delta)
                assert cert["lower_bound"] <= optimum + 1e-12
                if max(cert["row_l1"], cert["col_l1"], cert["gap"]) < 1e-8:
                    break
        else:
            raise ArithmeticError("DYS did not reach the small-instance target")
        assert abs(cert["primal"] - optimum) <= cert["gap"] + 1e-12
        assert np.max(np.abs(plan-reference)) < 1e-5
        print(f"lambda={lam:g}: {steps} DYS rounds, gap={cert['gap']:.3g}, "
              f"maximum difference from SLSQP={np.max(abs(plan-reference)):.3g}")


if __name__ == "__main__":
    run_checks()
