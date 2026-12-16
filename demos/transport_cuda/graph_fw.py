"""Classical Frank-Wolfe with the native graph gradient and a CPU transport oracle."""
import numpy as np
from scipy.optimize import brentq, linprog
from scipy.sparse import csr_matrix, eye, kron, vstack


class TransportOracle:
    """Solve min <cost,S> over the two marginals with a network simplex or HiGHS."""

    def __init__(self, a, b):
        self.a, self.b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        try:
            from ot import emd
        except ImportError:
            emd = None
        self.emd = emd
        self.name = "POT network simplex" if emd is not None else "SciPy HiGHS"
        if emd is None:
            m, n = len(a), len(b)
            rows = kron(eye(m), csr_matrix(np.ones((1, n))))
            cols = kron(csr_matrix(np.ones((1, m))), eye(n)).tocsr()[:-1]
            self.equations = vstack((rows, cols), format="csr")
            self.rhs = np.r_[a, b[:-1]]

    def solve(self, cost):
        cost = np.ascontiguousarray(cost, dtype=np.float64)
        if self.emd is not None:
            atom, diagnostics = self.emd(self.a, self.b, cost, numItermax=1_000_000,
                                         log=True, numThreads=1)
            if diagnostics["warning"] is not None:
                raise RuntimeError(f"Transport oracle failed: {diagnostics['warning']}")
            return atom
        result = linprog(cost.ravel(), A_eq=self.equations, b_eq=self.rhs,
                         bounds=(0, None), method="highs")
        if not result.success:
            raise RuntimeError(f"Transport oracle failed: {result.message}")
        return result.x.reshape(cost.shape)


def line_step(slope, curvature, edge_terms, weights, lam):
    """Minimize along one feasible segment from directional derivative coefficients.

    Each row of edge_terms is (delta² + |v|², <v,q>, |q|²) for the
    current edge displacement difference v and its direction q.
    """
    if slope >= 0:
        return 0.0
    if lam == 0:
        return min(1.0, -slope / curvature) if curvature > 0 else 1.0
    base, cross, squared = edge_terms.T
    original = cross / np.sqrt(base)

    def derivative(t):
        length = np.sqrt(np.maximum(base + t * (2 * cross + t * squared),
                                    np.finfo(float).tiny))
        graph_change = weights @ ((cross + t * squared) / length - original)
        return slope + t * curvature + lam * graph_change

    if derivative(1.0) <= 0:
        return 1.0
    return brentq(derivative, 0.0, 1.0, xtol=1e-12)


class FrankWolfe:
    """Keep the plan on the GPU; transfer each linearized cost to the CPU LP."""

    def __init__(self, graph, data, mu, lam, delta, *, array_module=None):
        if array_module is None:
            import cupy as array_module
        self.xp = array_module
        _, a, b, source, target, ei, ek, w = data
        self.graph, self.mu, self.lam, self.delta = graph, mu, lam, delta
        self.oracle = TransportOracle(a, b)
        self.weights = np.asarray(w, dtype=np.float64)
        self.a = self.xp.asarray(a)
        self.source, self.target = self.xp.asarray(source), self.xp.asarray(target)
        self.ei, self.ek = self.xp.asarray(ei), self.xp.asarray(ek)
        self.plan = self.xp.asarray(np.outer(a, b) / np.sum(a))
        self.iterations = 0

    def _as_host(self, array):
        return np.asarray(array) if self.xp is np else self.xp.asnumpy(array)

    def advance(self, steps):
        xp = self.xp
        for _ in range(steps):
            grad = self.graph.gradient(self.plan)
            atom = self.oracle.solve(self._as_host(grad))
            direction = xp.asarray(atom) - self.plan
            coeff = self._as_host(xp.stack((xp.vdot(grad, direction),
                                            self.mu * xp.vdot(direction, direction))))
            edge_terms = None
            if self.lam:
                shifts = (self.plan @ self.target) / self.a[:, None] - self.source
                d_shifts = (direction @ self.target) / self.a[:, None]
                v = shifts[self.ei] - shifts[self.ek]
                q = d_shifts[self.ei] - d_shifts[self.ek]
                edge_terms = self._as_host(xp.stack((
                    self.delta**2 + xp.sum(v*v, axis=1),
                    xp.sum(v*q, axis=1), xp.sum(q*q, axis=1)), axis=1))
            t = line_step(*coeff, edge_terms, self.weights, self.lam)
            self.plan += t * direction
            self.iterations += 1
        return self.plan
