"""Robust correlation calibration from synthetic observations of basket variances."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse


@dataclass
class RiskStep:
    x: np.ndarray
    y: np.ndarray
    residual: np.ndarray  # x - y; the DYS update is z - residual
    normal: np.ndarray  # normal to the PSD cone at y
    clipped_eigenvalues: int
    gamma: float


def _off_diagonal_operator(weights):
    """Build A on isometric upper-triangular coordinates sqrt(2) * X[i,j]."""
    rows, dimension = weights.shape
    upper = np.triu_indices(dimension, k=1)
    pair_index = np.empty((dimension, dimension), dtype=int)
    pair_index[upper] = np.arange(len(upper[0]))
    counts = np.diff(weights.indptr)
    pointers = np.r_[0, np.cumsum(counts * (counts - 1) // 2)]
    indices = np.empty(pointers[-1], dtype=np.int32)
    values = np.empty(pointers[-1])
    for count in np.unique(counts):
        selected = np.flatnonzero(counts == count)
        locations = weights.indptr[selected, None] + np.arange(count)
        assets, coefficients = weights.indices[locations], weights.data[locations]
        left, right = np.triu_indices(count, k=1)
        slots = pointers[selected, None] + np.arange(len(left))
        indices[slots] = pair_index[assets[:, left], assets[:, right]]
        values[slots] = np.sqrt(2.0) * coefficients[:, left] * coefficients[:, right]
    operator = sparse.csr_matrix((values, indices, pointers), shape=(rows, len(upper[0])))
    return upper, operator


def _squared_norm_bound(operator):
    """Bound ||A||_2^2 using a positive test vector for |A|^T |A|.

    For w > 0, the largest row sum of diag(w)^-1 |A|^T |A| diag(w)
    bounds its spectral radius, which in turn bounds ||A||_2^2.
    Five power iterations tighten the bound without ever forming A^T A.
    """
    absolute = abs(operator)
    transpose = absolute.T.tocsr()
    weight = np.ones(operator.shape[1])
    bound = np.inf
    for _ in range(6):
        product = transpose @ (absolute @ weight)
        bound = min(bound, np.max(product / weight))
        weight = product / max(float(product.max()), 1e-30) + 1e-10
    return float(bound * (1.0 + 1e-12))


def _psd_part(matrix):
    eigenvalues, vectors = linalg.eigh(matrix, check_finite=False, driver="evd")
    positive = eigenvalues > 0
    negative = eigenvalues < 0
    clipped = np.count_nonzero(negative)
    if clipped == 0:
        return matrix.copy(), 0
    if clipped < np.count_nonzero(positive):
        # This needs one eigenvector per eigenvalue removed.
        negative_vectors = vectors[:, negative]
        result = matrix - (negative_vectors * eigenvalues[negative]) @ negative_vectors.T
    else:
        positive_vectors = vectors[:, positive]
        result = (positive_vectors * eigenvalues[positive]) @ positive_vectors.T
    return (result + result.T) * 0.5, int(clipped)


class RiskProblem:
    """Calibrate the correlation matrix of assets standardized to unit variance.

    The full physical operator is measurements(X)[j] = a[j]^T X a[j].
    For the smooth loss, fix its diagonal contribution to one. This extension
    agrees on the whole unit-diagonal affine set, where DYS evaluates the
    gradient, and admits a Lipschitz bound involving only off-diagonal entries.
    """

    def __init__(self, basket_weights, quotes, mu=0.04, huber_scale=0.20, *,
                 truth=None, outlier_mask=None):
        weights = sparse.csr_matrix(basket_weights, dtype=float, copy=True)
        weights.sum_duplicates()
        weights.eliminate_zeros()
        weights.sort_indices()
        self.n_baskets, self.dimension = weights.shape
        if self.n_baskets < 1 or self.dimension < 4 or np.any(np.diff(weights.indptr) < 4):
            raise ValueError("Each basket must contain at least four assets")
        squared = weights.power(2)
        row_norms_sq = np.asarray(squared.sum(axis=1)).ravel()
        if not np.allclose(row_norms_sq, 1.0, rtol=1e-12, atol=1e-12):
            raise ValueError("Basket weights must have unit Euclidean norm")
        self.quotes = np.array(quotes, dtype=float, copy=True)
        if self.quotes.shape != (self.n_baskets,) or not np.all(np.isfinite(self.quotes)):
            raise ValueError("Supply one finite variance quote for each basket")
        if not np.isfinite(mu) or not np.isfinite(huber_scale) or min(mu, huber_scale) <= 0:
            raise ValueError("mu and huber_scale must be finite and positive")
        self.mu = float(mu)
        self.huber_scale = float(huber_scale)
        self.basket_weights = weights
        self._squared = squared
        self._upper, self._off = _off_diagonal_operator(weights)
        self._off_adjoint = self._off.T.tocsr()
        self._identity = np.eye(self.dimension)
        self.truth = truth
        self.outlier_mask = outlier_mask
        self.lipschitz = self.mu + _squared_norm_bound(self._off)
        self.step_size = 1.6 / self.lipschitz

    def initial_state(self):
        return self._identity.copy()

    def _off_prediction(self, matrix):
        i, j = self._upper
        # The observation on a general matrix depends only on its symmetric part.
        packed = (matrix[i, j] + matrix[j, i]) / np.sqrt(2.0)
        return self._off @ packed

    def _off_pullback(self, values):
        i, j = self._upper
        coefficients = (self._off_adjoint @ values) / np.sqrt(2.0)
        matrix = np.zeros_like(self._identity)
        matrix[i, j] = matrix[j, i] = coefficients
        return matrix

    def measurements(self, matrix):
        return self._off_prediction(matrix) + self._squared @ np.diag(matrix)

    def adjoint(self, values):
        matrix = self._off_pullback(values)
        np.fill_diagonal(matrix, self._squared.T @ values)
        return matrix

    def objective(self, matrix):
        errors = 1.0 + self._off_prediction(matrix) - self.quotes
        robust_loss = errors**2 / (1.0 + np.hypot(1.0, errors / self.huber_scale))
        return float(robust_loss.sum() + 0.5 * self.mu * np.sum((matrix - self._identity)**2))

    def gradient(self, matrix):
        errors = 1.0 + self._off_prediction(matrix) - self.quotes
        influence = errors / np.hypot(1.0, errors / self.huber_scale)
        return self._off_pullback(influence) + self.mu * (matrix - self._identity)

    @staticmethod
    def project_unit_diagonal(matrix):
        result = (matrix + matrix.T) * 0.5
        np.fill_diagonal(result, 1.0)
        return result

    @staticmethod
    def project_psd(matrix):
        return _psd_part((matrix + matrix.T) * 0.5)[0]

    def step(self, z, gamma=None):
        gamma = self.step_size if gamma is None else gamma
        if not 0 < gamma < 2 / self.lipschitz:
            raise ValueError("DYS requires 0 < gamma < 2 / lipschitz")
        x = self.project_unit_diagonal(z)
        reflected = 2.0 * x - z - gamma * self.gradient(x)
        y, clipped = _psd_part(reflected)
        return RiskStep(x, y, x - y, (reflected - y) / gamma, clipped, gamma)

    def feasible_readout(self, y):
        """Diagonal scaling of the PSD output (including a rounding cushion)."""
        # The small ridge also handles a PSD output with a zero diagonal entry.
        scale = max(1.0, float(np.linalg.norm(y, ord=np.inf)))
        ridge = 32 * np.finfo(float).eps * self.dimension * scale
        regularized = y.copy()
        regularized.flat[::self.dimension + 1] += ridge
        inv_std = 1.0 / np.sqrt(regularized.diagonal())
        candidate = regularized * inv_std[:, None] * inv_std[None, :]
        np.fill_diagonal(candidate, 1.0)
        return (candidate + candidate.T) * 0.5

    def certificate(self, step, gamma=None):
        """Bound the constrained optimum from both sides at a DYS evaluation.

        If D=(z-x)/gamma is the affine normal, S is the negative PSD normal,
        and G=grad h(x), then G+D+S=(x-y)/gamma. Strong convexity and
        <S,U> <= 0 for feasible U give the lower bound below. The small shift
        accounts for floating-point error in the reconstructed normal.
        """
        if gamma is not None and gamma != step.gamma:
            raise ValueError("Use the same gamma as the supplied DYS step")
        gamma = step.gamma
        feasible = self.feasible_readout(step.y)
        eigs = linalg.eigvalsh(feasible, check_finite=False)
        scale = max(1.0, float(np.linalg.norm(step.normal, ord=np.inf)))
        cushion = 32 * np.finfo(float).eps * self.dimension * scale
        top = linalg.eigh(step.normal, eigvals_only=True, check_finite=False,
                          subset_by_index=(self.dimension - 1, self.dimension - 1))[0]
        shift = max(0.0, float(top)) + cushion
        # S' = S - shift I is dual feasible. Absorb shift I into the
        # diagonal multiplier D so the stationarity defect stays (x-y)/gamma.
        lower = (self.objective(step.x) + np.sum(step.normal * step.x)
                 - shift * self.dimension
                 - np.sum(step.residual**2) / (2.0 * self.mu * gamma**2))
        upper = self.objective(feasible)
        gap = upper - lower
        result = {
            "objective": upper,
            "lower_bound": float(lower),
            "absolute_gap": float(gap),
            "relative_gap": float(gap / max(1.0, abs(upper), abs(lower))),
            "min_eigenvalue": float(eigs[0]),
            "diagonal_error": float(np.max(np.abs(np.diag(feasible) - 1.0))),
            "rank": int(np.count_nonzero(eigs > 1e-8 * max(1.0, eigs[-1]))),
        }
        if self.truth is not None:
            baseline_error = np.linalg.norm(self._identity - self.truth)
            if baseline_error > 0:
                result["error_vs_identity"] = float(np.linalg.norm(feasible - self.truth) / baseline_error)
        return result


def _basket_assets(rng, assets, baskets, count):
    # Rejection yields uniform subsets and avoids allocating baskets x assets.
    if count * count > assets:
        return np.array([np.sort(rng.choice(assets, count, replace=False))
                         for _ in range(baskets)])
    chosen = np.empty((baskets, count), dtype=int)
    missing = np.arange(baskets)
    while len(missing):
        draws = np.sort(rng.integers(assets, size=(len(missing), count)), axis=1)
        valid = np.all(np.diff(draws, axis=1) != 0, axis=1)
        chosen[missing[valid]] = draws[valid]
        missing = missing[~valid]
    return chosen


def make_problem(assets=96, baskets=12000, seed=574, basket_size=6, mu=0.04,
                 huber_scale=0.20):
    """Generate a factor correlation and noisy long/short basket variance quotes.

    Quotes are systematically stressed by extrapolating correlations 20% from
    the identity, then perturbed by Gaussian noise with standard deviation .035.
    An additional 6% receive signed errors of magnitude .35--.80. Observed
    variances are floored at .01. The underlying unstressed truth is feasible.
    """
    if not 4 <= basket_size <= assets or baskets < 1:
        raise ValueError("Require 4 <= basket_size <= assets and at least one basket")
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(assets, min(6, assets - 1)))
    factors /= np.linalg.norm(factors, axis=1, keepdims=True)
    truth = 0.985 * (factors @ factors.T) + 0.015 * np.eye(assets)
    ids = _basket_assets(rng, assets, baskets, basket_size)
    raw = rng.uniform(0.65, 1.35, size=ids.shape) * rng.choice([-1.0, 1.0], size=ids.shape)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    weights = sparse.csr_matrix((raw.ravel(), ids.ravel(), np.arange(baskets + 1) * basket_size),
                                shape=(baskets, assets))
    # Evaluate a^T X_true a through its factorization before corrupting quotes.
    exact = 0.985 * np.sum((weights @ factors)**2, axis=1) + 0.015
    quotes = 1.0 + 1.2 * (exact - 1.0) + rng.normal(0, 0.035, baskets)
    outlier_mask = np.zeros(baskets, dtype=bool)
    outlier_mask[rng.choice(baskets, size=round(0.06 * baskets), replace=False)] = True
    n_outliers = np.count_nonzero(outlier_mask)
    quotes[outlier_mask] += rng.choice([-1.0, 1.0], n_outliers) * rng.uniform(0.35, 0.80, n_outliers)
    return RiskProblem(weights, np.maximum(0.01, quotes), mu, huber_scale,
                       truth=truth, outlier_mask=outlier_mask)
