"""Balanced color transport with robust smoothing on a source-palette graph."""

from functools import lru_cache
from heapq import heappop, heappush

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from color_problem import load_photos, round_plan


def _palette(photo, requested):
    """Weighted median cut on distinct RGB values, preserving pixel multiplicities."""
    if not isinstance(requested, (int, np.integer)) or requested < 2:
        raise ValueError("request at least two palette colors")
    pixels = photo.reshape(-1, 3).astype(np.uint32)
    keys = (pixels[:, 0] << 16) + (pixels[:, 1] << 8) + pixels[:, 2]
    keys, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    rgb = np.column_stack((keys >> 16, (keys >> 8) & 255, keys & 255)).astype(float) / 255
    if requested > len(keys):
        raise ValueError("more palette colors requested than distinct colors")
    # Split the heaviest splittable box, omitting singleton boxes from the heap.
    boxes = {0: np.arange(len(keys))}
    pending = [(-int(counts.sum()), 0)]
    min_pixels = max(1, int(np.ceil(counts.sum() / (3 * requested))))
    counter = 1
    while len(boxes) < requested:
        if not pending:
            raise ValueError("cannot reach this number of bins with the minimum pixel mass")
        _, index = heappop(pending)
        box = boxes[index]
        axis = np.argmax(np.ptp(rgb[box], axis=0))
        ordered = box[np.argsort(rgb[box, axis], kind="stable")]
        cumulative = np.cumsum(counts[ordered])
        valid = np.flatnonzero((cumulative[:-1] >= min_pixels)
                               & (cumulative[-1] - cumulative[:-1] >= min_pixels))
        if not valid.size:
            continue
        split = int(valid[np.argmin(np.abs(2 * cumulative[valid] - cumulative[-1]))]) + 1
        del boxes[index]
        for child in (ordered[:split], ordered[split:]):
            boxes[counter] = child
            if child.size > 1:
                heappush(pending, (-int(counts[child].sum()), counter))
            counter += 1
    assignment = np.empty(len(keys), dtype=np.int32)
    centers, masses = [], []
    for index, box in enumerate(boxes.values()):
        assignment[box] = index
        mass = counts[box].sum()
        masses.append(mass / photo.shape[0] / photo.shape[1])
        centers.append(np.average(rgb[box], axis=0, weights=counts[box]))
    return np.asarray(centers), np.asarray(masses), assignment[inverse.reshape(-1)]


def make_problem(m, n=None, k=3, cache_dir=None):
    """Return cost, a, b, centered source/target RGB, graph endpoints and weights."""
    if n is None:
        n = m
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive neighbor count")
    source_photo, target_photo = load_photos(cache_dir)
    source, a, _ = _palette(source_photo, m)
    target, b, _ = _palette(target_photo, n)
    cost = cdist(source, target, "sqeuclidean")
    if cost.max() > 0:
        cost /= cost.max()
    degree = min(k, m - 1)
    _, candidates = cKDTree(source).query(source, k=degree + 1, workers=1)
    neighbors = np.stack([row[row != i][:degree] for i, row in enumerate(candidates)])
    rows = np.broadcast_to(np.arange(m)[:, None], neighbors.shape)
    edges = np.stack((np.minimum(rows, neighbors), np.maximum(rows, neighbors)), axis=-1)
    edges = np.unique(edges.reshape(-1, 2), axis=0).astype(np.int32)
    ei, ek = np.ascontiguousarray(edges[:, 0]), np.ascontiguousarray(edges[:, 1])
    weights = 2 * a[ei] * a[ek] / (a[ei] + a[ek])
    weights /= weights.sum()
    # On the marginal affine space, a common RGB translation leaves every
    # displacement invariant. This origin reduces the global gradient bound.
    origin = target.mean(axis=0)
    return cost, a, b, source-origin, target-origin, ei, ek, weights


def transfer_image(plan, m, n=None, cache_dir=None):
    """Recolor every original source pixel with its bin's feasible barycenter."""
    n = m if n is None else n
    source_photo, target_photo = load_photos(cache_dir)
    _, a, labels = _palette(source_photo, m)
    target, b, _ = _palette(target_photo, n)
    feasible = round_plan(plan, a, b)
    mapped = (feasible @ target) / a[:, None]
    return np.rint(255 * mapped[labels].clip(0, 1)).astype(np.uint8).reshape(source_photo.shape)


def lipschitz(problem, mu, lam, delta):
    """A global upper bound on the Frobenius Lipschitz constant of the gradient."""
    if not (mu > 0 and lam >= 0 and delta > 0):
        raise ValueError("require mu>0, lambda>=0 and delta>0")
    _, a, _, _, target, ei, ek, w = problem
    if lam == 0:
        return float(mu)
    # ||sqrt(W) B diag(1/a)||² is the spectral radius of a symmetric
    # weighted graph Laplacian in row-mass coordinates. Bound it by max row sum
    # of the entrywise absolute matrix, with no eigenvalue-estimation error.
    diagonal = (np.bincount(ei, w, len(a)) + np.bincount(ek, w, len(a))) / a**2
    offdiag = w / (a[ei]*a[ek])
    row_sum = diagonal + np.bincount(ei, offdiag, len(a)) + np.bincount(ek, offdiag, len(a))
    return float(mu + (lam/delta) * row_sum.max() * np.linalg.norm(target, 2)**2)


def value_gradient(plan, problem, mu, lam, delta):
    """Return smooth objective, ambient Euclidean gradient and raw graph roughness."""
    cost, a, _, source, target, ei, ek, w = problem
    disp = (plan @ target) / a[:, None] - source
    edge = disp[ei] - disp[ek]
    norm_sq = np.einsum("ij,ij->i", edge, edge)
    root = np.sqrt(delta**2 + norm_sq)
    roughness = float(w @ (norm_sq / (root + delta)))
    grad = cost + mu * plan
    if lam:
        tension = edge * (w / root)[:, None]
        div = np.zeros_like(source)
        np.add.at(div, ei, tension)
        np.add.at(div, ek, -tension)
        grad += lam * (div / a[:, None]) @ target.T
    quad = np.vdot(cost, plan) + .5 * mu * np.vdot(plan, plan)
    return float(quad + lam * roughness), grad, roughness


@lru_cache(maxsize=8)
def _marginal_constraints(m, n):
    row = sparse.kron(sparse.eye(m), np.ones((1, n)), format="csr")
    col = sparse.kron(np.ones((1, m)), sparse.eye(n), format="csr")
    return sparse.vstack((row, col[:-1]), format="csr")


def _lp_potentials(gradient, a, b):
    # HiGHS provides an independent dual oracle for small instances.
    # POT's exact transport simplex avoids a large explicit LP on wider grids.
    if gradient.size > 4096:
        try:
            from ot.lp import emd
        except ImportError:
            pass
        else:
            _, log = emd(a, b, np.ascontiguousarray(gradient), log=True,
                         numItermax=max(100000, 10 * gradient.size), numThreads=1)
            if log.get("warning"):
                raise ArithmeticError(f"Transport certificate failed: {log['warning']}")
            return log["u"], log["v"]
    lp = linprog(gradient.ravel(), A_eq=_marginal_constraints(len(a), len(b)),
                 b_eq=np.r_[a, b[:-1]], bounds=(0, None), method="highs")
    if not lp.success:
        raise ArithmeticError(f"Transport certificate failed: {lp.message}")
    potentials = lp.eqlin.marginals
    return potentials[:len(a)], np.r_[potentials[len(a):], 0.0]


def certificate(plan, problem, mu, lam, delta):
    """Bound the feasible repaired plan's error by its linearization (FW) gap."""
    _, a, b, *_ = problem
    if not np.isfinite(plan).all():
        raise ArithmeticError("nonfinite transport plan")
    feasible = round_plan(plan, a, b)
    primal, grad, roughness = value_gradient(feasible, problem, mu, lam, delta)
    u, v = _lp_potentials(grad, a, b)
    # Shift one potential family uniformly to restore floating-point dual
    # feasibility. The convex tangent at the repaired plan is a global support.
    violation = max(0.0, np.max(u[:, None] + v - grad))
    pad = 32 * np.finfo(float).eps * (1 + np.max(np.abs(grad)) + max(abs(u)) + max(abs(v)))
    linear_lower = a @ u + b @ v - a.sum() * (violation + pad)
    gap = float(np.vdot(feasible, grad) - linear_lower)
    if gap < -1e-12:
        raise ArithmeticError("linear dual lower bound exceeds feasible cost")
    gap = max(0.0, gap)
    return dict(primal=primal, lower_bound=primal-gap, gap=gap, roughness=roughness,
                row_l1=float(np.abs(plan.sum(axis=1)-a).sum()),
                col_l1=float(np.abs(plan.sum(axis=0)-b).sum()),
                negative_mass=float(np.maximum(-plan, 0).sum()))
