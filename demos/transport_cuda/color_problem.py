"""Quadratic optimal transport between two real photographs' RGB palettes."""

from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


DATA_URL = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/"
DATA_DOCS = "https://scikit-image.org/docs/stable/api/skimage.data.html"
PHOTOS = {
    "astronaut.png": "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5",
    "coffee.png": "cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7",
}


def _photo_bytes(name, cache):
    """Use upstream's published SHA-256 values for both packaged and remote photos."""
    package = find_spec("skimage")
    candidates = [cache / name]
    if package is not None and package.origin:
        candidates.insert(0, Path(package.origin).parent / "data" / name)
    for candidate in candidates:
        if candidate.is_file():
            data = candidate.read_bytes()
            if sha256(data).hexdigest() == PHOTOS[name]:
                return data

    with urlopen(DATA_URL + name, timeout=30) as response:
        data = response.read()
    if sha256(data).hexdigest() != PHOTOS[name]:
        raise ValueError(f"Checksum mismatch for {name}")
    cache.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache, delete=False) as output:
        temp_path = Path(output.name)
        output.write(data)
    try:
        temp_path.replace(cache / name)
    finally:
        temp_path.unlink(missing_ok=True)
    return data


def load_photos(cache_dir=None):
    """Return the NASA astronaut and Rachel Michetti coffee photographs as uint8 RGB."""
    cache = Path(cache_dir) if cache_dir is not None else Path(__file__).resolve().parent / "photo_cache"
    photos = []
    for name in PHOTOS:
        with Image.open(BytesIO(_photo_bytes(name, cache))) as image:
            photos.append(np.asarray(image.convert("RGB")))
    return tuple(photos)


def _occupied_colors(photo, bins):
    if not isinstance(bins, (int, np.integer)) or not 1 <= bins <= 256:
        raise ValueError("bins must be an integer between 1 and 256")
    if photo.ndim != 3 or photo.shape[2] != 3 or photo.dtype != np.uint8:
        raise ValueError("expected an RGB uint8 photograph")
    pixels = photo.reshape(-1, 3)
    labels = pixels.astype(np.int32) * bins // 256
    keys = (labels[:, 0] * bins + labels[:, 1]) * bins + labels[:, 2]
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    color_sums = np.column_stack([
        np.bincount(inverse, weights=pixels[:, channel]) for channel in range(3)
    ])
    return color_sums / (255.0 * counts[:, None]), counts, inverse


def load_color_problem(bins=6, cache_dir=None):
    """Return (cost, row_mass, col_mass, source_RGB, target_RGB, metadata).

    Each occupied RGB cube is represented by its empirical mean color. Positive
    masses are the fractions of pixels in those cubes. Float64 RGB and cost
    entries are in [0, 1]. Costs are divided by the maximum pairwise cost.
    """
    source, target = load_photos(cache_dir)
    source_rgb, source_counts, _ = _occupied_colors(source, bins)
    target_rgb, target_counts, _ = _occupied_colors(target, bins)
    p = source_counts / source_counts.sum()
    q = target_counts / target_counts.sum()
    cost = cdist(source_rgb, target_rgb, metric="sqeuclidean")
    cost_scale = float(cost.max())
    if cost_scale > 0:
        cost /= cost_scale
    metadata = {
        "dataset": "scikit-image v0.24.0 sample photographs",
        "source": "astronaut.png (NASA, Eileen Collins, public domain)",
        "target": "coffee.png (Rachel Michetti, Pikolo Espresso Bar, CC0)",
        "source_url": DATA_URL + "astronaut.png",
        "target_url": DATA_URL + "coffee.png",
        "credits_url": DATA_DOCS,
        "photo_sha256": PHOTOS.copy(),
        "source_shape": list(source.shape),
        "target_shape": list(target.shape),
        "bins_per_channel": int(bins),
        "source_counts": source_counts.tolist(),
        "target_counts": target_counts.tolist(),
        "max_squared_rgb_distance_before_scaling": cost_scale,
    }
    return cost, p, q, source_rgb, target_rgb, metadata


def recolor(X, source_photo, target_rgb, bins):
    """Apply barycentric color transfer using a nonnegative, row-positive plan."""
    _, counts, inverse = _occupied_colors(source_photo, bins)
    plan = np.asarray(X, dtype=np.float64)
    colors = np.asarray(target_rgb, dtype=np.float64)
    if plan.shape != (len(counts), len(colors)) or colors.ndim != 2 or colors.shape[1] != 3:
        raise ValueError("plan shape must match the source and target palettes")
    mass = plan.sum(axis=1)
    if np.any(mass <= 0) or np.any(plan < 0):
        raise ValueError("recolor requires a nonnegative plan with positive row masses")
    palette = (plan @ colors) / mass[:, None]
    pixels = np.rint(255 * np.clip(palette, 0.0, 1.0)).astype(np.uint8)
    return pixels[inverse].reshape(source_photo.shape)


def round_plan(X, p, q):
    """Construct a feasible transport plan (Altschuler et al., 2017, Algorithm 2)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    plan = np.maximum(np.asarray(X, dtype=np.float64), 0.0)
    if plan.shape != (p.size, q.size):
        raise ValueError("plan shape and marginals disagree")
    if np.any(p < 0) or np.any(q < 0) or not np.isclose(p.sum(), q.sum(), rtol=1e-13, atol=1e-15):
        raise ValueError("marginals must be nonnegative with equal total mass")
    rows = plan.sum(axis=1)
    plan *= np.minimum(1.0, np.divide(p, rows, out=np.ones_like(p), where=rows > 0))[:, None]
    cols = plan.sum(axis=0)
    plan *= np.minimum(1.0, np.divide(q, cols, out=np.ones_like(q), where=cols > 0))
    row_deficit = np.maximum(p - plan.sum(axis=1), 0.0)
    col_deficit = np.maximum(q - plan.sum(axis=0), 0.0)
    residual_mass = row_deficit.sum()
    if residual_mass > 0:
        plan += np.outer(row_deficit / residual_mass, col_deficit)
    return plan


def dual_bound(C, p, q, mu, a, b):
    """Evaluate the concave dual; every pair of real potentials gives a lower bound."""
    if mu <= 0:
        raise ValueError("quadratic regularization mu must be positive")
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    excess = np.maximum(a[:, None] + b - np.asarray(C, dtype=np.float64), 0.0)
    return float(np.dot(p, a) + np.dot(q, b) - np.einsum("ij,ij->", excess, excess) / (2 * mu))


def certificate(X, C, p, q, mu, lower_bound):
    """Report raw marginal L1 errors, negative mass, and a rounded-plan dual gap.

    Relative gap is (primal - dual) / max(abs(primal), abs(dual)) when the
    denominator is nonzero. A tiny negative gap can arise from float64 rounding.
    """
    if mu <= 0:
        raise ValueError("quadratic regularization mu must be positive")
    x = np.asarray(X, dtype=np.float64)
    feasible = round_plan(x, p, q)
    primal = float(np.einsum("ij,ij->", C, feasible) + 0.5 * mu * np.einsum("ij,ij->", feasible, feasible))
    gap = primal - float(lower_bound)
    scale = max(abs(primal), abs(lower_bound))
    return {
        "primal": primal,
        "gap": gap,
        "relative_gap": gap / scale if scale else 0.0,
        "row_l1": float(np.abs(x.sum(axis=1) - p).sum()),
        "col_l1": float(np.abs(x.sum(axis=0) - q).sum()),
        "negative_mass": float(np.maximum(-x, 0.0).sum()),
    }


def solve_reference(C, p, q, mu, *, maxiter=2000):
    """Independently maximize the smooth OT dual with SciPy's L-BFGS-B in float64."""
    C = np.asarray(C, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if mu <= 0 or C.shape != (p.size, q.size):
        raise ValueError("expected a positive regularization weight and matching dimensions")

    def negative_dual(z):
        a, b = z[:p.size], z[p.size:]
        plan = np.maximum(a[:, None] + b - C, 0.0) / mu
        value = 0.5 * mu * np.einsum("ij,ij->", plan, plan) - np.dot(a, p) - np.dot(b, q)
        gradient = np.concatenate((plan.sum(axis=1) - p, plan.sum(axis=0) - q))
        return value, gradient

    result = minimize(
        negative_dual, np.zeros(p.size + q.size), jac=True, method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-11, "maxls": 50},
    )
    a, b = result.x[:p.size], result.x[p.size:]
    raw_plan = np.maximum(a[:, None] + b - C, 0.0) / mu
    lower = dual_bound(C, p, q, mu, a, b)
    return {
        **certificate(raw_plan, C, p, q, mu, lower),
        "lower_bound": lower,
        "row_potential": a,
        "col_potential": b,
        "plan": round_plan(raw_plan, p, q),
        "iterations": int(result.nit),
        "solver_success": bool(result.success),
        "solver_message": str(result.message),
    }
