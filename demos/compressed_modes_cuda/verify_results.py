"""Independently check native compressed-mode endpoints on the CPU.

Usage: python verify_results.py RESULT_DIRECTORY
Requires NumPy and SciPy. Reads trials.csv and column-major FP64 frame dumps.
Returns a nonzero exit code on missing arms, incomplete frames, inconsistent
metadata, metric mismatches, or a pass classification that cannot be reproduced.
"""

import argparse
import csv
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq


METHODS = ("DYS", "AA-DYS", "ManPG-Ada", "SOC", "AA-DYS+ManPG-Ada")
STATUSES = {"pass", "stalled", "iteration_cap", "time_cap", "solver_stop", "numerical_error"}


def hamiltonian(x):
    n = x.shape[0]
    return (2.0 * x - np.roll(x, 1, axis=0) - np.roll(x, -1, axis=0)) * (n / 50.0) ** 2 / 2


def reference_target(n, p, mu):
    energies = []
    for width in range(1, n // p + 1):
        bump = np.sin(np.pi * np.arange(1, width + 1) / (width + 1)) ** 2
        bump /= np.linalg.norm(bump)
        differences = np.diff(np.pad(bump, 1))
        energies.append(0.5 * (n / 50.0) ** 2 * (differences @ differences) + mu * bump.sum())
    return 1.05 * p * min(energies)


def verify_start(path, n, p):
    data = path.read_bytes()
    if len(data) != 8 * n * p:
        raise ValueError("invalid starting-frame byte count")
    x = np.frombuffer(data, dtype="<f8").reshape((n, p), order="F")
    if not np.isfinite(x).all() or np.linalg.norm(x.T @ x - np.eye(p)) > 1e-10 * np.sqrt(p):
        raise ValueError("invalid starting frame")
    value = 14695981039346656037
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & 0xffffffffffffffff
    return f"{value:016x}"


def tangent_stationarity(x, hx, mu):
    """Compute ||D||_F/(t sqrt(p)) using convex-dual minimization with exact line searches."""
    n, p = x.shape
    lipschitz = 4 * (n / 50.0) ** 2 * np.sin(np.pi * (n // 2) / n) ** 2
    step = 1.0 / lipschitz
    # Work in velocity units D/t so refinement is equally accurate across grids.
    # B maps a symmetric multiplier in an orthonormal basis to vec(X Lambda).
    i, j = np.triu_indices(p)
    coeff = np.where(i == j, 1.0, 1 / np.sqrt(2.0))
    basis = np.zeros((len(i), p, p))
    basis[np.arange(len(i)), i, j] = coeff
    basis[np.arange(len(i)), j, i] = coeff
    b = (x @ basis).reshape(len(i), -1).T.copy()
    xscaled = x.ravel() / step
    base = -2 * hx.ravel()

    def velocity(shift):
        # soft(x/t + shift, mu) - x/t, with cancellation removed on active rows.
        trial = xscaled + shift
        return np.where(trial > mu, shift - mu, np.where(trial < -mu, shift + mu, -xscaled))

    def times_b(z):
        return np.einsum("ij,j->i", b, z)

    def moments(d):
        return np.einsum("ij,i->j", b, d)

    z = moments(2 * hx.ravel() + mu * np.sign(x.ravel()))
    for _ in range(250):
        shift = base + times_b(z)
        d = velocity(shift)
        gradient = moments(d)
        error = np.linalg.norm(gradient)
        if error <= 2e-14 * max(1.0, np.linalg.norm(d)):
            return np.linalg.norm(d) / np.sqrt(p)
        active = b[np.abs(xscaled + shift) > mu]
        eigen, vectors = np.linalg.eigh(active.T @ active)
        floor = max(1e-14, min(1e-4, error))
        ray = -vectors @ ((vectors.T @ gradient) / np.maximum(eigen, floor))
        ray /= np.linalg.norm(ray)
        bray = times_b(ray)

        # The dual objective is convex and piecewise quadratic. Its slope on
        # this ray is monotone even on flat faces where the root Jacobian is
        # singular. Bracket the line minimizer, so a small gradient can still
        # carry the multiplier across an interval of constant nonzero slope.
        def slope(alpha):
            return np.dot(bray, velocity(shift + alpha * bray))

        slope0 = np.dot(ray, gradient)
        if not slope0 < 0:
            raise ValueError("non-descent direction in independent tangent solve")
        high = 1.0
        while slope(high) < 0 and high < 1e12:
            high *= 2
        if slope(high) < 0:
            raise ValueError("could not bracket the convex dual line minimum")
        # At most 1e12/1e-25 spans 123 bisections. Allow additional
        # interpolation steps on nearly horizontal directional derivatives.
        alpha = brentq(lambda a: slope0 if a == 0 else slope(a), 0, high,
                       xtol=1e-25, rtol=2e-14, maxiter=500)
        z += alpha * ray
    raise ValueError(f"independent tangent solve did not resolve its constraints ({error:.3e} in velocity units)")


def check(directory):
    with (directory / "trials.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("empty trials.csv")
    problems = []
    runs = {}
    case_meta = {}
    targets = {}
    starts = {}
    max_errors = np.zeros(3)
    verified = 0
    failed_runs = 0
    for row in rows:
        method, status = row["method"], row["status"]
        n, p, seed, repeat = (int(row[key]) for key in ("n", "p", "seed", "repeat"))
        case = (n, p, seed, repeat)
        label = f"n={n}, p={p}, seed={seed}, repeat={repeat}, {method}"
        try:
            if method not in METHODS or status not in STATUSES:
                raise ValueError(f"unrecognized method/status {method}/{status}")
            if not 1 <= p <= n or n < 2:
                raise ValueError("invalid dimensions")
            case_methods = runs.setdefault(case, set())
            if method in case_methods:
                raise ValueError("duplicate trial")
            case_methods.add(method)
            mu, target, stat_tol, feas_tol = (float(row[k]) for k in
                    ("mu", "energy_target", "stationarity_target", "feasibility_target"))
            meta = (mu, target, stat_tol, feas_tol, row["start_hash"])
            if not all(math.isfinite(val) for val in meta[:4]) or not meta[-1]:
                raise ValueError("invalid target or starting-frame hash")
            if mu < 0 or stat_tol <= 0 or feas_tol <= 0:
                raise ValueError("invalid penalty or tolerances")
            if case_meta.setdefault(case, meta) != meta:
                raise ValueError("starts or targets differ between methods")
            scale = (n, p, mu)
            if scale not in targets:
                targets[scale] = reference_target(*scale)
            if not math.isclose(targets[scale], target, rel_tol=1e-11, abs_tol=1e-13):
                raise ValueError("energy target differs from the explicit feasible reference")
            start = (n, p, seed)
            if start not in starts:
                starts[start] = verify_start(directory / "starts" / f"{n}_{seed}.bin", n, p)
            if starts[start] != row["start_hash"]:
                raise ValueError("starting-frame bytes disagree with hash")
            native_sec = float(row["seconds"])
            if not math.isfinite(native_sec) or native_sec < 0 or int(row["iterations"]) < 0:
                raise ValueError("invalid elapsed time or iteration count")
            path = directory / "frames" / f"{n}_{seed}_{repeat}_{method}.bin"
            if status == "numerical_error":
                failed_runs += 1
                if not path.exists():
                    continue
            if path.stat().st_size != 8 * n * p:
                raise ValueError("frame byte count disagrees with dimensions")
            x = np.fromfile(path, dtype="<f8").reshape((n, p), order="F")
            if not np.isfinite(x).all():
                if status == "numerical_error":
                    continue
                raise ValueError("nonfinite frame")
            hx = hamiltonian(x)
            objective = np.sum(x * hx) + mu * np.abs(x).sum()
            feasibility = np.linalg.norm(x.T @ x - np.eye(p)) / np.sqrt(p)
            if status == "numerical_error":
                # A solver may expose its last finite iterate after a failed
                # update without recording final diagnostics for that iterate.
                continue
            stationarity = tangent_stationarity(x, hx, mu)
            expected = np.array([objective, stationarity, feasibility])
            native = np.array([float(row[k]) for k in ("objective", "stationarity", "feasibility")])
            if not np.isfinite(expected).all() or not np.isfinite(native).all():
                raise ValueError("nonfinite metric")
            errors = np.abs(native - expected)
            max_errors = np.maximum(errors, max_errors)
            if not np.all(errors <= np.array([1e-10 * max(1.0, abs(objective)),
                                               max(1e-7, 1e-5 * stationarity),
                                               2e-11])):
                raise ValueError(f"metric mismatch (native - independent): {(native - expected).tolist()}")
            hit = objective <= target and stationarity <= stat_tol and feasibility <= feas_tol
            if hit != (status == "pass"):
                raise ValueError(f"status {status} disagrees with independent pass={hit}")
            verified += 1
        except (ValueError, KeyError, OSError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
            problems.append(f"{label}: {exc}")
    for case, methods in sorted(runs.items()):
        if methods != set(METHODS):
            problems.append(f"{case}: missing arms {sorted(set(METHODS) - methods)}")
    print(f"{verified}/{len(rows)} endpoints verified; {failed_runs} numerical-error rows retained.")
    print("Largest absolute discrepancies (objective, stationarity, feasibility):",
          ", ".join(f"{v:.3e}" for v in max_errors))
    for problem in problems:
        print(problem, file=sys.stderr)
    return not problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    sys.exit(0 if check(args.results) else 1)
