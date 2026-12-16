"""Independently audit every trial in the six-method inexact Riemannian CUDA benchmark."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import math
from pathlib import Path
import sys

import numpy as np

# Shared code is staged beside this verifier in the runnable notebook and in
# the frozen source archive. It lives one directory higher in the repository.
if not Path(__file__).with_name("verify_results.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from verify_results import STATUSES, hamiltonian, reference_target, tangent_stationarity, verify_start


SIZES = (64, 128, 256, 512, 2048)
SEEDS = (11, 22, 33, 44, 55)
METHODS = ("Residual", "Residual-AA", "ManPG-Ada", "SOC", "Certified", "Certified-AA")
REFERENCE_START_DIGEST = "73afb6a7563c6b6f25cd9b4a1dbab8fc063bd5d069ad7d388fdda99cb106e7eb"
P = 4
MU = 0.1
STAT_TOL = 1e-3
FEAS_TOL = 1e-9


def trial_key(row):
    return int(row["n"]), int(row["seed"]), int(row["repeat"]), row["method"]


def measurements(row):
    return np.array([float(row[key]) for key in ("objective", "stationarity", "feasibility")])


def hits(values, energy):
    return values[0] <= energy and values[1] <= STAT_TOL and values[2] <= FEAS_TOL


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(directory):
    expected = set(product(SIZES, SEEDS, (1, 2), METHODS))
    trials = read_csv(directory / "trials.csv")
    keys = [trial_key(row) for row in trials]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f"expected all 300 distinct scheduled trials, missing {expected-set(keys)}")
    logs = {key: [] for key in keys}
    for checkpoint in read_csv(directory / "checkpoints.csv"):
        logs[trial_key(checkpoint)].append(checkpoint)
    starts = {}
    digest = sha256()
    for n, seed in product(SIZES, SEEDS):
        path = directory / "starts" / f"{n}_{seed}.bin"
        digest.update(path.read_bytes())
        starts[n,seed] = verify_start(path, n, P)
    if digest.hexdigest() != REFERENCE_START_DIGEST:
        raise ValueError("start bytes differ from the previous compressed-modes benchmark")
    print("All 25 starts match the original Table 4 frames byte for byte.")

    targets = {n: reference_target(n, P, MU) for n in SIZES}
    maximum = np.zeros(3)
    counts = {s: 0 for s in STATUSES}
    discrepancies = []
    for row, key in zip(trials, keys):
        n, seed, rep, method = key
        try:
            status = row["status"]
            counts[status] += 1
            if int(row["p"]) != P or float(row["mu"]) != MU:
                raise ValueError("dimensions or sparsity weight differ from original problem")
            if row["start_hash"] != starts[n,seed]:
                raise ValueError("trial hash differs from saved starting frame")
            e = float(row["energy_target"])
            if (not math.isclose(e, targets[n], rel_tol=1e-11, abs_tol=1e-13) or
                    float(row["stationarity_target"]) != STAT_TOL or float(row["feasibility_target"]) != FEAS_TOL):
                raise ValueError("accuracy targets differ from original experiment")
            k, elapsed = int(row["iterations"]), float(row["seconds"])
            if k < 0 or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("invalid timing or update count")
            if status == "iteration_cap":
                raise ValueError("unexpected iteration cap")
            if status == "time_cap" and elapsed < 15.0:
                raise ValueError("early timeout")
            # An exception during the common check can prevent a terminal
            # checkpoint from being written. Such a row is retained as an error.
            if status == "numerical_error":
                continue
            if method.startswith(("Certified","Residual")):
                count = int(row["certificate_checks"] or 0)
                if int(row["hx_calls"]) != int(row["inner_rounds"]) + k + count:
                    raise ValueError("Hamiltonian application count is inconsistent")
                if method.startswith("Certified") and k:
                    if count < k or not 0 <= float(row["max_accepted_ratio"]) <= 1:
                        raise ValueError("invalid relative error test or count")
                    # The driver checks the retained frame even if the next
                    # inner solve hits its cap. A passing frame takes precedence
                    # over solver_stop. A failed inner attempt never retracts.
                    caps = int(row["inner_cap_hits"])
                    accepted = int(row["polar_calls"])-int(row["backtracks"])
                    err, drop = float(row["last_error"]), float(row["last_drop"])
                    if caps:
                        if not (caps==1 and status in ("solver_stop","pass") and
                                accepted==k-1 and int(row["inner_rounds"])>=2048+accepted and
                                count>=514+accepted and math.isfinite(err) and math.isfinite(drop)
                                and err>=0 and (drop<=0 or err>drop)):
                            raise ValueError("failed attempt and retained frame counts disagree")
                    else:
                        stopped = status=="solver_stop" and row["detail"]=="polar Armijo search stalled"
                        if accepted!=k-int(stopped) or not (0<=err<=drop and drop>0):
                            raise ValueError("last retracted direction lacks a model certificate")
            checks = logs[key]
            if not checks or int(checks[0]["iterations"]) != 0 or int(checks[-1]["iterations"]) != k:
                raise ValueError("missing initial or terminal checkpoint")
            steps = [int(c["iterations"]) for c in checks]
            if any(a >= b for a, b in zip(steps, steps[1:])):
                raise ValueError("checkpoint order")
            if any(hits(measurements(c), e) for c in checks[:-1]):
                raise ValueError("continued past a passing checkpoint")
            if any(float(c["seconds"]) >= 15.0 for c in checks[:-1]):
                raise ValueError("continued after deadline checkpoint")
            if elapsed != float(checks[-1]["seconds"]):
                raise ValueError("terminal time disagreement")
            saved = measurements(row)
            if not np.all(np.isfinite(saved)) or not np.array_equal(saved, measurements(checks[-1])):
                raise ValueError("recorded metrics disagree with terminal checkpoint")
            frame = np.fromfile(directory / "frames" / f"{n}_{seed}_{rep}_{method}.bin", dtype="<f8")
            if frame.size != n*P or not np.isfinite(frame).all():
                raise ValueError("invalid saved final frame")
            x = frame.reshape((n,P),order="F")
            hx = hamiltonian(x)
            cpu = np.array([np.sum(x*hx) + MU * np.abs(x).sum(), tangent_stationarity(x,hx,MU),
                            np.linalg.norm(x.T@x-np.eye(P)) / np.sqrt(P)])
            error = np.abs(cpu-saved)
            maximum = np.maximum(maximum, error)
            if not np.all(error <= [1e-10*max(1., abs(cpu[0])), max(1e-7, 1e-5*cpu[1]), 2e-11]):
                raise ValueError(f"native minus independent metrics {saved-cpu}")
            if (status == "pass") != hits(cpu, e):
                raise ValueError("recorded pass flag disagrees with independent decision")
        except (ValueError, OSError, RuntimeError, FloatingPointError, KeyError, np.linalg.LinAlgError) as exc:
            discrepancies.append(f"{key}: {exc}")
    for message in discrepancies:
        print(message, file=sys.stderr)
    verified = len(trials)-counts["numerical_error"]-len(discrepancies)
    print(f"{verified}/300 endpoints verified; {counts['numerical_error']} numerical-error rows retained.")
    print("Passing frames retained after an unsuccessful inner cap:",sum(r["status"]=="pass" and r["method"].startswith("Certified") and int(r["inner_cap_hits"])==1 for r in trials))
    print("Late accurate endpoints excluded:",sum(r["status"]=="pass" and float(r["seconds"])>15 for r in trials))
    print("Status counts:", {k: v for k, v in sorted(counts.items()) if v})
    print("Largest absolute discrepancies (objective, stationarity, feasibility):",
          ", ".join(f"{v:.3e}" for v in maximum))
    return not discrepancies


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    sys.exit(0 if check(args.results) else 1)
