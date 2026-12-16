"""CPU outer trajectories from three archived n=2048 starts. Run python -B curvature_path.py.

At each cumulative map budget, report the last accepted frame, even if part
of the budget was spent solving an unfinished model. Only the regular target
checks (every 25 accepted steps, also initial and terminal) affect stopping.
The common_* columns additionally compare the largest accepted outer index
completed by both methods within each budget, to expose any per-step cost.
One DYS map is a unit of work here. Projection, certificate, FFT, Armijo,
polar and verification costs are not equalized. This is not a timing test.
"""
import csv
import os
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from curvature import CAP, aa_path, diagnose
from replay import HERE, SAVED, MU, hamiltonian, project

sys.path.insert(0, str(HERE.parent))
import verify_results as audit

N, P = 2048, 4
BUDGETS = (1024, 2048, 4096, 8192)
OUTER_CAP = 2000
TARGET = audit.reference_target(N, P, MU)
LAMBDA = 1 + 4*(N/50)**2*np.sin(np.pi*np.fft.rfftfreq(N))**2


def objective(x):
    return np.sum(x*hamiltonian(x)) + MU*np.sum(np.abs(x))


def measure(x):
    """Recompute energy via differences and r via the independent dual solver."""
    diff = x - np.roll(x, 1, axis=0)
    f = 0.5*(N/50)**2*np.sum(diff*diff) + MU*np.sum(np.abs(x))
    r = audit.tangent_stationarity(x, audit.hamiltonian(x), MU)
    feas = np.linalg.norm(x.T @ x - np.eye(P))/np.sqrt(P)
    if not np.isfinite([f, r, feas]).all() or not np.isclose(f, objective(x), atol=1e-10, rtol=1e-12):
        raise ValueError("Independent metric check failed")
    return dict(objective=f, stationarity=r, feasibility=feas,
                met_target=bool(f <= TARGET and r <= 1e-3 and feas <= 1e-9))


def certificate(x, hx, v, s, rule):
    hv = hamiltonian(v)
    y = x + v
    change = np.where((x >= 0) & (y >= 0), v,
                      np.where((x <= 0) & (y <= 0), -v, np.abs(y)-np.abs(x)))
    delta = np.sum(2*hx*v + MU*change)
    drop = -delta - np.sum(v*(hv+0.5*v))
    slack = np.sum(np.abs(y)*(MU-np.sign(y)*s))
    p = project(x, 2*(hx+hv) + v + s)
    inv_p = p if rule == "current" else np.fft.irfft(
        np.fft.rfft(p, axis=0)/LAMBDA[:, None], n=N, axis=0)
    error = slack + 0.5*np.sum(p*inv_p)
    if not np.isfinite([error, drop, delta]).all() or error < 0:
        raise ValueError("Invalid certificate")
    return delta if (delta < 0 and 0 < drop and error <= drop) else None


def armijo(x, value, v, delta):
    slack = 16*np.finfo(float).eps*max(1, abs(value))
    for back in range(30):
        alpha = 2.0**(-back)
        left, _, right = np.linalg.svd(x+alpha*v, full_matrices=False)
        candidate = left @ right
        next_value = objective(candidate)
        if np.isfinite(next_value) and next_value <= value + 1e-4*alpha*delta + slack:
            return candidate, next_value, back
    return None, value, 30


def run(x, rule, seed, first_expected, window=48):
    """Collect snapshots without resetting the active tangent model at a budget."""
    value = objective(x)
    previous = measure(x)
    accepted = used = frame_at = checks = backtracks = flat = 0
    first_round = first_f = first_r = None
    status = "pass" if previous["met_target"] else "running"
    rows = []
    accepted_frames = {0: (0, previous)}

    def save():
        budget = BUDGETS[len(rows)]
        m = measure(x)
        rows.append(dict(n=N, seed=seed, rule=rule, budget=budget, status=status,
                         maps_used=used, frame_at=frame_at, accepted_steps=accepted,
                         checks=checks, backtracks=backtracks, first_accepted=first_round,
                         first_objective=first_f, first_stationarity=first_r,
                         energy_target=TARGET, **m))
        print(seed, rule, budget, status, "frame", frame_at, "steps", accepted,
              "F", m["objective"], "r", m["stationarity"], flush=True)

    while status == "running":
        hx = hamiltonian(x)
        for k, v, s in aa_path(x,window=window):
            # All previous work is charged. A partially solved model has no
            # effect on the frame, even if its next check will accept.
            while frame_at + k > BUDGETS[len(rows)]:
                used = BUDGETS[len(rows)]
                if used == BUDGETS[-1]:
                    status = "map_cap"
                    break
                save()
            if status != "running":
                break
            used = frame_at+k
            checks += 1
            delta = certificate(x, hx, v, s, rule)
            if delta is not None:
                new_x, value, back = armijo(x, value, v, delta)
                backtracks += back
                if new_x is None:
                    status = "line_search_stop"
                    break
                x = new_x
                frame_at = used
                accepted += 1
                accepted_frames[accepted] = (frame_at, measure(x))
                if accepted == 1:
                    first = accepted_frames[accepted][1]
                    first_round, first_f, first_r = k, first["objective"], first["stationarity"]
                    if k != first_expected:
                        raise ValueError("First accepted round differs from the fixed-model replay")
                if accepted % 25 == 0:
                    m = accepted_frames[accepted][1]
                    stable = all(abs(m[key]-previous[key]) <= tol*(1+abs(previous[key]))
                                 for key, tol in (("objective", 1e-12), ("stationarity", 1e-9)))
                    flat = flat+1 if stable else 0
                    previous = m
                    if m["met_target"]:
                        status = "pass"
                    elif accepted == OUTER_CAP:
                        status = "outer_cap"
                    elif flat >= 6:
                        status = "stalled"
                break
            if k == CAP:
                status = "inner_cap"
                break
            if used == BUDGETS[-1]:
                status = "map_cap"
                break
        if used == BUDGETS[-1] and status == "running":
            status = "map_cap"
        if status == "running" and used == BUDGETS[len(rows)]:
            save()
    if measure(x)["met_target"]:
        status = "pass"
    while len(rows) < len(BUDGETS):
        save()
    return rows, accepted_frames


def main():
    with (SAVED/"trials.csv").open(newline="") as stream:
        starts = {int(r["seed"]): r for r in csv.DictReader(stream)
                  if int(r["n"]) == N and r["repeat"] == "1" and r["method"] == "R-AA-DYS"}
    rows = []
    for seed in (11, 22, 33):
        path = SAVED/"starts"/f"{N}_{seed}.bin"
        if (audit.verify_start(path, N, P) != starts[seed]["start_hash"]
                or abs(float(starts[seed]["energy_target"])-TARGET) > 1e-10):
            raise ValueError("Original start or target mismatch")
        x = np.fromfile(path, dtype="<f8").reshape(N, P, order="F")
        expected = diagnose(x)
        runs = [run(x.copy(order="F"), rule, seed, expected["first_"+rule])
                for rule in ("current", "curvature")]
        for i in range(len(BUDGETS)):
            common = min(log[i]["accepted_steps"] for log, frames in runs)
            for log, frames in runs:
                work, m = frames[common]
                row = log[i]
                row.update(common_steps=common, common_frame_at=work,
                           common_objective=m["objective"], common_stationarity=m["stationarity"])
                rows.append(row)
    with (HERE/"curvature_path.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
