"""Replay the last tangent problem at every earlier solver stop and plateau.

Run python -B replay.py [--reference]. The optional reference uses CVXPY and
Clarabel to solve the convex tangent models independently of the DYS code.
Reference objectives are numerical estimates. No outer iterate is advanced.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SAVED = HERE.parent / "riemannian" / "results"
MU = 0.1


def hamiltonian(x):
    return 0.5 * (len(x) / 50.0)**2 * (2*x - np.roll(x, -1, 0) - np.roll(x, 1, 0))


def project(x, w):
    g = x.T @ w
    return w - x @ ((g+g.T)/2)


def reference_drop(x):
    """Solve an independent sparse QP with the periodic gradient squared."""
    import cvxpy as cp

    v = cp.Variable(x.shape)
    y = x + v
    diff = cp.vstack([y[1:] - y[:-1], y[:1] - y[-1:]])
    model = 0.5 * (len(x)/50.0)**2 * cp.sum_squares(diff)
    model += MU * cp.norm1(y) + 0.5 * cp.sum_squares(v)
    prob = cp.Problem(cp.Minimize(model), [x.T @ v + v.T @ x == 0])
    prob.solve(solver="CLARABEL", tol_gap_abs=1e-12, tol_gap_rel=1e-12,
               tol_feas=1e-12, max_iter=400)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise ValueError(f"QP failed with status {prob.status}")
    tangent_error = np.linalg.norm(x.T @ v.value + v.value.T @ x)
    return np.sum(x*hamiltonian(x)) + MU*np.abs(x).sum() - prob.value, prob.status, tangent_error


def replay(x, accelerated, max_rounds=2048):
    n = x.shape[0]
    gamma = 1 / (1 + 4*(n/50)**2)
    threshold = gamma * MU
    state = np.zeros_like(x)
    hx = hamiltonian(x)
    history_state = []
    history_residual = []
    for k in range(1, max_rounds+1):
        a = x + state
        u = np.where(a > threshold, state-threshold, np.where(a < -threshold, state+threshold, -x))
        xu = np.sign(a)*np.maximum(np.abs(a)-threshold, 0)
        v = project(x, 2*u-state-gamma*(2*hamiltonian(xu)+u))
        residual = u-v
        gap = np.linalg.norm(residual)
        if k == 1:
            initial_gap = gap
        trial = x + v
        change = np.where((x >= 0) & (trial >= 0), v,
                          np.where((x <= 0) & (trial <= 0), -v, np.abs(trial)-np.abs(x)))
        delta = np.sum(2*hx*v + MU*change)
        squared = np.sum(v*v)
        drop = -delta - np.sum(v*hamiltonian(v)) - 0.5*squared
        # clip((W-U)/gamma) evaluated stably at active entries.
        s = np.clip(a/gamma, -MU, MU)
        normal_free = project(x, 2*hamiltonian(trial) + v + s)
        slack = np.sum(np.abs(trial)*(MU - np.sign(trial)*s))
        bound = slack + 0.5*np.sum(normal_free**2)
        descent = squared > 0 and delta < 0 and delta <= -0.25*squared
        old_ok = descent and gap <= 0.05*initial_gap
        certified = 0 <= bound <= drop and drop > 0
        yield dict(k=k, descent=descent, old_ok=old_ok, certified=certified,
                   scheduled=(k in (1, 2) or k % 4 == 0), drop=drop, bound=bound,
                   direction_norm=np.sqrt(squared), relative_gap=gap/initial_gap,
                   tangency=np.linalg.norm(x.T @ v + v.T @ x))

        next_state = state-residual
        if accelerated and k <= 48:
            if k > 1:
                history_state.append((state-last_state).ravel())
                history_residual.append((residual-last_residual).ravel())
                if gap <= initial_gap:
                    S = np.column_stack(history_state[-3:])
                    Y = np.column_stack(history_residual[-3:])
                    ridge = 1e-6*(np.sum(Y*Y)+np.sum(S*S))
                    if ridge > 0:
                        q = np.linalg.solve(Y.T @ Y + ridge*np.eye(Y.shape[1]), Y.T @ residual.ravel())
                        if np.linalg.norm(q) <= 10:
                            next_state -= ((S-Y) @ q).reshape(x.shape)
            last_state, last_residual = state, residual
        state = next_state


def first(records, criterion):
    return next((r for r in records if criterion(r)), None)


def summarize(x, accelerated, reference):
    records = []
    for r in replay(x, accelerated):
        records.append(r)
        if r["k"] >= 128 and any(a["certified"] and a["scheduled"] for a in records):
            break
    old = first(records, lambda a: a["old_ok"])
    new = first(records, lambda a: a["certified"] and a["scheduled"])
    first_new = first(records, lambda a: a["certified"])
    descent = first(records, lambda a: a["descent"])
    out = {"inner": "Anderson-DYS" if accelerated else "DYS",
           "first_descent": descent["k"] if descent else None,
           "first_old": old["k"] if old else None,
           "first_bound": first_new["k"] if first_new else None,
           "first_scheduled": new["k"] if new else None}
    for cap in (64, 128):
        out[f"old_{cap}"] = ("qualified" if old and old["k"] <= cap else
                             "fallback" if descent and descent["k"] <= cap else "no_descent")
        out[f"cert_{cap}"] = bool(new and new["k"] <= cap)
    for name, row in [("old", old), ("cert", new), ("round64", records[63])]:
        for col in ("direction_norm", "relative_gap", "drop", "bound"):
            out[f"{name}_{col}"] = row[col] if row else None
    out["max_tangency"] = max(z["tangency"] for z in records)
    if reference is not None:
        best, status, feasibility = reference
        out.update(reference_drop=best, reference_status=status, reference_tangency=feasibility,
                   max_gap_minus_bound=max(best-z["drop"]-z["bound"] for z in records),
                   accepted_estimated_gap=(best-new["drop"]) if new else None,
                   accepted_fraction=(new["drop"]/best) if new and best>0 else None,
                   samples_checked=len(records))
        if out["max_gap_minus_bound"] > 1e-9 or feasibility > 1e-9:
            raise ValueError("The independent QP and the error bound disagree")
    return out


def main(reference):
    with (SAVED/"trials.csv").open(newline="") as stream:
        trials = [r for r in csv.DictReader(stream) if r["status"] in ("solver_stop", "stalled")]
    rows = []
    for trial in trials:
        n, seed, arm = int(trial["n"]), trial["seed"], trial["method"]
        if trial["repeat"] != "1":
            continue
        def frame(rep):
            return SAVED/"frames"/f"{n}_{seed}_{rep}_{arm}.bin"
        if frame(1).read_bytes() != frame(2).read_bytes():
            raise ValueError("Timing repeats gave distinct frames; replay each independently")
        x = np.fromfile(frame(1), dtype="<f8").reshape(n, 4, order="F")
        oracle = reference_drop(x) if reference else None
        for accelerated in (False, True):
            row = dict(n=n, seed=seed, source_arm=arm, source_exit=trial["status"])
            row.update(summarize(x,accelerated,oracle))
            print(n,seed,arm,row["inner"],"old / bound / scheduled",row["first_old"],
                  row["first_bound"],row["first_scheduled"],"drop",row["cert_drop"],flush=True)
            rows.append(row)
    with (HERE/"replay.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if reference:
        print("Total QP comparisons",sum(row["samples_checked"] for row in rows))
        print("Max signed estimated gap minus bound",max(row["max_gap_minus_bound"] for row in rows))
        print("Max QP tangency error",max(row["reference_tangency"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="Check with CVXPY and Clarabel")
    main(parser.parse_args().reference)

