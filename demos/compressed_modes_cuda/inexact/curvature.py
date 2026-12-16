"""CPU diagnostic on the 15 archived R-AA-DYS final frames, repeat 1.

Run python -B curvature.py [--reference]. Both rules see exactly the same AA
trajectory at each fixed X. No retraction, further outer steps, or GPU timing.
The optional cross-check uses replay.py and a separate Clarabel tangent QP.

At any tangent V, minorize mu||X+D||_1 by <s,X+D> with ||s||_inf <= mu.
The resulting quadratic q_s has Hessian A = I + 2H. For tangent C,
q_s(V+C) = q_s(V) + <p,C> + <C,AC>/2, with p = P_X grad q_s(V).
Minimizing this expression over *all* C gives a lower bound on the tangent
minimum. Thus m(V)-min m <= slack + <p,A^{-1}p>/2 <= slack + ||p||^2/2,
where slack = m(V)-q_s(V). No claim that A preserves the tangent space.

CSV first_* fields are scheduled round numbers, blank on a miss. Each
rule's component snapshot is at its own first accepted round or at the cap.
Both smooth terms in each snapshot are evaluated on that same direction.
"""
import argparse
import csv
from collections import deque

import numpy as np

from replay import HERE, MU, SAVED, hamiltonian, project, reference_drop, replay


CAP = 2048


def aa_path(x, window=48):
    """Same tangent map, history depth, regularization and default 48-round AA prefix."""
    gamma = 1 / (1 + 4*(len(x)/50)**2)
    threshold = gamma * MU
    z = np.zeros_like(x)
    dz, dr = deque(maxlen=3), deque(maxlen=3)
    for k in range(1, CAP+1):
        a = x + z
        u = np.where(a > threshold, z-threshold, np.where(a < -threshold, z+threshold, -x))
        xu = np.sign(a)*np.maximum(np.abs(a)-threshold, 0)
        v = project(x, 2*u-z-gamma*(2*hamiltonian(xu)+u))
        r = u-v
        if k <= 2 or k % 4 == 0:
            yield k, v, np.clip(a/gamma, -MU, MU)
        next_z = z-r
        if k <= window:
            gap = np.linalg.norm(r)
            if k == 1:
                first_gap = gap
            else:
                dz.append((z-last_z).ravel())
                dr.append((r-last_r).ravel())
                if gap <= first_gap:
                    S, Y = np.column_stack(dz), np.column_stack(dr)
                    ridge = 1e-6*(np.sum(Y*Y)+np.sum(S*S))
                    if ridge > 0:
                        q = np.linalg.solve(Y.T @ Y + ridge*np.eye(len(dz)), Y.T @ r.ravel())
                        if np.linalg.norm(q) <= 10:
                            next_z -= ((S-Y) @ q).reshape(x.shape)
            last_z, last_r = z, r
        z = next_z


def diagnose(x, reference=False):
    n = len(x)
    hx = hamiltonian(x)
    # Real Fourier modes of I + (n/50)^2 times the periodic 1-D Laplacian.
    lam = 1 + 4*(n/50)**2*np.sin(np.pi*np.fft.rfftfreq(n))**2
    if reference:
        oracle, status, feasibility = reference_drop(x)
        original = (r for r in replay(x, True) if r["scheduled"])
        max_excess = -np.inf
    first = dict(positive=None, slack=None, current=None, curvature=None)
    snapshots = {}
    for checks, (k, v, s) in enumerate(aa_path(x), 1):
        hv = hamiltonian(v)
        y = x + v
        change = np.where((x >= 0) & (y >= 0), v,
                          np.where((x <= 0) & (y <= 0), -v, np.abs(y)-np.abs(x)))
        delta = np.sum(2*hx*v + MU*change)
        drop = -delta - np.sum(v*(hv+0.5*v))
        slack = np.sum(np.abs(y)*(MU-np.sign(y)*s))
        p = project(x, 2*(hx+hv) + v + s)
        inv_p = np.fft.irfft(np.fft.rfft(p, axis=0)/lam[:, None], n=n, axis=0)
        current = 0.5*np.sum(p*p)
        curvature = 0.5*np.sum(p*inv_p)
        if not (0 <= curvature <= current*(1+1e-12) and slack >= 0 and np.isfinite(drop)):
            raise ValueError("Invalid certificate components")
        if reference:
            row = next(original)
            if k != row["k"] or not np.allclose([drop, slack+current],
                    [row["drop"], row["bound"]], rtol=1e-8, atol=1e-13):
                raise ValueError("CPU trajectory differs from replay.py")
            max_excess = max(max_excess, oracle-drop-slack-curvature)
            if feasibility > 1e-9 or max_excess > 1e-9:
                raise ValueError("Independent QP and curvature bound disagree")
        positive = drop > 0 and delta < 0
        if positive and first["positive"] is None:
            first["positive"] = k
        if positive and slack <= drop and first["slack"] is None:
            first["slack"] = k
        for rule, smooth in (("current", current), ("curvature", curvature)):
            accepted = positive and slack+smooth <= drop
            if first[rule] is None and (accepted or k == CAP):
                if accepted:
                    first[rule] = k
                snapshots[rule] = dict(drop=drop, slack=slack, smooth_I=current, smooth_A=curvature)
        if first["current"] is not None and first["curvature"] is not None:
            break
    out = {f"first_{key}": val for key, val in first.items()}
    out.update(last_round=k, checks=checks)
    for rule in ("current", "curvature"):
        out.update({f"at_{rule}_{key}": val for key, val in snapshots[rule].items()})
    if reference:
        out.update(qp_drop=oracle, qp_status=status, qp_tangency=feasibility,
                   max_estimated_gap_minus_curvature_bound=max_excess)
    return out


def main(reference):
    with (SAVED/"trials.csv").open(newline="") as stream:
        archive = [r for r in csv.DictReader(stream) if r["method"] == "R-AA-DYS"
                   and r["repeat"] == "1"]
    expected = {(n, s) for n in (64, 128, 256, 512, 2048) for s in (11, 22, 33)}
    if len(archive) != 15 or {(int(t["n"]), int(t["seed"])) for t in archive} != expected:
        raise ValueError("Missing or duplicated archived trials")
    rows = []
    for t in archive:
        n, seed = int(t["n"]), int(t["seed"])
        path = SAVED/"frames"/f"{n}_{seed}_1_R-AA-DYS.bin"
        x = np.fromfile(path, dtype="<f8").reshape(n, 4, order="F")
        if float(t["mu"]) != MU or np.linalg.norm(x.T @ x-np.eye(4)) > 1e-9:
            raise ValueError(f"Unexpected input {path}")
        row = dict(n=n, seed=seed, source_exit=t["status"])
        row.update(diagnose(x, reference))
        rows.append(row)
        print(n, seed, "current", row["first_current"], "curvature", row["first_curvature"],
              "first drop covering slack", row["first_slack"], flush=True)
    with (HERE/"curvature.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="Cross-check against replay and Clarabel")
    main(parser.parse_args().reference)
