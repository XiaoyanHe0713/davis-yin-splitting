"""Certified, synchronized wall-clock comparison for graph-regularized color transfer."""
import csv
import os
from pathlib import Path
import platform
import statistics
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from color_problem import round_plan
from graph_fw import FrankWolfe
from graph_model import certificate, lipschitz, make_problem


def _write_table(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _budgets(cap):
    checkpoints, k = [], 1
    while k < cap:
        checkpoints.append(k)
        k *= 2
    return checkpoints + [cap]


def _trial(graph, data, method, meta, repeat, position, cap):
    import cupy as cp

    mu, lam, delta, gamma = (meta[key] for key in ("mu", "lam", "delta", "gamma"))
    sync = cp.cuda.get_current_stream().synchronize
    sync()
    start = perf_counter()
    if method == "dys":
        graph.start_dys()
        oracle_name = "none"
    else:
        fw = FrankWolfe(graph, data, mu, lam, delta)
        oracle_name = fw.oracle.name
    sync()
    work_time = perf_counter() - start
    audit_time = 0.0
    rows, previous, best_rank = [], 0, None
    for steps in _budgets(cap):
        tick = perf_counter()
        if method == "dys":
            plan = graph.advance_dys(steps - previous, gamma)
        else:
            plan = fw.advance(steps - previous)
        sync()
        work_time += perf_counter() - tick
        tick = perf_counter()
        raw_plan = cp.asnumpy(plan)
        stats = certificate(raw_plan, data, mu, lam, delta)
        if not all(np.isfinite(stats[k]) for k in
                   ("primal", "lower_bound", "gap", "roughness", "row_l1", "col_l1", "negative_mass")):
            raise ArithmeticError("Nonfinite certificate at a timing checkpoint.")
        if stats["gap"] < -1e-11:
            raise ArithmeticError(f"Invalid upper/lower objective bracket: {stats}")
        defect = max(stats["row_l1"], stats["col_l1"])
        feasible = defect <= meta["marginal_tol"] and stats["negative_mass"] <= meta["negative_tol"]
        hit = feasible and stats["gap"] <= meta["gap_tol"]
        audit_time += perf_counter() - tick
        elapsed = perf_counter() - start
        # Prefer a raw-feasible candidate; among these minimize its certified gap.
        rank = (not feasible, 0 if feasible else max(defect / meta["marginal_tol"],
                                                    stats["negative_mass"] / meta["negative_tol"]),
                stats["gap"])
        row = dict(**meta, method=method, repeat=repeat, position=position, steps=steps,
                   cap=cap, fw_update_oracles=steps if method == "fw" else 0,
                   fw_oracle=oracle_name, certificate_oracles=len(rows)+1,
                   met_target=hit, seconds=elapsed, solver_seconds=work_time,
                   certificate_seconds=audit_time, **stats)
        rows.append(row)
        if best_rank is None or rank < best_rank:
            best_rank, best_plan, best = rank, raw_plan, row
        if hit:
            break
        previous = steps
    final = dict(rows[-1], best_steps=best["steps"], best_gap=best["gap"],
                 best_row_l1=best["row_l1"], best_col_l1=best["col_l1"],
                 best_primal=best["primal"], best_roughness=best["roughness"])
    return final, rows, best_plan, best


def _summarize(trials):
    groups = {}
    for row in trials:
        key = row["m"], row["n"], row["lam"], row["method"]
        groups.setdefault(key, []).append(row)
    results = []
    for group in groups.values():
        common = group[0]
        complete = len(group) == common["planned_repeats"]
        all_hit = all(row["met_target"] for row in group)
        result = {key: common[key] for key in
                  ("m", "n", "edges", "lam", "mu", "delta", "L_bound", "gamma",
                   "gpu", "cupy", "cuda_runtime", "python", "method", "fw_oracle",
                   "cap", "gap_tol", "marginal_tol", "negative_tol", "planned_repeats")}
        median = statistics.median(row["seconds"] for row in group)
        result.update(n_repeats=len(group), complete=complete, all_met=all_hit,
                      seconds_to_target=median if complete and all_hit else None,
                      seconds_at_checkpoint=median,
                      steps_min=min(row["steps"] for row in group),
                      steps_max=max(row["steps"] for row in group),
                      median_solver_seconds=statistics.median(row["solver_seconds"] for row in group),
                      median_certificate_seconds=statistics.median(row["certificate_seconds"] for row in group),
                      worst_gap=max(row["gap"] for row in group),
                      worst_row_l1=max(row["row_l1"] for row in group),
                      worst_col_l1=max(row["col_l1"] for row in group),
                      median_roughness=statistics.median(row["roughness"] for row in group),
                      median_primal=statistics.median(row["primal"] for row in group))
        results.append(result)
    return results


def run_graph_benchmark(output_dir, sizes=(32, 64, 128), lambdas=(0., .1), repeats=2,
                        gap_tol=1e-4, marginal_tol=1e-3, dys_cap=8192, fw_cap=256,
                        mu=4., delta=.05, k=3, negative_tol=1e-8, step_factor=1.8):
    """Time fresh solves through the first passing powers-of-two checkpoint.

    Shared problem construction, device upload, library import/build, warm-up
    and disk writes are excluded. The main time includes solver initialization,
    all updates, transfers, synchronized waits, and every independent audit.
    The solver-only column excludes audits. FW is hybrid: each update includes
    a CPU exact linear OT solve and the associated host/device transfers.
    """
    import cupy as cp
    from graph_native import GraphGPU

    if not 0 < step_factor < 2 or min(gap_tol, marginal_tol, negative_tol, delta, mu) <= 0:
        raise ValueError("Positive tolerances, mu, delta and a step factor in (0,2) are required.")
    if any(int(v) != v or v < 1 for v in (dys_cap, fw_cap, repeats)):
        raise ValueError("Caps and timing repeats must be positive integers.")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    gpu = props["name"]
    if isinstance(gpu, bytes):
        gpu = gpu.decode()
    trials, checks = [], []
    with threadpool_limits(limits=1):
        for size in sizes:
            m, n = (int(size), int(size)) if np.isscalar(size) else map(int, size)
            data = make_problem(m, n, k=k)
            m, n = data[0].shape
            for lam in lambdas:
                lam = float(lam)
                if lam < 0:
                    raise ValueError("Graph weights must be nonnegative.")
                graph = GraphGPU(*data, mu, lam, delta)
                bound = lipschitz(data, mu, lam, delta)
                gamma = step_factor / bound
                graph.solve_dys(1, gamma)
                warm = FrankWolfe(graph, data, mu, lam, delta)
                warm_plan = cp.asnumpy(warm.advance(1))
                certificate(warm_plan, data, mu, lam, delta)
                del warm, warm_plan
                meta = dict(m=m, n=n, edges=len(data[-1]), lam=lam, mu=mu, delta=delta,
                            gpu=gpu, cupy=cp.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                            python=platform.python_version(), L_bound=bound, gamma=gamma,
                            gap_tol=gap_tol, marginal_tol=marginal_tol, negative_tol=negative_tol,
                            planned_repeats=repeats)
                for rep in range(1, repeats+1):
                    order = ("dys","fw") if rep % 2 else ("fw","dys")
                    for pos, method in enumerate(order, start=1):
                        cap = dys_cap if method == "dys" else fw_cap
                        row, updates, raw, chosen = _trial(graph, data, method, meta, rep, pos, cap)
                        trials.append(row)
                        checks.extend(updates)
                        if rep == 1:
                            path = out / f"graph_plan_m{m}_n{n}_lam{lam:g}_{method}.npz"
                            np.savez_compressed(path, raw_plan=raw, plan=round_plan(raw, data[1], data[2]),
                                                steps=chosen["steps"], terminal_steps=row["steps"],
                                                gap=chosen["gap"], primal=chosen["primal"],
                                                lower_bound=chosen["lower_bound"], met_target=chosen["met_target"])
                        _write_table(out / "graph_trials.csv", trials)
                        _write_table(out / "graph_checkpoints.csv", checks)
                        _write_table(out / "graph_summary.csv", _summarize(trials))
                        print(f"{m}x{n}, lambda={lam:g}, repeat {rep}/{repeats}, {method}: "
                              f"{row['steps']} updates, gap {row['gap']:.3g}, "
                              f"marginals {row['row_l1']:.2g}/{row['col_l1']:.2g}, "
                              f"passed={row['met_target']}, {row['seconds']:.3f}s", flush=True)
                del graph
    return _summarize(trials), trials, checks
