"""Common device-resident timing protocol for the color-transfer notebook."""
import statistics
import time
from operator import index

import numpy as np

from color_problem import certificate


def acceptable(stats, gap_tol, marginal_tol):
    return (all(np.isfinite(stats[key]) for key in ("gap", "row_l1", "col_l1", "negative_mass"))
            and -1e-12 <= stats["gap"] <= gap_tol
            and max(stats["row_l1"], stats["col_l1"]) <= marginal_tol
            and stats["negative_mass"] <= 1e-6)


def check_dys_implementations():
    """Compare native DYS and DRS against their own float64 trajectories."""
    import torch
    from dys import solve_drs_numpy, solve_dys_cuda, solve_dys_numpy
    from native_cuda import solve_drs_native_cuda, solve_dys_native_cuda

    rng = np.random.default_rng(574)
    with torch.cuda.stream(torch.cuda.Stream()):
        for m, n, mu in ((3, 5, 10.0), (65, 97, 0.4), (137, 251, 4.0)):
            cost = rng.uniform(0, 1, (m, n)).astype(np.float32)
            cost[0, 0] = 0
            a, b = rng.uniform(0.05, 1, m), rng.uniform(0.05, 1, n)
            host = (cost, (a/a.sum()).astype(np.float32), (b/b.sum()).astype(np.float32))
            device = tuple(torch.as_tensor(arr, device="cuda") for arr in host)
            reference_inputs = tuple(arr.astype(np.float64) for arr in host)
            for steps in (1, 2, 3, 17, 257):
                for reference, solvers in ((solve_dys_numpy, (solve_dys_cuda, solve_dys_native_cuda)),
                                           (solve_drs_numpy, (solve_drs_native_cuda,))):
                    expected = reference(*reference_inputs, mu, steps)
                    for solver in solvers:
                        plan = solver(*device, mu, steps).cpu().double().numpy()
                        error = np.linalg.norm(plan - expected)
                        if not error <= 2e-4*np.linalg.norm(expected) + 1e-8:
                            raise ArithmeticError(f"{solver.__name__}: inaccurate plan at "
                                                  f"{m} x {n}, {steps} steps (norm error {error:g})")


def time_dys_fixed_work(problem, mu, steps=256, repeats=6):
    """Time the two complete, device-resident DYS solves at one common budget."""
    import torch
    from dys import solve_dys_cuda
    from native_cuda import solve_dys_native_cuda

    if steps < 1 or repeats < 2 or repeats % 2:
        raise ValueError("Use positive steps and a positive even number of timing pairs.")
    tensors = tuple(torch.as_tensor(np.ascontiguousarray(t), dtype=torch.float32, device="cuda")
                    for t in problem[:3])
    solvers = (solve_dys_cuda, solve_dys_native_cuda)
    for solver in solvers:
        solver(*tensors, mu, steps)
    torch.cuda.synchronize()
    elapsed = np.empty((repeats, len(solvers)))
    for pair in range(repeats):
        for index in ((0, 1) if pair % 2 == 0 else (1, 0)):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            plan = solvers[index](*tensors, mu, steps)
            torch.cuda.synchronize()
            elapsed[pair, index] = time.perf_counter() - tick
            del plan
    # Independent of the timed calls. Compare color assignments, not just costs.
    cupy_plan, native_plan = (f(*tensors, mu, steps).cpu().double().numpy() for f in solvers)
    delta = np.linalg.norm(cupy_plan - native_plan)
    size = max(np.linalg.norm(cupy_plan), 1e-30)
    if not delta <= 2e-4*size + 1e-8:
        raise ArithmeticError(f"The fixed-work DYS plans disagree (relative error {delta/size:g})")
    return {
        "steps": steps, "timing_pairs": repeats,
        "cupy_ms": 1000 * np.median(elapsed[:, 0]),
        "native_ms": 1000 * np.median(elapsed[:, 1]),
        "native_speedup": np.median(elapsed[:, 0] / elapsed[:, 1]),
        "relative_plan_difference": delta / size,
    }


def check_gpu_solvers():
    import torch
    from dual_cuda import solve_dual_cuda
    from dys import solve_dys_cuda
    from native_cuda import solve_drs_native_cuda, solve_dys_native_cuda
    from qdrot_baseline import solve_qdrot

    block = torch.tensor([[0.03, 0.17, 0.15], [0.22, 0.09, 0.34]],
                         dtype=torch.float32, device="cuda")
    # Both dimensions are warp-aligned for QDROT's small-matrix kernel.
    p = block.repeat(16, 32) / (16 * 32)
    mu = 1.0 / (p.max() - p.min()).item()
    cost = mu * (p.max() - p)
    # On the feasible set, the objective is mu/2 ||X-p||² plus a constant.
    for solver, budget in ((solve_dys_cuda, 500), (solve_dys_native_cuda, 500),
                           (solve_drs_native_cuda, 500), (solve_dual_cuda, 80),
                           (solve_qdrot, 500), (solve_qdrot, 501)):
        answer = solver(cost, p.sum(dim=1), p.sum(dim=0), mu, budget)
        relative_error = (answer - p).norm() / p.norm()
        if not (relative_error.item() < 2e-3):
            raise ArithmeticError(f"{solver.__name__} failed at budget {budget}: "
                                  f"relative plan error {relative_error.item():.3g}")


def compare_cuda(problem, mu, lower_bound, budgets, repeats, gap_tol, marginal_tol, *,
                 samples_out=None, budgets_out=None, include_cupy=True):
    """Compare fixed-budget solves from fresh initializations on the same GPU inputs.

    Scan increasing budgets for the first certified output, or select the final
    budget on a miss. Time every solver at its selected budget, including cap
    misses. The optional lists receive one row per timing sample / screening
    budget, respectively. Screening and certificate calculations are untimed.
    """
    import torch
    from dual_cuda import solve_dual_cuda
    from dys import solve_dys_cuda
    from native_cuda import solve_drs_native_cuda, solve_dys_native_cuda
    from qdrot_baseline import solve_qdrot

    cost, a, b = problem[:3]
    if min(cost.shape) <= 128 and any(n % 32 for n in cost.shape):
        raise ValueError("Choose a finer color palette. This comparison uses QDROT's "
                         "small-matrix kernel only for fully warp-aligned matrices.")
    tensors = tuple(torch.as_tensor(np.ascontiguousarray(t), device="cuda",
                                    dtype=torch.float32) for t in (cost, a, b))
    methods = {"DYS (native CUDA C++)": solve_dys_native_cuda,
               "DRS (native CUDA C++)": solve_drs_native_cuda,
               "QDROT (authors' CUDA)": solve_qdrot,
               "Dual L-BFGS (PyTorch)": solve_dual_cuda}
    if include_cupy:
        methods["DYS (CuPy loop)"] = solve_dys_cuda

    def run(name, budget):
        method = methods[name]
        if method is solve_dual_cuda:
            return method(*tensors, mu, budget, return_work=True)
        plan = method(*tensors, mu, budget)
        return plan, {"actual_iterations": budget, "closure_evaluations": None}

    def audit(plan):
        return certificate(plan.detach().cpu().double().numpy(), cost, a, b, mu, lower_bound)

    return _measure_budgets(list(methods), run, audit, torch.cuda.synchronize,
                            budgets, repeats, gap_tol, marginal_tol, samples_out, budgets_out)


def _measure_budgets(names, run, audit, synchronize, budgets, repeats, gap_tol, marginal_tol,
                     samples_out, budgets_out):
    budgets = tuple(index(value) for value in budgets)
    repeats = index(repeats)
    if not budgets or budgets[0] <= 0 or any(b <= a for a, b in zip(budgets, budgets[1:])):
        raise ValueError("Supply a strictly increasing sequence of positive update budgets.")
    if repeats < 1 or not np.isfinite([gap_tol, marginal_tol]).all() or min(gap_tol, marginal_tol) < 0:
        raise ValueError("Use at least one timing repeat and finite nonnegative tolerances.")

    selected = {}
    for name in names:
        # The full screening solve then warms the selected budget at this shape.
        run(name, 2)
        synchronize()
        for budget in budgets:
            plan, work = run(name, budget)
            stats = audit(plan)
            del plan
            hit = acceptable(stats, gap_tol, marginal_tol)
            screening = dict(method=name, budget=budget, met_target=hit, **work, **stats)
            if budgets_out is not None:
                budgets_out.append(screening.copy())
            if hit:
                break
        selected[name] = screening
        print(f"{name}: selected cap {budget}, actual iterations {work['actual_iterations']}, "
              f"gap {stats['gap']:.2g}, max marginal error "
              f"{max(stats['row_l1'], stats['col_l1']):.2g}, target met = {hit}", flush=True)

    # Each full cycle places every method once in each timing position.
    base_order = list(names)
    np.random.default_rng(574).shuffle(base_order)
    by_method = {name: [] for name in names}
    for rep in range(repeats):
        shift = rep % len(names)
        for position, name in enumerate(base_order[shift:] + base_order[:shift], start=1):
            budget = selected[name]["budget"]
            synchronize()
            tick = time.perf_counter()
            plan, work = run(name, budget)
            synchronize()
            seconds = time.perf_counter() - tick
            stats = audit(plan)
            del plan
            sample = dict(method=name, budget=budget, repeat=rep + 1, order=position,
                          seconds_at_budget=seconds, met_target=acceptable(stats, gap_tol, marginal_tol),
                          **work, **stats)
            by_method[name].append(sample)
            if samples_out is not None:
                samples_out.append(sample.copy())

    results = []
    for name in names:
        rows = by_method[name]
        n_hits = sum(row["met_target"] for row in rows)
        hit = selected[name]["met_target"] and n_hits == repeats
        seconds = statistics.median(row["seconds_at_budget"] for row in rows)
        record = dict(method=name, budget=selected[name]["budget"], met_target=hit,
                      seconds=seconds if hit else None, seconds_at_budget=seconds,
                      passing_repeats=n_hits, pilot_met_target=selected[name]["met_target"])
        # Worst timed accuracy in each column; each raw row retains its own certificate.
        for key in ("gap", "row_l1", "col_l1", "negative_mass"):
            record[key] = float(np.max([row[key] for row in rows]))
        for key in ("actual_iterations", "closure_evaluations"):
            counts = [row[key] for row in rows if row[key] is not None]
            low, high = (min(counts), max(counts)) if counts else (None, None)
            record[key] = low if low == high else None
            record[key + "_min"], record[key + "_max"] = low, high
        results.append(record)
    return results
