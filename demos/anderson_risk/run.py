"""Benchmark DYS and Anderson-DYS on identical correlation-calibration instances."""

import argparse
import csv
import os
import platform
import sys
from pathlib import Path

# This is a serial CPU comparison. Set limits before loading either BLAS client.
for thread_env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                   "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_env] = "1"

import numpy as np
import scipy

from problem import make_problem
from solver import solve


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["benchmark", "diagnostic"])
    parser.add_argument("--assets", type=int, default=256)
    parser.add_argument("--baskets", type=int, default=8192)
    parser.add_argument("--basket-size", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--tolerances", type=float, nargs="+", default=[1e-3, 1e-4])
    parser.add_argument("--max-maps", type=int, default=1000)
    parser.add_argument("--mu", type=float, default=0.04)
    parser.add_argument("--huber-scale", type=float, default=0.20)
    parser.add_argument("--memory", type=int, default=3)
    parser.add_argument("--ridge", type=float, default=1e-6)
    parser.add_argument("--safeguard-scale", type=float, default=1.)
    parser.add_argument("--safeguard-power", type=float, default=.1)
    parser.add_argument("--probe-at", type=int, nargs="+",
                        default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.memory < 1 or len(args.seeds) != len(set(args.seeds)):
        parser.error("repeats and memory must be positive; seeds must be distinct")
    if len(args.tolerances) != len(set(args.tolerances)):
        parser.error("target tolerances must be distinct")
    return args


def run():
    args = parse_args()
    settings = dict(tolerances=args.tolerances, max_maps=args.max_maps,
                    ridge=args.ridge, safeguard_scale=args.safeguard_scale,
                    safeguard_power=args.safeguard_power)
    rows = []
    for seed_index, seed in enumerate(args.seeds):
        p = make_problem(assets=args.assets, baskets=args.baskets, seed=seed,
                         basket_size=args.basket_size, mu=args.mu, huber_scale=args.huber_scale)
        # Compilation, generation and setup of the data operator are outside timed solves.
        meta = dict(seed=seed, assets=p.dimension, baskets=p.n_baskets,
                    basket_size=args.basket_size, symmetric_variables=p.dimension * (p.dimension + 1) // 2,
                    mu=p.mu, huber_scale=p.huber_scale, lipschitz_bound=p.lipschitz,
                    gamma=p.step_size, map_budget=args.max_maps, blas_threads=1,
                    cpu=os.environ.get("PROCESSOR_IDENTIFIER") or platform.machine(),
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
        if args.mode == "diagnostic":
            replay = solve(p, memory=args.memory, probe_at=args.probe_at, **settings)
            for sample in replay.diagnostics:
                rows.append(dict(**meta, memory=args.memory, ridge=args.ridge,
                                 safeguard_scale=args.safeguard_scale, safeguard_power=args.safeguard_power,
                                 **sample))
            print(f"Seed {seed}: {len(replay.diagnostics)} paired same-state probes", flush=True)
            continue

        # Warm the eigensolver and each proposal path on the actual instance.
        for memory in (0, args.memory):
            solve(p, memory=memory, **{**settings, "max_maps": 4})
        for repeat in range(args.repeats):
            order = (0, args.memory) if (seed_index + repeat) % 2 == 0 else (args.memory, 0)
            for order_index, memory in enumerate(order, start=1):
                result = solve(p, memory=memory, **settings)
                name = "AA-DYS" if memory else "DYS"
                for target in sorted(args.tolerances, reverse=True):
                    cp = result.checkpoints[target]
                    # Strong primal and dual bounds use another spectral computation.
                    # Evaluate these only after the stopwatch for both targets has stopped.
                    diagnostics = p.certificate(cp.step)
                    row = dict(**meta, repeat=repeat + 1, order=order_index,
                               method=name, memory=memory, ridge=args.ridge if memory else "",
                               safeguard_scale=args.safeguard_scale if memory else "",
                               safeguard_power=args.safeguard_power if memory else "",
                               tolerance=target, passed=cp.passed, maps=cp.maps,
                               accepted=cp.accepted, rejected=cp.rejected, seconds=cp.seconds,
                               relative_residual=cp.relative_residual,
                               absolute_residual=cp.absolute_residual,
                               clipped_eigenvalues=cp.step.clipped_eigenvalues, **diagnostics)
                    rows.append(row)
                last = result.last
                print(f"Seed {seed}, repeat {repeat+1}, {name}: {last.maps} maps, "
                      f"r={last.relative_residual:.3g}, {last.seconds:.3f}s, passed={last.passed}",
                      flush=True)

    if not rows:
        sys.exit("No observations; choose a later stop or an earlier diagnostic index.")
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    run()
