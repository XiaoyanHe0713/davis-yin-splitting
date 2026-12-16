"""Regenerate Figure 1 from an untimed replay of the first calibration seed.

Run with --replay to record both trajectories using the benchmark solver.
Without --replay the plot uses the archived CSV and needs only Matplotlib.
"""
import argparse
import csv
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = 1e-4
SEED = 11
METHODS = ("DYS", "AA-DYS")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def replay():
    # Use the same BLAS settings and data generation as run.py.
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    import numpy as np
    from problem import make_problem
    from solver import solve

    out = []
    for name, memory in zip(METHODS, (0, 3)):
        p = make_problem(assets=256, baskets=8192, seed=SEED, basket_size=6,
                         mu=0.04, huber_scale=0.20)
        original = p.step
        norms = []

        def record(z, gamma):
            result = original(z, gamma)
            norms.append(float(np.linalg.norm(result.residual)))
            return result

        p.step = record
        result = solve(p, memory=memory, tolerances=(1e-3, TARGET),
                       ridge=1e-6, safeguard_scale=1., safeguard_power=0.1)
        if not result.last.passed or len(norms) != result.last.maps:
            raise ValueError(f"Replay failed for {name}")
        for i, norm in enumerate(norms, start=1):
            out.append(dict(seed=SEED, method=name, evaluation=i,
                            relative_residual=norm/norms[0]))
    return out


def checked_series(rows):
    series = {}
    recorded = read_rows(HERE / "results.csv")
    for method in METHODS:
        pts = [r for r in rows if r["method"] == method and int(r["seed"]) == SEED]
        values = [float(r["relative_residual"]) for r in pts]
        if [int(r["evaluation"]) for r in pts] != list(range(1, len(pts)+1)):
            raise ValueError("Missing or repeated evaluation")
        if values[0] != 1 or not all(v > 0 and math.isfinite(v) for v in values):
            raise ValueError("Invalid normalized residuals")
        ref = [r for r in recorded if r["method"] == method and int(r["seed"]) == SEED]
        for tol in (1e-3, TARGET):
            expected = [r for r in ref if float(r["tolerance"]) == tol]
            first = next(i for i, v in enumerate(values, 1) if v <= tol)
            if len(expected) != 2 or any(
                    first != int(r["maps"]) or not math.isclose(
                        values[first-1], float(r["relative_residual"]), rel_tol=1e-6)
                    for r in expected):
                raise ValueError(f"Replay differs from results.csv for {method} at {tol}")
            if tol == TARGET and first != len(values):
                raise ValueError("The trajectory should end at its first strict hit")
        series[method] = values

    probes = [r for r in read_rows(HERE/"diagnostics.csv") if int(r["seed"]) == SEED]
    # The first proposal starts from a common state. After that the two
    # trajectories separate, so later paired probes belong to the AA run only.
    for r in probes:
        j = int(r["iteration"])
        key = "anderson_next_relative" if r["accepted"] == "True" else "plain_next_relative"
        if not (math.isclose(series["AA-DYS"][j], float(r["current_relative"]), rel_tol=1e-6)
                and math.isclose(series["AA-DYS"][j+1], float(r[key]), rel_tol=1e-6)):
            raise ValueError(f"Replay differs from the archived probe at iteration {j}")
        if j == 1 and not math.isclose(series["DYS"][2], float(r["plain_next_relative"]),
                                       rel_tol=1e-6):
            raise ValueError("The first ordinary step differs from the archived probe")
    return series


def draw(series, output):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.0,
                         "pdf.fonttype": 42, "axes.unicode_minus": False,
                         "path.simplify": False})
    ink, blue, rust = "#273843", "#18527B", "#B44412"
    fig = plt.figure(figsize=(6.35, 2.08))
    ax = fig.add_axes([.124, .253, .856, .716])
    ax.set_yscale("log")
    ax.set_xlim(0, 354)
    ax.set_ylim(5.6e-5, 1.90)
    ax.set_xticks([0, 50, 100, 150, 200, 250, 300, 350])
    ax.set_yticks([1, .1, .01, .001, TARGET],
                  labels=["1", r"$10^{-1}$", r"$10^{-2}$", r"$10^{-3}$", r"$10^{-4}$"])
    ax.minorticks_off()
    ax.set_xlabel("DYS map evaluations", labelpad=3, color=ink, size=9.2)
    ax.set_ylabel("Relative residual", labelpad=3, color=ink, size=9.2)
    ax.tick_params(axis="both", color="#9ca7b1", labelcolor=ink,
                   length=2.5, pad=3, labelsize=8.3)
    for edge in ("right", "top"):
        ax.spines[edge].set_visible(False)
    for edge in ("left", "bottom"):
        ax.spines[edge].set_color("#9ca7b1")
        ax.spines[edge].set_linewidth(.6)
    for level in [1., .1, .01, .001]:
        ax.axhline(level, lw=.52, color="#D4DEE4", zorder=0)
    ax.axhline(TARGET, lw=.94, color="#56656F", ls=(0, (3, 2)), zorder=1)
    for name, color, marker in (("DYS", blue, "s"), ("AA-DYS", rust, "o")):
        vals = series[name]
        ax.plot(range(1, len(vals)+1), vals, lw=1.65, color=color,
                solid_capstyle="round", zorder=3)
        ax.plot(len(vals), vals[-1], marker=marker, ms=5.6, mfc=color,
                mec="white", mew=.65, zorder=4)
    aa, plain = series["AA-DYS"], series["DYS"]
    ax.annotate(f"AA–DYS at {len(aa)}", (len(aa), aa[-1]), xytext=(7, 4),
                textcoords="offset points", ha="left", fontsize=9,
                fontweight="bold", color=rust)
    ax.annotate(f"DYS at {len(plain)}", (len(plain), plain[-1]), xytext=(-2, 25),
                textcoords="offset points", ha="right", fontsize=9,
                fontweight="bold", color=blue,
                arrowprops=dict(arrowstyle="-", lw=.7, color=blue, shrinkB=3.5,
                                relpos=(.95, 0.)))
    ax.text(202, 1.43e-4, "Stopping target", color=ink, fontsize=8.1, ha="center")
    ax.plot(3, aa[2], marker="o", ms=4.8, color=rust, mec="white", mew=.55, zorder=4)
    ax.annotate(f"First Anderson step reaches {aa[2]:.2f}", xy=(3, aa[2]), xytext=(37, .51),
                ha="left", va="center", color=rust, fontsize=8.6,
                arrowprops=dict(arrowstyle="-", lw=.7, color=rust, shrinkB=3.5))
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None,
                "Title": "Calibration on seed 11, relative residual versus map evaluations"})
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--csv", type=Path, default=HERE/"calibration_trace.csv")
    parser.add_argument("--output", type=Path, default=HERE/"calibration-convergence.pdf")
    args = parser.parse_args()
    rows = replay() if args.replay else read_rows(args.csv)
    series = checked_series(rows)
    if args.replay:
        with args.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for method, values in series.items():
        print(f"{method}: {len(values)} evaluations, final residual {values[-1]:.8g}")
    draw(series, args.output)


if __name__ == "__main__":
    main()
