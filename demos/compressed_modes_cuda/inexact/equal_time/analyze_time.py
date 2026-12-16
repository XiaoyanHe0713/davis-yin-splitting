"""Summarize the six-method GPU rerun and compare its 25 starts with Table 4.

Run after the independent frame verifier. Only a recorded pass by 15.0 s in
both repetitions counts. An overrun, a stall or a numerical error is retained.
"""
import argparse
import csv
import json
import math
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SIZES = (64, 128, 256, 512, 2048)
SEEDS = (11, 22, 33, 44, 55)
METHODS = ("Residual", "Residual-AA", "Certified", "Certified-AA", "ManPG-Ada", "SOC")
REPS = (1, 2)
LIMIT = 15.0
CUTS = (1, 1.5, 2, 5, 10, 15)
KEYS = set(product(SIZES, SEEDS, METHODS, REPS))


def save(directory, name, rows):
    with (directory / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_trials(path, capped=False):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8-sig"))
    for k, expect in dict(sizes=list(SIZES), seeds=list(SEEDS), repeats=2,
                          maximum_seconds=15, precision="FP64", inner_limit=2048,
                          theta=1, sigma=1).items():
        if manifest.get(k) != expect:
            raise ValueError(f"{path}: {k} must be {expect}")
    if sorted(manifest["methods"]) != sorted(METHODS):
        raise ValueError("Expected all six Table 4 methods")
    if manifest.get("checkpoint_stride", 25) != 25:
        raise ValueError("Expected a scheduled check every 25 outer attempts")
    limit = manifest.get("maximum_outer_updates")
    if (capped and limit != 2000) or (not capped and limit not in (None, 0, -1)):
        raise ValueError(f"{path}: unexpected maximum_outer_updates={limit!r}")
    hashes, files = {}, {}
    for n, seed in product(SIZES, SEEDS):
        buf = (path / "starts" / f"{n}_{seed}.bin").read_bytes()
        if len(buf) != n*4*8:
            raise ValueError(f"Invalid frame dimensions at {n}, {seed}")
        value = 14695981039346656037
        for byte in buf:
            value = ((value ^ byte)*1099511628211) & 0xffffffffffffffff
        hashes[n, seed] = f"{value:016x}"
        files[n, seed] = sha256(buf).hexdigest()

    runs = {}
    with (path / "trials.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            n, seed, method, rep = key = (int(row["n"]), int(row["seed"]),
                                         row["method"], int(row["repeat"]))
            if key not in KEYS or key in runs or row["start_hash"] != hashes[n, seed]:
                raise ValueError(f"Unexpected or duplicated trial, or mismatched starting frame: {key}")
            if (int(row["p"]), float(row["mu"]), float(row["stationarity_target"]),
                    float(row["feasibility_target"])) != (4, 0.1, 1e-3, 1e-9):
                raise ValueError(f"Wrong dimension, weight or accuracy thresholds: {key}")
            status = row["status"]
            if status == "iteration_cap" and not capped:
                raise ValueError(f"Outer attempt cap still active: {key}")
            seconds, attempts = float(row["seconds"]), int(row["iterations"])
            if not math.isfinite(seconds) or seconds < 0 or attempts < 0:
                raise ValueError(f"Invalid timing or attempt count: {key}")
            objective_target = float(row["energy_target"])
            hit = False
            if status != "numerical_error":
                hit = (float(row["objective"]) <= objective_target and
                       float(row["stationarity"]) <= 1e-3 and float(row["feasibility"]) <= 1e-9)
                if status == "pass" and not hit:
                    raise ValueError(f"Pass fails endpoint targets: {key}")
                if hit and seconds < LIMIT and status != "pass":
                    raise ValueError(f"Endpoint met all targets before deadline with status {status}: {key}")
            runs[key] = dict(status=status, seconds=seconds, attempts=attempts,
                             energy_target=objective_target, strict=status == "pass" and seconds <= LIMIT,
                             late_hit=hit and seconds > LIMIT, cap=int(row["inner_cap_hits"] or 0))
    if set(runs) != KEYS:
        raise ValueError(f"{len(KEYS - set(runs))} of 300 trials missing")
    return manifest, runs, files


def analyze(results, baseline, output, capped_test):
    old_meta, old, old_files = read_trials(baseline, capped=True)
    meta, runs, files = read_trials(results, capped=capped_test)
    if files != old_files:
        raise ValueError("Starting frames differ from original Table 4")
    for key, r in runs.items():
        if r["energy_target"] != old[key]["energy_target"]:
            raise ValueError(f"Changed energy threshold: {key}")
    if output.resolve() in (results.resolve(), baseline.resolve(),
                            HERE.parent / "analysis", HERE.parent / "results"):
        raise ValueError("Use a separate output folder for the analysis")
    output.mkdir(parents=True, exist_ok=True)
    starts = []
    for n, seed, method in product(SIZES, SEEDS, METHODS):
        key = n, seed, method
        pair = [runs[key + (rep,)] for rep in REPS]
        prev = [old[key + (rep,)] for rep in REPS]
        passed = all(r["strict"] for r in pair)
        previous = all(r["strict"] for r in prev)
        starts.append(dict(n=n, seed=seed, method=method, start_sha256=files[n, seed],
                           original_solved=previous, solved=passed,
                           change="gain" if passed and not previous else "loss" if previous and not passed else "same",
                           original_status_1=prev[0]["status"], original_status_2=prev[1]["status"],
                           status_1=pair[0]["status"], status_2=pair[1]["status"],
                           seconds_1=pair[0]["seconds"], seconds_2=pair[1]["seconds"],
                           later_seconds=max(r["seconds"] for r in pair),
                           attempts_1=pair[0]["attempts"], attempts_2=pair[1]["attempts"],
                           repeat_passes=sum(r["strict"] for r in pair),
                           original_capped=any(r["status"] == "iteration_cap" for r in prev),
                           beyond_2000=any(r["attempts"] > 2000 for r in pair),
                           both_beyond_2000=all(r["attempts"] > 2000 for r in pair),
                           retained=method.startswith("Certified") and passed and any(r["cap"] for r in pair)))
    save(output, "by_start.csv", starts)
    summary, statuses, deadlines, grids = [], [], [], []
    for method in METHODS:
        trials = [r for key, r in runs.items() if key[2] == method]
        for status in sorted({r["status"] for r in trials}):
            group = [r for r in trials if r["status"] == status]
            statuses.append(dict(method=method, status=status, trials=len(group),
                                 strict_passes=sum(r["strict"] for r in group),
                                 beyond_2000=sum(r["attempts"] > 2000 for r in group),
                                 over_15s=sum(r["seconds"] > LIMIT for r in group),
                                 late_hits=sum(r["late_hit"] for r in group),
                                 min_seconds=min(r["seconds"] for r in group),
                                 median_seconds=median(r["seconds"] for r in group),
                                 max_seconds=max(r["seconds"] for r in group)))
        for grid in (*SIZES, "all"):
            group = [s for s in starts if s["method"] == method and (grid == "all" or s["n"] == grid)]
            for cut in CUTS:
                deadlines.append(dict(method=method, n=grid, seconds=cut, starts=len(group),
                                      both_repeats=sum(s["solved"] and s["later_seconds"] <= cut for s in group)))
            grids.append(dict(method=method, n=grid, starts=len(group),
                              old=sum(s["original_solved"] for s in group), solved=sum(s["solved"] for s in group),
                              gains=sum(s["change"] == "gain" for s in group), losses=sum(s["change"] == "loss" for s in group),
                              mixed=sum(s["repeat_passes"] == 1 for s in group),
                              beyond_2000=sum(s["beyond_2000"] for s in group),
                              solved_beyond_2000=sum(s["solved"] and s["beyond_2000"] for s in group),
                              solved_after_old_cap=sum(s["solved"] and s["original_capped"] for s in group),
                              retained=sum(s["retained"] for s in group)))
        counts = {f"n_{g['n']}": g["solved"] for g in grids if g["method"] == method and g["n"] != "all"}
        summary.append(dict(method=method, **counts, **{k: v for k, v in grids[-1].items() if k not in ("method","n")},
                            attempts_max=max(r["attempts"] for r in trials),
                            late_hits=sum(r["late_hit"] for r in trials)))
    for file, values in [("table4.csv", summary), ("by_grid.csv", grids),
                         ("time_budget.csv", deadlines), ("status.csv", statuses)]:
        save(output, file, values)

    lines = ["CAPPED ARCHIVE TEST ONLY" if capped_test else "Table 4 | 15 s per trial | no outer attempt limit",
             f"Original GPU: {old_meta['hardware']}", f"Analyzed GPU: {meta['hardware']}",
             "Verified 300 trial keys, all 25 starting frame hashes and unchanged accuracy targets.",
             "Both repetitions must pass all three tests in <=15.0 s. Late hits count as misses.",
             "A start beyond 2,000 uses more than 2,000 attempts in at least one repetition.",
             "", "Method           64 128 256 512 2048   Old  Now  Gain Loss  Mixed  Solved beyond 2000"]
    for r in summary:
        lines.append(f"{r['method']:15} " + "".join(f"{r[f'n_{n}']:3} " for n in SIZES) +
                     f"{r['old']:6}{r['solved']:5}{r['gains']:6}{r['losses']:5}{r['mixed']:7}{r['solved_beyond_2000']:20}")
    lines.extend(["", f"Trial exits: {dict(Counter(r['status'] for r in runs.values()))}",
                  f"Late target hits: {sum(r['late_hit'] for r in runs.values())}",
                  f"Certified successes involving a retained frame: {sum(s['retained'] for s in starts)}",
                  "Shorter deadlines summarize observed exit times in the recorded runs."])
    text = "\n".join(lines) + "\n"
    (output / "summary.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--baseline", type=Path, default=HERE.parent / "results")
    p.add_argument("--output", type=Path, default=HERE / "analysis")
    p.add_argument("--allow-capped-test", action="store_true", help="test on original capped results only")
    args = p.parse_args()
    analyze(args.results, args.baseline, args.output, args.allow_capped_test)

