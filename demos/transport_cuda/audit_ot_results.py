"""Audit the three original CSVs from Color transport on CUDA.ipynb (stdlib only)."""
import argparse
import csv
import io
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from zipfile import ZipFile


METHODS = ("DYS (native CUDA C++)", "DRS (native CUDA C++)",
           "QDROT (authors' CUDA)", "Dual L-BFGS (PyTorch)")
PALETTES = {10: (298, 188), 16: (858, 492), 20: (1396, 766), 32: (4029, 2089)}
PIN = "a6a900edb37844e14089b6b9dd3165f328be1ef3"
ACCURACY = ("gap", "row_l1", "col_l1", "negative_mass")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def flag(value):
    return {"true": True, "false": False}[value.lower()]


def integer(value):
    n = float(value)
    require(n.is_integer(), f"Expected integer, found {value!r}")
    return int(n)


def optional_int(value):
    return None if not value.strip() else integer(value)


def close(x, y):
    return math.isclose(float(x), float(y), rel_tol=2e-9, abs_tol=5e-13)


def load(path, suffix):
    name = "matched_cuda_" + suffix + ".csv"
    if path.is_dir():
        matches = list(path.rglob(name))
        require(len(matches) == 1, f"Expected one {name}, found {len(matches)} in {path}")
        stream = matches[0].read_bytes()
    else:
        with ZipFile(path) as archive:
            matches = [f for f in archive.namelist() if Path(f).name == name]
            require(len(matches) == 1, f"Expected one {name} in archive, found {len(matches)}")
            stream = archive.read(matches[0])
    return list(csv.DictReader(io.StringIO(stream.decode("utf-8-sig"))))


def check_raw(row, metadata, label):
    for key in ("gpu", "torch_version", "cuda_version", "cupy_version", "qdrot_sha"):
        require(row[key] == metadata[key], f"{label}: inconsistent {key}")
    for key in ("m", "n", "mu", "gap_tolerance", "marginal_tolerance", "lower_bound",
                "reference_gap", "repeats"):
        require(close(row[key], metadata[key]), f"{label}: inconsistent {key}")
    values = {key: float(row[key]) for key in ACCURACY}
    require(all(math.isfinite(v) for v in values.values()), f"{label}: nonfinite measurement")
    require(all(values[k] >= 0.0 for k in ("row_l1", "col_l1", "negative_mass")), f"{label}: negative defect")
    require(close(values["gap"], float(row["primal"]) - float(row["lower_bound"])),
            f"{label}: primal minus independent lower bound differs from recorded gap")
    hit = (-1e-12 <= values["gap"] <= float(metadata["gap_tolerance"])
           and max(values["row_l1"], values["col_l1"]) <= float(metadata["marginal_tolerance"])
           and values["negative_mass"] <= 1e-6)
    require(hit == flag(row["met_target"]), f"{label}: incorrect accuracy flag")
    cap = integer(row["budget"])
    it = integer(row["actual_iterations"])
    calls = optional_int(row["closure_evaluations"])
    if row["method"] == METHODS[-1]:
        require(0 <= it <= cap and calls is not None and calls >= max(it, 1),
                f"{label}: impossible L-BFGS work counts")
    else:
        require(it == cap and calls is None, f"{label}: inconsistent splitting work")
    return hit


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[integer(row["bins"]), row["method"]].append(row)
    return groups


def audit(path, partial=False):
    summary, trials, scans = [grouped(load(path, s)) for s in ("summary", "trials", "budget_scan")]
    require(set(summary) == set(trials) == set(scans), "Grid/method keys differ between CSVs")
    bins = sorted({k for k, _ in summary})
    require(bins and set(bins) <= PALETTES.keys(), f"Unexpected palettes: {bins}")
    if not partial:
        require(set(bins) == PALETTES.keys(), f"Incomplete palettes: {bins}; expected {sorted(PALETTES)}")
    results = {}
    total_scans = total_trials = 0
    for b in bins:
        require({m for k, m in summary if k == b} == set(METHODS), f"{b}: incomplete method set")
        meta = summary[b, METHODS[0]][0]
        require((integer(meta["m"]), integer(meta["n"])) == PALETTES[b], f"{b}: unexpected photo support")
        require(close(meta["mu"], 4.) and close(meta["gap_tolerance"], 1e-4)
                and close(meta["marginal_tolerance"], 1e-3), f"{b}: unexpected objective/tolerance")
        require(meta["qdrot_sha"] == PIN and -1e-12 <= float(meta["reference_gap"]) <= 2.5e-5,
                f"{b}: unexpected QDROT revision or loose reference certificate")
        require(integer(meta["repeats"]) == 4, f"{b}: expected four repeats")
        round_order = defaultdict(dict)
        max_budget = 32768 if b == 32 else 8192
        available = [2**i for i in range(2, int(math.log2(max_budget)) + 1)]
        for method in METHODS:
            key = b, method
            require(len(summary[key]) == 1, f"{key}: duplicate summary")
            s = summary[key][0]
            for field in ("m","n","mu","gpu","qdrot_sha","torch_version","cuda_version","cupy_version",
                          "gap_tolerance","marginal_tolerance","repeats","lower_bound","reference_gap"):
                require(s[field] == meta[field], f"{key}: inconsistent summary {field}")
            selected = integer(s["budget"])
            require(selected in available, f"{key}: unknown selected cap {selected}")
            screen = sorted(scans[key], key=lambda row: integer(row["budget"]))
            require([integer(r["budget"]) for r in screen] == [k for k in available if k <= selected],
                    f"{key}: scan does not match prespecified grid through {selected}")
            hits = [check_raw(r, meta, f"{key} pilot {r['budget']}") for r in screen]
            require(not any(hits[:-1]) and (hits[-1] or selected == max_budget),
                    f"{key}: selected budget differs from first passing cap or maximum")
            require(flag(s["pilot_met_target"]) == hits[-1], f"{key}: pilot flag mismatch")
            total_scans += len(screen)
            runs = sorted(trials[key], key=lambda r: integer(r["repeat"]))
            require([integer(r["repeat"]) for r in runs] == [1,2,3,4], f"{key}: missing/duplicate repeats")
            require({integer(r["order"]) for r in runs} == {1,2,3,4}, f"{key}: order does not balance")
            successes = []
            for r in runs:
                rep, pos = integer(r["repeat"]), integer(r["order"])
                require(pos not in round_order[rep], f"Conflicting slots at {key}, repeat {rep}")
                round_order[rep][pos] = method
                require(integer(r["budget"]) == selected, f"{key}: timed cap mismatch")
                require(float(r["seconds_at_budget"]) > 0 and math.isfinite(float(r["seconds_at_budget"])),
                        f"{key}: nonpositive or nonfinite time")
                successes.append(check_raw(r, meta, f"{key} repeat {rep}"))
            total_trials += len(runs)
            success = hits[-1] and all(successes)
            require(flag(s["met_target"]) == success and integer(s["passing_repeats"]) == sum(successes),
                    f"{key}: final quality flag mismatch")
            seconds = median(float(r["seconds_at_budget"]) for r in runs)
            require(close(seconds, s["seconds_at_budget"]), f"{key}: median mismatch")
            require((success and s["seconds"].strip() and close(seconds, s["seconds"]))
                    or (not success and not s["seconds"].strip()), f"{key}: uncensored time-to-target")
            for k in ACCURACY:
                require(close(max(float(r[k]) for r in runs), s[k]), f"{key}: summary {k} mismatch")
            for k in ("actual_iterations", "closure_evaluations"):
                counts = [optional_int(r[k]) for r in runs if r[k].strip()]
                low, high = (min(counts), max(counts)) if counts else (None, None)
                require((optional_int(s[k+"_min"]), optional_int(s[k+"_max"])) == (low, high)
                        and optional_int(s[k]) == (low if low == high else None), f"{key}: mismatched work {k}")
            results[key] = s
        first = [round_order[1][p] for p in (1,2,3,4)]
        for rep in range(1,5):
            require([round_order[rep][p] for p in (1,2,3,4)] == first[rep-1:] + first[:rep-1],
                    f"{b}: repeat {rep} differs from prespecified rotation")
    print(f"Passed: {len(bins)} palettes, {len(results)} summaries, {total_trials} timed repeats, {total_scans} screens.")
    print("Matched native CUDA solvers (median seconds at the first certified grid cap)")
    print("bins  dimensions  DYS(cap / sec)     DRS(cap / sec)     DRS time / DYS time")
    for b in bins:
        x,y = (results[b,m] for m in METHODS[:2])
        def short(r):
            return f"{r['budget']} / {float(r['seconds']):.5f}" if r['seconds'] else f"{r['budget']} / miss"
        ratio = f"{float(y['seconds'])/float(x['seconds']):.3f}" if x['seconds'] and y['seconds'] else "—"
        print(f"{b:>4}  {x['m']+'×'+x['n']:<10}  {short(x):<17}  {short(y):<17}  {ratio}")
    print("All methods (capped time denotes the solve cost even when accuracy fails)")
    print("bins  method  cap  actual iterations  closures  pass  seconds_at_cap  gap  rowL1  colL1")
    for (b,m),r in results.items():
        def count(k):
            lo, hi = r[k+'_min'], r[k+'_max']
            if not lo or not hi:
                return '—'
            a,z=integer(lo),integer(hi)
            return str(a) if a==z else f"{a}–{z}"
        print(b, m.split(' (')[0], r['budget'], count('actual_iterations'),count('closure_evaluations'),
              r['met_target'], f"{float(r['seconds_at_budget']):.5f}",
              *(f"{float(r[k]):.4g}" for k in ('gap','row_l1','col_l1')), sep=" | ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Benchmark ZIP or directory containing the three CSVs")
    parser.add_argument("--partial", action="store_true", help="Allow complete results for fewer than four palettes")
    args = parser.parse_args()
    audit(args.input, partial=args.partial)
