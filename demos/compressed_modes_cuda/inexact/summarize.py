"""Summarize every trial by start. A solved start requires both timing repeats."""
from pathlib import Path
from hashlib import sha256
import json
from itertools import combinations
from statistics import median
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "results"
METHODS = ["Residual", "Residual-AA", "Certified", "Certified-AA", "ManPG-Ada", "SOC"]
SIZES = [64, 128, 256, 512, 2048]
KEY = ["n", "seed"]
SUBSETS = ["all", "original", "fresh"] + [str(x) for x in SIZES]
OUT = HERE / "analysis"


def audit_sources():
    manifest = json.loads((DATA / "manifest.json").read_text())
    for name, digest in manifest["source_and_input_sha256"].items():
        frozen = DATA / "source" / name
        if name.startswith("fixed_starts/"):
            frozen = DATA / "starts" / Path(name).name
            current = HERE.parent / "results" / "starts" / frozen.name
            content = current.read_bytes()
        elif name == "riem.cuh":
            content = (HERE.parent / "riemannian" / name).read_text().replace(
                "static constexpr int inner_limit = 64;", "static constexpr int inner_limit = 2048;").encode()
        else:
            current = HERE / name if (HERE / name).is_file() else HERE.parent / name
            content = current.read_text(encoding="utf-8").encode()
        if sha256(frozen.read_bytes()).hexdigest() != digest or (name!="verify_inexact.py" and sha256(content).hexdigest() != digest):
            raise ValueError("Input or source hash mismatch for " + name)
    print("Verified all packaged inputs and native sources against the run manifest.")


def select(df, subset):
    if subset == "all":
        return df
    if subset in ("original","fresh"):
        return df[df.cohort.eq(subset)]
    return df[df.n.eq(int(subset))]


def starts_frame(d):
    d = d.copy()
    d["hit"] = d.status.eq("pass")
    d["in_time"] = d.hit & d.seconds.le(15)
    d["cohort"] = d.seed.le(33).map({True:"original",False:"fresh"})
    d["stationary"] = (d.stationarity <= d.stationarity_target) & (d.feasibility <= d.feasibility_target)
    d["low_energy"] = (d.objective <= d.energy_target) & (d.feasibility <= d.feasibility_target)
    g = d.sort_values("repeat").groupby(KEY+["cohort","method"],sort=True)
    assert g.size().eq(2).all() and g.repeat.nunique().eq(2).all()
    a = g.agg(solved=("hit","all"), hits=("hit","sum"), within_15s=("in_time","all"),
              stationary=("stationary","all"), low_energy=("low_energy","all"),
              exits=("status", lambda values:" / ".join(values)),
              seconds=("seconds","median"), objective=("objective","median"),
              stationarity=("stationarity","max"), outer_attempts=("iterations","median"),
              inner_rounds=("inner_rounds","median"), inner_caps=("inner_cap_hits","max"),
              hx_calls=("hx_calls","median"), backtracks=("backtracks","median")).reset_index()
    a["time_to_pass"] = a.seconds.where(a.solved)
    return a


def median_value(series):
    return median(series) if len(series) else None


def paired(a, raw):
    raw = raw.rename(columns={"iterations":"outer_attempts"}).set_index(KEY+['method','repeat']).sort_index()
    for subset in SUBSETS:
        selected = select(a, subset)
        for method_a,method_b in combinations(METHODS,2):
            left = selected[selected.method.eq(method_a)].set_index(KEY)
            right = selected[selected.method.eq(method_b)].set_index(KEY)
            assert left.index.equals(right.index)
            ok = left.solved & right.solved
            common = left.index[ok]
            def paired_ratio(col):
                series_a = raw.xs(method_a,level="method")[col]
                series_b = raw.xs(method_b,level="method")[col]
                sample = (series_a / series_b.where(series_b.gt(0))).where(series_a.gt(0))
                return sample.groupby(level=KEY).median().reindex(common).dropna()
            ratios = paired_ratio("seconds")
            assert len(ratios) == len(common)
            row = dict(subset=subset, A=method_a, B=method_b, both=int(ok.sum()),
                       A_only=int((left.solved & ~right.solved).sum()),
                       B_only=int((right.solved & ~left.solved).sum()),
                       neither=int((~left.solved & ~right.solved).sum()),
                       B_faster=int(ratios.gt(1).sum()),
                       median_time_A_over_B=median_value(ratios),
                       median_s_A=median_value(left.seconds[ok]),median_s_B=median_value(right.seconds[ok]))
            for col in ("inner_rounds","outer_attempts","hx_calls"):
                row[col+"_A_over_B"] = median_value(paired_ratio(col))
            yield row


def solve_summary(a):
    for subset in SUBSETS:
        selected=select(a,subset)
        for method in METHODS:
            b=selected[selected.method.eq(method)]
            h=b[b.solved]
            yield dict(subset=subset,method=method,starts=len(b),solved=len(h),
                       strict_15s=int(b.within_15s.sum()),mixed=int(b.hits.eq(1).sum()),
                       stationary=int(b.stationary.sum()),low_energy=int(b.low_energy.sum()),
                       both_missed=int((~b.stationary & ~b.low_energy).sum()),
                       starts_with_inner_cap=int(b.inner_caps.gt(0).sum()),
                       median_s_on_pass=median_value(h.seconds),
                       median_outer_on_pass=median_value(h.outer_attempts),
                       median_inner_on_pass=median_value(h.inner_rounds.dropna()))


def main():
    OUT.mkdir(exist_ok=True)
    audit_sources()
    d = pd.read_csv(DATA / "trials.csv")
    assert len(d)==300
    a = starts_frame(d)
    assert a.groupby("method").size().eq(25).all()
    a.to_csv(OUT / "by_start.csv",index=False)
    pd.crosstab(d.method,d.status).reindex(METHODS).to_csv(OUT / "trial_outcomes.csv")
    messages = pd.DataFrame(solve_summary(a))
    messages.to_csv(OUT/"success.csv",index=False)
    timings = pd.DataFrame(paired(a,d))
    timings.to_csv(OUT/"paired.csv",index=False)
    prev = starts_frame(pd.read_csv(HERE.parent / "riemannian" / "results" / "trials.csv"))
    old = prev.pivot(index=KEY,columns="method",values="solved").add_suffix(" (previous run)")
    current = a.pivot(index=KEY,columns="method",values="solved")[METHODS]
    current.join(old).to_csv(OUT/"comparison.csv")
    print(messages.pivot(index="method",columns="subset",values="solved").loc[METHODS,SUBSETS].to_string())
    print("Previous 64-round cohort",old.sum().to_dict())
    print("Status counts including all misses")
    print(pd.crosstab(d.method,d.status).to_string())
    print("Paired comparisons across start-grid pairs")
    print(timings[timings.subset.eq("all")].round(3).to_string(index=False))
    print("Disagreement between repetitions", int(a.hits.eq(1).sum()))
    print("Pass records over 15s", int((d.seconds.gt(15)&d.status.eq("pass")).sum()))
    print("Maximum accepted certificate ratio",d.max_accepted_ratio.max())


if __name__ == "__main__":
    main()
