"""Compare cutoffs only within the independent four-method T4 session."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import pandas as pd
from make_window import HERE, SRC, get_files
import summarize as common

DATA=HERE/"results"
OUT=HERE/"analysis"
METHODS=["Certified-AA48","Certified-AA512","ManPG-Ada","SOC"]

def main():
    OUT.mkdir(exist_ok=True)
    import contextlib, io
    scope={"__file__":str(SRC/"verify_inexact.py"),"__name__":"window_check"}
    exec(compile(get_files()["verify_inexact.py"],"verify_window","exec"),scope)
    report=io.StringIO()
    with contextlib.redirect_stdout(report):
        assert scope["check"](DATA)
    print(report.getvalue())
    (OUT/"verified.txt").write_text(report.getvalue(),encoding="utf-8")
    frozen=json.loads((DATA/"manifest.json").read_text())
    assert frozen["anderson_windows"]==[48,512] and frozen["methods"]==METHODS
    for name,content in get_files().items():
        if name!="verify_inexact.py":
            assert frozen["source_and_input_sha256"][name]==sha256(content).hexdigest(),name
    for seed in [11,22,33,44,55]:
        name=f"2048_{seed}.bin"
        assert (DATA/"starts"/name).read_bytes()==(SRC/"results"/"starts"/name).read_bytes()
    print("All five overlapping starting matrices match the independent main GPU run byte for byte.")
    raw=pd.read_csv(DATA/"trials.csv")
    checkpoints=pd.read_csv(DATA/"checkpoints.csv")
    valid=checkpoints[checkpoints.seconds.le(15)]
    last=valid.sort_values("iterations").groupby(["method","seed","repeat"]).tail(1)
    last.sort_values(["method","seed","repeat"]).to_csv(OUT/"within_15s.csv",index=False)
    starts=common.starts_frame(raw)
    assert len(raw)==64 and len(starts)==32
    starts["cohort"]=starts.seed.map(lambda seed:"pilot" if seed<=33 else "main_only" if seed<=55 else "new")
    starts.to_csv(OUT/"by_start.csv",index=False)
    achieved=starts.pivot(index="seed",columns="method",values="solved")[METHODS]
    print(achieved.to_string())
    print(pd.crosstab(raw.method,raw.status).to_string())
    counts=starts.groupby(["method","cohort"]).solved.sum().unstack().loc[METHODS,["pilot","main_only","new"]]
    counts["total"]=counts.sum(axis=1)
    counts["strict_15s"]=starts.groupby("method").within_15s.sum()
    counts["mixed"]=starts.hits.eq(1).groupby(starts.method).sum()
    counts["stationary"]=starts.groupby("method").stationary.sum()
    counts["low_energy"]=starts.groupby("method").low_energy.sum()
    counts.to_csv(OUT/"counts.csv")
    print(counts.to_string())
    print("Stationarity at termination. Larger residual across two repeats.")
    print(starts.pivot(index="seed",columns="method",values="stationarity")[METHODS].round(6).to_string())
    print("Median time by passing start")
    print(starts.pivot(index="seed",columns="method",values="time_to_pass")[METHODS].round(4).to_string())
    common.METHODS=METHODS
    common.SUBSETS=["all"]
    pairs=pd.DataFrame(common.paired(starts,raw))
    pairs.to_csv(OUT/"paired.csv",index=False)
    print(pairs.round(4).to_string(index=False))
    print("Accepted E/d maximum",raw.max_accepted_ratio.max())
    print("For each window, cumulative Anderson proposals, inner work and caps")
    print(raw.groupby("method")[["aa_accepted","aa_rejected","inner_rounds","inner_cap_hits"]].sum(min_count=1).to_string())

if __name__=="__main__":
    main()
