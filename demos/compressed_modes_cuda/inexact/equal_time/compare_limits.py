"""Separate the effect of extra attempts from ordinary between-session variation.

Run this after import_equal_time.py. At 2,000 every method already had a normal
checkpoint (stride 25). Replaying that prefix requires no timing interpolation.
"""
from collections import defaultdict
import csv
from pathlib import Path
import statistics
from analyze_time import read_trials, save, HERE, METHODS, SIZES, SEEDS, REPS, LIMIT

def report(new=HERE/"results", old=HERE.parent/"results", out=HERE/"analysis"):
    _, original, old_hashes=read_trials(old,True)
    _, rerun, new_hashes=read_trials(new)
    if old_hashes!=new_hashes:
        raise ValueError("The rerun must use the original starts")
    checkpoints=defaultdict(list)
    with (new/"checkpoints.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            key=(int(row["n"]),int(row["seed"]),row["method"],int(row["repeat"]))
            checkpoints[key].append(row)
    # Only checkpoints at which all targets had actually been observed by
    # the deadline count. The original methods stopped at the first such check.
    prefix={}
    extended=[]
    for key,run in rerun.items():
        log=checkpoints[key]
        if run["status"]=="numerical_error":
            prefix[key]=False
            continue
        if not log:
            raise ValueError(f"No checkpoints for {key}")
        def hit(c):
            return (float(c["seconds"])<=LIMIT and float(c["stationarity"])<=1e-3 and
                    float(c["objective"])<=run["energy_target"] and float(c["feasibility"])<=1e-9)
        qualified=[c for c in log if hit(c)]
        if bool(qualified)!=run["strict"] or (qualified and qualified!=[log[-1]]):
            raise ValueError(f"First-hit mismatch at {key}")
        prefix[key]=any(int(c["iterations"])<=2000 for c in qualified)
        if run["attempts"]>2000:
            at_cap,=[c for c in log if int(c["iterations"])==2000]
            if hit(at_cap) or float(at_cap["seconds"])>=LIMIT:
                raise ValueError(f"Invalid continuation beyond 2,000 at {key}")
            extended.append(dict(n=key[0],seed=key[1],method=key[2],repeat=key[3],
                old_status=original[key]["status"],at_2000_seconds=at_cap["seconds"],
                at_2000_stationarity=at_cap["stationarity"],at_2000_energy=at_cap["objective"],
                at_2000_feasibility=at_cap["feasibility"],target_energy=run["energy_target"],
                final_attempts=run["attempts"],final_seconds=run["seconds"],end_status=run["status"],
                final_stationarity=log[-1]["stationarity"],final_energy=log[-1]["objective"],
                final_feasibility=log[-1]["feasibility"],on_time=run["strict"]))
    if extended:
        save(out,"beyond_2000_trials.csv",extended)
    parsed=[]
    for m in METHODS:
        for n in SIZES:
            for s in SEEDS:
                keys=[(n,s,m,r) for r in REPS]
                matches=[rerun[k] for k in keys]
                ok=all(r["strict"] for r in matches)
                parsed.append(dict(method=m,n=n,seed=s,original=all(original[k]["strict"] for k in keys),
                       by_2000=all(prefix[k] for k in keys),by_15s=ok,after_2000=ok and not all(prefix[k] for k in keys),
                       extra_iterations=any(r["attempts"]>2000 for r in matches),
                       without_failed_proposal=ok and not (m.startswith("Certified") and any(r["cap"] for r in matches)),
                       later_seconds=max(r["seconds"] for r in matches),
                       maximum_attempts=max(r["attempts"] for r in matches)))
    save(out,"matched_starts.csv",parsed)
    summary=[]
    for m in METHODS:
        group=[r for r in parsed if r["method"]==m]
        def count(field):
            return sum(r[field] for r in group)
        line=dict(method=m,original=count("original"),rerun_by_2000=count("by_2000"),
                  rerun_by_15s=count("by_15s"),rescued=count("after_2000"),
                  starts_extended=count("extra_iterations"),without_retained_exits=count("without_failed_proposal"),
                  original_to_prefix_disagreements=sum(r["original"]!=r["by_2000"] for r in group),
                  new_seeds_by_15s=sum(r["by_15s"] for r in group if r["seed"] in (44,55)))
        summary.append(line)
    save(out,"cap_effect.csv",summary)
    print("method,original,new by 2000,new by 15s,rescued,extended,without retained,prefix differences,additional seeds")
    for r in summary:
        print(*r.values(),sep=",")
    print(len(extended),"trials continued beyond 2,000; all had a timed nonpassing checkpoint there.")
    # Compare wall times only on common on-time start pairs.
    pairs=[]
    for left,right in [("Certified","Certified-AA"),("SOC","Certified-AA"),("ManPG-Ada","Certified"),
                        ("ManPG-Ada","Certified-AA"),
                        ("Residual","Certified"),("Residual-AA","Certified-AA")]:
        for grid in (*SIZES,"all"):
            shared=[]
            for n in SIZES:
                if grid!="all" and grid!=n:
                    continue
                for s in SEEDS:
                    a=[rerun[(n,s,left,rep)] for rep in REPS]
                    b=[rerun[(n,s,right,rep)] for rep in REPS]
                    if all(t["strict"] for t in a+b) and min(t["seconds"] for t in b)>0:
                        shared.append(statistics.median(x["seconds"]/y["seconds"] for x,y in zip(a,b)))
            pairs.append(dict(left=left,right=right,n=grid,shared=len(shared),
                         median_time_left_over_right=statistics.median(shared) if shared else "",
                         left_faster=sum(x<1 for x in shared),right_faster=sum(x>1 for x in shared)))
    save(out,"paired_times.csv",pairs)

if __name__=="__main__":
    report()

