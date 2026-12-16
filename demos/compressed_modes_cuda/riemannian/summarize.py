"""Summarize the fixed cohort, distinguishing new starts from repeated timings."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median

ARMS = ("R-DYS","R-AA-DYS","ManPG-Ada","SOC")


def index(rows):
    keyed = {(int(r["n"]),int(r["seed"]),int(r["repeat"]),r["method"]):r for r in rows}
    if len(keyed)!=len(rows):
        raise ValueError("Duplicate trial identifiers")
    return keyed


def summarize(directory):
    with (directory/"trials.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    lookup=index(rows)
    sizes=sorted({k[0] for k in lookup})
    seeds=sorted({k[1] for k in lookup})
    repeats=sorted({k[2] for k in lookup})
    output=["# Matched CUDA results","",
            "A start counts in the table when both timing repetitions pass the common target. "
            "Status counts below include every timing repetition.",""]
    def add_table(columns, data):
        output.append("| "+" | ".join(map(str,columns))+" |")
        output.append("| "+" | ".join(["---"]*len(columns))+" |")
        for values in data:
            output.append("| "+" | ".join(map(str,values))+" |")
        output.append("")
    success={}
    start_status={}
    for n in sizes:
        for m in ARMS:
            passed=[sum(lookup[n,s,r,m]["status"]=="pass" for r in repeats) for s in seeds]
            success[n,m]=sum(x==len(repeats) for x in passed)
            start_status[n,m]=sum(0<x<len(repeats) for x in passed)
    add_table(["Method",*sizes,"All starts"],[[m,*[success[n,m] for n in sizes],
              f"{sum(success[n,m] for n in sizes)}/{len(sizes)*len(seeds)}"] for m in ARMS])
    outcomes=sorted({r["status"] for r in rows})
    counts=Counter((r["method"],r["status"]) for r in rows)
    add_table(["Method",*outcomes,"Starts with mixed repeats"],[[m,*[counts[m,s] for s in outcomes],
              sum(start_status[n,m] for n in sizes)] for m in ARMS])
    output.extend(["## Paired time and inner work","",
       "Each comparison uses seed–repeat pairs where both tangent solvers passed. Ratios divide plain DYS by "
       "Anderson–DYS within a pair. We take the median within each start and then over starts; a ratio "
       "above one favors Anderson. Counts and medians are conditional on these matched passes.",""])
    compare=[]
    numeric=("seconds","iterations","inner_rounds","hx_calls","polar_calls")
    for n in sizes+[None]:
        by_start=[]
        num=0
        for size in (sizes if n is None else [n]):
            for seed in seeds:
                pairs=[]
                for rep in repeats:
                    a,b=[lookup[size,seed,rep,m] for m in ARMS[:2]]
                    if a["status"]==b["status"]=="pass":
                        pairs.append((a,b))
                if not pairs:
                    continue
                num+=len(pairs)
                by_start.append([median(float(a[field])/float(b[field]) for a,b in pairs)
                                 for field in numeric])
        compare.append([n or "All",len(by_start),num,*[f"{median(t[j] for t in by_start):.3g}"
                            if by_start else "—" for j in range(len(numeric))]])
    add_table(["Grid","Matched starts","Matched trials","Time ratio","Outer-update ratio",
               "Inner-round ratio","H application ratio","Polar ratio"],compare)
    output.extend(["## Endpoints and cost by grid","",
        "These medians include unsuccessful runs. Elapsed seconds describe cost to the recorded exit. "
        "The seconds-to-target column uses successful runs only.",""])
    work=[]
    for n in sizes:
        for m in ARMS:
            block=[lookup[n,s,r,m] for s in seeds for r in repeats]
            good=[r for r in block if r["status"]=="pass"]
            def mid(key, records):
                vals=[float(r[key]) for r in records if r.get(key) not in ("",None,"NA","nan","-1")]
                return f"{median(vals):.5g}" if vals else "—"
            work.append([n,m,len(good),mid("seconds",good),mid("seconds",block),
                         *[mid(k,block) for k in ("iterations","inner_rounds","hx_calls","polar_calls",
                                                 "inner_cap_hits","aa_accepted","objective","stationarity")]])
    add_table(["Grid","Method","Passes","Seconds to target","Seconds to exit",
               "Outer updates","Inner rounds","H calls","Polar calls","Inner cap hits",
               "AA accepts","Final energy","Final stationarity"],work)
    (directory/"summary.md").write_text("\n".join(output)+"\n", encoding="utf-8")
    return "\n".join(output[:15])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    print(summarize(parser.parse_args().results))

