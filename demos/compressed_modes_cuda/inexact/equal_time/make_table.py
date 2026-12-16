"""Build a stand-alone Table 4 and readable summary from verified real measurements."""
from pathlib import Path
import csv, json
from analyze_time import HERE,METHODS,SIZES

LABELS={"Residual":"Residual DYS","Residual-AA":"Residual DYS + AA",
        "Certified":"Certified DYS","Certified-AA":"Certified DYS + AA",
        "ManPG-Ada":"ManPG-Ada","SOC":"SOC"}
COLAB="https://colab.research.google.com/drive/1wF2-DA534wCpnPRcK_MV1V0nxdw9gITc"

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def create(folder=HERE):
    a=folder/"analysis"
    results=folder/"results"
    if not (a/"local_verification.txt").exists():
        raise ValueError("Run the independent import and audit first")
    trial=read(results/"trials.csv")
    meta=json.loads((results/"manifest.json").read_text(encoding='utf8'))
    assert len(trial)==300 and meta["maximum_outer_updates"] is None and meta["maximum_seconds"]==15
    counts={r['method']:r for r in read(a/"table4.csv")}
    caps={r['method']:r for r in read(a/"cap_effect.csv")}
    timings={(r["method"],float(r["seconds"])):r["both_repeats"]
             for r in read(a/"time_budget.csv") if r["n"]=="all"}
    assert len(counts)==len(caps)==6
    def make_table(head, rows):
        assert all(len(r)==len(head) for r in rows)
        return "\n".join("| "+" | ".join(map(str,row))+" |" for row in
                         [head,["---"]+["---:"]*(len(head)-1),*rows])
    grid=[]; bytime=[]; bycap=[]
    for m in METHODS:
        c=counts[m]
        h=caps[m]
        values=[c[f'n_{n}'] for n in SIZES]
        assert sum(map(int,values))==int(c['solved'])==int(timings[m,15.0])==int(h['rerun_by_15s'])
        assert int(h['rerun_by_2000'])+int(h['rescued'])==int(c['solved'])
        grid.append([LABELS[m],*values,c['solved'],c['old'],f"{int(c['solved'])-int(c['old']):+d}".replace('+0','0')])
        bytime.append([LABELS[m],*(timings[m,t] for t in [1,1.5,2,5,10,15])])
        bycap.append([LABELS[m],h['original'],h['rerun_by_2000'],h['starts_extended'],h['rescued'],h['rerun_by_15s']])
    tex=[r"\begin{table}[!ht]\centering\small",
         r"\caption{Starts meeting all three targets in both repetitions within 15 seconds. Each grid has five starts. The last column gives the original total with a 2,000-attempt cap.}\label{tab:modes}",
         r"\smallskip",r"\setlength{\tabcolsep}{5pt}",r"\begin{tabular}{lrrrrrrr}\hline",
         r"Method & 64 & 128 & 256 & 512 & 2,048 & Total / 25 & Original / 25\\\hline"]
    for row in grid:
        tex.append(" & ".join(row[:-1])+r"\\")
    tex.extend([r"\hline\end{tabular}",r"\end{table}"])
    (a/"table4.tex").write_text("\n".join(tex)+"\n",encoding="utf8")
    hits=sum(r['status']=="pass" and float(r['seconds'])<=15 for r in trial)
    late=sum(r['status']=="pass" and float(r['seconds'])>15 for r in trial)
    beyond=sum(int(r['iterations'])>2000 for r in trial)
    mixed=sum(int(c['mixed']) for c in counts.values())
    differences=sum(int(c["original_to_prefix_disagreements"]) for c in caps.values())
    timing_rows=read(a/"paired_times.csv")
    comparison=[]
    for x,y in (("SOC","Certified-AA"),("ManPG-Ada","Certified")):
        r,=[row for row in timing_rows if row["n"]=="all" and row["left"]==x and row["right"]==y]
        label="The same" if int(r['shared'])==int(counts[x]['solved'])==int(counts[y]['solved']) else "Shared"
        comparison.append([LABELS[x],LABELS[y],label+" "+r["shared"],r["left_faster"],r["right_faster"],
                           f"{float(r['median_time_left_over_right']):.2f}"])
    stalled=sum(r["status"]=="stalled" for r in trial)
    timed_out=sum(r["status"]=="time_cap" for r in trial)
    largest=max(float(r["seconds"]) for r in trial)
    late_note="No qualifying endpoint arrived late." if late==0 else f"We excluded {late} late qualifying endpoints."
    summary=[
    "# Table 4 under a 15-second deadline",
    f"Rerun on a Colab {meta['hardware'].split(',')[0]} in double precision. All 25 starting frames match the original byte for byte. Six methods, five grids, five starts per grid and two repetitions gave 300 trials.",
    "## Successful starts",
    make_table(["Method","64","128","256","512","2,048","Total / 25","Original / 25","Change"],grid),
    "Both repetitions must meet all three targets within 15.000 seconds. Each method uses the same starts and the same budgets. The original column uses the earlier runs with both an attempt cap and a time cap.",
    "## How much did the attempt cap matter?",
    make_table(["Method","Original","New by 2,000","Continued","Extra successes","New by 15 s"],bycap),
    "All methods still running at attempt 2,000 had a scheduled check there. The third column counts starts that met all three accuracy targets by then and within 15 seconds in both repetitions. Continued counts starts with at least one repetition beyond 2,000. Extra successes are starts that passed only after that point.",
    f"Restricting the new run to its first 2,000 attempts reproduces {150-differences} of 150 original method–start decisions. Of 300 individual trials, {beyond} went beyond 2,000 attempts.",
    "## Which method finished first on the same starts?",
    make_table(["Method A","Method B","Shared successes","A faster","B faster","Median time A/B"],comparison),
    "We compare only starts on which both methods succeeded twice. We divide A's time by B's in each repetition, take the median within that start and then the median across starts. The faster method has the lower time to the recorded passing check. A ratio below one favors A.",
    "## Recorded successes by time",
    make_table(["Method","1 s","1.5 s","2 s","5 s","10 s","15 s"],bytime),
    "The shorter deadlines use observed check times. A first passing check can occur after the mathematical target has already been met.",
    "## Verification",
    f"Of 300 runs, {hits} met all targets on time, {stalled} stalled and {timed_out} timed out. {late_note} The two repetitions agreed on {150-mixed} of 150 success decisions. The longest recorded duration was {largest:.3f} s, including completion of the last attempt and its check.",
    "The driver retains the last accepted frame if an inner solve fails. The exit check tests that frame against the original targets. As a sensitivity check, dropping all such successful exits gives "
    +caps["Certified"]["without_retained_exits"]+" certified DYS successes and "+caps["Certified-AA"]["without_retained_exits"]+" certified DYS + AA successes out of 25.",
    "The [trial audit](local_verification.txt) verifies the GPU results independently on CPU. See [all exits](status.csv), [every start](by_start.csv), [individual trials beyond 2,000](beyond_2000_trials.csv), [paired timings on shared successes](paired_times.csv) and the [LaTeX table](table4.tex).",
    "## Experimental conditions",
    "The 15 s budget includes solver setup, accepted and failed attempts, transfers, synchronization, and common checks. The timer excludes compilation, warm-up, writing final frames and independent CPU verification. A noninterruptible operation can finish late. Raw elapsed times remain unchanged.",
    "We kept the 2,048-round limit inside each tangent DYS solve, the placement of feasibility and stationarity checks at the start, every 25 outer attempts and at exit, and the original plateau and solver-stop rules. Order rotates over starts and reverses for the second repetition. The three targets are stationarity at most 0.001, orthogonality error at most 1e-9, and energy at most 1.05 times the best reference energy on that grid.",
    f"[Colab notebook]({COLAB}) · [Notebook file](../Table%204%20-%20Equal%2015%20seconds.ipynb) · [Raw downloaded evidence](../table4_equal_15s.zip)"
    ]
    (a/"Table 4.md").write_text("\n\n".join(summary)+"\n",encoding="utf8")

if __name__=="__main__":
    create()

