"""Plot target attainment and paired cost from trials.csv; requires Matplotlib."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from summarize import ARMS, index


SIZES = (64, 128, 256, 512, 2048)
SEEDS = (11, 22, 33)
REPEATS = (1, 2)
ARM_LABELS = ("Tangent DYS", "Tangent Anderson–DYS", "ManPG-Ada", "SOC")
COLORS = ("#EAECED", "#F6D88F", "#236C67")
TIME, WORK = "#12639A", "#BF5A17"


def reduce_trials(lookup):
    hits, pairs = {}, []
    for n in SIZES:
        for seed in SEEDS:
            for method in ARMS:
                rows = [lookup.get((n, seed, r, method)) for r in REPEATS]
                hits[n, seed, method] = (sum(row is not None for row in rows),
                                         sum(row is not None and row["status"] == "pass" for row in rows))
            paired = []
            for r in REPEATS:
                a, b = [lookup.get((n, seed, r, m)) for m in ARMS[:2]]
                if a and b and a["status"] == b["status"] == "pass":
                    paired.append((a, b))
            if paired:
                factors = []
                for key in ("seconds", "inner_rounds"):
                    values = [(float(a[key]), float(b[key])) for a,b in paired]
                    if all(math.isfinite(x) and x > 0 for pair in values for x in pair):
                        factors.append(median(a/b for a,b in values))
                    else:
                        factors.append(None)
                pairs.append((n, seed, len(paired), *factors))
    return hits, pairs


def plot(directory, stem):
    with (directory / "trials.csv").open(encoding="utf-8-sig", newline="") as stream:
        lookup = index(list(csv.DictReader(stream)))
    permitted = {(n,s,r,m) for n in SIZES for s in SEEDS for r in REPEATS for m in ARMS}
    if not set(lookup) <= permitted:
        raise ValueError("Unexpected grid, seed, repeat or method in trials.csv")
    hits, pairs = reduce_trials(lookup)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "pdf.fonttype": 42,
                         "axes.labelcolor": "#263747", "xtick.color": "#364956", "ytick.color": "#364956"})
    fig, (a,b) = plt.subplots(1, 2, figsize=(12, max(4.4, 2.05+0.27*len(pairs))),
                             gridspec_kw={"width_ratios":[1.4, 1]})
    fig.subplots_adjust(left=.14, right=.975, top=.77, bottom=.25, wspace=.34)
    for ax,title,subtitle in [
            (a,"A   Shared target by starting frame","Numbers show how many of the two timing repeats passed."),
            (b,"B   Cost on paired passes","Each row pairs the same grid, seed and timing repeat.")]:
        ax.text(0,1.26,title,transform=ax.transAxes,fontsize=13,weight="bold",color="#172A38")
        ax.text(0,1.12,subtitle,transform=ax.transAxes,fontsize=9,color="#445561")
    for i,method in enumerate(ARMS):
        for j,n in enumerate(SIZES):
            for k,seed in enumerate(SEEDS):
                x = j*3+k
                observed, passed = hits[n,seed,method]
                text = str(passed) if observed == len(REPEATS) else f"{passed}/{observed}"
                fill = COLORS[passed] if observed == len(REPEATS) else "white"
                a.add_patch(Rectangle((x-.47,i-.46),.94,.92,facecolor=fill,
                                      edgecolor="#AFB5BA" if observed < len(REPEATS) else "none",
                                      linewidth=.6, hatch="//" if observed < len(REPEATS) else None))
                a.text(x,i,text,ha="center",va="center",fontsize=9.2,
                       color="white" if observed == 2 and passed==2 else "#172A38")
    a.set(xlim=(-.52,14.52),ylim=(3.55,-.55),yticks=range(4),yticklabels=ARM_LABELS,
          xticks=range(15),xticklabels=SEEDS*len(SIZES),xlabel="Starting seed")
    a.tick_params(axis="both",length=0,pad=4)
    a.tick_params(axis="x",labelsize=8)
    for i,n in enumerate(SIZES):
        a.text((i*3+1+.5)/15,1.015,str(n),transform=a.transAxes,ha="center",fontsize=9.4,weight="bold")
    for i in range(1,len(SIZES)):
        a.axvline(i*3-.5,color="#9BA6AB",lw=.75)
    for spine in a.spines.values():
        spine.set_visible(False)
    for name in ("top", "right", "left"):
        b.spines[name].set_visible(False)
    b.spines["bottom"].set_color("#83909B")
    b.tick_params(axis="y",length=0)
    b.grid(axis="x",color="#E4E8EC",lw=.65)
    b.axvline(1,ls="--",lw=1.15,color="#52616D")
    b.set_xscale("log",base=2)
    vals=[v for row in pairs for v in row[3:] if v is not None]
    low=min([-1]+[math.floor(math.log2(v)) for v in vals])
    high=max([1]+[math.ceil(math.log2(v)) for v in vals])
    tick_step=max(1,math.ceil((high-low)/6))
    powers=sorted({0, *range(low,high+1,tick_step)})
    b.set_xticks([2.**p for p in powers], [f"{2.**p:g}×" for p in powers])
    b.set(xlim=(2.**(low-.13),2.**(high+.13)),xlabel="Plain DYS / Anderson–DYS")
    labels=[]
    for i,(n,seed,count,seconds,work) in enumerate(pairs):
        labels.append(f"{n} / {seed}" + (" *" if count<2 else ""))
        for factor,offset,color,marker in ((seconds,-.14,TIME,"o"),(work,.14,WORK,"D")):
            if factor is not None:
                b.plot([1,factor],[i+offset]*2,color=color,alpha=.45,lw=1.05)
                b.scatter(factor,i+offset,marker=marker,s=31,color=color,zorder=3)
    b.set_yticks(range(len(pairs)),labels)
    b.set_ylim(max(len(pairs)-.45,.5),-.55)
    if not pairs:
        b.text(.5,.48,"No shared passing repeat",ha="center",transform=b.transAxes,
               color="#445561",bbox={"facecolor":"white","edgecolor":"none"})
    b.legend(handles=[Line2D([],[],color=TIME,marker="o",lw=0,label="Elapsed time"),
                      Line2D([],[],color=WORK,marker="D",lw=0,label="Inner rounds")],
             ncol=2,loc="upper center",bbox_to_anchor=(.5,-.18),frameon=False,columnspacing=1.2)
    left_note="Column groups show grid size. All exits contribute to panel A."
    if any(k!=2 for k,_ in hits.values()):
        left_note+=" Hatching gives passes / recorded repeats for incomplete pairs."
    right_note="Ratios above 1 favor Anderson. Each start uses the median of its paired ratios."
    if any(row[2]==1 for row in pairs):
        right_note+="  * One matched repeat."
    if any(row[3] is None or row[4] is None for row in pairs):
        right_note+=" Missing marks indicate undefined ratios."
    fig.text(.04,.079,left_note,ha="left",color="#445561",fontsize=8.4)
    fig.text(.04,.032,right_note,ha="left",color="#445561",fontsize=8.4)
    stem.parent.mkdir(parents=True,exist_ok=True)
    for extension in (".png",".pdf"):
        out=stem.with_suffix(extension)
        fig.savefig(out,dpi=180,facecolor="white",metadata={"Title":"Riemannian compressed modes on CUDA"})
        print(out)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("--output",type=Path,help="Output filename stem for PNG and PDF")
    args=parser.parse_args()
    plot(args.results,args.output or args.results/"riemannian_comparison")
