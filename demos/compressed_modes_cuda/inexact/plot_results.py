"""Plot all starts using a common wall budget and count both timing repetitions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import pandas as pd
import numpy as np
from summarize import DATA, OUT, METHODS, SIZES, starts_frame

LABEL = ["5% residual", "5% residual + AA", "Certified DYS", "Certified DYS + AA", "ManPG-Ada", "SOC"]
COLOR = ["#b66532", "#a1371b", "#16897f", "#074d44", "#777697", "#304d7a"]
STYLE = ["--", "-", "--", "-", ":", "-."]


def plot():
    OUT.mkdir(exist_ok=True)
    trials = pd.read_csv(DATA / "trials.csv")
    a = starts_frame(trials)
    assert len(a)==150 and len(trials)==300
    a = a.merge(trials.groupby(["n","seed","method"]).seconds.max().reset_index(name="worst_time"))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlepad":14,
                         "axes.labelcolor":"#405268","xtick.color":"#405268",
                         "ytick.color":"#405268","text.color":"#172d47","pdf.fonttype":42})
    fig = plt.figure(figsize=(11.2,4.6),facecolor="white")
    grid = fig.add_gridspec(1,2,width_ratios=[1.10,1],wspace=.30,left=.064,right=.985,bottom=.245,top=.80)
    ax=fig.add_subplot(grid[0])
    bx=fig.add_subplot(grid[1])
    cmap=LinearSegmentedColormap.from_list("hits",["#eff3f7","#aad5ce","#12665f"])
    hits = a.groupby(["method","n"]).solved.sum().unstack()[SIZES].loc[METHODS]
    ax.set_xlim(-3.47,5.45)
    ax.set_ylim(5.65,-.65)
    ax.set_axis_off()
    for j, n in enumerate(SIZES):
        ax.text(j,-.95,f"{n:,}",ha="center",va="center",fontsize=10,color="#405268")
    ax.text(5,-.95,"Total",ha="center",va="center",fontsize=10,color="#405268")
    for i,method in enumerate(METHODS):
        ax.text(-3.45,i,LABEL[i],ha="left",va="center",fontsize=10.2,
                color=COLOR[i],fontweight="bold" if i==3 else "normal")
        for j,value in enumerate(hits.loc[method]):
            ax.add_patch(plt.Rectangle((j-.474,i-.455),.948,.91,facecolor=cmap(float(value)/5),edgecolor="none"))
            ax.text(j,i,str(value),ha="center",va="center",color="white" if value>=4 else "#173449",
                    fontsize=11,fontweight="bold")
        ax.text(5,i,str(hits.loc[method].sum()),ha="center",va="center",color=COLOR[i],fontsize=11,fontweight="bold")
    ax.text(0,1.18,"Starts solved by grid size",transform=ax.transAxes,fontsize=13,weight="bold")
    bx.text(0,1.18,"Starts solved within each time budget",transform=bx.transAxes,fontsize=13,weight="bold")
    lower = min(.05, a[a.solved].worst_time.min()*.85)
    upper=max(15.0,a[a.solved].worst_time.max())
    profile=[]
    for i, method in enumerate(METHODS):
        times=np.sort(a.loc[a.solved&a.method.eq(method),"worst_time"].values)
        bx.step([lower,*times,upper],[0,*range(1,len(times)+1),len(times)],where="post",
                color=COLOR[i],lw=2.3 if i==3 else 1.75,linestyle=STYLE[i],label=LABEL[i])
        for t in (.1,.25,.5,1,2,5,10,15):
            profile.append(dict(method=method,seconds=t,both_repeats=int((times<=t).sum())))
    pd.DataFrame(profile).to_csv(OUT/"time_budget.csv",index=False)
    bx.set_xscale("log")
    bx.set_xlim(lower,upper*1.05)
    bx.set_xticks([.05,.1,.25,.5,1,2,5,10,15])
    bx.xaxis.set_major_formatter(FuncFormatter(lambda t,pos:f"{t:g}"))
    bx.minorticks_off()
    bx.set_ylim(-.4,25.4)
    bx.set_yticks(range(0,26,5))
    bx.set_xlabel("Elapsed seconds per run (log scale)",labelpad=7)
    bx.grid(axis="y",color="#dee7eb",lw=.9)
    bx.spines[["top","right","left","bottom"]].set_visible(False)
    bx.tick_params(length=0,pad=5,labelsize=9)
    bx.legend(loc="lower center",bbox_to_anchor=(.5,1.005),ncol=3,frameon=False,fontsize=8.35,
              handlelength=2.0,columnspacing=1.3,handletextpad=.6,borderaxespad=0)
    fig.text(.065,.058,"Five starts per grid. Both runs must meet the energy, stationarity and orthogonality targets. AA denotes Anderson acceleration.",
             color="#405268",fontsize=9.7)
    for ext in ["png","pdf"]:
        fig.savefig(OUT/("attainment."+ext),dpi=170,facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    plot()
