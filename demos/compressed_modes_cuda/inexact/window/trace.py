"""Trace the second and third tangent problems on each of the three original fine grids."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from curvature_path import np, aa_path, hamiltonian, project, objective, armijo, MU, N, P, CAP, SAVED
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def trace(x,window):
    hx=hamiltonian(x)
    for k,v,s in aa_path(x,window):
        y=x+v
        delta=np.sum(2*hx*v)+MU*(np.abs(y).sum()-np.abs(x).sum())
        drop=-delta-np.sum(v*(hamiltonian(v)+.5*v))
        defect=np.sum(np.abs(y)*(MU-np.sign(y)*s))
        q=project(x,2*hamiltonian(y)+v+s)
        error=defect+.5*np.sum(q*q)
        fraction=drop/(drop+error) if drop>0 else 0.
        accepted=bool(drop>0 and error<=drop and delta<0)
        log=dict(window=window,round=k,drop=drop,error=error,defect=defect,
                 guaranteed_fraction=fraction,accepted=accepted)
        yield log,v,delta
        if accepted:
            break

def compute():
    records=[]
    for seed in (11,22,33):
        x=np.fromfile(SAVED/"starts"/f"{N}_{seed}.bin",dtype="<f8").reshape((N,P),order="F")
        first,v,delta=list(trace(x,48))[-1]
        assert first["accepted"] and first["round"]==24
        x,energy,back=armijo(x,objective(x),v,delta)
        assert x is not None and np.linalg.norm(x.T@x-np.eye(P))<1e-10
        for model in (2,3):
            for window in (0,48,512):
                for row,v,delta in trace(x,window):
                    records.append(dict(n=N,seed=seed,model=model,initial_energy=energy,**row))
                print(seed,model,window,row["round"],row["accepted"],round(row["guaranteed_fraction"],3))
            # Both accelerated paths have accepted before their first possible
            # difference on model 2. Use their common frame for model 3.
            if model==2:
                assert row["accepted"] and row["round"]<=48
                x,energy,back=armijo(x,energy,v,delta)
                assert x is not None
    df=pd.DataFrame(records)
    for key,block in df.groupby(["model","seed"]):
        short=block[(block.window==48)&(block["round"]<=48)]
        long=block[(block.window==512)&(block["round"]<=48)]
        assert np.array_equal(short.guaranteed_fraction.to_numpy(),long.guaranteed_fraction.to_numpy())
    df.to_csv(ROOT/"trace.csv",index=False)
    return df

def plot(df):
    colors=["#566881","#b95524","#087567"]
    labels=["Plain DYS","AA through round 48","AA through round 512"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlepad":9,
                         "axes.labelcolor":"#405268","xtick.color":"#405268",
                         "ytick.color":"#405268","text.color":"#172d47","pdf.fonttype":42})
    fig,axes=plt.subplots(2,3,figsize=(11.5,5.4),sharex=True,sharey=True)
    fig.subplots_adjust(left=.072,right=.98,top=.82,bottom=.17,wspace=.14,hspace=.25)
    for ax,((model,seed),block) in zip(axes.ravel(),df.groupby(["model","seed"])):
        ax.axhline(.5,color="#738397",lw=1,ls="--")
        ax.axvline(48,color="#b95524",alpha=.45,lw=1,ls=":")
        for j,(window,t) in enumerate(block.groupby("window")):
            ax.plot(t["round"],t.guaranteed_fraction,color=colors[j],lw=2.0 if j!=1 else 2.7,
                    label=labels[j],ls="-" if j!=1 else "--")
            last=t.iloc[-1]
            ax.scatter(last["round"],last.guaranteed_fraction,s=33,edgecolor=colors[j],
                       facecolor=colors[j] if last.accepted else "white",zorder=4)
        if model==2: ax.set_title(f"Seed {seed}",fontweight="bold",fontsize=11)
        ax.set_xscale("log")
        ax.set_xlim(1,2550)
        ax.set_ylim(-.015,max(.65,df.guaranteed_fraction.max()+.06))
        ax.set_xticks([1,8,48,256,2048],["1","8","48","256","2,048"])
        ax.set_yticks([0,.25,.50],["0%","25%","50%"])
        ax.minorticks_off()
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_color("#ccd6df")
        ax.tick_params(length=0,pad=6)
        ax.grid(axis="y",alpha=.13)
    axes[0,0].set_ylabel("Model 2",labelpad=7,weight="bold")
    axes[1,0].set_ylabel("Model 3",labelpad=7,weight="bold")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.995),
               frameon=False,ncol=3,handlelength=3)
    fig.text(.53,.066,"Inner DYS evaluations on the same tangent problem (log scale)",ha="center",fontsize=10.5)
    fig.text(.53,.021,"Curves show the guaranteed fraction of the best model decrease. The two AA curves coincide through round 48. Acceptance requires 50%.",ha="center",fontsize=9,color="#52657b")
    for ext in ("png","pdf"):
        fig.savefig(ROOT/f"trace.{ext}",dpi=140)
    plt.close(fig)

if __name__=="__main__":
    plot(compute())
