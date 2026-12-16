"""Independent audit of graph_color_cuda_results.zip; run beside graph_model.py."""
import argparse
import csv
from functools import lru_cache
from io import BytesIO, StringIO
from pathlib import Path
import statistics
import sys
import zipfile

import numpy as np
from scipy.optimize import linprog
from scipy import sparse

from graph_model import make_problem


def truth(row, key):
    assert row[key] in ("True", "False"), row
    return row[key] == "True"


def close(left, right, *, atol=2e-12, rtol=2e-11):
    assert np.isclose(float(left), float(right), atol=atol, rtol=rtol), (left, right)


class Source:
    def __init__(self, path):
        self.path = path
        self.zip = None if path.is_dir() else zipfile.ZipFile(path)

    def read(self, name):
        return self.zip.read(name) if self.zip else (self.path / name).read_bytes()

    def csv(self, name):
        return list(csv.DictReader(StringIO(self.read(name).decode("utf-8-sig"))))


def key(row):
    return int(row["m"]), int(row["n"]), float(row["lam"]), row["method"]


def trial_key(row):
    return key(row) + (int(row["repeat"]),)


@lru_cache(None)
def equations(m,n):
    rows = sparse.kron(sparse.eye(m), np.ones((1,n)), format="csr")
    cols = sparse.kron(np.ones((1,m)), sparse.eye(n), format="csr")
    return sparse.vstack((rows, cols[:-1]), format="csr")


def independently_certify(P, data, mu, lam, delta):
    C,a,b,S,Y,i,j,w=data
    assert P.min() >= -2e-14
    assert max(abs(P.sum(axis=1)-a).sum(),abs(P.sum(axis=0)-b).sum()) < 2e-12
    d=(P@Y)/a[:,None]-S
    t=d[i]-d[j]
    scale=np.sqrt(delta**2+(t*t).sum(axis=1))
    roughness=float(w@(scale-delta))
    base=float((C*P).sum()+0.5*mu*(P*P).sum())
    # Build incidence matrix explicitly; the benchmark uses indexed divergence.
    E=len(w)
    incidence=sparse.coo_matrix((np.r_[np.ones(E),-np.ones(E)],
                                 (np.tile(np.arange(E),2),np.r_[i,j])),shape=(E,len(a))).tocsr()
    gradient=C+mu*P+lam*((incidence.T@((w/scale)[:,None]*t))/a[:,None])@Y.T
    A=equations(*P.shape)
    rhs=np.r_[a,b[:-1]]
    lp=linprog(gradient.ravel(), A_eq=A,b_eq=rhs,bounds=(0,None),method="highs")
    assert lp.success, lp.message
    v=lp.eqlin.marginals
    shift=max(0., (A.T@v-gradient.ravel()).max())
    fw_gap=(P*gradient).sum()-rhs@v+shift*a.sum()
    return base, roughness, fw_gap


def audit(path, sizes=((16,12),(64,48),(128,96),(256,192)), repeats=4):
    source=Source(path)
    summaries=source.csv("graph_summary.csv")
    trials=source.csv("graph_trials.csv")
    checkpoints=source.csv("graph_checkpoints.csv")
    wanted={(m,n,weight,method) for m,n in sizes for weight in (0.,.1) for method in ("dys","fw")}
    results={key(row):row for row in summaries}
    assert set(results)==wanted and len(results)==len(summaries)
    by_trial={trial_key(row):row for row in trials}
    assert len(by_trial)==len(trials)==len(wanted)*repeats
    assert {k4 for k4 in by_trial}=={k4+(rep,) for k4 in wanted for rep in range(1,repeats+1)}
    checked={}
    for c in checkpoints:
        checked.setdefault(trial_key(c),[]).append(c)
    assert set(checked)==set(by_trial)
    for k4,summary in results.items():
        group=[by_trial[k4+(r,)] for r in range(1,repeats+1)]
        assert int(summary["n_repeats"])==int(summary["planned_repeats"])==repeats
        assert truth(summary,"complete")
        hits=[]
        for tr in group:
            rep=int(tr["repeat"]); cap=int(tr["cap"]); last=int(tr["steps"])
            hits.append(truth(tr,"met_target"))
            assert int(tr["position"])==1+int((tr["method"]=="fw")==(rep % 2==1))
            trace=checked[trial_key(tr)]
            expected=[]; power=1
            while power<last:
                expected.append(power); power*=2
            expected.append(last)
            assert expected==[int(r["steps"]) for r in trace]
            assert last<=cap and (last==cap or last==power)
            elapsed=0
            for j,c in enumerate(trace,1):
                assert float(c["seconds"])>=elapsed
                elapsed=float(c["seconds"])
                assert 0 <= float(c["solver_seconds"])+float(c["certificate_seconds"]) <= elapsed+1e-6
                assert int(c["certificate_oracles"])==j
                assert int(c["fw_update_oracles"])==(int(c["steps"]) if k4[-1]=="fw" else 0)
                gap,row,col,neg=map(float,[c["gap"],c["row_l1"],c["col_l1"],c["negative_mass"]])
                assert gap >= 0 and min(row,col,neg)>=0
                close(float(c["primal"])-float(c["lower_bound"]),gap)
                hit=(gap<=float(c["gap_tol"]) and max(row,col)<=float(c["marginal_tol"])
                     and neg<=float(c["negative_tol"]))
                assert truth(c,"met_target")==hit
                if j<len(trace): assert not hit
            for field in ("gap","primal","lower_bound","seconds","solver_seconds","certificate_seconds"):
                close(tr[field],trace[-1][field])
            assert hits[-1]==truth(trace[-1],"met_target")
            if not hits[-1]: assert last==cap
            def merit(c):
                violation=max(float(c["row_l1"])/float(c["marginal_tol"]),
                              float(c["col_l1"])/float(c["marginal_tol"]),
                              float(c["negative_mass"])/float(c["negative_tol"]))
                return violation>1, violation if violation>1 else 0, float(c["gap"])
            best=min(trace,key=merit)
            assert int(tr["best_steps"])==int(best["steps"])
            close(tr["best_gap"],best["gap"])
        assert truth(summary,"all_met")==all(hits)
        for output,input_key in (("seconds_at_checkpoint","seconds"),("median_solver_seconds","solver_seconds"),
                                 ("median_certificate_seconds","certificate_seconds"),("median_primal","primal"),
                                 ("median_roughness","roughness")):
            close(summary[output],statistics.median(float(r[input_key]) for r in group))
        if all(hits): close(summary["seconds_to_target"],summary["seconds_at_checkpoint"])
        else: assert not summary["seconds_to_target"]
        for o,n in (("worst_gap","gap"),("worst_row_l1","row_l1"),("worst_col_l1","col_l1")):
            close(summary[o],max(float(r[n]) for r in group))
    print(f"Audited {len(summaries)} summaries, {len(trials)} timed runs and {len(checkpoints)} certificates")
    for m,n in sizes:
        data=make_problem(m,n,k=3)
        saved={}
        for lam in (0.,.1):
            pts=[r for r in checkpoints if key(r)[:3]==(m,n,lam)]
            assert max(float(c["lower_bound"]) for c in pts)<=min(float(c["primal"]) for c in pts)+2e-11
            for method in ("dys","fw"):
                s=results[m,n,lam,method]
                r=by_trial[m,n,lam,method,1]
                with np.load(BytesIO(source.read(f"graph_plan_m{m}_n{n}_lam{lam:g}_{method}.npz"))) as npz:
                    P,raw=npz["plan"],npz["raw_plan"]
                    assert P.shape==raw.shape==(m,n)
                    assert int(npz["steps"])==int(r["best_steps"])
                    assert int(npz["terminal_steps"])==int(r["steps"])
                    close(npz["gap"],r["best_gap"])
                    close(float(abs(raw.sum(1)-data[1]).sum()), r["best_row_l1"])
                    close(float(abs(raw.sum(0)-data[2]).sum()), r["best_col_l1"])
                    base,rough,gap=independently_certify(P,data,float(r["mu"]),lam,float(r["delta"]))
                    close(base+lam*rough,r["best_primal"],atol=1e-9)
                    close(rough,r["best_roughness"],atol=1e-9)
                    close(gap,npz["gap"],atol=1e-7,rtol=1e-6)
                    saved[lam,method]=(base,rough,P)
                print(f"{m}x{n} lambda {lam:g} {method:3s} {s['steps_max']:>6} "
                      f"{float(s['seconds_at_checkpoint']):8.4f} s, pass {s['all_met']}, "
                      f"gap {float(s['worst_gap']):.3g}, solver {float(s['median_solver_seconds']):.4f}s, "
                      f"cert {float(s['median_certificate_seconds']):.4f}s")
        for method in ("dys","fw"):
            q0,r0,P0=saved[0.,method]; q1,r1,P1=saved[.1,method]
            print(f"  {method} independently checked roughness: {r0:.6g} -> {r1:.6g} "
                  f"({100*(1-r1/r0):.2f}% lower); L1 plan change {abs(P1-P0).sum():.6g}; "
                  f"regularized objective improvement {(q0+.1*r0)-(q1+.1*r1):.6g}")
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("--sizes",default="16x12,64x48,128x96,256x192")
    p.add_argument("--repeats",type=int,default=4)
    args=p.parse_args()
    audit(args.path, [tuple(map(int,s.split("x"))) for s in args.sizes.split(",")], args.repeats)
