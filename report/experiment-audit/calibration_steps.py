"""Step-size sensitivity for Table 1. Run with Python 3, NumPy and SciPy.
Place this folder beside demos/ or inside report/ in the report package.
All timed solves call the existing solver. Outputs go beside this script.
"""
from pathlib import Path
import csv, os, platform, sys
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS',
            'OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
out = Path(__file__).resolve().parent
src = next(p/'demos'/'anderson_risk' for p in out.parents
           if (p/'demos/anderson_risk/problem.py').exists())
sys.path.insert(0,str(src))
import numpy as np
import scipy
from scipy.sparse.linalg import eigsh, lsqr
from solver import solve
from problem import make_problem

def save(name, rows):
    with (out/name).open('w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def run():
    obs, norms = [], []
    for si,seed in enumerate((11,22,33)):
        p=make_problem(assets=256,baskets=8192,seed=seed)
        B=p._off
        gram=B@B.T
        start=np.random.default_rng(574).normal(size=B.shape[0])
        # B uses isometric off-diagonal coordinates. The pseudo-Huber
        # curvature is between 0 and 1 and equals 1 for zero error.
        e,v=eigsh(gram,k=1,which='LA',tol=1e-13,v0=start)
        lo=eigsh(gram,k=1,which='SA',tol=1e-11,v0=start,return_eigenvectors=False)[0]
        z=lsqr(B,p.quotes-1,atol=1e-14,btol=1e-14)[0]
        fit=max(abs(B@z-(p.quotes-1)))
        res=np.linalg.norm(gram@v[:,0]-e[0]*v[:,0])
        assert lo>0 and fit<1e-9 and res<1e-9
        old=p.lipschitz
        spectral=p.mu+e[0]
        norms.append(dict(seed=seed,original=old,spectral=spectral,ratio=old/spectral,
                         gamma_original=1.6/old,gamma_spectral=1.6/spectral,
                         effective_factor=1.6*spectral/old,minimum_eigenvalue_BBt=lo,
                         eigen_residual=res,max_unconstrained_fit_error=fit))
        save('norms.csv',norms)
        print(norms[-1], flush=True)
        settings=dict(tolerances=(1e-3,1e-4),max_maps=1000)
        bounds={'original':old, 'spectral':spectral}
        def trial(label,mem,budget):
            p.lipschitz=bounds[label]
            p.step_size=1.6/p.lipschitz
            return solve(p,memory=mem,**{**settings,'max_maps':budget})
        for label in bounds:
            for mem in (0,3):
                trial(label,mem,4)
        # Balance all four configurations by position in each block of four.
        conditions=[('original',0),('original',3),('spectral',0),('spectral',3)]
        for rep in range(4):
            order=([0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1])[(rep+si)%4]
            for index,c in enumerate(order):
                label,mem=conditions[c]
                result=trial(label,mem,1000)
                for target in settings['tolerances']:
                    cp=result.checkpoints[target]
                    obs.append(dict(seed=seed,bound=label,gamma=p.step_size,
                              method='AA-DYS' if mem else 'DYS',repeat=rep+1,position=index+1,
                              tolerance=target,passed=cp.passed,maps=cp.maps,
                              accepted=cp.accepted,rejected=cp.rejected,seconds=cp.seconds,
                              relative_residual=cp.relative_residual,absolute_residual=cp.absolute_residual,
                              **p.certificate(cp.step),numpy=np.__version__,scipy=scipy.__version__,
                              python=platform.python_version(),cpu=os.environ.get('PROCESSOR_IDENTIFIER','')))
            save('timings.csv',obs)
            print('seed',seed,'repeat',rep+1,'done',flush=True)
    stats=[]
    for seed in (11,22,33):
        for tol in (1e-3,1e-4):
            for label in bounds:
                block=[r for r in obs if r['seed']==seed and r['tolerance']==tol and r['bound']==label]
                row=dict(seed=seed,tolerance=tol,bound=label,all_pass=all(r['passed'] for r in block))
                for method,key in [('DYS','plain'),('AA-DYS','aa')]:
                    group=[r for r in block if r['method']==method]
                    assert len(group)==4
                    seconds=[r['seconds'] for r in group]
                    row[key+'_maps']=np.median([r['maps'] for r in group])
                    row[key+'_seconds']=np.median(seconds)
                    row[key+'_min']=min(seconds)
                    row[key+'_max']=max(seconds)
                    row[key+'_worst_relative_gap']=max(r['relative_gap'] for r in group)
                row['skipped_aa']=group[0]['rejected']
                row['speedup']=row['plain_seconds']/row['aa_seconds']
                stats.append(row)
    save('comparison.csv',stats)

if __name__=='__main__':
    run()
