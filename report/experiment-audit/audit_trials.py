"""Audit Tables 1–4 from the saved outputs, including an independent endpoint test.
Run python audit_trials.py inside experiment-audit/ under the report directory.
Uses NumPy, pandas and SciPy. The original experiment files are read only.
"""
import os
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import pandas as pd
from scipy.optimize import root

out=Path(__file__).resolve().parent
d=next(p/'demos' for p in out.parents if (p/'demos/compressed_modes_cuda').exists())
m=d/'compressed_modes_cuda/inexact'
ot=d/'transport_cuda'
a=pd.read_csv(m/'results/trials.csv')
b=pd.read_csv(m/'window/results/trials.csv')

def starts(df):
    assert not df.duplicated(['n','seed','repeat','method']).any()
    assert (df.groupby(['n','seed','method']).size()==2).all()
    return df.assign(hit=df.status=='pass').groupby(['n','seed','method']).agg(
        both=('hit','all'),seconds=('seconds','max'),cap=('inner_cap_hits','max')).reset_index()

s=starts(a)
count=[]
for name,g in s.groupby('method',sort=True):
    fresh=g.seed.isin([44,55])
    uncapped=g.cap.fillna(0)==0
    values={f'by_{t:g}s':int((g.both & (g.seconds<=t)).sum()) for t in [1,1.5,2,5,10,15]}
    count.append(dict(method=name,**values,passes=g.both.sum(),
                      passes_without_inner_cap=(g.both & uncapped).sum(),
                      fresh_passes=(g.both & fresh).sum(),
                      fresh_without_inner_cap=(g.both & fresh & uncapped).sum()))
pd.DataFrame(count).to_csv(out/'attainment.csv',index=False)
a.groupby(['method','status']).seconds.agg(['size','min','median','max']).to_csv(out/'exit_times.csv')

def ratios(df,left,right):
    keep=starts(df)
    keep=keep[keep.both & keep.method.isin([left,right])].groupby(['n','seed']).size()
    keep=keep[keep==2].index
    df=df[df.method.isin([left,right])].set_index(['n','seed','repeat','method'])
    x=df.xs(left,level='method')
    y=df.xs(right,level='method')
    q=(x[['seconds','inner_rounds']]/y[['seconds','inner_rounds']]).groupby(['n','seed']).median()
    return q.loc[keep].reset_index()

c=ratios(a,'Certified','Certified-AA')
c.to_csv(out/'plain_over_aa.csv',index=False)
e=ratios(b,'Certified-AA48','Certified-AA512')
e.to_csv(out/'short_over_long.csv',index=False)
print('Plain/AA ratios across shared starts',c.groupby('n').seconds.agg(['size','min','median','max']))
print('Pooled median',c[['seconds','inner_rounds']].median().to_dict())
print('Mixing 48/512', e[['seconds','inner_rounds']].median().to_dict())

def endpoint(path,n,p,mu):
    # Reconstruct the velocity W=L*D by solving the ten tangent equations
    # for a symmetric multiplier. Do not import the original verifier.
    x=np.fromfile(path,dtype='<f8').reshape((n,p),order='F')
    grad=(n/50.)**2*(2*x-np.roll(x,1,axis=0)-np.roll(x,-1,axis=0))
    L=4*(n/50.)**2
    i,j=np.triu_indices(p)
    def velocity(v):
        multiplier=np.zeros((p,p))
        multiplier[i,j]=multiplier[j,i]=v
        z=L*x-grad-x@multiplier
        return np.sign(z)*np.maximum(abs(z)-mu,0.)-L*x
    def constraint(v):
        t=x.T@velocity(v)
        return (t+t.T)[i,j]
    r=root(constraint,np.zeros(len(i)),method='lm',options={'ftol':1e-13,'xtol':1e-13,'gtol':1e-13})
    assert max(abs(constraint(r.x)))<1e-9, r
    energy=(x*grad).sum()/2+mu*abs(x).sum()
    feas=np.linalg.norm(x.T@x-np.eye(p))/np.sqrt(p)
    return energy,feas,np.linalg.norm(velocity(r.x))/np.sqrt(p),max(abs(constraint(r.x)))

rows=[]
for experiment,table,directory in [('main',a,m),('window',b,m/'window')]:
    for row in table[(table.n==2048) & (table.status=='pass') & table.method.str.startswith('Certified')].itertuples():
        file=directory/'results/frames'/f'{row.n}_{row.seed}_{row.repeat}_{row.method}.bin'
        energy,feas,stat,defect=endpoint(file,row.n,row.p,row.mu)
        assert energy<=row.energy_target and feas<=row.feasibility_target and stat<=row.stationarity_target
        assert abs(stat-row.stationarity)<1e-7 and abs(energy-row.objective)<1e-10
        accepted=row.polar_calls-row.backtracks
        assert accepted==row.iterations-row.inner_cap_hits
        rows.append(dict(experiment=experiment,method=row.method,seed=row.seed,repeat=row.repeat,
                         attempts=row.iterations,accepted=accepted,failed_cap=row.inner_cap_hits,
                         stationarity=stat,logged_stationarity=row.stationarity,tangency_error=defect,
                         energy=energy,energy_target=row.energy_target,feasibility=feas))
pd.DataFrame(rows).to_csv(out/'checked_frames.csv',index=False)

graph=pd.read_csv(ot/'graph_cuda_results/certified_comparison.csv')
graph['check_fraction_approx']=graph.median_certificate_seconds/graph.seconds_to_target
graph[['m','n','lam','method','seconds_to_target','median_solver_seconds',
       'median_certificate_seconds','check_fraction_approx']].to_csv(out/'graph_breakdown.csv',index=False)
quad=pd.read_csv(ot/'matched_cuda_summary.csv')
quad['gamma_mu']=np.minimum(1.,2*quad.mu/(quad.m+quad.n))
quad['ms_per_update_incl_setup']=1e3*quad.seconds_at_budget/quad.actual_iterations
quad[['m','n','method','budget','met_target','actual_iterations','seconds_at_budget',
      'ms_per_update_incl_setup','gamma_mu']].to_csv(out/'quadratic_breakdown.csv',index=False)
scan=pd.read_csv(ot/'matched_cuda_budget_scan.csv')
print(scan[(scan.bins==32) & scan.method.str.contains('QDROT') & (scan.budget>=16384)]
      [['budget','gap','row_l1','col_l1']])
tv=pd.concat([pd.read_csv(d/'anderson_tv'/file) for file in ['benchmark_1024.csv','benchmark_1024_strict.csv']])
tv.groupby(['seed','tolerance','method']).seconds.agg(['size','min','median','max']).to_csv(out/'tv_spread.csv')
risk=pd.read_csv(d/'anderson_risk/results.csv')
print(risk[risk.method=='AA-DYS'].groupby(['seed','tolerance']).rejected.agg(['min','max']))

def verify_full_rank():
    # Each column with exactly one remaining row forces that coefficient
    # in any dependence of remaining rows to vanish. All pivots are nonzero.
    import sys
    sys.path.insert(0,str(d/'anderson_risk'))
    from problem import make_problem
    results=[]
    for seed in (11,22,33):
        B=make_problem(assets=256,baskets=8192,seed=seed)._off
        B.eliminate_zeros()
        active=np.arange(B.shape[0])
        rounds=0
        while active.size:
            sub=B[active].tocsc()
            cols=np.flatnonzero(np.diff(sub.indptr)==1)
            assert len(cols)>0
            pivot_rows=np.unique(sub.indices[sub.indptr[cols]])
            active=np.delete(active,pivot_rows)
            rounds+=1
        results.append(dict(seed=seed,rows=B.shape[0],rank=B.shape[0]-active.size,rounds=rounds))
    pd.DataFrame(results).to_csv(out/'row_rank.csv',index=False)
verify_full_rank()


