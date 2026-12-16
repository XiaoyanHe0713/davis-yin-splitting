"""Check the saved Table 3 data. Portable version of the graph export audit."""
from pathlib import Path
import io, json, tempfile, zipfile
import numpy as np
import pandas as pd
from audit_graph_comparison import audit

directory=Path(__file__).resolve().parent/'graph_cuda_results'
archive=directory/'graph_color_cuda_verified_results.zip'
sizes=[(16,12),(64,48),(128,96),(256,192)]
with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as tmp:
    assert z.testzip() is None
    root=Path(tmp)
    def read_csv(f):
        return pd.read_csv(io.BytesIO(z.read(f)))
    tables={name:read_csv('graph_'+name+'.csv') for name in ('summary','trials','checkpoints')}
    stage=tables['summary']
    groups={(int(r.m),int(r.n),float(r.lam)) for r in stage.itertuples() if not r.all_met}
    assert groups=={(16,12,.1)}
    for f in z.namelist():
        if not '/' in f and f.endswith('.npz'):
            (root/f).write_bytes(z.read(f))
    for m,n,lam in groups:
        prefix=f'extended/m{m}_n{n}_lam{lam:g}/'
        for kind,base in tables.items():
            follow=read_csv(prefix+'graph_'+kind+'.csv')
            assert set(follow.method)=={'dys','fw'}
            keep=~((base.m==m)&(base.n==n)&(base.lam==lam))
            tables[kind]=pd.concat([base[keep],follow],ignore_index=True)
        for f in z.namelist():
            if f.startswith(prefix) and f.endswith('.npz'):
                (root/Path(f).name).write_bytes(z.read(f))
    for kind,t in tables.items():
        t.to_csv(root/('graph_'+kind+'.csv'), index=False)
    audit(root,sizes,4)
    comp=tables['summary'].sort_values(['m','lam','method']).copy()
    assert comp.all_met.all() and comp.complete.all()
    comp['run']=['extended' if (r.m,r.n,r.lam) in groups else 'initial' for r in comp.itertuples()]
    fixed=json.loads(z.read('graph_large_fixed_work.json'))
    assert (fixed['m'],fixed['n'],fixed['updates'])==(4096,2048,64)
    assert np.isclose(fixed['median_seconds'],np.median(fixed['seconds'])) and len(fixed['seconds'])==3

    expected=pd.read_csv(directory/'certified_comparison.csv')
    pd.testing.assert_frame_equal(comp.reset_index(drop=True),expected,check_dtype=False,rtol=1e-11,atol=1e-12)
    assert (directory/'graph_color_transfer.png').read_bytes()==z.read('graph_color_transfer.png')
    print('Verified graph comparison, extended rerun, color figure and large fixed-work timing.')
