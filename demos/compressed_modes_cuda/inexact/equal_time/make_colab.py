"""Build the matched 15 s Colab rerun from the original Table 4 inputs.
The original solver sources, timing order, checkpoint stride and inner caps stay fixed.
"""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent
ORIGINAL = MAIN / "Inexact Riemannian splitting on CUDA.ipynb"
NOTEBOOK = HERE / "Table 4 - Equal 15 seconds.ipynb"
START_DIGEST = "73afb6a7563c6b6f25cd9b4a1dbab8fc063bd5d069ad7d388fdda99cb106e7eb"

def unpack(nb):
    source = "".join(nb["cells"][1]["source"])
    literal, = [n.value for n in ast.parse(source).body
                if isinstance(n, ast.Assign) and getattr(n.targets[0],"id","") == "encoded"]
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(ast.literal_eval(literal),validate=True))) as z:
        files = {name:z.read(name) for name in z.namelist()}
    checks = json.loads(files.pop("package_manifest.json"))
    assert checks == {key:hashlib.sha256(data).hexdigest() for key,data in files.items()}
    return files

def replace(text, pairs):
    for old,new in pairs:
        assert text.count(old)==1, old
        text=text.replace(old,new)
    return text

def build():
    nb=json.loads(ORIGINAL.read_text(encoding="utf8"))
    files=unpack(nb)
    # All numerical sources must match the previous timed run.
    for name, data in files.items():
        if not name.startswith("fixed_starts/") and name!="verify_inexact.py":
            assert (MAIN/"results/source"/name).read_bytes()==data, name
    digest=hashlib.sha256()
    for n in (64,128,256,512,2048):
        for seed in (11,22,33,44,55):
            name=f"{n}_{seed}.bin"
            data=(MAIN/"results/starts"/name).read_bytes()
            assert len(data)==n*4*8
            digest.update(data)
            files["fixed_starts/"+name]=data
    assert digest.hexdigest()==START_DIGEST
    driver=replace(files["bench_inexact.cu"].decode(),[
        ('std::string status="iteration_cap"', 'std::string status="numerical_error"'),
        ('int budget,double time_cap', 'double time_cap'),
        (' && k<budget &&', ' &&'),
        ('            if (k==budget) break;\n',''),
        ('int repeats,int budget,double wall_seconds','int repeats,double wall_seconds'),
        ('if (budget<1 || repeats<1','if (repeats<1'),
        ('auto host=seed<=33 ? read_start(fs::path("fixed_starts")/(suffix+".bin"),c.N)\n                               : starting_frame(n,P,seed);',
         'auto host=read_start(fs::path("fixed_starts")/(suffix+".bin"),c.N);'),
        ('x0.d,i,budget,wall_seconds','x0.d,i,wall_seconds'),
        ('if(argc!=7)', 'if(argc!=6)'),
        ('REPEATS MAX_UPDATES WALL_SECONDS','REPEATS WALL_SECONDS'),
        ('std::stoi(argv[5]),std::stod(argv[6])', 'std::stod(argv[5])'),
    ])
    assert 'k<budget' not in driver and 'k==budget' not in driver and 'iteration_cap' not in driver
    files["bench_inexact.cu"]=driver.encode()
    worker=replace(files["run_inexact.py"].decode(),[
        ('REPEATS, MAX_UPDATES, MAX_SECONDS = 2, 2000, 15','REPEATS, MAX_SECONDS = 2, 15'),
        ('maximum_outer_updates=MAX_UPDATES,','maximum_outer_updates=None, checkpoint_stride=25,\n                    success_rule="status == pass and seconds <= 15 in both repetitions",'),
        ('str(REPEATS), str(MAX_UPDATES), str(MAX_SECONDS)', 'str(REPEATS), str(MAX_SECONDS)'),
        ('"inexact_modes_results.zip"','"table4_equal_15s.zip"'),
        ('completed % 12 == 0','completed % 6 == 0'),
        ('audit = subprocess.run([sys.executable, "-u", "verify_inexact.py", str(out)], capture_output=True, text=True)',
         '''assert all(r["status"] != "iteration_cap" for r in rows)
    with (out/"deadlines.csv").open("w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["n","seed","repeat","method","status","seconds","on_time"])
        for row in rows:
            wr.writerow([row[k] for k in ("n","seed","repeat","method","status","seconds")]+
                        [row["status"]=="pass" and float(row["seconds"])<=MAX_SECONDS])
    audit = subprocess.run([sys.executable, "-u", "verify_inexact.py", str(out)], capture_output=True,
                           text=True, env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"))'''),
    ])
    files["run_inexact.py"]=worker.encode()
    verify=replace(files["verify_inexact.py"].decode(),[
        ('cf81f0742f41943bcdbb54a221d4a9035f116da5debb8138267257f6b305ad5f',START_DIGEST),
        ('        if seed<=33:\n            digest.update(path.read_bytes())','        digest.update(path.read_bytes())'),
        ('All 15 starting frames match the archived GPU starts byte for byte.', 'All 25 starts match the original Table 4 frames byte for byte.'),
        ('if not 0 <= k <= 2000 or','if k < 0 or'),
        ('if status == "iteration_cap" and k != 2000:', 'if status == "iteration_cap":'),
        ('raise ValueError("incorrect iteration cap exit")','''raise ValueError("unexpected iteration cap")
            if status == "time_cap" and elapsed < 15.0:
                raise ValueError("early timeout")'''),
        ('            saved = measurements(row)', '''            if any(float(c["seconds"]) >= 15.0 for c in checks[:-1]):
                raise ValueError("continued after deadline checkpoint")
            if elapsed != float(checks[-1]["seconds"]):
                raise ValueError("terminal time disagreement")
            saved = measurements(row)'''),
        ('    print("Status counts:",', '''    print("Late accurate endpoints excluded:",sum(r["status"]=="pass" and float(r["seconds"])>15 for r in trials))
    print("Status counts:",'''),
    ])
    files["verify_inexact.py"]=verify.encode()
    for name in ("bench_inexact.cu","run_inexact.py","verify_inexact.py"):
        (HERE/name).write_bytes(files[name])
    files["package_manifest.json"]=json.dumps({k:hashlib.sha256(v).hexdigest() for k,v in files.items()},indent=2).encode()
    payload=io.BytesIO()
    with zipfile.ZipFile(payload,"w") as z:
        for name,data in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(name,(2026,12,13,0,0,0)), data, compress_type=zipfile.ZIP_DEFLATED)
    raw=payload.getvalue()
    encoded=base64.b64encode(raw).decode("ascii")
    chunks="\n".join('    "'+encoded[i:i+100]+'"' for i in range(0,len(encoded),100))
    intro="""# Table 4 under a 15-second deadline

Run all cells on a T4 GPU. Six methods use the same 25 archived frames, the original three accuracy targets and two repetitions with reversed order. There is no outer attempt cap. The 2,048-round inner cap, plateau rule and checks every 25 outer attempts and at exit are unchanged.

A start counts only if both repetitions pass by 15.000 seconds, including setup, checks and failed attempts. A final step can finish late. Every late endpoint is kept in the archive and excluded from the deadline count. The notebook verifies each saved frame on the CPU and downloads the full evidence.
"""
    setup='''# @title Restore the exact Table 4 starts and native CUDA sources
import base64, hashlib, io, subprocess, sys, zipfile
from pathlib import Path
ROOT=Path("/content/table4_equal_15s")
ROOT.mkdir(exist_ok=True)
encoded=(
CHUNKS
)
payload=base64.b64decode(encoded)
assert hashlib.sha256(payload).hexdigest() == "DIGEST"
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    z.extractall(ROOT)
print("All 25 starts restored. No outer cap. Two repeats of each of the 150 cases.")
'''.replace("CHUNKS",chunks).replace("DIGEST",hashlib.sha256(raw).hexdigest())
    results='''# @title Count successes before 15 seconds and download the full trial archive
import pandas as pd
from IPython.display import display
from google.colab import files
archive=ROOT/"table4_equal_15s.zip"
with zipfile.ZipFile(archive) as z:
    print(z.read("audit.txt").decode())
    df=pd.read_csv(z.open("trials.csv"))
    assert len(df)==300 and not df.status.eq("iteration_cap").any()
    df["hit"]=df.status.eq("pass") & df.seconds.le(15)
    print("Recorded exits, including any late accurate frames")
    display(pd.crosstab(df.method,df.status))
    hits=df.groupby(["method","n","seed"]).hit.all().groupby(["method","n"]).sum().unstack()
    hits["Total"]=hits.sum(axis=1)
    print("Table 4 - both repetitions passed in 15 seconds")
    display(hits)
    print("Trials beyond the former limit:",sum(df.iterations>2000))
print("Archive SHA256",hashlib.sha256(archive.read_bytes()).hexdigest())
files.download(str(archive))
'''
    for idx,content in [(0,intro),(1,setup),(3,results)]:
        nb['cells'][idx]['source']=content.splitlines(True)
    for c in nb['cells'][1:]:
        c["execution_count"]=None
        c["outputs"]=[]
        compile("".join(c["source"]), c["id"],"exec")
    NOTEBOOK.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+"\n",encoding="utf8")
    print(NOTEBOOK)
    print("Package ID",hashlib.sha256(raw).hexdigest())

if __name__=="__main__":
    build()

