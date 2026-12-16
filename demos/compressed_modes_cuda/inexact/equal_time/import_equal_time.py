"""Validate and import a Table 4 rerun without changing the capped experiment."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile
from make_colab import HERE, MAIN, NOTEBOOK, unpack

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def collect(download):
    # Compare to the exact notebook that was uploaded, before running local checks.
    inputs=unpack(json.loads(NOTEBOOK.read_text(encoding="utf-8")))
    by_name={("starts/"+k.split("/")[1] if k.startswith("fixed_starts/") else "source/"+k):v
             for k,v in inputs.items()}
    with (MAIN/"results/trials.csv").open(encoding="utf-8-sig",newline="") as stream:
        baseline=list(csv.DictReader(stream))
    def key(row):
        return tuple(row[k] for k in ("n","seed","repeat","method"))
    order=[key(r) for r in baseline]
    require(len(order)==len(set(order))==300,"Original schedule is incomplete")
    expected=set(by_name)|{"trials.csv","checkpoints.csv","deadlines.csv","manifest.json",
                           "selftest.txt","audit.txt","native.log"}
    expected.update("frames/"+"_".join(k)+".bin" for k in order)
    blob=download.read_bytes()
    fingerprint=hashlib.sha256(blob).hexdigest()
    print("Downloaded SHA-256",fingerprint)
    with ZipFile(io.BytesIO(blob)) as z:
        require(set(z.namelist())==expected and len(z.namelist())==len(expected),
                f"Unexpected archive entries: {set(z.namelist()) ^ expected}")
        require(sum(i.file_size for i in z.infolist())<500_000_000 and z.testzip() is None,
                "Invalid archive or checksum")
        manifest=json.loads(z.read("manifest.json"))
        require({k:hashlib.sha256(v).hexdigest() for k,v in inputs.items()}
                ==manifest["source_and_input_sha256"],"Source manifest mismatch")
        for name,data in by_name.items():
            require(z.read(name)==data,"Notebook input mismatch for "+name)
        require(manifest["maximum_outer_updates"] is None and manifest["maximum_seconds"]==15 and
                manifest["checkpoint_stride"]==25,"Wrong protocol")
        def rows(name):
            return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))
        raw=rows("trials.csv")
        require([key(r) for r in raw]==order,"Trial order changed")
        deadlines=rows("deadlines.csv")
        require([key(r) for r in deadlines]==order,"Deadline schedule mismatch")
        for new,old,saved in zip(raw,baseline,deadlines):
            for name in ["n","p","seed","repeat","method","start_hash","mu","energy_target",
                         "stationarity_target","feasibility_target"]:
                require(new[name]==old[name],"Target or start changed for "+str(key(new))+" "+name)
            require(saved["seconds"]==new["seconds"] and saved["status"]==new["status"] and
                    saved["on_time"]==str(new["status"]=="pass" and float(new["seconds"])<=15),
                    "Deadline flag disagreement")
        checks={k:[] for k in order}
        for c in rows("checkpoints.csv"):
            checks[key(c)].append(c)
        for r in raw:
            if r["status"]=="numerical_error":
                continue
            log=checks[key(r)]
            k=int(r["iterations"])
            scheduled=list(range(0,k,25))+[k]
            require([int(c["iterations"]) for c in log]==scheduled,"Missing scheduled checkpoint")
            times=[float(c["seconds"]) for c in log]
            require(times==sorted(times) and times[-1]==float(r["seconds"]),"Checkpoint time order")
            if k%25:
                require(float(r["seconds"])>=15 or r["status"]=="solver_stop" or
                        int(r["inner_cap_hits"] or 0)>0 or r["status"]=="pass",
                        "Unexplained exit before scheduled check")
        print(manifest["hardware"])
        print(z.read("selftest.txt").decode().strip())
        print(z.read("audit.txt").decode().strip())
        with tempfile.TemporaryDirectory(dir=HERE,prefix="check_") as tmp:
            dest=Path(tmp)
            # Extract only the exact filenames above. No downloaded programs are executed.
            for name in expected:
                file=dest/name
                file.parent.mkdir(parents=True,exist_ok=True)
                file.write_bytes(z.read(name))
            env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
            env["PYTHONPATH"]=str(MAIN.parent)
            require((HERE/"verify_inexact.py").read_bytes()==inputs["verify_inexact.py"],"Verifier changed")
            require((MAIN.parent/"verify_results.py").read_text(encoding="utf-8").encode()==inputs["verify_results.py"],
                    "Shared verifier changed")
            cpu=subprocess.run([sys.executable,"-B",str(HERE/"verify_inexact.py"),str(dest)],
                               capture_output=True,text=True,env=env)
            print("Independent local CPU check",cpu.stdout, cpu.stderr)
            cpu.check_returncode()
            destination=HERE/"results"
            target=HERE/"table4_equal_15s.zip"
            if target.exists():
                require(target.read_bytes()==blob,"A different download is already present")
            if destination.exists():
                require(all((destination/name).read_bytes()==z.read(name) for name in expected),
                        "A different rerun is already present")
            else:
                shutil.copytree(dest,destination)
            if not target.exists():
                target.write_bytes(blob)
            analysis=HERE/"analysis"
            analysis.mkdir(exist_ok=True)
            (analysis/"local_verification.txt").write_text(
                f"Archive SHA-256 {fingerprint}\nAll 25 archived input frames and 300 method/seed/repetition keys "
                "matched the original starts, order and targets. Every checkpoint through 2,000 and beyond "
                "was checked for cadence and timing.\n"+cpu.stdout,encoding="utf-8")
    subprocess.run([sys.executable,"-B",str(HERE/"analyze_time.py")],check=True)
    subprocess.run([sys.executable,"-B",str(HERE/"compare_limits.py")],check=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("download",type=Path)
    collect(parser.parse_args().download)

