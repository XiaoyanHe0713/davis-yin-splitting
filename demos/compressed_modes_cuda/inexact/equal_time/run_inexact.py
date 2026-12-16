"""Compile the CUDA solvers and keep the full matched cohort and its independent audit."""
import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIZES = [64, 128, 256, 512, 2048]
SEEDS = [11, 22, 33, 44, 55]
METHODS = ["Residual", "Residual-AA", "ManPG-Ada", "SOC", "Certified", "Certified-AA"]
REPEATS, MAX_SECONDS = 2, 15


def main():
    os.chdir(ROOT)
    out = ROOT / ("run_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    out.mkdir()
    package = json.loads(Path("package_manifest.json").read_text())
    for name, expected in package.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise RuntimeError("Input checksum differs: " + name)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total",
                                   "--format=csv,noheader"], text=True).strip()
    capability = gpu.splitlines()[0].split(",")[1].strip().replace(".", "")
    if not re.fullmatch(r"\d{2,3}", capability):
        raise RuntimeError("Unexpected GPU architecture: " + gpu)
    flags = ["-O3", "-std=c++17", "-I.", "-arch=sm_" + capability]
    metadata = dict(hardware=gpu, toolkit=subprocess.check_output(["nvcc", "--version"],text=True),
                    platform=platform.platform(), compile_flags=flags, sizes=SIZES, seeds=SEEDS,
                    repeats=REPEATS, methods=METHODS, maximum_outer_updates=None, checkpoint_stride=25,
                    success_rule="status == pass and seconds <= 15 in both repetitions",
                    maximum_seconds=MAX_SECONDS, precision="FP64", inner_limit=2048, theta=1, sigma=1, old_seeds=SEEDS[:3], new_seeds=SEEDS[3:], source_and_input_sha256=package)
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2))
    print("GPU:", gpu, flush=True)
    for name, exe in [("selftest_inexact.cu","test_riem"), ("bench_inexact.cu","bench_inexact")]:
        subprocess.run(["nvcc", *flags, name, "-o", exe, "-lcusolver", "-lcublas", "-lcufft"], check=True)
    tests = subprocess.run(["./test_riem"], capture_output=True, text=True)
    (out / "selftest.txt").write_text(tests.stdout + tests.stderr)
    print(tests.stdout + tests.stderr, flush=True)
    tests.check_returncode()
    print("Native CUDA tests passed. Starting 300 trials.", flush=True)
    cmd = ["./bench_inexact", str(out), ",".join(map(str,SIZES)), ",".join(map(str,SEEDS)),
           str(REPEATS), str(MAX_SECONDS)]
    completed = 0
    with (out/"native.log").open("w") as log, subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        for line in process.stdout:
            log.write(line)
            log.flush()
            if any(method in line for method in METHODS) and re.match(r"^\d+,", line):
                completed += 1
                if completed % 6 == 0:
                    print(f"{completed}/300 trials recorded, n={line.split(chr(44))[0]}", flush=True)
            else:
                print(line.rstrip(), flush=True)
        rc = process.wait()
    if rc:
        raise RuntimeError(f"Native benchmark exited with code {rc}")
    with (out/"trials.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    expected = {(n,s,r,m) for n in SIZES for s in SEEDS for r in (1,2) for m in METHODS}
    recorded = [(int(a["n"]),int(a["seed"]),int(a["repeat"]),a["method"]) for a in rows]
    if len(recorded) != len(expected) or set(recorded) != expected:
        raise RuntimeError("Matched trial groups are incomplete")
    assert all(r["status"] != "iteration_cap" for r in rows)
    with (out/"deadlines.csv").open("w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["n","seed","repeat","method","status","seconds","on_time"])
        for row in rows:
            wr.writerow([row[k] for k in ("n","seed","repeat","method","status","seconds")]+
                        [row["status"]=="pass" and float(row["seconds"])<=MAX_SECONDS])
    audit = subprocess.run([sys.executable, "-u", "verify_inexact.py", str(out)], capture_output=True,
                           text=True, env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"))
    audit_text = audit.stdout + audit.stderr
    (out/"audit.txt").write_text(audit_text)
    print(audit_text, flush=True)
    print("Final outcomes:", sorted(Counter((r["method"],r["status"]) for r in rows).items()), flush=True)
    archive = ROOT / "table4_equal_15s.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for item in sorted(out.rglob("*")):
            if item.is_file():
                z.write(item,item.relative_to(out))
        for name in package:
            if not name.startswith("fixed_starts/"):
                z.write(ROOT/name, "source/"+name)
    print("Archive:", archive, flush=True)
    if audit.returncode:
        raise RuntimeError("Independent endpoint audit requires review")
    print("GPU BENCHMARK VERIFIED", flush=True)


if __name__ == "__main__":
    main()

