"""Build the portable GPU notebook from checked-in source and the original starting frames."""
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
SHARED = ("core.cuh", "manpg.cuh", "split.cuh", "bench.cu", "verify_results.py")
NEW = ("certified.cuh", "bench_inexact.cu", "selftest_inexact.cu", "verify_inexact.py", "run_inexact.py")


def code(key, title, content):
    return dict(cell_type="code", execution_count=None, id=key, outputs=[],
                metadata=dict(id=key,cellView="form"),
                source=("# @title " + title + "\n" + content.strip() + "\n").splitlines(True))


def main():
    files = {}
    for base, names in [(PARENT, SHARED), (HERE, NEW)]:
        for name in names:
            files[name] = (base/name).read_text(encoding="utf-8").encode()
    # The 5% control uses exactly the same cap as the two certificate solvers.
    prior = (PARENT/"riemannian"/"riem.cuh").read_text(encoding="utf-8")
    assert prior.count("static constexpr int inner_limit = 64;") == 1
    files["riem.cuh"] = prior.replace("static constexpr int inner_limit = 64;",
                                        "static constexpr int inner_limit = 2048;").encode()
    for n in (64,128,256,512,2048):
        for seed in (11,22,33):
            name = f"{n}_{seed}.bin"
            files["fixed_starts/"+name] = (PARENT/"results"/"starts"/name).read_bytes()
    manifest = {name:sha256(data).hexdigest() for name,data in files.items()}
    files["package_manifest.json"] = json.dumps(manifest, indent=2).encode()
    stream = BytesIO()
    with ZipFile(stream, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for name,data in files.items():
            z.writestr(name,data)
    payload = stream.getvalue()
    encoded = base64.b64encode(payload).decode()
    chunks = "\n".join('    "' + encoded[i:i+100] + '"' for i in range(0,len(encoded),100))
    # Keep source and exact original binary inputs together. The archive is checked before extraction.
    setup = """
import base64, hashlib, io, subprocess, sys, zipfile
from pathlib import Path
ROOT=Path("/content/cm_inexact_cuda")
ROOT.mkdir(exist_ok=True)
encoded=(
CHUNKS
)
payload=base64.b64decode(encoded)
assert hashlib.sha256(payload).hexdigest() == "DIGEST"
with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
    bundle.extractall(ROOT)
print("Restored native sources and the 15 original starting frames.")
""".replace("CHUNKS",chunks).replace("DIGEST",sha256(payload).hexdigest())
    run = """
process = subprocess.Popen([sys.executable, "-u", "run_inexact.py"], cwd=ROOT,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in process.stdout:
    print(line, end="", flush=True)
if process.wait():
    raise RuntimeError("See the native log and independent audit above.")
"""
    results = """
import csv, zipfile, io
from collections import Counter
from IPython.display import display
import pandas as pd
from google.colab import files
archive=ROOT/"inexact_modes_results.zip"
with zipfile.ZipFile(archive) as z:
    print(z.read("audit.txt").decode())
    trials=pd.read_csv(z.open("trials.csv"))
    display(pd.crosstab(trials.method, trials.status))
    passed = trials.assign(hit=trials.status.eq("pass")).groupby(["method","n","seed"]).hit.all().reset_index()
    display(passed.groupby(["method","n"]).hit.sum().unstack())
files.download(str(archive))
"""
    intro = (
        "# Inexact Riemannian splitting on CUDA\n\n"
        "Compare a relative model-error bound with the 5% residual rule, each with and without Anderson acceleration, alongside "
        "ManPG-Ada and SOC. Each method uses the identical starting frames and the same energy, "
        "stationarity and orthogonality targets. We use 15 original starts and 10 fresh starts, two timing repetitions, and a common 2,048-round inner cap. All outcomes are retained.\n\n"
        "**Audit note.** The first run produced 300 frames on a Tesla T4. Its original checker flagged eight final attempts "
        "at the inner cap. None was applied. The retained frames met the outer targets, and the independent CPU check "
        "verified all 300 outcomes. This notebook checks retraction counts separately from attempts. The timed CUDA code is unchanged.\n\n"
        "Select a GPU runtime and choose **Run all**. The first cell restores the CUDA source and archived "
        "starting matrices. The second compiles the native tests and drivers, times the six methods and "
        "independently checks the final frames. The final cell displays the counts and downloads the evidence.\n"
    )
    cells = [dict(cell_type="markdown",id="overview",metadata=dict(id="overview"), source=intro.splitlines(True)),
             code("restore","Restore the CUDA source and matched starts",setup),
             code("benchmark","Compile, self-test, and time the six CUDA methods",run),
             code("results","Summarize and download the verified runs",results)]
    nb = dict(nbformat=4,nbformat_minor=5,
              metadata=dict(accelerator="GPU",colab=dict(gpuType="T4",provenance=[]),
                            kernelspec=dict(name="python3",display_name="Python 3"),
                            language_info=dict(name="python")),
              cells=cells)
    for cell in cells[1:]:
        compile("".join(cell["source"]), cell["id"], "exec")
    dest = HERE/"Inexact Riemannian splitting on CUDA.ipynb"
    dest.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()

