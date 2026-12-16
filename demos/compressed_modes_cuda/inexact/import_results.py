"""Validate one Colab download against its embedded source before unpacking it."""
import argparse
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import shutil
import zipfile

BASE=Path(__file__).resolve().parent

def checked_import(download,window):
    destination=BASE / "window" if window else BASE
    notebook="Anderson mixing cutoff on CUDA.ipynb" if window else "Inexact Riemannian splitting on CUDA.ipynb"
    with zipfile.ZipFile(download) as z:
        current=z.read("source/verify_inexact.py")== (BASE/"verify_inexact.py").read_text().encode()
        if window:
            from window.make_window import get_files
            current=z.read("source/verify_inexact.py")==get_files()["verify_inexact.py"]
    notebook_path=destination/notebook if current else BASE/"frozen_notebooks"/notebook
    notebook=json.loads(notebook_path.read_text(encoding="utf-8"))
    tree=ast.parse("".join(notebook["cells"][1]["source"]))
    assignments=[s for s in tree.body if isinstance(s,ast.Assign)
                 and isinstance(s.targets[0],ast.Name) and s.targets[0].id=="encoded"]
    assert len(assignments)==1
    inline=base64.b64decode(ast.literal_eval(assignments[0].value),validate=True)
    folder=(destination/"results").resolve()
    with zipfile.ZipFile(io.BytesIO(inline)) as package,zipfile.ZipFile(download) as data:
        assert data.testzip() is None and package.testzip() is None
        assert len(set(data.namelist()))==len(data.namelist())
        for name in data.namelist():
            assert (folder/name).resolve().is_relative_to(folder)
            if (folder/name).exists():
                assert (folder/name).read_bytes()==data.read(name), name
        manifest=json.loads(data.read("manifest.json"))
        checks=json.loads(package.read("package_manifest.json"))
        assert checks==manifest["source_and_input_sha256"]
        for name,digest in checks.items():
            key=name.replace("fixed_starts/","starts/") if name.startswith("fixed_starts/") else "source/"+name
            expected=package.read(name)
            assert hashlib.sha256(expected).hexdigest()==digest and data.read(key)==expected, name
        print(manifest["hardware"], manifest["methods"])
        print(data.read("audit.txt").decode()[:900])
        archive=destination/("window_results.zip" if window else "inexact_modes_results.zip")
        if archive.exists():
            assert archive.read_bytes()==download.read_bytes()
        else:
            shutil.copyfile(download,archive)
        data.extractall(folder)
    print("Validated packaged sources. Download SHA-256",hashlib.sha256(download.read_bytes()).hexdigest())

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("download",type=Path)
    ap.add_argument("--window",action="store_true")
    opts=ap.parse_args()
    checked_import(opts.download,opts.window)
