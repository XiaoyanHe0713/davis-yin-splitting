"""Build a separate n=2048 Anderson-window ablation from the unchanged main solver."""
from io import BytesIO
import base64, json, sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE=Path(__file__).resolve().parent
SRC=HERE.parent
BASE=SRC.parent
sys.path.insert(0,str(SRC))
from make_colab import SHARED, NEW, code

def one(text,a,b):
    if text.count(a)!=1:
        raise ValueError("Expected one instance of "+a)
    return text.replace(a,b)

def get_files():
    files={}
    for directory,names in [(BASE,SHARED),(SRC,NEW),(BASE/"riemannian",["riem.cuh"])]:
        for name in names:
            files[name]=(directory/name).read_text(encoding="utf-8")
    s=one(files["riem.cuh"],"static constexpr int inner_limit = 64;","static constexpr int inner_limit = 2048;")
    files["riem.cuh"]=one(s,"static constexpr int mix_window = 48;","int mix_window = 48;")
    s=one(files["bench_inexact.cu"],'std::array<const char*,6> method_names{"Residual","Residual-AA","ManPG-Ada","SOC","Certified","Certified-AA"}',
          'std::array<const char*,4> method_names{"Certified-AA48","Certified-AA512","ManPG-Ada","SOC"}')
    s=one(s,"case 0: case 1: riem=std::make_unique<Riem>(c,x,index==1); break;\n        case 4: case 5: certified=std::make_unique<Certified>(c,x,index==5); break;",
          """case 0: case 1:
            certified=std::make_unique<Certified>(c,x,true);
            certified->mix_window = index==0 ? 48 : 512;
            break;""")
    files["bench_inexact.cu"]=one(one(one(s,"i<6;++i","i<4;++i"),"j<6;++j","j<4;++j"),"5-j))%6","3-j))%4")
    for name in ["run_inexact.py","verify_inexact.py"]:
        s=one(files[name],'"Residual", "Residual-AA", "ManPG-Ada", "SOC", "Certified", "Certified-AA"',
              '"Certified-AA48", "Certified-AA512", "ManPG-Ada", "SOC"')
        s=one(s,"64, 128, 256, 512, 2048","2048,")
        s=one(s,"11, 22, 33, 44, 55","11, 22, 33, 44, 55, 66, 77, 88")
        s=s.replace("300","64").replace("six-method","four-method")
        if name=="run_inexact.py":
            s=one(s,"completed % 12","completed % 4")
            s=one(s,"new_seeds=SEEDS[3:]","new_seeds=SEEDS[3:], pilot_seeds=SEEDS[:3], main_only_seeds=SEEDS[3:5], extra_seeds=SEEDS[5:], anderson_windows=[48,512]")
            s=s.replace("inexact_modes_results.zip","window_results.zip")
        else:
            s=one(s,"All 15 starting frames","The three frozen starting frames")
            s=one(s,"cf81f0742f41943bcdbb54a221d4a9035f116da5debb8138267257f6b305ad5f",
                "f1b76b5b5275700cda0f1fd630671a07569e9116a767e9b301b27cf373213535")
        compile(s,name,"exec")
        files[name]=s
    files={name:s.encode() for name,s in files.items()}
    for seed in (11,22,33):
        name=f"2048_{seed}.bin"
        files["fixed_starts/"+name]=(BASE/"results"/"starts"/name).read_bytes()
    return files

def main():
    files=get_files()
    files["package_manifest.json"]=json.dumps({name:sha256(data).hexdigest() for name,data in files.items()},indent=2).encode()
    z=BytesIO()
    with ZipFile(z,"w",ZIP_DEFLATED) as archive:
        for name,content in files.items():
            archive.writestr(name,content)
    raw=z.getvalue()
    digest=sha256(raw).hexdigest()
    b=base64.b64encode(raw).decode()
    payload="\n".join("    "+repr(b[i:i+100]) for i in range(0,len(b),100))
    setup="""
import base64, hashlib, io, subprocess, sys, zipfile
from pathlib import Path
ROOT=Path("/content/cm_window_cuda")
ROOT.mkdir(exist_ok=True)
encoded=(
CHUNKS
)
raw=base64.b64decode(encoded)
assert hashlib.sha256(raw).hexdigest() == "DIGEST"
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    z.extractall(ROOT)
print("Restored the native sources and the three archived n=2048 starts.")
""".replace("CHUNKS",payload).replace("DIGEST",digest)
    prior=json.loads((SRC/"Inexact Riemannian splitting on CUDA.ipynb").read_text(encoding="utf-8"))
    prior["cells"][0]["source"]=("""# How long should Anderson mixing stay active?

This exploratory follow-up compares a maximum of 48 or 512 mixing rounds per tangent model on the 2,048-point grid. Both variants use the same certificate, Anderson memory of three, 2,048-round inner cap, and polar line search. ManPG-Ada and SOC use the same eight starting frames and accuracy checks. The original three starts informed the CPU pilot, two more appear in the main study, and seeds 66, 77 and 88 are new here. Each method runs twice. We keep every outcome.

Select a GPU runtime and choose **Run all**. The final cell downloads the complete evidence archive.
""").splitlines(True)
    prior["cells"][1]=code("restore","Restore CUDA sources and the frozen inputs",setup)
    prior["cells"][2]["source"][0]="# @title Compile, test and run all 64 trials\n"
    prior["cells"][3]["source"]="".join(prior["cells"][3]["source"]).replace("inexact_modes_results.zip","window_results.zip").splitlines(True)
    for cell in prior["cells"][1:]:
        compile("".join(cell["source"]),cell["id"],"exec")
    out=HERE/"Anderson mixing cutoff on CUDA.ipynb"
    out.write_text(json.dumps(prior,indent=1,ensure_ascii=False)+"\n",encoding="utf-8")
    print(out)

if __name__=="__main__":
    main()
