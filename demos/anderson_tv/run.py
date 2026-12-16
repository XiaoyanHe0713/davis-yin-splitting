"""Compile and run the DYS / safeguarded AA-DYS experiment (standard library only)."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
SOURCES = ("TvProblem.cs", "Solver.cs", "RunExperiment.cs")


def build(directory):
    if os.name == "nt":
        framework = Path(os.environ["WINDIR"]) / "Microsoft.NET" / "Framework64" / "v4.0.30319"
        compiler = framework / "csc.exe"
        if compiler.is_file():
            exe = directory / "TvExperiment.exe"
            subprocess.run(
                [str(compiler), "/nologo", "/optimize+", "/platform:x64", f"/out:{exe}",
                 *(str(ROOT / name) for name in SOURCES)], check=True, stdout=sys.stderr
            )
            return [str(exe)]
    if shutil.which("mcs") and shutil.which("mono"):
        exe = directory / "TvExperiment.exe"
        subprocess.run(["mcs", "-optimize+", f"-out:{exe}", *(str(ROOT / n) for n in SOURCES)],
                       check=True, stdout=sys.stderr)
        return ["mono", str(exe)]
    if shutil.which("dotnet"):
        sdks = subprocess.check_output(["dotnet", "--list-sdks"], text=True).splitlines()
        versions = [int(row.split(".")[0]) for row in sdks if row[:1].isdigit()]
        if versions and max(versions) >= 6:
            project = directory / "TvExperiment.csproj"
            project.write_text(
                '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
                f'<TargetFramework>net{max(versions)}.0</TargetFramework>'
                '</PropertyGroup></Project>', encoding="utf-8"
            )
            for name in SOURCES:
                shutil.copyfile(ROOT / name, directory / name)
            output = directory / "bin-release"
            subprocess.run(["dotnet", "build", str(project), "-c", "Release", "-o", str(output)],
                           check=True, stdout=sys.stderr)
            return ["dotnet", str(output / "TvExperiment.dll")]
    raise SystemExit("Install .NET SDK 6+ or Mono, or use Windows .NET Framework 4.x.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["test", "benchmark", "diagnostic"])
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-maps", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=5742026)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory", type=int, default=3)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="anderson-tv-") as tmp:
        cmd = build(Path(tmp)) + [args.mode]
        if args.mode != "test":
            cmd += list(map(str, (args.size, args.repeats, args.max_maps, args.tol, args.seed,
                                  args.threads, args.memory, args.radius)))
        if args.output is None:
            subprocess.run(cmd, check=True)
            return
        dest = args.output.resolve()
        with NamedTemporaryFile("w", dir=dest.parent, suffix=".tmp", delete=False,
                                newline="", encoding="utf-8") as file:
            partial = Path(file.name)
            try:
                with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as process:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        file.write(line)
                    if process.wait():
                        raise subprocess.CalledProcessError(process.returncode, cmd)
            except BaseException:
                file.close()
                partial.unlink(missing_ok=True)
                raise
        partial.replace(dest)


if __name__ == "__main__":
    main()
