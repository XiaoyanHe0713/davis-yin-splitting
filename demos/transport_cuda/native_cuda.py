"""Build and call the native FP32 DYS and DRS transport solvers in Colab Linux."""

import ctypes
import math
import operator
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Lock

from dys import step_size


_libraries = {}
_build_lock = Lock()


def build_native(device=None):
    """Compile once per GPU architecture in this process and return its ctypes library.

    Call this in the setup cell to exclude compilation from timing. ``device``
    defaults to PyTorch's current CUDA device. Restart the runtime or reload this
    module after changing the adjacent ``dys_native.cu`` source.
    """
    import torch

    if sys.platform != "linux" or not torch.cuda.is_available():
        raise RuntimeError("The native solver requires Linux and a visible NVIDIA GPU.")
    arch = torch.cuda.get_device_capability(device)
    with _build_lock:
        if arch in _libraries:
            return _libraries[arch]
        source = Path(__file__).resolve().with_name("dys_native.cu")
        if not source.is_file():
            raise FileNotFoundError(f"Missing native solver source: {source}")
        cuda_home = Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda")
        nvcc = cuda_home / "bin" / "nvcc"
        if not nvcc.is_file():
            located = shutil.which("nvcc")
            if located is None:
                raise RuntimeError("Cannot find nvcc in CUDA_HOME/bin or PATH.")
            nvcc = Path(located).resolve()
            cuda_home = nvcc.parent.parent

        # A private directory prevents concurrent notebooks from reading a partial
        # build. Linux keeps the loaded library mapped after the temporary file is removed.
        with tempfile.TemporaryDirectory(prefix="dys_native_") as directory:
            output = Path(directory) / "libdys_native.so"
            command = [str(nvcc), "-O3", "--shared", "-Xcompiler=-fPIC", "--cudart=shared",
                       f"-arch=sm_{arch[0]}{arch[1]}", str(source), "-o", str(output)]
            if (cuda_home / "lib64").is_dir():
                command.extend(["-Xlinker", "-rpath", "-Xlinker", str(cuda_home / "lib64")])
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"Native transport CUDA compilation failed:\n{result.stderr or result.stdout}")
            library = ctypes.CDLL(str(output))

        ptr = ctypes.c_void_p
        for solver in (library.dys_solve_cuda, library.drs_solve_cuda):
            solver.argtypes = [ptr, ptr, ptr, ptr, ctypes.c_int, ctypes.c_int,
                               ctypes.c_float, ctypes.c_float, ctypes.c_int, ptr]
            solver.restype = ctypes.c_int
        library.cudaGetErrorString.argtypes = [ctypes.c_int]
        library.cudaGetErrorString.restype = ctypes.c_char_p
        _libraries[arch] = library
        return library


def solve_dys_native_cuda(cost, rows, cols, mu, steps):
    """Run the native Davis–Yin iteration with a forward gradient step."""
    return _solve_native_cuda(cost, rows, cols, mu, steps, drs=False)


def solve_drs_native_cuda(cost, rows, cols, mu, steps):
    """Run unrelaxed Douglas–Rachford with the joint cost-and-orthant prox."""
    return _solve_native_cuda(cost, rows, cols, mu, steps, drs=True)


def _solve_native_cuda(cost, rows, cols, mu, steps, *, drs):
    """Use one native call on PyTorch's current CUDA stream.

    Inputs are contiguous FP32 tensors on one GPU. The routine returns a fresh
    nonnegative shadow on that device after synchronizing the solve's stream.
    """
    import torch

    if cost.ndim != 2 or min(cost.shape) == 0:
        raise ValueError("cost must be a nonempty matrix")
    m, n = cost.shape
    if rows.shape != (m,) or cols.shape != (n,):
        raise ValueError("marginal lengths must match the dimensions of cost")
    for tensor in (cost, rows, cols):
        if not tensor.is_cuda or tensor.device != cost.device:
            raise ValueError("inputs must be on the same CUDA device")
        if tensor.dtype != torch.float32 or not tensor.is_contiguous() or tensor.is_neg():
            raise ValueError("inputs must be contiguous FP32 tensors with materialized values")
    steps = operator.index(steps)
    if steps <= 0 or max(m, n, steps) > 2**31 - 1:
        raise ValueError("dimensions and steps must be positive signed 32-bit integers")
    mu = ctypes.c_float(float(mu)).value
    if not math.isfinite(mu) or mu <= 0:
        raise ValueError("mu must be positive and finite in FP32")
    gamma = step_size((m, n), mu)

    with torch.cuda.device(cost.device):
        library = build_native(cost.device)
        stream = torch.cuda.current_stream(cost.device)
        plan = torch.empty_like(cost, requires_grad=False)
        solver = library.drs_solve_cuda if drs else library.dys_solve_cuda
        status = solver(cost.data_ptr(), rows.data_ptr(), cols.data_ptr(), plan.data_ptr(),
                        m, n, gamma, mu, steps, stream.cuda_stream)
        if status:
            message = library.cudaGetErrorString(status)
            detail = message.decode(errors="replace") if message else "unknown CUDA error"
            raise RuntimeError(f"{solver.__name__} failed (CUDA {status}): {detail}")
    return plan
