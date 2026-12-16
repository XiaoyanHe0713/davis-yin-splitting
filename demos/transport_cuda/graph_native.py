"""FP64 native CUDA DYS and graph gradient for balanced color transport.

The GPU does the matrix reductions, graph derivatives and coordinate updates.
One ctypes call drives an entire DYS budget from C++. Methods synchronize the
caller's CuPy stream before returning. An instance owns its mutable workspace.
"""
import ctypes as ct
import math
import operator
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Lock

import numpy as np


class _Problem(ct.Structure):
    _fields_ = [("m", ct.c_int), ("n", ct.c_int),
                ("mu", ct.c_double), ("lam", ct.c_double), ("delta", ct.c_double)]
    _fields_ += [(name, ct.c_void_p) for name in
                 ("cost", "a", "b", "source", "target", "offset", "neighbor", "weight")]


class _Workspace(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in
                ("row", "col", "mean", "partials", "displacement", "factor")]


_libraries = {}
_build_lock = Lock()


def build_graph_native():
    """Compile for the current GPU, once per source/architecture per Python process."""
    import cupy as cp

    arch = cp.cuda.Device().compute_capability
    source = Path(__file__).with_name("graph_native.cu")
    key = (arch, source.read_bytes())
    with _build_lock:
        if key in _libraries:
            return _libraries[key]
        nvcc = shutil.which("nvcc")
        if nvcc is None:
            nvcc = str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "nvcc")
        with tempfile.TemporaryDirectory(prefix="graph_cuda_") as folder:
            libpath = str(Path(folder) / "libgraph_transport.so")
            command = [nvcc, "-O3", "--shared", "-Xcompiler=-fPIC", "--cudart=shared",
                       f"-arch=sm_{arch}", str(source), "-o", libpath]
            compiled = subprocess.run(command, text=True, capture_output=True)
            if compiled.returncode:
                raise RuntimeError("Failed to compile the graph CUDA solver:\n" +
                                   (compiled.stderr or compiled.stdout))
            library = ct.CDLL(libpath)
        handles = [ct.POINTER(_Problem), ct.POINTER(_Workspace), ct.c_void_p, ct.c_void_p]
        library.graph_dys.argtypes = handles + [ct.c_int, ct.c_double, ct.c_void_p]
        library.graph_gradient.argtypes = handles + [ct.c_void_p]
        library.graph_dys.restype = library.graph_gradient.restype = ct.c_int
        _libraries[key] = library
        return library


def _finite_array(values, shape=None):
    array = np.ascontiguousarray(values, dtype=np.float64)
    if (shape is not None and array.shape != shape) or not np.isfinite(array).all():
        raise ValueError("Incorrect array shape or non-finite data")
    return array


def _adjacency(m, edge_i, edge_k, weight):
    i, k = np.asarray(edge_i), np.asarray(edge_k)
    if i.ndim != 1 or k.shape != i.shape:
        raise ValueError("Undirected edge arrays must have matching one-dimensional shapes")
    if i.size and (i.dtype.kind not in "iu" or k.dtype.kind not in "iu"):
        raise ValueError("Edge endpoints must be integers")
    weight = _finite_array(weight, i.shape)
    if (i.size > (2**31-1)//2 or np.any(i < 0) or np.any(k < 0)
            or np.any(i >= m) or np.any(k >= m) or np.any(weight < 0)):
        raise ValueError("Invalid graph edges or weights")
    i, k = i.astype(np.int32), k.astype(np.int32)
    nodes = np.concatenate((i, k))
    order = np.argsort(nodes, kind="stable")
    offsets = np.zeros(m + 1, dtype=np.int32)
    np.cumsum(np.bincount(nodes, minlength=m), out=offsets[1:])
    return offsets, np.concatenate((k, i))[order], np.concatenate((weight, weight))[order]


class GraphGPU:
    """Compile, upload immutable problem data and allocate shared graph workspace.

    Use centered RGB arrays if the CPU model uses centered RGB arrays. Weights
    are used exactly as provided, with each input undirected edge listed once.
    """
    def __init__(self, cost, a, b, source, target, edge_i, edge_k, edge_w, mu, lam, delta):
        import cupy as cp

        cost = _finite_array(cost)
        if cost.ndim != 2 or min(cost.shape) < 1:
            raise ValueError("Expected a nonempty two-dimensional cost matrix")
        m, n = cost.shape
        if max(m, n) >= (2**31-1)//3 or m*n > 2**31-1:
            raise ValueError("Problem exceeds the supported native matrix index range")
        a, b = _finite_array(a, (m,)), _finite_array(b, (n,))
        if np.any(a <= 0) or np.any(b < 0) or not np.isclose(a.sum(), b.sum(), rtol=1e-12, atol=1e-15):
            raise ValueError("Source masses must be positive and both marginals must have equal total mass")
        source = _finite_array(source, (m, 3))
        target = _finite_array(target, (n, 3))
        if (not np.isfinite([mu, lam, delta]).all() or mu < 0 or lam < 0 or delta <= 0):
            raise ValueError("Expected nonnegative objective weights and a positive smoothing parameter")
        csr = _adjacency(m, edge_i, edge_k, edge_w)
        self._lib = build_graph_native()
        self._cp = cp
        self._device = cp.cuda.Device()
        self._data = [cp.asarray(x) for x in (cost, a, b, source, target, *csr)]
        self._problem = _Problem(m, n, mu, lam, delta, *(x.data.ptr for x in self._data))
        shapes = (m, n, 1, ((m + 63)//64, n), (m, 3), (m, 3))
        self._scratch = [cp.empty(shape, dtype=cp.float64) for shape in shapes]
        self._workspace = _Workspace(*(x.data.ptr for x in self._scratch))
        self.shape = (m, n)
        self._state = None
        cp.cuda.get_current_stream().synchronize()

    def _check(self, status):
        if status:
            error = self._cp.cuda.runtime.getErrorString(status)
            raise RuntimeError(f"Graph transport CUDA error {status}: {error}")

    def gradient(self, plan):
        """Compute the full smooth gradient at an arbitrary plan on the device."""
        cp = self._cp
        with self._device:
            if isinstance(plan, cp.ndarray) and plan.device.id != self._device.id:
                raise ValueError("The plan and the problem must reside on the same GPU")
            plan = cp.ascontiguousarray(plan, dtype=cp.float64)
            if plan.shape != self.shape:
                raise ValueError("Gradient input shape differs from the cost matrix")
            out = cp.empty_like(plan)
            self._check(self._lib.graph_gradient(
                ct.byref(self._problem), ct.byref(self._workspace), plan.data.ptr,
                out.data.ptr, cp.cuda.get_current_stream().ptr))
        return out

    def start_dys(self):
        """Start a new trajectory with zero state."""
        with self._device:
            self._state = self._cp.zeros(self.shape, dtype=self._cp.float64)
            self._cp.cuda.get_current_stream().synchronize()

    def advance_dys(self, steps, gamma):
        """Advance the persistent state and return a fresh final nonnegative shadow."""
        steps = operator.index(steps)
        if not (1 <= steps <= 2**31-1 and math.isfinite(gamma) and gamma > 0):
            raise ValueError("Expected a positive signed 32-bit budget and a finite positive step")
        if self._state is None:
            self.start_dys()
        with self._device:
            out = self._cp.empty_like(self._state)
            self._check(self._lib.graph_dys(
                ct.byref(self._problem), ct.byref(self._workspace), self._state.data.ptr,
                out.data.ptr, steps, gamma, self._cp.cuda.get_current_stream().ptr))
        return out

    def solve_dys(self, steps, gamma):
        """Run a fixed budget from zero."""
        self.start_dys()
        return self.advance_dys(steps, gamma)
