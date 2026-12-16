"""Adapter for the authors' compiled QDROT PyTorch extension (reg_drot).

Build and test instructions:
https://github.com/WangZesen/Regularized-DROT/blob/main/pytorch/README.md
Binding and fixed-budget output convention:
https://github.com/WangZesen/Regularized-DROT/blob/main/pytorch/src/qr_drot_cuda_kernel.cu
https://github.com/WangZesen/Regularized-DROT/blob/main/core/drot_qr.hpp
https://github.com/WangZesen/Regularized-DROT/blob/main/core/kernel_qr.hpp
"""

import math
from operator import index


def solve_qdrot(cost, rows, cols, mu, steps):
    """Run exactly `steps` QDROT updates and return the nonnegative primal iterate.

    All tensors must be CUDA float32 on one device. The cost has shape (m, n).
    The two positive marginal vectors must each have unit mass. The authors
    recommend costs in [0, 1]. Supply cost and mu in the same objective units:
    <cost, X> + (mu / 2) * ||X||_F^2. Each call starts from the authors' initial
    state, so a larger budget must be measured as a separate solve.
    """
    import torch

    if cost.ndim != 2 or rows.shape != (cost.shape[0],) or cols.shape != (cost.shape[1],):
        raise ValueError("Expected an (m, n) cost and marginal vectors of lengths m and n")
    if not cost.is_cuda or any(t.device != cost.device or t.dtype != torch.float32
                               for t in (cost, rows, cols)):
        raise ValueError("QDROT requires float32 tensors on the same CUDA device")
    m, n = cost.shape
    # The extension uses two warp sums even on tiny grids, grid.y per marginal,
    # and a signed 32-bit byte count when initializing the output matrix.
    if min(m, n) < 2 or max(m, n) > 65535 or cost.numel() * 4 > 2**31 - 1:
        raise ValueError("Matrix shape exceeds the compiled QDROT kernel's supported dimensions")
    steps = index(steps)
    if not 0 < steps < 2**31 - 1:
        raise ValueError("steps must be a positive iteration count that fits the CUDA loop counter")
    mu = float(mu)
    if not math.isfinite(mu) or mu < 0:
        raise ValueError("mu must be finite and nonnegative")

    import reg_drot

    rho = 2.0
    # CUDA allocates on the current device and launches kernels on its default stream.
    with torch.cuda.device(cost.device), torch.no_grad():
        current = torch.cuda.current_stream(cost.device)
        default = torch.cuda.default_stream(cost.device)
        if current != default:
            current.synchronize()
        with torch.cuda.stream(default):
            # The C++ binding names its first marginal p and sums along tensor
            # dimension zero for it. A row-major cost is passed in its original shape.
            plan = reg_drot.quadratic_drot(cost.contiguous(), cols.contiguous(),
                                           rows.contiguous(), rho, mu / (m + n), steps, 0.0)
            if steps % 2:
                # With eps=0 the strict residual test never exits. On a final
                # zero-based even update the kernel stores X - step_size * cost.
                # Apply its fix_x recovery, normally executed only on early exit.
                plan.add_(cost, alpha=rho / (m + n)).clamp_min_(0)
        if current != default:
            default.synchronize()
    return plan
