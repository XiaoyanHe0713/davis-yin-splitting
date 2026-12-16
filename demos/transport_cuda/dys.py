"""Splitting methods for balanced quadratically regularized transport.

Both methods first project onto the affine marginal equations. DYS takes a
gradient step on the smooth objective before clipping. DRS incorporates the
same objective into the orthant prox. Both return the nonnegative shadow.
"""
from operator import index

import numpy as np


def step_size(shape, mu):
    # Use the DROT paper's inverse-size scale, capped inside the DYS bound.
    return min(2.0 / sum(shape), 1.0 / mu)


def solve_dys_numpy(cost, rows, cols, mu, steps):
    """Reference Davis--Yin iteration from zero with an explicit gradient."""
    return _solve_numpy(cost, rows, cols, mu, steps, drs=False)


def solve_drs_numpy(cost, rows, cols, mu, steps):
    """Reference unrelaxed Douglas--Rachford iteration with the joint prox."""
    return _solve_numpy(cost, rows, cols, mu, steps, drs=True)


def _solve_numpy(cost, rows, cols, mu, steps, *, drs):
    steps = index(steps)
    if steps < 1:
        raise ValueError("steps must be positive")
    if not np.isfinite(mu) or mu <= 0:
        raise ValueError("mu must be positive and finite")
    m, n = cost.shape
    gamma = step_size(cost.shape, mu)
    z = np.zeros_like(cost)
    drs_scale = 1.0 / (1.0 + gamma * mu)
    for _ in range(steps):
        dr = (rows - z.sum(axis=1)) / n
        dc = (cols - z.sum(axis=0)) / m
        x = z + dr[:, None] + dc[None, :] - dr.mean()
        reflected = 2*x - z
        if drs:
            plan = np.maximum(reflected - gamma*cost, 0) * drs_scale
        else:
            plan = np.maximum(reflected - gamma*(cost + mu*x), 0)
        z += plan - x
    return plan


CUDA_UPDATE = r"""
extern "C" __global__
void transport_step(float* z, float* plan, const float* cost,
                    const float* dr, const float* dc, const float* grand,
                    int m, int n, float gamma, float mu) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= m || j >= n) return;
    long long k = (long long)i * n + j;
    float x = z[k] + dr[i] + dc[j] - grand[0];
    float y = fmaxf(2.0f*x - z[k] - gamma*(cost[k] + mu*x), 0.0f);
    plan[k] = y;
    z[k] += y - x;
}
"""


def solve_dys_cuda(cost, rows, cols, mu, steps):
    """Take fixed-budget FP32 steps from zero on the current PyTorch stream."""
    import cupy as cp
    import torch

    m, n = cost.shape
    gamma = np.float32(step_size((m, n), mu))
    kernel = cp.RawKernel(CUDA_UPDATE, "transport_step")
    with cp.cuda.Device(cost.device.index):
        with cp.cuda.ExternalStream(torch.cuda.current_stream(cost.device).cuda_stream):
            c, a, b = (cp.from_dlpack(t) for t in (cost, rows, cols))
            z = cp.zeros_like(c)
            plan = cp.empty_like(c)
            grid = ((n + 31)//32, (m + 7)//8)
            for _ in range(steps):
                dr = (a - z.sum(axis=1)) / np.float32(n)
                dc = (b - z.sum(axis=0)) / np.float32(m)
                kernel(grid, (32, 8), (z, plan, c, dr, dc, dr.mean(),
                                       np.int32(m), np.int32(n), gamma, np.float32(mu)))
            return torch.from_dlpack(plan)
