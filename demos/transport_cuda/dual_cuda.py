"""CUDA L-BFGS on the smooth dual of quadratically regularized transport.

Blondel, Seguy and Rolet derive the dual and primal recovery formula:
https://proceedings.mlr.press/v84/blondel18a.html
An earlier GPU benchmark used this dual with PyTorch L-BFGS on a Tesla V100:
https://github.com/WangZesen/Regularized-DROT#gpu-benchmark
"""

import math
import operator

import torch


@torch.no_grad()
def solve_dual_cuda(cost, rows, cols, mu, steps, *, return_work=False):
    """Return the current FP32 transport plan after at most ``steps`` iterations.

    ``cost`` is an m by n matrix. ``rows`` and ``cols`` are the nonnegative
    prescribed marginals of equal total mass. All inputs are contiguous FP32
    tensors on one CUDA device. The primal quadratic penalty is mu/2 * ||P||².
    A finite-budget result can still have marginal error.

    The plan, potentials, analytic gradient and L-BFGS history stay on the GPU.
    PyTorch's strong-Wolfe search reads scalar losses and directional derivatives
    on the host, synchronizing CUDA as it decides whether to try another step.
    When return_work is true, also return the number of optimizer iterations
    attempted and the number of objective/gradient closure evaluations.
    Reconstructing the final plan is included in the solve time and does not
    call the closure.
    """
    if cost.ndim != 2 or min(cost.shape) == 0:
        raise ValueError("cost must be a nonempty matrix")
    m, n = cost.shape
    if rows.shape != (m,) or cols.shape != (n,):
        raise ValueError("marginal lengths must match the dimensions of cost")
    for tensor in (cost, rows, cols):
        if not tensor.is_cuda or tensor.device != cost.device:
            raise ValueError("inputs must be on the same CUDA device")
        if tensor.dtype != torch.float32 or not tensor.is_contiguous():
            raise ValueError("inputs must be contiguous FP32 tensors")
    mu = float(mu)
    steps = operator.index(steps)
    if not math.isfinite(mu) or mu <= 0 or steps < 0:
        raise ValueError("mu must be finite and positive and steps nonnegative")

    potentials = cost.new_zeros(m + n, requires_grad=True)

    def plan_at_potentials():
        u, v = potentials.split((m, n))
        # Orthogonal projection onto sum(u) == sum(v) fixes the arbitrary
        # offset (u + c, v - c). This treats the two marginals symmetrically.
        offset = (u.sum() - v.sum()) / (m + n)
        u, v = u - offset, v + offset
        plan = (u[:, None] + v[None, :]).sub_(cost).clamp_min_(0).div_(mu)
        return u, v, plan

    closure_evaluations = 0

    @torch.no_grad()
    def closure():
        nonlocal closure_evaluations
        closure_evaluations += 1
        u, v, plan = plan_at_potentials()
        # The negative dual is mu/2 * ||P||² - <rows,u> - <cols,v>.
        # Its derivatives are the two marginal defects, including at zero slack.
        grad_u = plan.sum(dim=1) - rows
        grad_v = plan.sum(dim=0) - cols
        # Differentiate the gauge projection used in plan_at_potentials.
        offset = (grad_u.sum() - grad_v.sum()) / (m + n)
        potentials.grad = torch.cat((grad_u - offset, grad_v + offset))
        flat_plan = plan.view(-1)
        return (mu / 2) * flat_plan.dot(flat_plan) - rows.dot(u) - cols.dot(v)

    iterations = 0
    if steps:
        optimizer = torch.optim.LBFGS(
            [potentials],
            max_iter=steps,
            max_eval=1 + 26 * steps,
            tolerance_grad=0.0,
            tolerance_change=0.0,
            history_size=20,
            line_search_fn="strong_wolfe",
        )
        optimizer.step(closure)
        iterations = int(optimizer.state[potentials]["n_iter"])
    plan = plan_at_potentials()[2]
    if return_work:
        return plan, {"actual_iterations": iterations,
                      "closure_evaluations": closure_evaluations}
    return plan
