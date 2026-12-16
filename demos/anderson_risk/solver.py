"""Plain and safeguarded type-II Anderson iterations on the same DYS map."""

from collections import deque
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np


class AndersonHistory:
    """Keep successive differences of states and of G(z) = z - T(z)."""

    def __init__(self, memory=3, ridge=1e-6):
        if memory < 1 or not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("memory and ridge must be positive")
        self.ridge = ridge
        self.columns = deque(maxlen=memory)
        self.previous_z = None
        self.previous_g = None

    def record(self, z, residual):
        if self.previous_z is not None:
            s = z - self.previous_z
            y = residual - self.previous_g
            self.columns.append((y, s - y, np.vdot(s, s)))
        self.previous_z = z.copy()
        self.previous_g = residual.copy()

    def candidate(self, z, residual, return_model=False):
        # Normal equations for min ||G-Yq||² + rho (||S||²+||Y||²) ||q||².
        proposal = z - residual
        model = residual.copy() if return_model else None
        m = len(self.columns)
        if m:
            gram = np.empty((m, m))
            rhs = np.empty(m)
            for i, (yi, _, _) in enumerate(self.columns):
                rhs[i] = np.vdot(yi, residual)
                for j in range(i + 1):
                    gram[i, j] = gram[j, i] = np.vdot(yi, self.columns[j][0])
            scale = gram.trace() + sum(col[2] for col in self.columns)
            if scale > 0:
                gram.flat[::m + 1] += self.ridge * scale
                coeffs = np.linalg.solve(gram, rhs)
                for coeff, (y, delta_map, _) in zip(coeffs, self.columns):
                    proposal -= coeff * delta_map
                    if return_model:
                        model -= coeff * y
        return (proposal, model) if return_model else proposal


@dataclass
class Checkpoint:
    maps: int
    accepted: int
    rejected: int
    relative_residual: float
    absolute_residual: float
    seconds: float
    step: object
    z: np.ndarray
    passed: bool


@dataclass
class SolveResult:
    checkpoints: dict
    last: Checkpoint
    diagnostics: list


def solve(p, *, memory=0, tolerances=(1e-3,), max_maps=1000, gamma=None,
          ridge=1e-6, safeguard_scale=1.0, safeguard_power=0.1, probe_at=()):
    """Evaluate G once per production iteration; each tolerance is a first hit.

    If specified, probe_at contains zero-based iteration indices for an untimed
    diagnostic replay. Its two extra map calls per sample are counted separately.
    """
    targets = sorted(set(tolerances), reverse=True)
    if not targets or any(not np.isfinite(t) or t <= 0 for t in targets):
        raise ValueError("at least one finite positive tolerance is required")
    if max_maps < 1 or memory < 0 or not np.isfinite(safeguard_scale) or safeguard_scale < 0:
        raise ValueError("invalid iteration or safeguard settings")
    if not np.isfinite(safeguard_power) or safeguard_power <= 0:
        raise ValueError("safeguard_power must be positive (exponent = 1 + safeguard_power)")
    if gamma is None:
        gamma = p.step_size
    if not np.isfinite(gamma) or gamma <= 0 or gamma >= 2.0 / p.lipschitz:
        raise ValueError("DYS requires a step size strictly between 0 and 2/L")
    probes = set(probe_at)
    if probes and not memory:
        raise ValueError("same-state probes require Anderson history")
    checkpoints, diagnostics = {}, []
    accepted = rejected = 0
    first_norm = None
    start = perf_counter()
    history = AndersonHistory(memory, ridge) if memory else None
    z = p.initial_state()
    for k in range(max_maps):
        step = p.step(z, gamma)
        residual = step.residual
        norm = float(np.linalg.norm(residual))
        if not np.isfinite(norm):
            raise FloatingPointError(f"nonfinite residual at map {k + 1}")
        if first_norm is None:
            first_norm = norm
        rel = norm / first_norm if first_norm else 0.0
        passes = rel <= targets[-1]
        new_hits = [t for t in targets if t not in checkpoints and rel <= t]
        if new_hits or passes or k + 1 == max_maps:
            last = Checkpoint(k + 1, accepted, rejected, rel, norm,
                              perf_counter() - start, step, z, passes)
            for target in new_hits:
                checkpoints[target] = replace(last, passed=True)
        if passes or k + 1 == max_maps:
            break
        if history is None:
            z = z - residual
            continue
        history.record(z, residual)
        if k == 0:
            z = z - residual
            continue
        gate = safeguard_scale * (accepted + 1) ** (-1 - safeguard_power)
        accept = rel <= gate
        if k in probes:
            plain = z - residual
            trial, model = history.candidate(z, residual, return_model=True)
            plain_step = p.step(plain, gamma)
            trial_step = p.step(trial, gamma)
            plain_norm = float(np.linalg.norm(plain_step.residual))
            trial_norm = float(np.linalg.norm(trial_step.residual))
            diagnostics.append(dict(
                iteration=k, production_map=k + 1, extra_probe_maps=2,
                accepted=accept, safeguard_threshold=gate, current_relative=rel,
                model_relative=np.linalg.norm(model) / first_norm,
                plain_next_relative=plain_norm / first_norm,
                anderson_next_relative=trial_norm / first_norm,
                plain_clipped=plain_step.clipped_eigenvalues,
                anderson_clipped=trial_step.clipped_eigenvalues,
            ))
            z = trial if accept else plain
        elif accept:
            z = history.candidate(z, residual)
        else:
            z = z - residual
        accepted += int(accept)
        rejected += int(not accept)
    for target in targets:
        if target not in checkpoints:
            checkpoints[target] = replace(last, passed=False)
    return SolveResult(checkpoints, last, diagnostics)
