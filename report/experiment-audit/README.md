# Audit of the Davis–Yin experiments

The most convincing comparison in Section 6 changes the inner stopping rule while keeping the outer method and starts fixed. The data also show how much the choice of computational budget matters when comparing different solvers.

## Current Table 4

The [15-second rerun](../../demos/compressed_modes_cuda/inexact/equal_time/analysis/Table%204.md) removed the outer attempt cap for all six methods. Restricting its records to 2,000 attempts reproduced all 150 original decisions. Continuing beyond that point gave nine more starts to ManPG-Ada, four to SOC and one to residual DYS with AA. SOC and certified DYS with AA solved the same 22 starts. SOC was faster on 17.

The analysis below documents the original capped runs and the separate mixing experiment. Use [the equal-time data](../../demos/compressed_modes_cuda/inexact/equal_time/analysis/table4.csv) for the grid entries in the revised table.

## Original comparison and the mixing follow-up

### 1. Which cap mattered?

The code applied both limits to all methods. A single attempt can include up to 2,048 inner DYS rounds, whereas SOC performs a sweep and ManPG-Ada performs a proximal step with its own subproblem and line search. All 14 SOC misses and 26 ManPG-Ada misses reached 2,000 attempts in 0.96–1.49 s and 1.18–1.90 s respectively. All 14 certified misses stopped at the 15 s limit. The longest certified success took 7.62 s.

| Both repetitions passed by | SOC | ManPG-Ada | Certified DYS | Certified DYS + AA |
|---|---:|---:|---:|---:|
| 1 s | 16 | 10 | 11 | 9 |
| 1.5 s | 18 | 12 | 12 | 14 |
| 2 s | 18 | 12 | 14 | 16 |
| 5 s | 18 | 12 | 16 | 20 |
| Recorded exit | 18 | 12 | 21 | 22 |

These are [observed successes out of 25](attainment.csv) by a deadline, computed from the two recorded exit times per start. The project's time_budget.csv has rows for 1 and 2 seconds. The 1.5 s row here was calculated from the raw trials. Every SOC miss had already stopped by 1.5 s. The new experiment above addresses this limitation by allowing all six methods to run until the common deadline, success or an earlier solver stop.

### 2. What was certified at the largest grid?

[The CUDA driver](../../demos/compressed_modes_cuda/inexact/bench_inexact.cu) checks the current frame on exit, including after an unsuccessful attempt. A failure of the inner test leaves the previous accepted frame unchanged. The original checker applied the acceptance test to the failed direction before reaching the saved-frame check. Its 292/300 figure counts verified trials, not successful solves. The revised checker accounts for the failed attempt and tests the saved frame against the original three targets.

An additional [independent calculation](checked_frames.csv) solved the ten symmetric multiplier equations for the tangent stationarity measure directly from the binary frames. All eight flagged trials met the energy and orthogonality limits and had stationarity between 0.000225 and 0.000547 against a limit of 0.001. These are seeds 11 and 44, two methods and two repetitions. Keeping them gives 21 and 22 successes. Excluding all such exits gives 19 and 20. Both comparisons favor the certified stopping rule over the residual versions at 7 and 15.

On the ten additional starts from seeds 44 and 55 the plain residual and certified methods solved 2 and 9. With AA the counts were 7 and 9. Omitting the retained-frame cases reduces both 9s to 8. The seeds were new relative to the pilot. The five grids reuse the two seed labels.

### 3. The speedup changes with grid size

[Plain time divided by AA time](plain_over_aa.csv) was computed within each repetition, then summarized by the median within each start and across shared successful starts.

| Grid | Shared successes | Median | Range |
|---:|---:|---:|---:|
| 64 | 5 | 0.45 | 0.41–0.93 |
| 128 | 5 | 0.53 | 0.25–0.74 |
| 256 | 5 | 2.30 | 1.24–8.44 |
| 512 | 4 | 3.14 | 1.47–3.42 |
| 2,048 | 2 | 1.33 | 1.27–1.39 |

The pooled median is 1.24. Omitting the two largest-grid shared successes changes it to 0.93. The direction within each remaining grid is unchanged.

### 4. What does the 0.996 ratio mean?

[The mixing follow-up](short_over_long.csv) uses time with 48 eligible rounds divided by time with 512. At the three shared successful starts, the shorter window was checked after failed attempts 33, 34 and 35. The longer window was checked at scheduled attempt 50. The median time ratio of 0.996 and evaluation ratio of 2.81 describe the observed runs including failed work. The first time each trajectory met the target between checks is unknown.

## Table 1

### 5. A tighter calibration step

The original bound was valid. In isometric off-diagonal coordinates the smooth Hessian is $\mu I+B^\top D B$, with $0<D_{ii}\le 1$ and equality at zero prediction error. Each of the three matrices $B$ has [full row rank](row_rank.csv). To see this, repeatedly select columns with just one remaining nonzero. In any linear dependence, that row must have zero coefficient. Four rounds remove all 8,192 rows in each matrix. Thus the linear system $Bz=b-\mathbf 1$ has a solution on the unit-diagonal affine space. At this point $D=I$, so the global constant for the implemented smooth extension is $L_*=\mu+\lambda_{\max}(BB^\top)$. The point need not be PSD.

The new CPU runs used the same seeds, start, solvers, safeguard and relative residual targets. They balanced the order of the four method and step combinations over four repetitions each. Setup, spectral estimation and final validation were outside the timed solves. Timings are medians per method and seed. The speedup is the ratio of those medians. All 48 solves reached both targets.

| Seed | Original bound | Spectral $L_*$ | Original $\gamma L_*$ | Original-step speedup in rerun | Tighter-step speedup | Tighter-step maps, plain / AA |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 3.890 | 1.939 | 0.798 | 3.70× | 2.94× | 170 / 51 |
| 22 | 3.867 | 1.953 | 0.808 | 3.56× | 2.86× | 169 / 53 |
| 33 | 3.883 | 2.012 | 0.829 | 3.39× | 3.04× | 177 / 53 |

The table above uses the stricter target $10^{-4}$. The initial residual depends on the step. An independent accuracy measure helps here. With the tighter step, every relative objective interval width was below $1.15\times10^{-7}$ at the strict target. The statement that AA always took less than a third of the time holds for the original Table 1 medians. It fails on two of three seeds with the tighter step.

### 6. Safeguard and timing variation

The original safeguard skipped mixing 18, 17 and 15 times for seeds 11, 22 and 33. The fallback uses the ordinary step without evaluating a trial AA state. At the tighter step the counts were 5, 6 and 6. TV used one image. At the stricter TV target, four runs spanned 2.63–3.47 s for DYS and 2.49–2.57 s for AA. The respective map counts were always 116 and 78.

## Tables 2 and 3

### 7. Solver work and accuracy checks

At $64\times48$ and $\lambda=0$, the [graph timing breakdown](graph_breakdown.csv) gives solver-only medians of 0.040 s for DYS and 0.190 s for hybrid FW. Including checks gives 0.361 and 0.385 s. The corresponding median check times were 0.321 and 0.194 s. Each median was taken separately. Table 3 measures time to a verified plan. At $16\times12$ and $\lambda=0$, the checks accounted for about 90% of DYS time and only 3% of FW time.

### 8. Interpreting the largest quadratic transport run

The [quadratic timing breakdown](quadratic_breakdown.csv) gives 36.246 s for QDROT and 6.729 s for DYS. The 5.39× ratio combines twice the first passing tested budget and 2.69× the amortized time per update including setup. At 16,384 QDROT met the marginal targets but its gap was $1.374\times10^{-4}$ against $10^{-4}$. The next tested budget was 32,768. The first passing iteration is unknown.

L-BFGS returned after 2,069 iterations and 2,123 objective-gradient evaluations under a 32,768 budget. The log does not identify the internal exit criterion. The matched DRS comparison uses $\gamma\mu=8/(m+n)$, so the bound on the difference of proposals from the same state ranges from 1.65% to 0.13% of the DRS move. Shared kernels and equal tested budgets also contribute to the similar timings. The bound alone does not predict complete trajectories.

## Reproducing this audit

Run the scripts in this directory with Python, NumPy, pandas and SciPy. They read from the project's demos folder and write their own CSV files beside the scripts. Running them again replaces these audit CSVs.

- [audit_trials.py](audit_trials.py) computes the retrospective comparisons, checks the saved frames independently and tests rank. It uses the archived GPU results.
- [calibration_steps.py](calibration_steps.py) runs the original and tighter steps on the CPU. See the [norm estimates](norms.csv), [trial measurements](timings.csv) and [comparison](comparison.csv).
