# Inexact Riemannian proximal steps for compressed modes

The [15-second rerun](equal_time/analysis/Table%204.md) supplies the revised Table 4. It uses the same starting frames and targets with no outer attempt cap. The results below document the original capped experiment and the separate mixing study.

**How accurately must we solve the tangent problem for the next frame to improve?** We compare two stopping policies for Davis–Yin splitting (DYS), each with and without Anderson acceleration (AA). We also time ManPG-Ada and splitting with orthogonality constraints (SOC) on the same starts.

[Original capped notebook](https://colab.research.google.com/drive/1HIzohY_B66kxZliNpbqazM0SqZYPLK5D) · [Mathematical derivation](theory.md) · [Native acceptance rule](certified.cuh) · [Complete archive](results/)

## Original capped comparison on the Colab Tesla T4

The stopping rule made the largest difference to the number of starts solved. With plain DYS, switching from the residual policy to the relative error bound increased the count from 7 to 21. With Anderson mixing eligible for 48 rounds per model, it rose from 15 to 22. Every start that passed with the residual policy also passed with its certified counterpart. In both comparisons the inner cap was 2,048.

| Inner policy or baseline | Original 15 | Additional 10 | Total out of 25 | Both runs within 1 s |
|---|---:|---:|---:|---:|
| Residual DYS | 5 | 2 | 7 | 2 |
| Residual DYS + AA | 8 | 7 | 15 | 4 |
| Certified DYS | 12 | 9 | 21 | 11 |
| Certified DYS + AA | 13 | 9 | 22 | 9 |
| ManPG-Ada | 7 | 5 | 12 | 10 |
| SOC | 10 | 8 | 18 | 16 |

![Target attainment by grid size and wall-time budget](analysis/attainment.png)

All 300 trials are accounted for. There were 190 passes, 92 outer-iteration limits, 16 wall limits and two plateaus. Repetitions agreed on every pass decision. All four DYS variants met the energy and orthogonality tests on every run. Their misses came from the stationarity residual. At $n=64$, seed 11, the residual-only method plateaued at $0.0111$ after 1,025 attempts. The certified versions both passed at 150 attempts, with residuals of $0.000952$ and $0.000899$.

### When did Anderson save time?

On 21 starts that both certified solvers passed, the median paired ratio of plain to accelerated work was 2.10 for inner DYS evaluations and 1.24 for elapsed time. The table uses the ratio within each timing repetition, the median within the start, then the median across starts. Values above one favor AA.

| Grid | Both passed | AA faster | Plain / AA inner evaluations | Plain / AA seconds |
|---|---:|---:|---:|---:|
| 64 | 5 | 0 | 1.32 | 0.45 |
| 128 | 5 | 0 | 2.10 | 0.53 |
| 256 | 5 | 5 | 4.48 | 2.30 |
| 512 | 4 | 4 | 6.41 | 3.14 |
| 2,048 | 2 | 2 | 1.50 | 1.33 |

AA reduced total inner evaluations on 20 of the 21 shared successes. Its extra work includes computing Gram matrices, fitting coefficients, and checking eligibility between certificate checks. These operations can absorb the savings on small problems. Grid sizes were run in increasing order and no per-kernel profiling was performed. This crossover is specific to the tested implementations and run.

SOC passed 18 starts. Certified DYS + AA passed all 18 and four more. SOC took less time on 16 of those 18, with a median paired ratio of 2.59 for Certified DYS + AA divided by SOC. ManPG-Ada was quicker than Certified DYS + AA on 8 of their 12 joint successes. These comparisons measure time to the first verified checkpoint. Misses count in the success table and have no assigned time to solution.

### Audit of the eight flagged trials

The [initial audit](results/audit.txt) flagged eight final proposals on grid 2,048, seeds 11 and 44, for both certificate solvers and both repetitions. At each of those endpoints a new tangent solve ran out of inner rounds. The algorithm **kept the previous accepted frame** and the termination check found it already met all targets. Both the inner cap and the successful endpoint matter. Each recorded time includes the unsuccessful attempt.

The checker originally assumed that the last proposal had been taken whenever the final frame passed. The [corrected audit](analysis/verified.txt) checks the attempt count, polar retractions, backtracks, inner cap and maximum accepted error-to-drop ratio. Each flagged trial had exactly one fewer accepted update than attempts. No rejected proposal was applied. The largest recorded $E/d$ over accepted steps was 0.999979. Independent CPU calculations reproduced all 300 endpoint decisions. Only the offline checker and accompanying notebook text changed. The first-run [notebooks](frozen_notebooks) and the original result ZIP retain the historical audit.

As a conservative sensitivity check, treating all eight flagged trials as misses would reduce Certified DYS from 21 to 19 starts and Certified DYS + AA from 22 to 20. The ranking by starts solved would remain unchanged. Both certified methods would then have zero successes on the largest grid.

## What is being optimized?

For $X\in\mathbb R^{n\times4}$ we minimize

$$
F(X)=\operatorname{tr}(X^\top H X)+0.1\|X\|_1,\qquad X^\top X=I_4 .
$$

Here $H=-\Delta_h/2$ is a centered periodic difference operator on $[0,50)$. The four columns should be smooth, localized and mutually orthogonal. For reproducibility the entrywise penalty weight stays fixed as $n$ changes. These are discrete tests at different sizes.

At an orthonormal frame $X$, hold $X$ fixed while solving the convex tangent problem

$$
\min_{V\in T_X}\ m_X(V)=F(X+V)+\tfrac12\|V\|_F^2,\qquad
T_X=\{V:X^\top V+V^\top X=0\}.
$$

DYS handles three operations separately, applying shifted soft thresholding, a gradient involving $H$, and projection onto $T_X$. Each tangent problem starts from zero with $\gamma=1/(2\|H\|_2+1)$. The outer method takes $X^+=\operatorname{polar}(X+\alpha V)$ with Armijo backtracking. The nonconvex constraint enters through the changing tangent space and retraction. Convex DYS convergence applies at fixed $X$.

### Two ways to stop the inner iteration

- **Residual** requires the disagreement of the proximal outputs to fall to 5% of its initial norm and requires a descent prediction $\Delta_X(V)\le-\|V\|_F^2/4$ for a nonzero step. It checks every round. At the cap it can use the best descent prediction seen.
- **Certified** measures the achieved decrease $d=m_X(0)-m_X(V)$ and bounds the remaining model error by $E$. It accepts when $d>0$ and $E\le d$, checking rounds 1, 2 and multiples of 4. It stops if no direction qualifies at the cap. Since the best possible decrease is at most $d+E$, every accepted direction captures **at least half** of it. This fraction refers to the tangent model before retraction.
- **AA** uses depth 3, ridge factor $10^{-6}$ and a coefficient norm limit of 10. It mixes only when the current residual norm is at most the first residual norm and a fit succeeds during the first 48 rounds. Every new frame resets the history. Ordinary DYS continues thereafter. This leaves the acceptance criterion unchanged for each pair.

The [proof](theory.md) explains why an unlimited exact-arithmetic version eventually certifies a direction at a nonstationary frame and why every outer cluster point is stationary. The numerical implementation can stop sooner. The error bound gives no guarantee of global optimality or wall-time improvement.

## Matched CUDA protocol

- Each method uses five grid sizes ($64,128,256,512,2048$) with five seeds per size. Seeds 11, 22 and 33 use the 15 original binary frames. Seeds 44 and 55 contribute ten additional frames, generated from Gaussian columns by two-pass orthogonalization. The order rotates across starts and reverses on the second timing repetition.
- A start passes only if **both** repetitions reach all three targets simultaneously. Orthogonality error $\|X^\top X-I\|_F/\sqrt{4}$ must be at most $10^{-9}$ and the normalized tangent proximal residual $r(X)$ at most $10^{-3}$. Energy must be at most 1.05 times the minimum over a fixed family of feasible raised-cosine frames. The reference is attainable. Its distance from the global optimum is unknown.
- The methods share 2,000 outer attempts and a 15-second wall limit per run. The four tangent DYS variants share a 2,048-round inner cap. The [previous experiment](../riemannian/README.md) had a 64-round inner cap. The notebook changes that one constant in its staged copy of the old residual solver. The [baseline implementations](../README.md) are unchanged.
- The timer includes setup, common checks, line searches, transfers and synchronization. Compilation, warm-up, saving frames and independent verification are excluded. Checks occur initially, every 25 outer attempts, and at termination. Wall time is checked between attempts. A last attempt and verification can cross 15 seconds and still pass. A failed attempt counts in the recorded iteration count. Six consecutive intervals with negligible changes in objective and stationarity trigger a stall. No outcome is discarded.
- Paired time ratios use starts where both methods pass twice. Divide the times within each repetition, then take the median within a start and finally across starts. The time-budget plot counts both runs by the indicated deadline. Each certificate check incurs an additional Hamiltonian application and projection. The policies differ in check frequency, fallback behavior and synchronization as well as their mathematical tests.

## Why change the rule?

We [replayed five saved stops or stalls](replay.csv) from the previous study at fixed frames. At $n=64$, seed 11, plain DYS met the previous rule in six rounds with a model decrease of $3.83\times10^{-15}$. The numerically optimal decrease was about $2.50\times10^{-4}$. Certified DYS obtained $1.96\times10^{-4}$ at round 20 and Certified AA obtained $2.33\times10^{-4}$ at round 16. That earlier plateau occurred without hitting the inner cap, so simply raising the cap would leave this step unchanged.

On the five fixed frames the new rule needed 20, 68, 84, 84 and 224 rounds with DYS, compared with 16, 28, 24, 24 and 204 with AA. The ten accepted directions captured 71.6% to 94.4% of the best estimated decreases. Independent convex quadratic solves with Clarabel were consistent with the error bound across all 1,452 sampled directions. Only five reference problems underlie those checks.

## What limits progress on a fine grid?

[Follow-up in Colab](https://colab.research.google.com/drive/1WfGMvqNBtSyEabXN4IZm04hZSNddo8zo) · [Shared-model traces](window/trace.pdf) · [Follow-up GPU data](window/results/trials.csv)

Two explanations are plausible. The bound could overestimate the remaining model error, or Anderson mixing could end while the model is far from solved. The following CPU probes use archived starts and frames. Map counts exclude fitting, Fourier transforms, checking and retraction costs.

**Tightening the error bound.** Replacing the squared projected gradient norm by a quadratic form with $(I+2H)^{-1}$ gives a smaller valid upper bound, computable by Fourier transforms. The [derivation](theory.md) uses a quadratic lower model. On 15 fixed frames saved by the earlier R-AA-DYS solver, the sharper bound qualified earlier on seven and tied on eight. The total fell from 1,120 to 684 DYS evaluations. Of 15 independent QP references, 14 returned optimal and one returned optimal_inaccurate. We retained its status in the [data](curvature.csv). A repeat of that QP with tolerance $10^{-11}$ changed the estimated optimal decrease by less than $2\times10^{-11}$.

Changing a stopping test changes the subsequent frames. With 8,192 inner evaluations per trajectory at $n=2048$, the [sharper bound](curvature_path.csv) enabled 13 accepted outer steps versus nine on all three original starts. It gave lower energy and stationarity residual on all three at this budget. At the same ninth step, however, it gave higher values of both. Neither variant reached the common targets. The original 48-round mixing cutoff was used throughout this comparison.

**Keeping Anderson active longer.** A separate [CPU pilot](mix_window.csv) crossed both error bounds with two mixing cutoffs. On the original certificate, 512 rounds of mixing eligibility yielded 44, 44 and 52 accepted outer steps within 8,192 inner evaluations, compared with nine each at the 48-round cutoff. One of the three met all targets with the longer cutoff. This motivated a separate GPU comparison on $n=2048$. The cutoffs restrict how long mixing may run. Both retain only three differences and revert to ordinary DYS for the remaining rounds.

![Fraction of the optimal tangent-model decrease guaranteed by each iterate on three original starts.](window/trace.png)

The [traces](window/trace.csv) isolate a single model at a time. The accelerated paths agree on the first two frames, so the third tangent problem is identical when they diverge. For each frame we also start plain DYS at zero. The curves show $d/(d+E)$ for $d>0$ and zero when the model did not improve. At model 2, both accelerated paths finish before the first cutoff. At model 3 the longer cutoff reduces the number of evaluations from 544 to 136, 484 to 132 and 744 to 196. These numbers describe the three starting frames used to select the follow-up.

### Follow-up on the 2,048-point grid

We reran Certified DYS + AA with the two mixing cutoffs, ManPG-Ada and SOC on a new T4 session. The two accelerated versions differ only in the maximum number of inner rounds eligible for Anderson mixing. The original error bound stayed fixed. The five overlapping starts were byte-identical to those in the main run. Seeds 66, 77 and 88 were added after the CPU pilot. This exploratory study contributes 64 trials. We keep its results separate from the 25-start comparison.

| Method | Passed twice | Median seconds on the three shared successes | Misses |
|---|---:|---:|---|
| Certified AA through round 48 | 3/8 | 4.67 | Five time limits |
| Certified AA through round 512 | 3/8 | 4.82 | Five time limits |
| SOC | 3/8 | 0.67 | Five outer limits |
| ManPG-Ada | 0/8 | — | Eight outer limits |

The three passing methods solved the same starts, seeds 11, 44 and 88. Each passed one of the three additional starts. All repeat classifications agreed. The [independent CPU audit](window/analysis/verified.txt) reproduced all 64 decisions.

On those three shared successes the median paired ratio of inner evaluations was 2.81 for the shorter cutoff divided by the longer one. The paired time ratio was 0.996. The shorter cutoff used a median of 1,505 accepted mixes per passing trial and the longer one used 7,608. The measured times include these fits and synchronizations. They also include different checkpoints. The shorter cutoff reached a failed inner attempt at outer attempts 33–35 and passed on its retained frame in all six successful runs. The longer cutoff passed at the scheduled check at 50, with no inner cap hits. The actual first time each trajectory met the target between checks is unknown.

On all five missed starts the longer cutoff gave a smaller residual in both repetitions. The median residual across those ten timed-out runs went from 0.00391 to 0.00126, still above the target of 0.001. The ordering also holds at the [last recorded checkpoints within 15 seconds](window/analysis/within_15s.csv). The extra mixing improved progress without changing the pass count under this budget.

[Per-start outcomes](window/analysis/by_start.csv) · [Paired timings](window/analysis/paired.csv) · [All follow-up runs and sources](window/results/)

## Implications for the reading report

**Section 4.** Use the Anderson examples to distinguish work per step, total evaluations and time to a checked solution. The fixed-model traces illustrate why ending mixing after a few dozen rounds can matter.

**Section 5.** Keep the transport experiment as the example of simple parallel operators. In compressed modes the stencil is cheap, while Anderson adds reductions, fits and synchronization. The measured crossover is a reason to report the cost of the full method.

**Section 6.** Start with the stalled example, derive the half-decrease rule, and place the convex DYS argument inside a tangent model. Then show the main table and briefly report the cutoff comparison. The strongest evidence concerns the stopping rule. The stationarity argument applies to the idealized algorithm. No numerical pass establishes global optimality. The finer curvature bound can stay in the supporting material.

## Reproducing the evidence

Both GPU notebooks embed the CUDA C++17 source and the original binary starts. Run all cells on a GPU runtime. The final cell downloads a ZIP of the exact timed sources, hardware manifest, checkpoints, trials, frames, native tests and CPU audit. Run the commands below from this directory. Skip the import commands when using the archived results. The importer refuses to replace different files. Python analysis needs NumPy, SciPy, pandas and Matplotlib. Independent QP checks also use CVXPY and Clarabel.

~~~sh
python make_colab.py
python window/make_window.py
python import_results.py PATH_TO_MAIN_ZIP
python import_results.py --window PATH_TO_FOLLOWUP_ZIP
python verify_inexact.py results
python window/results/source/verify_inexact.py window/results
python summarize.py
python plot_results.py
python window/summarize_window.py
python replay.py --reference
python curvature.py --reference
python curvature_path.py
python mix_window.py
python window/trace.py
~~~

The frozen main ZIP contains the original audit flags. Run the current local verifier as shown above to check the distinction between attempted and accepted steps. The follow-up summary also runs the corrected verifier. The updated main Colab notebook and both current local notebooks include this correction.

The [per-start table](analysis/by_start.csv) includes the terminal statuses of both repeats. The [paired table](analysis/paired.csv) gives each comparison's denominator, including the starts passed only by A or only by B, and uses A divided by B for time and work. [All trial records](results/trials.csv) include misses. The per-start time to pass is blank on any miss.
