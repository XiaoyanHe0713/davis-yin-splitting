# Reproducing the Davis–Yin experiments

[Project overview](README.md) · [Report](report/davis-yin-splitting.pdf) · [Experiment index](#find-an-experiment)

This guide follows the numbering in the report. The saved CPU and GPU runs are included. Start with a separate working copy for any commands that regenerate outputs.

## Setup

Clone the repository or extract GitHub's source ZIP. Keep the directory structure intact. For the analysis scripts, use Python 3.12 and install the dependencies from the repository root.

~~~sh
python -m pip install -r requirements.txt
~~~

See [CPU experiments and checks](#cpu-experiments-and-checks) for the C# solver and [GPU runs](#gpu-runs) for Colab. To verify the original files before regenerating results, run `sha256sum -c SHA256SUMS.txt` from the repository root in a shell with GNU coreutils.

## Rebuild the PDF

From `report/`, run `tectonic report.tex` or run `pdflatex report.tex` twice. The output is `report.pdf`. The three PDF figures are beside the TeX file. The two color-transfer images are under `demos/transport_cuda/`, where the TeX source expects them.

## Find an experiment

| Report | Folder under `demos/` | Start here | Saved evidence |
|---|---|---|---|
| 4.3 and 4.4 · Image deblurring | `anderson_tv/` | `run.py` builds the C# solver | Two benchmark CSVs and `diagnostic_1024.csv` |
| 4.3 and 4.4 · Correlation calibration | `anderson_risk/` | `run.py` | [Table 1 timings](report/experiment-audit/timings.csv), original `results.csv` and `diagnostics.csv` |
| 5.1 · Quadratic transport | `transport_cuda/` | `Color transport on CUDA.ipynb` | `matched_cuda_summary.csv`, trials and budget scan |
| 5.2 · Graph-regularized transport | `transport_cuda/` | `Graph color transfer on CUDA.ipynb` | `graph_cuda_results/` contains the final comparison and raw archive |
| 6.1 · Figure 3 | `compressed_modes_cuda/inexact/equal_time/` | [plot_modes.py](demos/compressed_modes_cuda/inexact/equal_time/plot_modes.py) | [Compressed modes](report/compressed-modes.pdf), grid 64, seed 11 |
| 6.3 · Stalled step | `compressed_modes_cuda/inexact/` | `python replay.py --reference` | `replay.csv` and the earlier frames in `../riemannian/results/` |
| 6.4 · Table 4, 15 seconds per run | `compressed_modes_cuda/inexact/equal_time/` | [Table 4 - Equal 15 seconds.ipynb](demos/compressed_modes_cuda/inexact/equal_time/Table%204%20-%20Equal%2015%20seconds.ipynb) | [Comparison](demos/compressed_modes_cuda/inexact/equal_time/analysis/Table%204.md), 300 trials, checkpoints, 25 starts and 300 final frames |
| 6.4 · Original column only | `compressed_modes_cuda/inexact/` | `Inexact Riemannian splitting on CUDA.ipynb` | Original 300 trials with a 2,000-attempt cap |
| Supplement · Longer mixing | `compressed_modes_cuda/inexact/window/` | `Anderson mixing cutoff on CUDA.ipynb` | Separate 64-trial comparison with the original cap |

## Reproduce Figure 3

From the repository root, run this command with NumPy and Matplotlib installed.

~~~sh
python -B demos/compressed_modes_cuda/inexact/equal_time/plot_modes.py --output report/compressed-modes.pdf
~~~

The left panel uses one orthonormal frame minimizing the unpenalized kinetic energy on the periodic 64-point grid. Its columns are the normalized constant, first cosine, first sine and second cosine. The second sine has the same eigenvalue as the last column, so this choice is not unique. The right panel uses the signed columns in the [stored frame](demos/compressed_modes_cuda/inexact/equal_time/results/frames/64_11_1_Certified.bin) returned by certified DYS without AA. Both repetitions have identical frames. Both plots repeat the first sample at position 50 to close the ring.

The script checks orthogonality and the saved objective. It also computes kinetic energy and the shortest cyclic window containing at least 99% of each squared column norm. The four displayed Fourier profiles need 64, 57, 57 and 60 grid points. Each computed profile needs nine. For this comparison the kinetic energy increases from 0.04726 to 0.28843 while the entrywise one-norm falls from 29.57 to 11.36.

## Section 6 background

The [tangent model and stationarity argument](demos/compressed_modes_cuda/inexact/theory.md) give the details behind Sections 6.2 and 6.3. Section 6.3 compares two stopping points on a single ordinary DYS sequence. The [replay script](demos/compressed_modes_cuda/inexact/replay.py) takes the final frame of a stalled run and holds it fixed. Run `python -B replay.py --reference` from the `demos/compressed_modes_cuda/inexact/` directory in a working copy with NumPy, CVXPY and Clarabel installed. The command regenerates [replay.csv](demos/compressed_modes_cuda/inexact/replay.csv).

For the Section 6.3 replay on page 11, select the row where `n=64`, `seed=11`, `source_arm=R-DYS` and `inner=DYS`.

- The residual test first passes at `first_old` (round 6). Read `old_relative_gap`, `old_direction_norm` and `old_drop` for the residual relative to the first round, the size of the proposed step and the model decrease. The required descent scales with the squared step norm.
- The certificate first holds at `first_bound` (round 19). The first scheduled pass is `first_scheduled` (round 20). Compare `cert_bound` with `cert_drop` and divide `cert_drop` by `reference_drop` to reproduce the 78.3% share.
- Clarabel provides an independent estimate of the best model decrease on this fixed frame. Neither rule needs that estimate. Table 4 measures complete runs from the starting frames.

For Section 6.4, compare the Residual and Certified rows at grid 64, seed 11 in [the full runs](demos/compressed_modes_cuda/inexact/equal_time/results/trials.csv). The two methods start from the same original frame and run without AA. The residual policy meets the objective target by attempt 25 but stalls at 1,025, with a stationarity measure of 0.01107. Its final frame is byte-identical to the one used for the inner replay. The certified policy passes all targets at attempt 150 with a stationarity measure of 0.00095155. Both repetitions agree. This is a comparison of complete runs from the common start. The inner replay by itself does not advance the frame.

## Reproduce Table 4

The [equal-time experiment](demos/compressed_modes_cuda/inexact/equal_time/analysis/Table%204.md) uses all 25 original starting matrices and the same accuracy targets. Each of six methods has 15 seconds per repetition with no outer attempt limit. A start passes if both repetitions meet the targets within the deadline. All DYS methods retain their inner limit of 2,048 rounds. Late checks, failed attempts and stalls remain in the evidence.

The objective test uses the full objective including the sparsity penalty. The driver stops a run as stalled after six consecutive intervals with negligible changes in both the objective and stationarity. The [driver](demos/compressed_modes_cuda/inexact/equal_time/results/source/bench_inexact.cu) uses the scaled tolerances defined in [the comparison routine](demos/compressed_modes_cuda/inexact/equal_time/results/source/bench.cu).

To check the effect of failed inner solves and stalls on Table 4, group [the 300 trials](demos/compressed_modes_cuda/inexact/equal_time/results/trials.csv) by method, grid size and seed. Both repetitions must qualify. Crediting every stall as a pass adds seven starts for residual DYS and three with AA. The [per-start decisions](demos/compressed_modes_cuda/inexact/equal_time/analysis/by_start.csv) identify two retained-frame successes for each certified method at n = 2048, seeds 11 and 44. Reclassifying only those exits as failures gives 19 and 20 successes for the certified methods, compared with 21 for ManPG-Ada and 22 for SOC. Omitting those starts for all methods gives ties at 19/23 and 20/23. Table 4 counts all verified endpoints that met the targets on time in both repetitions.

For the timing comparison in Section 6.4, use the [paired times](demos/compressed_modes_cuda/inexact/equal_time/analysis/paired_times.csv) for Certified and Certified-AA. Divide the time without AA by the time with AA for each repetition and average the two ratios for each shared success. This equals the median of two ratios reported by the script. For the SOC comparison divide the SOC time by the certified AA time in each repetition. The first two grids contribute 10 starts and the last three contribute 11. To compare work on the smallest grid, match the inner_rounds column by seed and repetition for these two methods at n = 64 in the trial file.

Run the following commands from `demos/compressed_modes_cuda/inexact/equal_time/` in a working copy of this repository with Python, NumPy and SciPy. The first command verifies the raw Colab download against the uploaded notebook and original cohort, checks every endpoint on the CPU and regenerates all comparisons. The second writes the [LaTeX table](demos/compressed_modes_cuda/inexact/equal_time/analysis/table4.tex) and the accompanying summary.

~~~sh
python -B import_equal_time.py table4_equal_15s.zip
python -B make_table.py
~~~

- [Counts by grid](demos/compressed_modes_cuda/inexact/equal_time/analysis/table4.csv) and [paired times](demos/compressed_modes_cuda/inexact/equal_time/analysis/paired_times.csv) support the main comparison.
- [The 2,000-attempt checkpoint](demos/compressed_modes_cuda/inexact/equal_time/analysis/cap_effect.csv) isolates the extra successes after the old limit. [The per-trial file](demos/compressed_modes_cuda/inexact/equal_time/analysis/beyond_2000_trials.csv) lists all 92 continuations.
- The [local CPU audit](demos/compressed_modes_cuda/inexact/equal_time/analysis/local_verification.txt) covers all 300 endpoints, including the eight trials where a failed inner solve left an acceptable frame unchanged.
- To repeat the GPU run, use the [15-second Colab notebook](https://colab.research.google.com/drive/1wF2-DA534wCpnPRcK_MV1V0nxdw9gITc) or upload the bundled notebook to a fresh T4 runtime. Choose **Run all**. The last cell downloads a ZIP with the timed source, numerical outputs and checks. Keep a new download separate from the saved reference runs.

## Experiment settings for Tables 1–4

- **Table 1.** We timed the CPU runs after warm-up on an Intel Core Ultra 9 386H, with up to four TV workers and one BLAS thread for calibration. To generate the calibration data, we increased the off-diagonal correlations of a six-factor model by 20%, added noise and further corrupted 6% of the reports. Each solver used a step of 1.6 divided by a gradient Lipschitz bound. For the row-sum setting, [the bound routine](demos/anderson_risk/problem.py) tries the all-ones weight vector and five power refinements, keeping the smallest weighted maximum row sum. For the spectral setting, [the comparison script](report/experiment-audit/calibration_steps.py) computes the largest eigenvalue of the observation Gram matrix. Both settings add the quadratic penalty coefficient μ to obtain the final bound. At a relative residual of 10⁻⁴, the relative gap between objective bounds was below 1.15 × 10⁻⁷ in every spectral run.
- **Table 2.** We grouped the photograph colors into occupied RGB cubes. For the authors' QDROT code, we used a step numerator of 2 and a regularization input of μ/(m+n). On the largest plan the gap at 16,384 QDROT updates was 1.37 × 10⁻⁴, just above the target.
- **Table 3.** For both values of λ we used weighted median-cut palettes centered at the target mean. DYS used a step of 1.8 divided by a Lipschitz bound for the gradient of the smooth objective. A dual bound for the linearized minimum certified the gap on the rounded plan. For the 16 × 12 graph problem, we retimed both solvers after Frank–Wolfe missed the target at its initial limit of 2,048 updates. See the [graph transport notebook](https://colab.research.google.com/drive/1OPxT1SHOPfP0Z5hYOVC1FSAEfBtKjzUx).
- **Table 4.** Each inner Anderson solve used memory 3 and a regularization parameter of 10⁻⁶. The [convergence argument](demos/compressed_modes_cuda/inexact/theory.md) explains the uniform step bound and the conclusion about limit points. Use the [15-second rerun](https://colab.research.google.com/drive/1wF2-DA534wCpnPRcK_MV1V0nxdw9gITc) for the main results. The [original comparison](https://colab.research.google.com/drive/1HIzohY_B66kxZliNpbqazM0SqZYPLK5D) and [mixing experiment](https://colab.research.google.com/drive/1WfGMvqNBtSyEabXN4IZm04hZSNddo8zo) used the earlier outer attempt limit.

## Additional checks in Sections 4–6

The [experiment audit](report/experiment-audit/README.md) covers step sizes in calibration, transport timings and the earlier compressed-modes experiment. Table 1 uses the [strict TV runs](demos/anderson_tv/benchmark_1024_strict.csv) at a relative residual of 10⁻³ and the [balanced calibration comparison](report/experiment-audit/comparison.csv) at 10⁻⁴. The latter includes both step sizes, each with four repetitions per method and seed. The [bound calculations](report/experiment-audit/norms.csv) give each step before rounding. The [earlier two-run results](demos/anderson_risk/results.csv) remain available for the Figure 1 checks. Their evaluation counts agree with the rerun.

To reproduce Section 4.4, take the median time for each method, step and seed. Divide each median by that method's number of evaluations to obtain its average cost per evaluation. Divide the AA cost by the DYS cost and subtract one to obtain the fractional overhead c. The fraction of evaluations that must be saved to break even is c/(1+c). Use unrounded timings throughout. For the spectral step, overhead ranges from 9.7% to 13.3% and savings in evaluations range from 68.6% to 70.1%.

Run these from the repository root with the Python dependencies below. Use a working copy so you can preserve the supplied CSVs.

- Run `python report/experiment-audit/audit_trials.py` to reproduce the original capped comparisons, mixing-window statistics and transport timing breakdowns.
- Run `python report/experiment-audit/calibration_steps.py` to repeat the CPU step-size test. The [comparison](report/experiment-audit/comparison.csv) and [individual timings](report/experiment-audit/timings.csv) are included.

## CPU experiments and checks

Use Python 3.12 and install the analysis packages with `python -m pip install -r requirements.txt` from this folder. The TV launcher also needs Windows .NET Framework 4.x, Mono or a .NET SDK version 6 or later. Run each command from the indicated experiment folder. Use a separate working copy when regenerating tables or plots, since some scripts write into the experiment folder.

- In [anderson_tv](demos/anderson_tv/README.md), run `python run.py test`. The local README gives both benchmark commands.
- In [anderson_risk](demos/anderson_risk/README.md), run `python -m unittest test_risk`. The local README gives the benchmark and diagnostic commands.
- To reproduce Figure 1 from the [saved seed 11 trace](demos/anderson_risk/calibration_trace.csv), run `python demos/anderson_risk/plot_convergence.py --output report/calibration-convergence.pdf` from the repository root. Add `--replay` to regenerate the trace with the benchmark solver. This untimed replay checks both first hits against [the timed solves](demos/anderson_risk/results.csv) and verifies the sampled states against [the diagnostic replay](demos/anderson_risk/diagnostics.csv). The plotted curves follow the two solvers separately. The 21 one-step comparisons instead try both proposals at each of seven states along each of three accelerated runs.
- For the supplementary plot of individual proposals, run `python demos/plot_anderson_step_comparison.py` from this folder.
- In `transport_cuda/`, run `python audit_ot_results.py .` and `python verify_graph_results.py` to check the saved measurements. The second command combines the original and extended runs for Table 3 in a temporary folder. For the Figure 2 comparison, filter the [verified plans](demos/transport_cuda/graph_cuda_results/certified_comparison.csv) to the DYS rows with 256 source colors and 192 target colors. The graph penalty measures disagreement between shifts of neighboring colors. Recover the base objective for each setting as `median_primal - lam * median_roughness`. Increasing the weight from 0 to 0.1 lowers disagreement from 0.01460365 to 0.00969578 and raises the base objective from 0.03254808 to 0.03267360. The four repeats in each setting agree on the plan metrics.
- In [inexact](demos/compressed_modes_cuda/inexact/README.md), run `python verify_inexact.py results`, `python summarize.py` and `python window/summarize_window.py`. These use the current endpoint checks. The original main-run audit flagged eight trials where a failed inner attempt left an already acceptable frame unchanged. The corrected audit is in `analysis/verified.txt`. The earlier compressed-modes archives are included as expanded directories. The equal-time folder also includes the raw download. The binary files hold starts and final frames.

## GPU runs

Open each listed notebook in a separate Google Colab GPU runtime and run all cells. The notebooks embed their solver sources. The transport notebooks use CUDA, NVCC and CuPy. The quadratic notebook also uses CUDA-enabled PyTorch and downloads and builds the authors' [QDROT implementation](https://github.com/WangZesen/Regularized-DROT/tree/a6a900edb37844e14089b6b9dd3165f328be1ef3) at a fixed revision. The graph notebook installs POT if needed. Run its final cell to include the extended comparison. The local photo cache contains the scikit-image astronaut and coffee inputs. Colab may download them again.

Section 5 used an NVIDIA L4 and Section 6 used a Tesla T4. Hardware and library versions affect timings. The earlier `riemannian/` run supplies the stalled frame. Use `inexact/equal_time/` for Table 4. The older `inexact/` and `inexact/window/` notebooks retain the original outer attempt limit.

`SHA256SUMS.txt` lists file hashes for checking the checkout before running scripts.
