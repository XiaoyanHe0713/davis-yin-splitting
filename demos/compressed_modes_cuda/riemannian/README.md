# Riemannian compressed modes on CUDA

The benchmark minimizes \(F(X)=\operatorname{tr}(X^\top H X)+\mu\|X\|_1\) over \(X^\top X=I_p\). Each column is an orbital on the periodic interval \([0,50)\). We use the centered finite-difference operator \(H=-\Delta_h/2\), \(p=4\), and \(\mu=0.1\). Shrinkage promotes localization, the trace penalizes high kinetic energy, and orthogonality keeps the orbitals distinct. The grid and both baseline algorithms follow the [ManPG compressed-modes study](https://www1.se.cuhk.edu.hk/~manchoso/papers/ManPG-SIOPT.pdf) and the [previous CUDA benchmark](../README.md).

## Results on the Colab Tesla T4

The tangent method with Anderson reached the target on eight of 15 starts. The same method with plain DYS reached it on two. SOC passed on ten starts and ManPG-Ada on seven. Both repeats agreed on the pass classification for every start and method. At 256 grid points the Anderson variant passed all three starts, and the plain tangent solver missed all three. At 2,048 points only SOC passed, on one start.

Both tangent methods passed on seeds 11 and 22 at 128 grid points. On seed 11, Anderson used 5,737 inner rounds versus 9,807 for plain DYS and took 1.50× as long. On seed 22 it used 4,457 versus 7,209 and took 1.77× as long. Time ratios are medians of within-repeat comparisons. Each Anderson fit computes a small Gram matrix and solves for mixing coefficients. The benchmark measures their combined cost with the rest of the algorithm; it does not time the fit in isolation.

Across all four methods, 54 runs passed, 56 reached the outer-iteration cap, eight stopped after the inner cap without a certified descent direction, and two met the plateau criterion. Every run exported a finite final frame and passed an independent endpoint audit in Colab and locally.

[Complete results by grid and method](results/summary.md) · [Paired comparison figure](results/riemannian_comparison.pdf) · [Raw trials](results/trials.csv) · [GPU measurements, frames and source](results/)

## Proposed tangent method

At each feasible frame \(X\), the two new methods use the same strongly convex model

\[
\min_{D:\,X^\top D+D^\top X=0}
\operatorname{tr}((X+D)^\top H(X+D))+\tfrac12\|D\|_F^2+\mu\|X+D\|_1 .
\]

For \(L=2\|H\|_2\) and \(\gamma=1/(L+1)\), one DYS update from the ambient matrix \(W\) is

\[
 U=\operatorname{soft}(X+W,\gamma\mu)-X,\quad
 V=P_X\!\left(2U-W-\gamma[2H(X+U)+U]\right),\quad
 T(W)=W+V-U,
\]
where \(P_X(Y)=Y-X\operatorname{sym}(X^\top Y)\) projects onto the linear tangent space. R-DYS takes \(T(W)\). R-AA-DYS mixes the fixed-point residuals with a regularized type-II Anderson update (depth 3, ridge factor \(10^{-6}\)). Mixing is eligible within the first 48 map evaluations when history is available, the current residual is at most its initial norm, the fit succeeds and its coefficient vector has norm at most 10. Both methods start from \(W=0\) at each new frame. The history belongs to the current tangent model.

Write \(\Delta_X(V)=\langle2HX,V\rangle+\mu(\|X+V\|_1-\|X\|_1)\). A nonzero direction must satisfy \(\Delta_X(V)<0\) and \(\Delta_X(V)\le-\|V\|_F^2/4\). The inner solve stops once that test holds and the fixed-point residual norm is at most 5% of its initial value. After 64 evaluations the method can use the previously certified direction with the most negative \(\Delta_X\); if none exists, it records a solver stop. The outer line search halves \(\alpha\) from one until \(F(\operatorname{polar}(X+\alpha V))\le F(X)+10^{-4}\alpha\Delta_X(V)\) up to roundoff. A failed line search retains the last feasible frame. The experimental outer scheme uses inexact directions; its measured pass rates characterize this implementation.

## Comparison protocol

- The notebook embeds the 15 original FP64 orthonormal starting matrices. Each method uses all three starts on each grid \(n=64,128,256,512,2048\). Two timed repeats give 120 trials. Method order rotates with grid and seed and reverses on the second repeat. ManPG-Ada and SOC are timed again on the same GPU.
- A pass requires all three tests at the same checkpoint. The normalized orthogonality error is at most \(10^{-9}\). The norm of the ManPG tangent proximal direction at \(t=1/L\), divided by \(t\sqrt p\), is at most \(10^{-3}\). The energy ceiling is \(1.05\) times the lowest energy in a prespecified family of feasible disjoint raised-cosine frames. This ceiling is an attainable quality reference. Computing the reference and its relation to the unknown optimal energy are described in the [original protocol](../README.md).
- All methods use a 2,000-outer-update cap and a 15-second per-trial wall budget. Checks occur at update zero, every 25 outer updates and at any termination. The wall limit is observed between updates, with time for the final update and check charged. A plateau over six consecutive check intervals, a solver stop, the update cap, and the wall cap have distinct labels. All failures and successes remain in the raw CSV.
- Timings include method-specific setup, inner residual checks and Anderson fits, backtracking, host–device synchronization, and common accuracy checks. Compilation, shared warm-up, final frame export and the independent CPU audit are outside the timer. Work counters exclude the common verifier. An H call is an explicit stencil application. SOC uses FFT pairs for its periodic linear solve and can have zero explicit H calls.
- The independent CPU audit checks the full grid/seed/repeat/method roster, validates the original starting bytes and recomputes the objective, orthogonality, and tangent stationarity at every finite final frame. Numerical errors are retained and counted separately.

## Reproduction

Open **Riemannian compressed modes on CUDA.ipynb** in Colab with a GPU and choose **Run all**. The final cell displays status counts and downloads the complete evidence archive. Use the exact Colab source from its source directory to rerun the independent verifier on the extracted results:

```sh
python source/verify_riem.py .
```

The local notebook builder reads the shared CUDA files and original starts one directory above. Running `python make_colab.py` rebuilds the self-contained notebook. In this directory, `python summarize.py results` regenerates the timing and work tables.
