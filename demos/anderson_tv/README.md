# Anderson acceleration for three-operator image restoration

The experiment reconstructs a square image $U$ from a noisy diagonal motion blur $B$. It minimizes

$$
  0.012\sum_{i,j}|U_{i,j+1}-U_{ij}|+
  0.009\sum_{i,j}|U_{i+1,j}-U_{ij}|+
  \tfrac12\|KU-B\|_F^2 .
$$

The TV sums use differences between neighboring pixels inside the image. The five-tap blur averages the circular diagonal shifts from −2 to +2. Its adjoint is the same blur, and its operator norm is one because each shift is an isometry and constants are preserved. Both solvers use $\gamma=1.6<2$, double-precision arithmetic, and the same initial state $z^0=B$. The synthetic source contains rectangles, a disk, vertical stripes and a diagonal line. The noise is seeded Gaussian noise with standard deviation 0.018.

The first DYS proximal map computes vertical one-dimensional TV denoising separately on each column, yielding $x$. The second denoises each row at the reflected, gradient-adjusted input, yielding $y$. Both solvers use the same direct [one-dimensional TV algorithm of Condat](https://doi.org/10.1109/LSP.2013.2278339). Each fixed-point map evaluation performs one column TV sweep, one row TV sweep and one gradient evaluation. Each gradient calls the blur twice.

The accelerated run uses safeguarded, regularized type-II Anderson mixing with three differences, regularization coefficient $10^{-6}$, safeguard scale $D=1$ and exponent $\epsilon=0.1$. The safeguard checks the current relative DYS residual against $(i+1)^{-1-\epsilon}$, where $i$ counts previously accepted extrapolations. A failed check takes the ordinary DYS proposal, retaining the actual visited state in the history. The Gram entries for retained residual differences are reused, and the large Anderson vector operations use the same worker cap as the TV sweeps. [Heng, Liu and Chi, Algorithm 1 and equations (19)–(22)](https://arxiv.org/html/2502.14269v1#S3.SS3)

## Reproduce

Run from this directory with Python 3. On 64-bit Windows the launcher uses the .NET Framework 4.x C# compiler. Mono or a .NET SDK version 6 or later is also supported. The launcher builds an optimized binary in a temporary directory. It requires no third-party Python packages.

```sh
python run.py test
python run.py benchmark --size 1024 --repeats 4 --tol 0.01 --max-maps 300 --output benchmark_1024.csv
python run.py benchmark --size 1024 --repeats 4 --tol 0.001 --max-maps 1200 --output benchmark_1024_strict.csv
python run.py diagnostic --size 1024 --tol 0.001 --max-maps 1200 --output diagnostic_1024.csv
```

## Measurements

The saved results use one 1,048,576-pixel instance (seed 5742026) on an Intel Core Ultra 9 386H, Windows build 26300, .NET Framework x64, with at most four workers in each solver. The four timing repetitions alternate which method runs first, with both code paths warmed before timing. Repetitions measure variation on the same instance.

| Relative residual target | DYS map evaluations | AA-DYS map evaluations | DYS median seconds | AA-DYS median seconds |
|---|---:|---:|---:|---:|
| 0.01 | 40 | 24 | 1.003 | 0.645 |
| 0.001 | 116 | 78 | 3.355 | 2.529 |

At the stricter target the safeguard accepted all 76 extrapolations proposed before stopping. In the separate diagnostic the accelerated proposal had a smaller true next residual than the ordinary proposal at seven of nine sampled states. The ordinary proposal had a smaller residual at iterations 16 and 64.

Both solvers stop at the first evaluated state satisfying

$$
    \|G(z)\|_F/\|G(z^0)\|_F\le\mathrm{tol},
    \qquad G(z)=z-Tz=x-y.
$$

An initial fixed point stops after one map. The reported count includes the initial and final map evaluation. Elapsed time includes solver state allocation, the full map, residual testing, history operations, mixing, and fallbacks. Observation generation, shared map workspace setup, compilation, warm-up, and evaluation of the objective at the final primal readout $x$ occur outside the timer. The tolerance measures fixed-point agreement. The objective column gives the common primal objective evaluated at each solver's final $x$.

The separate diagnostic visits the same accelerated trajectory and forks at selected indices. It records the model residual $\|G_k-Y_k\zeta^k\|_F$, the true residual of the ordinary proposal, and the true residual of the accelerated proposal, all relative to the initial norm. The ratio compares both proposals from exactly the same state and history. The model uses the regularized least-squares coefficients, and the reported model norm excludes the penalty. The fused-change fraction compares the two proximal outputs' horizontal and vertical fused-edge flags with those at the previous visited state (absolute threshold $10^{-10}$, $2n(n-1)$ edges). A change in a fused flag detects some local pattern changes; it does not establish that all states share one affine region. Two extra map calls per sampled state are confined to this diagnostic.

The tests certify randomized and tied one-dimensional prox outputs with the TV dual KKT conditions. They also check the four-pixel counterexample and its exact optimizer, the diagonal stencil and adjoint, the regularized Anderson coefficient, an initial fixed point, forced safeguard rejections, and convergence of both methods on a separate 31 × 31 instance.
