# Does Anderson acceleration help calibrate a correlation matrix?

A portfolio manager has noisy risk estimates for many small portfolios that share assets. Can one correlation matrix explain those estimates? For example, if two standardized assets have correlation $\rho$, the variance of a portfolio with exposures $(1,1)/\sqrt{2}$ is $1+\rho$. Reversing the sign of the second exposure changes the variance to $1-\rho$. With many assets each observed variance gives information about several correlations at once. A valid fitted matrix must also give a nonnegative variance to **every** possible portfolio.

The benchmark uses synthetic risk reports so that the data generation and the comparison can be repeated. Financial correlation calibration is an established application of positive semidefinite optimization. The overlapping portfolios and robust loss below define our experiment. [Higham, *Computing the Nearest Correlation Matrix* (2002)](https://eprints.maths.manchester.ac.uk/232/)

## Results

Both methods reached both fixed-point residual targets on all three datasets. A map evaluation includes one full $256\times256$ eigendecomposition. Times below are seconds to the first qualifying state on an Intel Core Ultra 9 386H. Each time is the median of two runs in opposite method order for that seed. The speedup is their ratio. [Raw timed runs and certificates](results.csv)

| Residual target | Seed | DYS maps | Anderson-DYS maps | DYS seconds | Anderson-DYS seconds | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| $10^{-3}$ | 11 | 237 | 64 | 1.772 | 0.565 | 3.14× |
| $10^{-3}$ | 22 | 234 | 65 | 1.862 | 0.558 | 3.33× |
| $10^{-3}$ | 33 | 237 | 68 | 1.905 | 0.605 | 3.15× |
| $10^{-4}$ | 11 | 341 | 82 | 2.553 | 0.727 | 3.51× |
| $10^{-4}$ | 22 | 335 | 85 | 2.657 | 0.726 | 3.66× |
| $10^{-4}$ | 33 | 342 | 92 | 2.740 | 0.821 | 3.34× |

At $10^{-4}$, both methods returned feasible matrices with relative objective gaps bounded by $1.21\times10^{-7}$. The PSD projections clipped 204, 205 and 204 eigenvalues on seeds 11, 22 and 33, respectively. The PSD constraint was active in every case. The fitted matrices' errors relative to the planted correlations were 44–47% of the identity baseline's error. This last comparison measures matrix recovery from the stressed data.

**Can one good step explain the speedup?** In a separate replay, we took the current state and its history, tried both the ordinary and accelerated proposals, and measured each proposal's true next residual. We did this at iterations 1, 2, 4, 8, 16, 32 and 64 on each seed. Anderson gave the smaller next residual at 9 of 21 sampled states. Its first extrapolation actually gave a residual 1.49–1.57 times the ordinary step's on all three seeds. At iteration 64 it gave a smaller residual on all three. The safeguard permits occasional increases because it checks the residual at the current state. The timed results show a saving over the full trajectory even with these early increases and the extra arithmetic per Anderson step. The probes sample seven states per seed and are excluded from all timings. [Paired residual measurements](diagnostics.csv)

## Three terms in the objective

Let $X$ be the symmetric correlation matrix of standardized asset returns, $a_\ell$ the known exposure vector of portfolio $\ell$, and $b_\ell$ its observed variance. The fit is a sum of pseudo-Huber losses on the errors $a_\ell^\top X a_\ell-b_\ell$, plus a positive quadratic penalty toward the identity. The loss

$$
\varphi_\delta(t)=\delta^2\!\left(\sqrt{1+(t/\delta)^2}-1\right)
$$

is approximately quadratic for small errors, and its derivative has magnitude at most $\delta$. A badly corrupted variance report therefore has limited influence on the gradient. The quadratic penalty makes the objective strongly convex, so there is a unique optimal correlation matrix.

Write $\operatorname{off}(X)$ for $X$ with its diagonal set to zero. With unit-length exposures and the known unit diagonal, $a_\ell^\top X a_\ell=1+a_\ell^\top\operatorname{off}(X)a_\ell$. The implementation uses this expression even away from the unit-diagonal set to define a smooth function on all symmetric matrices. The resulting problem is

$$
\min_{X=X^\top}\quad
\underbrace{\sum_\ell\varphi_\delta\big(1+a_\ell^\top\operatorname{off}(X)a_\ell-b_\ell\big)
+\tfrac{\mu}{2}\|X-I\|_F^2}_{h(X)}
+\underbrace{\iota_D(X)}_{\operatorname{diag}(X)=\mathbf{1}}
+\underbrace{\iota_K(X)}_{X\succeq0}.
$$

The indicator $\iota_C$ is zero on $C$ and infinite elsewhere. One DYS evaluation uses

$$
x=P_D(z),\qquad v=2x-z-\gamma\nabla h(x),\qquad
y=P_K(v),\qquad Tz=z+y-x .
$$

The first projection sets the diagonal to one. The second keeps the eigenvectors and replaces each negative eigenvalue by zero. Both constraints matter. For example, the unit-diagonal matrix with off-diagonal entries $2$ in dimension two has eigenvalues $3$ and $-1$. Projecting it onto $K$ gives diagonal entries $1.5$. Resetting them to one gives a matrix with smallest eigenvalue $-0.5$. An exact projection onto the intersection would itself be a nearest-correlation-matrix problem.

## What the comparison tests

In the [image restoration experiment](../anderson_tv/README.md), a fixed local pattern of fused pixels can make the DYS map affine. Here the robust gradient varies continuously with each fitted variance. The eigenvectors defining the PSD projection can also rotate as the estimate changes. A linear combination of recent residuals can still predict a useful step, but the affine-model explanation from the image experiment no longer suffices.

Ordinary and safeguarded type-II Anderson DYS use the same underlying map. The Anderson rule fits a short history of changes in the residual $G(z)=z-Tz=x-y$. The comparison counts and times complete map evaluations until the first observed state satisfying $\|G(z)\|_F/\|G(z^0)\|_F\leq\tau$. This measures agreement between the two projections. A separate feasible objective bound measures how accurately each solver solved the optimization problem. [Heng, Liu and Chi, Algorithm 1](https://arxiv.org/html/2502.14269v1#S3.SS3)

## Instances and timing

Each instance has 256 assets and 8,192 portfolios, each holding six assets with signed, normalized exposures. The 32,640 unknown off-diagonal correlations outnumber the variance reports. To generate data, draw six latent factors per asset, normalize each asset's factor vector to unit length and form $X_{\rm true}=0.985FF^\top+0.015I$. For a portfolio with true variance $v$, draw its report around $1+1.2(v-1)$ with Gaussian noise of standard deviation 0.035. Add a signed error of magnitude 0.35 to 0.80 to 6% of reports and floor every reported variance at 0.01. This stress is deliberate. The matrix $I+1.2(X_{\rm true}-I)$ that generates the stressed means has eigenvalue $-0.182$ on the orthogonal complement of the factor space. The fitted matrix must give nonnegative variance in those directions too. The benchmark fits the reported variances with $\delta=0.20$ and $\mu=0.04$.

Both solvers start at $I$ and take the same step $\gamma=1.6/L$ on each seed. If $B$ maps symmetric off-diagonal coordinates to portfolio variance contributions, then $0\leq\varphi_\delta''\leq1$ gives a gradient Lipschitz constant of at most $\mu+\|B\|_2^2$. The code takes $L$ from a weighted row-sum upper bound on $|B|^\top |B|$ plus $\mu$. The absolute values are entrywise. Weights obtained by a few power iterations tighten this upper bound.

The Anderson fit uses three residual differences, ridge coefficient $10^{-6}$, safeguard scale $1$ and exponent $1.1$, as in the image experiment. Each timed run includes the initial and final map evaluations, including each eigendecomposition, and all Anderson history and mixing costs. Both solvers are warmed up. On each seed the two repeats reverse the order. The CPU run limits BLAS to one thread. Data generation, checkpoint certificates and extra same-state probes take place outside the timings.

## Checking the optimization accuracy

The feasible readout $U$ rescales the positive semidefinite shadow $y$ on both sides by its inverse diagonal standard deviations, after a small diagonal shift for numerical roundoff. This gives a correlation matrix, so $h(U)$ is an upper bound on the optimum. A lower bound costs no separate optimization. At a recorded map, define $S=(v-y)/\gamma\preceq0$ and $N=(z-x)/\gamma$, a diagonal matrix. Then

$$
\nabla h(x)+N+S=(x-y)/\gamma .
$$

For any feasible $W$, $\langle N,W-x\rangle=0$ and $\langle S,W\rangle\le0$. Substitute the displayed identity into the strong-convexity inequality for $h(W)$ at $x$ and minimize the resulting quadratic in $W-x$. This gives

$$
h(x)+\langle S,x\rangle-\frac{\|x-y\|_F^2}{2\mu\gamma^2}
\ \leq\ h(X^*)\ \leq\ h(U).
$$

The implementation shifts the computed normal slightly inside the negative semidefinite cone for floating-point roundoff. It reports the bound width divided by the largest of one and the absolute endpoint values. The planted correlation evaluates statistical recovery separately from this optimization certificate.

## Reproduce

Use Python with NumPy and SciPy. From this directory, run

```sh
python -m unittest -v test_risk
python run.py benchmark --output results.csv
python run.py diagnostic --output diagnostics.csv
```

The defaults reproduce all three data seeds (11, 22 and 33), the two residual tolerances and the 1,000-map budget. For a quick run, add `--assets 32 --baskets 512 --seeds 11 --repeats 1` to the benchmark command. The [model](problem.py) defines the objective, maps and certificates. The [solvers](solver.py) implement both iterations, and the [runner](run.py) controls settings, order and timing.

The eight [independent tests](test_risk.py) include a four-asset case in which permutation symmetry forces every off-diagonal correlation to equal a scalar $\rho$. Positive semidefiniteness reduces to $-1/3\le\rho\le1$. Solving that scalar problem provides an independent optimal matrix and objective. Two choices of variance reports give a full-rank and a rank-one optimum. A separate five-asset case uses the optimality conditions to construct 30 variance reports with a known rank-three solution. The tests check both solvers and both objective bounds against all three solutions, as well as the sparse measurement adjoint, gradient, projections, Anderson formula and rejection path.
