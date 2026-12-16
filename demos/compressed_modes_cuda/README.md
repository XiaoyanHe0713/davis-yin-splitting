# Shared compressed-modes files

Start with [the 15-second rerun](inexact/equal_time/analysis/Table%204.md) for Table 4 and [the original comparison](inexact/README.md) for the capped runs, the mixing experiment and the derivation. The files here supply the shared CUDA kernels, baselines, checker and original input frames. The [earlier tangent experiment](riemannian/README.md) supplies the saved frames for the stalled-step replay. The 64-round inner limit in the earlier solver is set to 2,048 in the main notebook generator. Both raw runs and their corrected analysis are preserved in the inexact folder.

## Common accuracy target

At a feasible candidate $X$, fix $t=1/L$ and compute the tangent proximal direction

$$
D_t=\arg\min_{X^\top D+D^\top X=0}\;\langle 2HX,D\rangle_F+\frac{1}{2t}\|D\|_F^2+\mu\|X+D\|_1.
$$

A run passes when all three inequalities below hold at the same checkpoint.

$$
\frac{\|X^\top X-I\|_F}{\sqrt p}\le10^{-9},\qquad
\frac{\|D_t\|_F}{t\sqrt p}\le10^{-3},\qquad
\Phi(X)\le1.05E_{\rm ref}.
$$

To compute $E_{\rm ref}$ before running any solver, build a unit column proportional to $1-\cos(2\pi j/(w+1))$ on $j=1,\ldots,w$ and zero elsewhere. Place $p$ disjoint copies into a frame, then take the lowest energy over $w=1,\ldots,\lfloor n/p\rfloor$. This gives an attainable energy benchmark. The Stiefel constraint is nonconvex, so a pass certifies the stated numerical tests only.
