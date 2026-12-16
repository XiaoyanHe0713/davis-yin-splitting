# A relative error certificate for the compressed-modes tangent solve

Suppose $H=H^\top\succeq0$, $L=2\|H\|_2>0$, $\mu\ge0$, and $X^\top X=I_p$ for $X\in\mathbb R^{n\times p}$. Write $F(Y)=\langle Y,HY\rangle+\mu\|Y\|_1$ with the Frobenius inner product and entrywise $\ell_1$ norm. An unmarked norm is Frobenius. The tangent space and its orthogonal projection are

$$
T_X=\{V:X^\top V+V^\top X=0\},\qquad
P_X Z=Z-X\,\operatorname{sym}(X^\top Z).
$$

The model $m_X(V)=F(X+V)+\tfrac12\|V\|^2$ is 1-strongly convex on $T_X$. Write $m_X^\star=\min_{T_X}m_X$, $B_X=m_X(0)-m_X^\star$ and $d=m_X(0)-m_X(V)$. Each certified step captures **at least half the best possible model decrease**. In exact arithmetic, unlimited inner solves with this rule and polar backtracking lead to stationarity of every outer cluster point.

## Certifying an approximate direction

For any $V\in T_X$ and $\|s\|_\infty\le\mu$, set

$$
E_X(V,s)=\mu\|X+V\|_1-\langle s,X+V\rangle
+\tfrac12\|P_X(2H(X+V)+V+s)\|^2 .
$$

Replacing the penalty by $\langle s,X+D\rangle$ gives a global lower model $q_s(D)\le m_X(D)$. Strong convexity on $T_X$ gives, for every tangent $D$,

$$
q_s(D)\ge q_s(V)+\langle P_X\nabla q_s(V),D-V\rangle
+\tfrac12\|D-V\|^2\ge q_s(V)-\tfrac12\|P_X\nabla q_s(V)\|^2 .
$$

Subtract the last expression from $m_X(V)$ to obtain

$$
0\le m_X(V)-m_X^\star\le E_X(V,s), \qquad
d\le B_X\le d+E_X(V,s).
$$

Thus $d>0$ and $E_X(V,s)\le\theta d$ guarantee $d\ge B_X/(1+\theta)$. We take $\theta=1$.

## Why the inner solve can meet the rule

At fixed $X$, let $\gamma=1/(L+1)$ and compute

$$
\begin{aligned}
U &= \operatorname{soft}(X+W,\gamma\mu)-X,\\
V &= P_X\big(2U-W-\gamma[2H(X+U)+U]\big),\\
s &= (W-U)/\gamma .
\end{aligned}
$$

The shrinkage condition gives $s\in\mu\partial\|X+U\|_1$. Equivalently, $s$ clips $(X+W)/\gamma$ entrywise to $[-\mu,\mu]$. Rearranging the projection gives the identity

$$
P_X\big(2H(X+V)+V+s\big)=P_X\big((LI-2H)(U-V)\big).
$$

The ordinary DYS update is $W\gets W+V-U$. The two nonsmooth functions are the shifted norm and the tangent-space indicator. The smooth gradient is $(L+1)$-Lipschitz, and a solution exists by strong convexity and coercivity. The shifted norm is continuous everywhere, so the convex sum rule gives a fixed point. Anderson mixing ends after at most 48 rounds at this $X$. From the resulting state, an unlimited ordinary DYS tail converges and $U,V$ approach the unique tangent minimizer by the finite-dimensional [Davis–Yin convergence argument, §3](https://arxiv.org/pdf/1504.01032#page=17). This use of DYS concerns a single convex tangent problem. It requires no convergence assumption on the finite Anderson prefix.

The projected term therefore vanishes. The first term in $E_X$ is zero at $U$ and bounded at $V$ by $2\mu\|V-U\|_1$. Consequently $E_X\to0$ and $d\to B_X$. If $B_X>0$, the relative rule eventually succeeds along any unbounded sequence of check indices. If $B_X=0$, zero is already the tangent minimizer. Its optimality condition is

$$
P_X(2HX+s_\star)=0,\qquad s_\star\in\mu\partial\|X\|_1 .
$$

This is first-order stationarity on the Stiefel manifold. The ideal algorithm terminates there, since a strictly positive model decrease is impossible.

## From model decrease to outer stationarity

Define $\Delta_X(V)=\langle2HX,V\rangle+\mu(\|X+V\|_1-\|X\|_1)$ and $K(V)=\langle V,HV\rangle$. A certified direction satisfies
$-\Delta_X(V)=d+K(V)+\tfrac12\|V\|^2>0$.

For $0<\alpha\le1$ set $Y=X+\alpha V$ and $R=\operatorname{polar}(Y)$. Tangency gives $Y^\top Y=I+\alpha^2 V^\top V$. Hence $Y$ has full column rank and

$$
\|R-Y\|\le\tfrac12\alpha^2\|V\|^2,\qquad K(R)\le K(Y).
$$

The first bound follows by applying $\sqrt{1+t}-1\le t/2$ to the singular values of $Y$. The second follows from $0\preceq(Y^\top Y)^{-1}\preceq I$ and $Y^\top H Y\succeq0$. By convexity of the penalty along $X+\alpha V$,

$$
F(R)-F(X)\le
\alpha\Delta_X(V)+\alpha^2\big[K(V)+\tfrac12\mu\sqrt{np}\|V\|^2\big].
$$

With $C=\max(1,\mu\sqrt{np})$, the bracket is at most $C[-\Delta_X(V)]$. Armijo decrease $F(R)-F(X)\le c\alpha\Delta_X(V)$ therefore holds for $\alpha\le(1-c)/C$, $0<c<1$. Halving from one gives $\alpha\ge\underline\alpha=(1-c)/(2C)$ and an actual decrease of at least $c\underline\alpha\,d$.

To relate this to the benchmark, let $D=D_{1/L}(X)$ minimize $\Delta_X(A)+L\|A\|^2/2$ over $A\in T_X$ and set $r(X)=L\|D\|/\sqrt p$. Strong convexity of this auxiliary problem gives $\Delta_X(D)\le-L\|D\|^2$. Testing the original model at $\tau D$ with $\tau=L/(L+1)$, using convexity of $\Delta_X$ and $K(D)\le L\|D\|^2/2$, gives

$$
B_X\ge\left(\tau L-\tfrac{L+1}{2}\tau^2\right)\|D\|^2
=\frac{p}{2(L+1)}r(X)^2 .
$$

With $\theta=1$ each accepted step thus reduces $F$ by at least $c\underline\alpha\,p\,r(X)^2/[4(L+1)]$. Since $F\ge0$, an infinite run satisfies $\sum_k r(X_k)^2<\infty$. At a convergent subsequence of frames, $D\to0$. The auxiliary optimality conditions give $P_X(2HX+LD+s_D)=0$ with $s_D\in\mu\partial\|X+D\|_1$. These bounded subgradients admit a further convergent subsequence. Closedness of the convex subdifferential graph and continuity of $P_X$ give stationarity at that limit. Compactness ensures cluster points exist.

## Finite experiment

The code checks the certificate at rounds 1, 2 and every multiple of 4. At 2,048 unsuccessful rounds it stops without taking an uncertified direction. It tries at most 30 Armijo steps with $c=10^{-4}$ and a roundoff allowance of $16\epsilon_{\rm mach}\max(1,|F(X)|)$. The common numerical stationarity check approximates $r(X)$ at checkpoints. The empirical energy threshold is an additional quality test. Finite budgets, roundoff and stagnation exits can interrupt the ideal process. The proof gives no ranking of solver times or guarantee of a globally minimizing frame.

## A sharper bound on a periodic grid

The following refinement is evaluated separately on the CPU. The main CUDA run uses $E_X$ above. Put $A=I+2H$, $p_V=P_X(2H(X+V)+V+s)$, and $e_1=\mu\|X+V\|_1-\langle s,X+V\rangle$. For any tangent correction $C$ the quadratic lower model satisfies

$$
q_s(V+C)-q_s(V)=\langle p_V,C\rangle+\tfrac12\langle C,AC\rangle .
$$

Minimizing the right side over all matrices can only decrease the minimum. Completing the square gives

$$
m_X(V)-m_X^\star
 \le E_X^A := e_1+\tfrac12\langle p_V,A^{-1}p_V\rangle
 \le e_1+\tfrac12\|p_V\|^2=E_X .
$$

The second inequality uses $A\succeq I$. Here $A^{-1}p_V$ need not be tangent. The unconstrained minimization is only a lower bound on the minimum over tangent corrections. The same descent proof holds with $E_X^A$ in the acceptance rule. At fixed $X$ the new bound can be satisfied earlier. Subsequent frames can then differ, so this order need not carry over to the total work.

On the periodic grid the eigenvalues of $A$ are $1+4(n/50)^2\sin^2(\pi j/n)$, $0\le j<n$. Dividing Fourier coefficients by these eigenvalues reduces the contribution of high-frequency errors to the bound. The extra transforms have their own cost. Counting inner maps alone omits it.
