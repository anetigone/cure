# Optimization-Time State-Space Restoration

## A Theory-First Formulation

This document develops the theory independently of any current implementation
or experimental result. Its purpose is not to retrofit a convergence story to a
particular network. Instead, it defines a mathematically coherent solver first,
states exactly what can be proved, and derives the architectural obligations
that a future implementation must satisfy.

The central object is an **optimization-time state-space solver**: the SSM state
persists across restoration iterations and acts as the internal memory of a
learned iterative method. The theory has four distinct layers:

1. **Structural identity:** what it means to place an SSM on optimization time.
2. **Algorithmic interpretation:** why the SSM is a learned multi-step method,
   rather than merely a recurrent feature block.
3. **Dynamical stability:** when the lifted iteration converges and when its
   residual certifies proximity to equilibrium.
4. **Restoration correctness:** when that equilibrium corresponds to the
   desired inverse-problem solution.

These layers must not be conflated. A stable hidden SSM does not by itself make
the full restoration solver convergent; a convergent solver need not converge to
the correct image; and a shared transition can be evaluated for more steps
without necessarily improving for more steps.

---

## 1. Restoration as a Lifted Fixed-Point Problem

Let \(\mathcal X\) be a finite-dimensional Hilbert space of images, let
\(\mathcal Y\) be the observation space, and fix a degraded observation
\(y\in\mathcal Y\). The desired restoration is represented by a nonempty
solution set

\[
\mathcal S(y)\subseteq \mathcal X.
\]

This notation covers several possible inverse-problem formulations:

\[
\mathcal S(y)
=
\operatorname*{arg\,min}_{x\in\mathcal X} F_y(x),
\]

or, more generally,

\[
\mathcal S(y)
=
\{x\in\mathcal X:0\in \mathcal A_y(x)\},
\]

where \(\mathcal A_y\) may be a gradient, a monotone operator, a learned
equilibrium field, or a physical data-consistency operator plus a prior.

An optimization-time SSM augments the image with a persistent memory state
\(h_k\in\mathcal H\) and optional auxiliary state \(a_k\in\mathcal A\):

\[
z_k=(x_k,h_k,a_k)\in
\mathcal Z
:=
\mathcal X\times\mathcal H\times\mathcal A.
\]

The auxiliary state may contain a latent degradation estimate, cross-stage
features, uncertainty variables, or other solver variables. It is not required
for the core theory; it is included to make the lifted formulation general.

For fixed \(y\), a shared solver step is a single map

\[
z_{k+1}=T_{\theta,y}(z_k).
\]

A useful implementation-independent decomposition is

\[
\begin{aligned}
u_k
&=
\mathcal G_\theta(z_k;y),
\\
h_{k+1}^{\mathrm{prop}}
&=
\mathcal M_\theta(h_k,u_k,a_k;y),
\\
p_k
&=
\mathcal R_\theta(h_{k+1}^{\mathrm{prop}},u_k,a_k;y),
\\
x_{k+1}^{\mathrm{prop}}
&=
x_k-\eta p_k,
\\
a_{k+1}^{\mathrm{prop}}
&=
\mathcal U_\theta(a_k,x_k,h_k,u_k;y).
\end{aligned}
\]

The proposal map collecting these updates is denoted by
\(\widehat T_{\theta,y}\). A relaxed outer transition has the form

\[
T_{\theta,y}
=
(1-\alpha)I+\alpha \widehat T_{\theta,y},
\qquad
\alpha\in(0,1).
\]

The relaxation is not cosmetic: it gives a direct route to averaged-operator
convergence when \(\widehat T_{\theta,y}\) is nonexpansive in a suitable metric.

### Definition 1: Optimization-Time State-Space Solver

A restoration method is an optimization-time state-space solver if:

1. its state contains a memory variable \(h_k\) that persists across restoration
   iterations;
2. the memory transition is driven by information generated along the
   restoration trajectory;
3. the memory readout changes the next restoration update; and
4. the recurrence index \(k\) denotes restoration time, not a scan over spatial
   tokens.

The fourth condition is the defining axis shift. Spatial processing may occur
inside \(\mathcal G_\theta\), \(\mathcal M_\theta\), or
\(\mathcal R_\theta\), but the persistent SSM recurrence is

\[
z_0\longrightarrow z_1\longrightarrow\cdots\longrightarrow z_K,
\]

not

\[
\text{token}_1\longrightarrow\text{token}_2
\longrightarrow\cdots\longrightarrow\text{token}_N.
\]

### Proposition 1: Shared Dynamics and Depth Extension

For fixed \(y\), a shared transition defines

\[
z_K=T_{\theta,y}^{\,K}(z_0),
\qquad
f_K(y)=\pi_xT_{\theta,y}^{\,K}(I_\theta(y)),
\]

for every integer \(K\geq 0\), without introducing new stage parameters.

An unshared \(K\)-stage network instead defines

\[
z_K
=
T_{\theta_{K-1},y}
\circ\cdots\circ
T_{\theta_0,y}(z_0),
\]

and has no canonical \((K+1)\)-st step unless an additional rule is specified.

**Proof.** The shared case follows by repeated composition of one map. The
unshared case is a finite ordered list of maps, so its definition ends with the
last supplied map. \(\square\)

This proposition establishes **parameter-free depth extension**, not
performance improvement or convergence. Those require additional dynamical
conditions below.

### 1.1 Equilibrium Existence Is Not Restoration Correctness

Let

\[
\operatorname{Fix}(T_{\theta,y})
=
\{z\in\mathcal Z:T_{\theta,y}(z)=z\}.
\]

Two separate properties are needed.

**Attainability** requires every desired restoration to admit a compatible
lifted equilibrium:

\[
\mathcal S(y)
\subseteq
\pi_x\operatorname{Fix}(T_{\theta,y}).
\]

**No-spurious-equilibrium consistency** requires every reachable equilibrium
image to solve the restoration problem:

\[
\pi_x\operatorname{Fix}(T_{\theta,y})
\subseteq
\mathcal S(y).
\]

Exact equilibrium correctness is the equality

\[
\pi_x\operatorname{Fix}(T_{\theta,y})
=
\mathcal S(y).
\]

An approximate version permits an equilibrium bias

\[
\sup_{z^\star\in\operatorname{Fix}(T_{\theta,y})}
\operatorname{dist}
\bigl(\pi_x z^\star,\mathcal S(y)\bigr)
\leq
\varepsilon_{\mathrm{eq}}.
\]

This distinction is fundamental:

- stability answers **whether the solver approaches an equilibrium**;
- equilibrium consistency answers **whether that equilibrium is a valid
  restoration**.

No contraction or Lyapunov argument can replace the second requirement.

---

## 2. The SSM as a Causal Memory over Optimization Time

Consider the trajectory-wise linear state update

\[
h_{k+1}=A_k h_k+B_k u_k.
\]

The matrices may be generated adaptively from the current state, so the model
can still be nonlinear as a whole. Define the transition product

\[
\Phi(K,j)
=
\begin{cases}
A_{K-1}A_{K-2}\cdots A_j, & K>j,\\
I, & K=j.
\end{cases}
\]

### Theorem 1: Optimization-Time History Representation

For every \(K\geq 1\),

\[
h_K
=
\Phi(K,0)h_0
+
\sum_{j=0}^{K-1}
\Phi(K,j+1)B_j u_j.
\]

If, along the trajectory,

\[
\|A_k\|\leq q_h<1,
\qquad
\|B_k\|\leq \beta_h,
\]

then

\[
\|h_K\|
\leq
q_h^K\|h_0\|
+
\beta_h
\sum_{j=0}^{K-1}
q_h^{K-1-j}\|u_j\|.
\]

In particular, if \(\|u_j\|\leq U\), then

\[
\|h_K\|
\leq
q_h^K\|h_0\|
+
\frac{\beta_h U(1-q_h^K)}{1-q_h}.
\]

**Proof.** Repeated substitution gives the first identity. Submultiplicativity
of the norm gives

\[
\|\Phi(K,j)\|\leq q_h^{K-j},
\]

which yields the two bounds. \(\square\)

The theorem gives two precise interpretations.

First, \(h_K\) is a causal summary of innovations

\[
u_0,u_1,\ldots,u_{K-1}
\]

generated during restoration. Second, a strict bound \(q_h<1\) gives fading
memory and bounded-input bounded-state behavior for the hidden subsystem.

The bound is **trajectory-wise** when \(A_k\) and \(B_k\) depend on the state.
It does not by itself bound the distance between two complete trajectories,
because perturbing an earlier state may also change all later gates. Therefore:

> Hidden-state stability is a property of one subsystem, not a convergence
> theorem for the full restoration map \(T_{\theta,y}\).

### 2.1 Exact Zero-Order-Hold Memory

Suppose an optimization-time continuous state equation is locally frozen on
the interval \([k,k+\Delta_k]\):

\[
\dot h(t)=A_k h(t)+B_k u_k.
\]

The exact zero-order-hold discretization is

\[
h_{k+1}
=
\bar A_kh_k+\bar B_ku_k,
\]

where

\[
\bar A_k=e^{\Delta_kA_k},
\qquad
\bar B_k
=
\int_0^{\Delta_k}e^{\tau A_k}B_k\,d\tau.
\]

If

\[
\frac{A_k+A_k^\ast}{2}\preceq-\gamma I,
\qquad
\Delta_k\geq\Delta_{\min}>0,
\]

then

\[
\|\bar A_k\|_2
\leq
e^{-\gamma\Delta_{\min}}
<1.
\]

For a diagonal generator

\[
A_k=-\operatorname{diag}(a_{k,1},\ldots,a_{k,r}),
\qquad
a_{k,i}\geq a_{\min}>0,
\]

the result is immediate:

\[
\|\bar A_k\|_2
\leq
e^{-a_{\min}\Delta_{\min}}.
\]

This is a principled way to construct stable solver memory. It certifies the
memory kernel, but not the image, auxiliary, or cross-feedback dynamics.

---

## 3. A State-Space Memory Is a Learned Multi-Step Optimizer

The algorithmic content becomes explicit in the time-invariant linear core

\[
\begin{aligned}
h_{k+1}&=Ah_k+Bu_k,\\
p_k&=Ch_{k+1}+Du_k,\\
x_{k+1}&=x_k-\eta p_k.
\end{aligned}
\]

Unrolling the memory gives

\[
p_k
=
CA^{k+1}h_0
+
(D+CB)u_k
+
\sum_{j=0}^{k-1}
CA^{k-j}B\,u_j.
\]

Thus the current image update uses a learned causal filter of all previous
optimization-time innovations. The matrices \(A,B,C,D\) determine:

- the poles and time constants of the optimizer memory;
- how new restoration evidence enters that memory;
- how stored evidence is read out; and
- the instantaneous correction applied at the current step.

This is more specific than saying that the network is recurrent. It identifies
the SSM as a finite-dimensional realization of a multi-step optimization
filter.

Eliminating \(h_k\) turns the image iteration into a history-dependent
recurrence:

\[
x_{k+1}
=
x_k
-
\eta
\left[
CA^{k+1}h_0
+
(D+CB)u_k
+
\sum_{j=0}^{k-1}CA^{k-j}B\,u_j
\right].
\]

The image process alone is therefore generally non-Markovian: its next update
depends on the restoration history. The lifted state \((x_k,h_k)\) is a
finite-dimensional Markov realization of that multi-step method. This
**Markovization of optimization history** is a central reason to use a
state-space representation rather than explicitly storing all earlier
iterates.

### Examples

**Gradient descent** is recovered by

\[
h_{k+1}=u_k,
\qquad
p_k=h_{k+1},
\qquad
u_k=\nabla F_y(x_k).
\]

**Heavy-ball momentum** is recovered by

\[
h_{k+1}=\beta h_k+\nabla F_y(x_k),
\qquad
x_{k+1}=x_k-\eta h_{k+1}.
\]

Indeed, since \(x_k-x_{k-1}=-\eta h_k\),

\[
x_{k+1}
=
x_k-\eta\nabla F_y(x_k)
+
\beta(x_k-x_{k-1}).
\]

An optimization-time SSM generalizes such methods by learning several memory
channels, multiple time constants, state-conditioned input maps, and nonlinear
readouts. The conceptual claim is not that momentum is new; it is that the
solver memory is represented and learned systematically as a state-space model.

### Theorem 2: Exact Modal Dynamics on a Quadratic Problem

Consider

\[
F(x)=\frac12x^\top Qx-b^\top x,
\qquad
Q=Q^\top\succ0,
\]

with solution \(x^\star=Q^{-1}b\). Let

\[
u_k=\nabla F(x_k)=Q(x_k-x^\star).
\]

Assume the memory is separable across the eigenmodes of \(Q\): \(A\in
\mathbb R^{r\times r}\), \(B\in\mathbb R^{r\times1}\),
\(C\in\mathbb R^{1\times r}\), and \(D\in\mathbb R\) act identically on each
image eigenmode.

For an eigenvalue \(\lambda\in\sigma(Q)\), let \(e_k^\lambda\) be the
corresponding image-error coefficient and \(m_k^\lambda\in\mathbb R^r\) the
memory coefficient. Then

\[
\begin{bmatrix}
m_{k+1}^\lambda\\
e_{k+1}^\lambda
\end{bmatrix}
=
M(\lambda)
\begin{bmatrix}
m_k^\lambda\\
e_k^\lambda
\end{bmatrix},
\]

with

\[
M(\lambda)
=
\begin{bmatrix}
A & B\lambda\\
-\eta CA & 1-\eta\lambda(D+CB)
\end{bmatrix}.
\]

The complete modal state
\((m_k^\lambda,e_k^\lambda)\) converges to \((0,0)\) for every initialization
if and only if

\[
\max_{\lambda\in\sigma(Q)}\rho(M(\lambda))<1.
\]

The complete lifted iteration is uniformly stable over all quadratic problems
with spectrum in \([\mu,L]\) if

\[
\sup_{\lambda\in[\mu,L]}\rho(M(\lambda))<1.
\]

**Proof.** Diagonalize \(Q=U\Lambda U^\top\). Separability makes each
eigenmode invariant. Substitution of
\(u_k^\lambda=\lambda e_k^\lambda\) gives \(M(\lambda)\). A finite-dimensional
linear iteration converges to zero for every initialization exactly when its
iteration matrix is Schur stable. Applying this to every invariant eigenmode
proves the result. \(\square\)

### Corollary 2.1: Endpoint Lyapunov Certificate

The modal matrix \(M(\lambda)\) is affine in \(\lambda\). Suppose there are
\(P_m\succ0\) and \(q_m<1\) such that

\[
M(\mu)^\top P_mM(\mu)
\preceq
q_m^2P_m
\]

and

\[
M(L)^\top P_mM(L)
\preceq
q_m^2P_m.
\]

Then, for every \(\lambda\in[\mu,L]\),

\[
M(\lambda)^\top P_mM(\lambda)
\preceq
q_m^2P_m,
\]

so the complete lifted quadratic iteration is uniformly geometrically stable
over the spectral interval.

**Proof.** Write

\[
M(\lambda)
=
tM(\mu)+(1-t)M(L)
\]

for some \(t\in[0,1]\). For any vector \(v\), convexity of the squared
\(P_m\)-norm gives

\[
\begin{aligned}
\|M(\lambda)v\|_{P_m}^2
&\leq
t\|M(\mu)v\|_{P_m}^2
+
(1-t)\|M(L)v\|_{P_m}^2\\
&\leq
q_m^2\|v\|_{P_m}^2.
\end{aligned}
\]

Since the inequality holds for every \(v\), the matrix inequality follows.
\(\square\)

For a fixed modal model, this corollary converts stability across a continuum of
inverse-problem modes into two endpoint linear matrix inequalities in a common
metric \(P_m\). Jointly learning the model matrices and the metric is generally
bilinear, but the certificate still suggests alternating certification,
constrained parameterizations, or a sampled Lyapunov regularizer.

For heavy-ball, \(A=\beta\), \(B=C=1\), and \(D=0\). The modal characteristic
polynomial becomes

\[
r^2-(1+\beta-\eta\lambda)r+\beta=0,
\]

which is the classical heavy-ball recurrence.

The theorem reveals the role of optimization-time SSM learning: it designs a
family of modal filters \(M(\lambda)\) over the inverse problem's spectrum.
Increasing the memory dimension increases the order of this filter and permits
richer learned acceleration and damping. In the linear regime, the resulting
input-output map is rational in the temporal shift operator; this is the precise
sense in which the SSM acts as a learned rational preconditioner over
optimization time.

---

## 4. Nonlinear Convergence in the Lifted State Space

The modal analysis is exact for linear-quadratic problems. For a nonlinear
restoration model, the cleanest general theory treats the entire lifted
transition \(T_{\theta,y}\), including image, memory, and auxiliary feedback.

Let \(P\succ0\) define the Hilbert norm

\[
\|z\|_P^2=\langle z,Pz\rangle.
\]

All statements below are pointwise in the fixed observation \(y\). Uniform
guarantees over a dataset require constants that are uniform in \(y\).

### Definition 2: Averaged Lifted Transition

A map \(T:\mathcal Z\to\mathcal Z\) is \(\alpha\)-averaged in the
\(P\)-norm, with \(\alpha\in(0,1)\), if

\[
T=(1-\alpha)I+\alpha R
\]

for a nonexpansive map \(R\):

\[
\|Rz-Rz'\|_P\leq\|z-z'\|_P.
\]

Averagedness is weaker than contraction. It permits nonunique fixed points and
is the natural condition behind many splitting and proximal algorithms.

### Theorem 3: Fejér Descent and Residual Rate

Assume \(T_{\theta,y}\) is \(\alpha\)-averaged in the \(P\)-norm and
\(\operatorname{Fix}(T_{\theta,y})\neq\varnothing\). Then, for every
\(z^\star\in\operatorname{Fix}(T_{\theta,y})\),

\[
\|z_{k+1}-z^\star\|_P^2
\leq
\|z_k-z^\star\|_P^2
-
\frac{1-\alpha}{\alpha}
\|z_{k+1}-z_k\|_P^2.
\]

Consequently,

\[
\sum_{k=0}^{\infty}
\|z_{k+1}-z_k\|_P^2
\leq
\frac{\alpha}{1-\alpha}
\|z_0-z^\star\|_P^2,
\]

and

\[
\min_{0\leq k<K}
\|z_{k+1}-z_k\|_P^2
\leq
\frac{\alpha}{(1-\alpha)K}
\operatorname{dist}_P
\bigl(z_0,\operatorname{Fix}(T_{\theta,y})\bigr)^2.
\]

In finite dimensions, \(z_k\) converges to a fixed point of
\(T_{\theta,y}\).

**Proof.** Write \(T=(1-\alpha)I+\alpha R\). For a fixed point
\(z^\star=Rz^\star\), the polarization identity gives

\[
\begin{aligned}
\|Tz-z^\star\|_P^2
&=
(1-\alpha)\|z-z^\star\|_P^2
+
\alpha\|Rz-z^\star\|_P^2\\
&\quad
-
\alpha(1-\alpha)\|z-Rz\|_P^2.
\end{aligned}
\]

Nonexpansiveness bounds the second term, and
\(z-Tz=\alpha(z-Rz)\), proving the one-step inequality. Summation gives the
residual bounds. The sequence is bounded and asymptotically regular. Every
cluster point is a fixed point by continuity, and Fejér monotonicity makes that
cluster point the limit. \(\square\)

This theorem supplies a genuine anytime statement:

- the full lifted trajectory remains controlled;
- the squared full-state increments are summable;
- the best squared lifted residual decays as \(O(1/K)\), equivalently the best
  residual norm decays as \(O(K^{-1/2})\); and
- the iterates converge in finite dimensions.

It does **not** say that PSNR or any task metric improves monotonically. It also
does not turn the image-only increment
\(\|x_{k+1}-x_k\|\) into a fixed-point certificate; the residual must cover the
entire state unless additional observability conditions are proved.

### Corollary 3.1: Restoration Convergence under Equilibrium Consistency

Under Theorem 3, if

\[
\pi_x\operatorname{Fix}(T_{\theta,y})
\subseteq
\mathcal S(y),
\]

then the image sequence \(x_k=\pi_xz_k\) converges to an element of
\(\mathcal S(y)\).

If only \(\varepsilon_{\mathrm{eq}}\)-consistency holds, then the limiting image
\(x_\infty\) satisfies

\[
\operatorname{dist}(x_\infty,\mathcal S(y))
\leq
\varepsilon_{\mathrm{eq}}.
\]

### Theorem 4: Linear Convergence from a Fixed-Point Error Bound

In addition to Theorem 3, assume the residual error bound

\[
\operatorname{dist}_P
\bigl(z,\operatorname{Fix}(T_{\theta,y})\bigr)
\leq
\kappa\|z-T_{\theta,y}z\|_P
\]

holds on the invariant region containing the trajectory. Let

\[
c_\alpha=\frac{1-\alpha}{\alpha}.
\]

Then

\[
\operatorname{dist}_P
\bigl(z_{k+1},\operatorname{Fix}(T_{\theta,y})\bigr)^2
\leq
\max\left\{0,1-\frac{c_\alpha}{\kappa^2}\right\}
\operatorname{dist}_P
\bigl(z_k,\operatorname{Fix}(T_{\theta,y})\bigr)^2.
\]

**Proof.** Take the infimum of the Fejér inequality over the fixed-point set and
use

\[
\|z-Tz\|_P
\geq
\kappa^{-1}
\operatorname{dist}_P(z,\operatorname{Fix}T).
\]

\(\square\)

The error-bound condition is strictly weaker in spirit than demanding a global
contraction. It is a form of metric subregularity: the residual must reliably
measure distance to the equilibrium set. It converts asymptotic convergence
into a linear rate.

### Theorem 5: Contraction and an A-Posteriori Certificate

Assume the full transition is a \(q\)-contraction on a nonempty closed invariant
set \(\Omega_y\), and \(z_0\in\Omega_y\):

\[
\|T_{\theta,y}(z)-T_{\theta,y}(z')\|_P
\leq
q\|z-z'\|_P,
\qquad
0\leq q<1.
\]

Then it has a unique fixed point \(z^\star(y)\), and

\[
\|z_K-z^\star(y)\|_P
\leq
q^K\|z_0-z^\star(y)\|_P.
\]

Moreover, every iterate admits the a-posteriori bound

\[
\|z_k-z^\star(y)\|_P
\leq
\frac{1}{1-q}
\|z_{k+1}-z_k\|_P.
\]

**Proof.** Existence, uniqueness, and the geometric estimate follow from
Banach's fixed-point theorem. For the residual estimate,

\[
\begin{aligned}
\|z_k-z^\star\|_P
&\leq
\|z_k-z_{k+1}\|_P
+
\|Tz_k-Tz^\star\|_P\\
&\leq
\|z_k-z_{k+1}\|_P
+
q\|z_k-z^\star\|_P.
\end{aligned}
\]

Rearranging proves the claim. \(\square\)

Contraction gives a stronger certificate than averagedness, but may be too
restrictive for the most expressive model. The theory therefore supports two
valid design regimes:

1. an averaged solver with general asymptotic convergence; or
2. a contractive solver with uniqueness, a geometric rate, and a direct
   residual certificate.

---

## 5. When the SSM Readout Is a Descent Direction

Fixed-point theory does not require an explicit energy. If an energy
interpretation is desired, it must be attached to the **effective image
direction** \(p_k\), after memory and readout, rather than merely to an internal
field \(u_k\).

Suppose

\[
x_{k+1}=x_k-\eta p_k
\]

and \(F_y:\mathcal X\to\mathbb R\) has \(L\)-Lipschitz gradient.

### Theorem 6: Sector-Bounded Descent

Assume there are constants \(\mu_p>0\) and \(\nu_p<\infty\) such that, along
the trajectory,

\[
\langle p_k,\nabla F_y(x_k)\rangle
\geq
\mu_p\|\nabla F_y(x_k)\|^2
\]

and

\[
\|p_k\|
\leq
\nu_p\|\nabla F_y(x_k)\|.
\]

If

\[
0<\eta<
\frac{2\mu_p}{L\nu_p^2},
\]

then, with

\[
c
=
\eta\mu_p-\frac{L\eta^2\nu_p^2}{2}>0,
\]

the energy satisfies

\[
F_y(x_{k+1})
\leq
F_y(x_k)
-
c\|\nabla F_y(x_k)\|^2.
\]

If \(F_y\) is bounded below, then

\[
\sum_{k=0}^{\infty}
\|\nabla F_y(x_k)\|^2<\infty,
\qquad
\|\nabla F_y(x_k)\|\to0.
\]

If \(F_y\) additionally satisfies the Polyak--Łojasiewicz inequality

\[
\frac12\|\nabla F_y(x)\|^2
\geq
\mu_{\mathrm{PL}}
\bigl(F_y(x)-F_y^\star\bigr),
\]

and \(0<2\mu_{\mathrm{PL}}c<1\), then

\[
F_y(x_{k+1})-F_y^\star
\leq
\left(1-2\mu_{\mathrm{PL}}c\right)
\left(F_y(x_k)-F_y^\star\right).
\]

**Proof.** Smoothness gives

\[
\begin{aligned}
F_y(x_{k+1})
&\leq
F_y(x_k)
-
\eta\langle\nabla F_y(x_k),p_k\rangle
+
\frac{L\eta^2}{2}\|p_k\|^2\\
&\leq
F_y(x_k)
-
\left(
\eta\mu_p-\frac{L\eta^2\nu_p^2}{2}
\right)
\|\nabla F_y(x_k)\|^2.
\end{aligned}
\]

The remaining statements follow by summation and the PL inequality.
\(\square\)

One sufficient condition is a relative direction error

\[
\|p_k-\nabla F_y(x_k)\|
\leq
\delta\|\nabla F_y(x_k)\|,
\qquad
0\leq\delta<1.
\]

It implies

\[
\mu_p=1-\delta,
\qquad
\nu_p=1+\delta,
\]

so descent follows for

\[
0<\eta<
\frac{2(1-\delta)}
{L(1+\delta)^2}.
\]

This result gives a precise meaning to the phrase **pseudo-gradient**. A learned
field or memory readout deserves that interpretation only if an acute-angle and
magnitude condition, or a stronger approximation condition, is established.
Naming an internal tensor a data-consistency field is not itself a theoretical
guarantee.

The sector theorem and lifted fixed-point theorem are complementary:

- the sector theorem gives an energy interpretation of the image direction;
- the lifted theorem controls all recurrent states and also applies to
  nonconservative learned fields.

---

## 6. Robustness to Inexact Learned Dynamics

A learned inverse solver will rarely apply an ideal transition exactly. The
innovation may be approximate, the degradation estimate may be imperfect, and
finite precision may perturb the update. Contractive lifted dynamics give a
clean robustness statement.

### Theorem 7: Input-to-State Stability of an Inexact Solver

Let \(T_{\theta,y}\) be a \(q\)-contraction on a domain that contains the
perturbed trajectory, with fixed point \(z^\star(y)\), and consider

\[
\widetilde z_{k+1}
=
T_{\theta,y}(\widetilde z_k)+\xi_k.
\]

Then

\[
\|\widetilde z_K-z^\star(y)\|_P
\leq
q^K\|\widetilde z_0-z^\star(y)\|_P
+
\sum_{j=0}^{K-1}
q^{K-1-j}\|\xi_j\|_P.
\]

Consequently:

1. if \(\|\xi_k\|_P\leq\varepsilon\), then

   \[
   \limsup_{K\to\infty}
   \|\widetilde z_K-z^\star(y)\|_P
   \leq
   \frac{\varepsilon}{1-q};
   \]

2. if \(\|\xi_k\|_P\to0\), then
   \(\widetilde z_k\to z^\star(y)\); and
3. if \(\sum_k\|\xi_k\|_P<\infty\), the accumulated perturbation remains
   finite and its tail vanishes.

**Proof.** The one-step recursion

\[
\|\widetilde z_{k+1}-z^\star\|_P
\leq
q\|\widetilde z_k-z^\star\|_P+\|\xi_k\|_P
\]

unrolls to the stated convolution bound. \(\square\)

If the ideal transition is \(L_u\)-Lipschitz with respect to an innovation
field and the learned field has error \(e_k\), then

\[
\|\xi_k\|_P\leq L_u\|e_k\|.
\]

The theorem therefore converts a field-approximation guarantee into a
restoration-trajectory guarantee.

### Corollary 7.1: Restoration Error Decomposition

Assume the equilibrium bias obeys

\[
\operatorname{dist}
\bigl(\pi_xz^\star(y),\mathcal S(y)\bigr)
\leq
\varepsilon_{\mathrm{eq}}.
\]

Define the projection norm

\[
\|\pi_x\|_P
:=
\sup_{z\neq0}
\frac{\|\pi_xz\|}{\|z\|_P}.
\]

Then

\[
\begin{aligned}
\operatorname{dist}
\bigl(\pi_x\widetilde z_K,\mathcal S(y)\bigr)
\leq\;&
\varepsilon_{\mathrm{eq}}
\\
&+
\|\pi_x\|_P
q^K\|\widetilde z_0-z^\star(y)\|_P
\\
&+
\|\pi_x\|_P
\sum_{j=0}^{K-1}
q^{K-1-j}\|\xi_j\|_P.
\end{aligned}
\]

The three terms have different meanings:

1. **equilibrium modeling bias** \(\varepsilon_{\mathrm{eq}}\);
2. **finite-depth optimization error** \(q^K\|\widetilde z_0-z^\star\|_P\);
3. **accumulated inexact-dynamics error** from \(\xi_j\).

This decomposition is a useful organizing principle for both architecture and
training. Increasing inference depth reduces only the second term. It cannot
remove equilibrium bias, and it can amplify persistent update errors when
\(q\) is close to one.

### Theorem 8: Sensitivity to Observation Perturbations

Assume \(T_{\theta,y}\) is a uniform \(q\)-contraction in \(z\) and is
\(L_y\)-Lipschitz in the observation:

\[
\|T_{\theta,y}(z)-T_{\theta,y'}(z)\|_P
\leq
L_y\|y-y'\|.
\]

Then the equilibrium map is Lipschitz:

\[
\|z^\star(y)-z^\star(y')\|_P
\leq
\frac{L_y}{1-q}\|y-y'\|.
\]

**Proof.**

\[
\begin{aligned}
\|z^\star(y)-z^\star(y')\|_P
&=
\|T_{\theta,y}(z^\star(y))
-
T_{\theta,y'}(z^\star(y'))\|_P\\
&\leq
q\|z^\star(y)-z^\star(y')\|_P
+
L_y\|y-y'\|.
\end{aligned}
\]

Rearrangement gives the result. \(\square\)

The factor \(1/(1-q)\) exposes a genuine trade-off. Dynamics with \(q\) near
one retain long temporal memory and may permit aggressive acceleration, but
their equilibrium can be more sensitive to persistent model and observation
perturbations. Stability margin is therefore not merely a proof artifact; it is
a robustness resource.

---

## 7. How a Future Model Can Satisfy the Theory

The preceding results are conditional. This section turns them into explicit
design obligations.

### 7.1 Construct an Invariant State Domain

All global operator bounds need a domain on which they hold. A future solver
should define a closed invariant set

\[
\Omega_y\subseteq\mathcal Z,
\qquad
T_{\theta,y}(\Omega_y)\subseteq\Omega_y.
\]

Possible mechanisms include projected image variables, bounded latent updates,
normalized features, proximal maps, or an explicitly coercive Lyapunov
function. Bounding only a single update does not establish invariance when
updates accumulate indefinitely.

### 7.2 Make the Outer Map Averaged

The most direct construction is

\[
T_{\theta,y}
=
(1-\alpha)I+\alpha R_{\theta,y},
\qquad
\alpha\in(0,1),
\]

where \(R_{\theta,y}\) is nonexpansive in a learned or fixed \(P\)-metric.
Nonexpansiveness can be promoted through operator-norm control, orthogonal or
contractive parameterizations, monotone blocks, and constrained residual
scales.

This construction certifies convergence to a fixed point if the fixed-point set
is nonempty. Equilibrium consistency must still be designed or learned
separately.

### 7.3 Use a Common Quadratic Lyapunov Certificate

If \(T_{\theta,y}\) is differentiable on a convex invariant domain, the
condition

\[
J_T(z)^\ast P J_T(z)
\preceq
q^2P,
\qquad
q<1,
\qquad
\forall z\in\Omega_y,
\]

implies

\[
\|T_{\theta,y}(z)-T_{\theta,y}(z')\|_P
\leq
q\|z-z'\|_P.
\]

This follows by integrating the Jacobian along the line segment between
\(z\) and \(z'\). It provides a full-system contraction certificate and a
natural regularization target.

A local version around an equilibrium yields local convergence. A finite set of
sampled Jacobian norms is empirical evidence, not a uniform certificate.

### 7.4 Use a Block Small-Gain Certificate

For \(z=(x,h,a)\), define block distances

\[
r(z,z')
=
\begin{bmatrix}
\|x-x'\|_x\\
\|h-h'\|_h\\
\|a-a'\|_a
\end{bmatrix}.
\]

Suppose a nonnegative gain matrix \(M\) satisfies

\[
r(T_{\theta,y}z,T_{\theta,y}z')
\preceq
Mr(z,z')
\]

on the invariant domain. If

\[
\rho(M)<1,
\]

then there exist \(w\succ0\) and \(q<1\) such that

\[
Mw\preceq qw.
\]

The weighted block maximum norm

\[
\|z-z'\|_w
=
\max_i\frac{r_i(z,z')}{w_i}
\]

then satisfies

\[
\|T_{\theta,y}z-T_{\theta,y}z'\|_w
\leq
q\|z-z'\|_w.
\]

Hence the full transition is contractive.

This certificate makes the limitation of hidden-only stability explicit. A
stable memory self-gain controls one diagonal entry of \(M\); image-to-memory,
memory-to-image, auxiliary feedback, and image residual paths determine the
remaining entries. The complete loop, not a single block, must have gain below
one.

### 7.5 Preserve the Desired Equilibrium

A stable transition can converge to a useless constant. The architecture must
also encode an equilibrium condition. A principled design is

\[
T_{\theta,y}(z)
=
z-\mathcal P_\theta(z;y)\mathcal F_\theta(z;y),
\]

where

\[
\mathcal F_\theta(z;y)=0
\]

is constructed so that its image component is equivalent, exactly or
approximately, to the target restoration condition. The preconditioner
\(\mathcal P_\theta(z;y)\) must be injective on the residual range—for example,
uniformly positive definite in the relevant metric—so that
\(T_{\theta,y}(z)=z\) cannot be caused by a spurious null direction of
\(\mathcal P_\theta\).

The memory and auxiliary updates should vanish or reach compatible equilibria
when the image condition is satisfied. Training only finite-depth outputs does
not automatically guarantee this property; equilibrium consistency requires an
explicit loss, structural constraint, or identifiability argument.

---

## 8. Theory-Driven Solver Blueprint

A theoretically aligned optimization-time SSM should have the following
structure.

### 8.1 Innovation

Generate an innovation

\[
u_k=\mathcal G_\theta(z_k;y)
\]

that measures violation of a restoration condition. It may be physical,
variational, or learned, but its equilibrium meaning must be specified.

### 8.2 Stable Memory

Use a memory transition

\[
h_{k+1}
=
\bar A_\theta(z_k;y)h_k
+
\bar B_\theta(z_k;y)u_k
\]

with a strict uniform decay margin

\[
\|\bar A_\theta(z;y)\|\leq q_h<1
\]

on the intended state domain.

### 8.3 Effective Multi-Step Direction

Read out a direction

\[
p_k
=
\mathcal R_\theta(h_{k+1},u_k,z_k;y)
\]

whose sector, monotonicity, or operator gain can be controlled. If an energy
interpretation is claimed, the condition must apply to \(p_k\), not only
\(u_k\).

### 8.4 Averaged or Contractive Outer Step

Update the complete state through an averaged map, or enforce a common
Lyapunov/small-gain contraction. The stability condition must include all
persistent feedback variables.

### 8.5 Equilibrium-Compatible Auxiliary State

Latent degradation and feedback variables should evolve inside an invariant
domain and admit a fixed state whenever the image satisfies the restoration
condition.

### 8.6 Shared Optimization-Time Parameters

Tie the transition parameters across restoration steps. This makes the solver
time-homogeneous and lets the same certified map be iterated to a data-dependent
stopping time.

The clean stopping rule in the contractive regime is the full-state residual:

\[
\|z_{k+1}-z_k\|_P
\leq
(1-q)\varepsilon
\quad\Longrightarrow\quad
\|z_k-z^\star\|_P\leq\varepsilon.
\]

For an averaged solver with an error-bound constant \(\kappa\),

\[
\|z_k-T_{\theta,y}z_k\|_P\leq\varepsilon
\quad\Longrightarrow\quad
\operatorname{dist}_P
\bigl(z_k,\operatorname{Fix}(T_{\theta,y})\bigr)
\leq
\kappa\varepsilon.
\]

These are principled anytime criteria. Without contraction or an error bound,
a small residual is descriptive but not a certified distance to the solution.

---

## 9. Theorem Hierarchy and Claim Boundary

The theory supports claims at different levels of strength.

| Level | Statement | Required condition |
|---|---|---|
| Structural | The SSM recurrence lies on restoration time | Persistent state across shared solver steps |
| Representational | The memory implements a causal multi-step filter | State-space recurrence and readout |
| Hidden stability | Earlier innovations have fading direct influence | Uniform \(\|A_k\|\leq q_h<1\) |
| Linear solver stability | Every quadratic eigenmode is stable | \(\sup_\lambda\rho(M(\lambda))<1\) |
| Nonlinear convergence | The lifted state converges to a fixed point | Averagedness and a nonempty fixed-point set |
| Linear nonlinear rate | Distance to the fixed-point set decays linearly | Averagedness plus a residual error bound |
| Residual certificate | Residual bounds distance to equilibrium | Contraction or metric subregularity |
| Restoration correctness | The limit solves the inverse problem | Equilibrium consistency |
| Robust restoration | Errors and observation noise remain controlled | Stability margin plus Lipschitz error coupling |

The following implications are invalid and should never appear as theoretical
claims:

\[
\text{stable hidden memory}
\centernot\Longrightarrow
\text{stable full solver},
\]

\[
\text{shared parameters}
\centernot\Longrightarrow
\text{monotone quality improvement},
\]

\[
\text{small image increment}
\centernot\Longrightarrow
\text{correct restoration},
\]

\[
\text{existence of a fixed point}
\centernot\Longrightarrow
\text{equilibrium consistency},
\]

\[
\text{bounded single-step update}
\centernot\Longrightarrow
\text{bounded infinite trajectory},
\]

and

\[
q=1
\centernot\Longrightarrow
\text{strict contraction}.
\]

This claim boundary is part of the theory, not a disclaimer. It identifies the
precise gaps that architecture, training, and validation must close.

---

## 10. Scientific Consequences

The framework yields several falsifiable hypotheses for a future implementation.

### H1: Solver-Memory Hypothesis

Persistent memory should outperform a matched reset-memory solver when the
restoration problem benefits from multi-step information. This tests the
optimization-time role of \(h_k\), not merely the capacity of an SSM block.

### H2: Modal-Filter Hypothesis

In a locally linear regime, the learned lifted Jacobian should shape different
restoration modes with stable but nonidentical temporal responses. This is the
empirical counterpart of \(M(\lambda)\).

### H3: Full-State Stability Hypothesis

The gain of the complete lifted transition, not only the hidden recurrence,
should remain below the selected averagedness or contraction threshold on the
intended operating domain.

### H4: Equilibrium-Consistency Hypothesis

Late fixed points should remain close to the desired restoration set. A model
can pass the stability test and fail this test; both are necessary.

### H5: Robustness-Margin Hypothesis

Models with a larger certified stability margin should be less sensitive to
field approximation, latent-state perturbation, numerical error, and
observation noise, consistent with the factor \(1/(1-q)\).

These hypotheses are consequences of the theory, not assumptions extracted
from existing experiments.

---

## 11. Publication-Facing Contribution

The defensible theoretical contribution is:

> We formulate image restoration as a lifted optimization-time state-space
> system. The persistent SSM state is not a spatial token mixer; it is the
> internal memory of a learned multi-step inverse solver. Unrolling the state
> equation yields an explicit causal filter over past restoration innovations,
> and, on quadratic problems, an exact modal iteration matrix that contains
> gradient descent and momentum as special cases. For nonlinear restoration, we
> analyze the complete lifted transition using averaged-operator, error-bound,
> contraction, and input-to-state stability tools. This separates three
> questions that are often conflated: whether the memory is stable, whether the
> solver converges, and whether its equilibrium is a correct restoration.

The novelty is the **optimization-time state-space formulation and the
resulting learned multi-step solver**, not Banach's theorem, averaged-operator
theory, heavy-ball momentum, or small-gain analysis. Those established tools
provide the language and certificates needed to make the formulation precise.

### Compact Main-Paper Version

For a fixed observation \(y\), let
\(z_k=(x_k,h_k,a_k)\) collect the image, persistent SSM memory, and auxiliary
inverse-problem state. CURE applies a shared lifted transition
\(z_{k+1}=T_{\theta,y}(z_k)\), so the recurrence axis is restoration time rather
than spatial scan order. The state equation makes \(h_k\) a causal filter of
past restoration innovations and turns the image update into a learned
multi-step method; in the linear-quadratic regime, each inverse-problem
eigenmode follows an explicit state-space iteration matrix \(M(\lambda)\).
For nonlinear dynamics, an averaged lifted transition gives Fejér monotonicity,
summable squared residuals, and fixed-point convergence, while contraction
strengthens this to a geometric rate, an a-posteriori residual bound, and
robustness to inexact learned fields. Finally, equilibrium consistency is stated
separately: convergence is useful for restoration only when the projected fixed
points coincide, exactly or approximately, with the desired solution set.

---

## 12. What Must Happen Next

Theory now precedes implementation. The next design stage should choose one of
two routes:

1. **Averaged route:** build
   \(T=(1-\alpha)I+\alpha R_\theta\) with a certifiably nonexpansive proposal,
   then add an equilibrium-consistency objective.
2. **Contractive route:** enforce a full-system Jacobian or block small-gain
   margin \(q<1\), gaining geometric convergence, stopping certificates, and
   perturbation robustness at the cost of a tighter expressivity constraint.

In either route, the architecture should be derived from the theorem
assumptions. Only after that alignment should experiments be designed to test
the structural, stability, and correctness claims separately.
