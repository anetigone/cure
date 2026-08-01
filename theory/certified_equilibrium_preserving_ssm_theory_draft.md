# Certified Equilibrium-Preserving Time-Scale-Selective State-Space Solvers

## A Theory-First Draft

This document develops a narrow theory for a particular class of learned
iterative solvers. It does not claim that recurrent inference, learned
optimizers, fixed-point acceleration, state-space analysis, or exact
zero-order-hold discretization are new by themselves. The intended contribution
is the following combination:

1. a recurrent residual filter whose steady-state action is independent of its
   selected time scale;
2. an exact equilibrium-preserving parameterization in which the state-space
   memory contributes only a transient correction;
3. a common Lyapunov/IQC certificate for the complete nonlinear switched
   feedback loop;
4. a finite verification principle for a continuous set of admissible
   time-scale selectors; and
5. a rate comparison that separates certified convergence from genuine
   acceleration.

The central design principle is:

> The restoration operator determines what the solution is. The state-space
> memory changes how the solver approaches that solution, but is not allowed to
> move the solution.

The paper-facing term should therefore be **time-scale-selective** or
**Delta-selective state-space solver**. It should not be described as covering
all selective state-space models: the present theory selects the memory time
scale, while more general selective SSMs may also vary their input, output, and
state matrices.

---

## 1. Problem Setting

Let \(\mathcal X\simeq\mathbb R^n\) be a finite-dimensional real Hilbert space
of images, let \(\mathcal H\simeq\mathbb R^r\) be a finite-dimensional memory
space, and let \(\mathcal Y\) be a normed observation space. Fix an observation
\(y\in\mathcal Y\).

A learned or model-based restoration operator is

\[
G_{\theta,y}:\mathcal X\to\mathcal X.
\]

Its residual is

\[
u_{\theta,y}(x)
=
x-G_{\theta,y}(x).
\]

The learned equilibrium set is

\[
\mathcal S_\theta(y)
=
\operatorname{Fix}(G_{\theta,y})
=
\{x\in\mathcal X:u_{\theta,y}(x)=0\}.
\]

Most of the theory only requires a continuous innovation field

\[
u_y:\mathcal X\to\mathcal X
\]

with a nonempty zero set

\[
\operatorname{zer}(u_y)
=
\{x\in\mathcal X:u_y(x)=0\}.
\]

The fixed-point residual \(x-G_{\theta,y}(x)\), a physical normal-equation
residual, and the gradient of a restoration energy are all special cases.

The solver augments the image with a persistent memory state:

\[
z_k=(h_k,x_k)\in\mathcal Z
:=
\mathcal H\times\mathcal X.
\]

Its recurrent transition is

\[
\begin{aligned}
h_{k+1}
&=
A_{\xi_k}h_k+B_{\xi_k}u_y(x_k),
\\
p_k
&=
C_{\xi_k}h_{k+1}+D_{\xi_k}u_y(x_k),
\\
x_{k+1}
&=
x_k-\eta p_k,
\qquad \eta>0,
\end{aligned}
\tag{1}
\]

where the selector may depend on the current state and observation:

\[
\xi_k=\sigma_\theta(h_k,x_k;y)\in\Xi.
\]

Equation (1) makes one call to the innovation field per iteration. The memory
is part of the solver state, not a spatial token scan.

### 1.1 Three different correctness questions

The theory separates three statements:

1. **equilibrium preservation:** the recurrent memory introduces no new image
   equilibria and removes no desired image equilibria;
2. **dynamical convergence:** the complete state \((h_k,x_k)\) converges to an
   equilibrium; and
3. **restoration correctness:** the equilibrium of the learned restoration
   operator is close to the desired clean image.

Only the first two can follow from the solver construction. The third also
depends on modeling, data, training, and identifiability.

If \(x_\theta^\star(y)\) is the learned equilibrium selected by the solver and
\(x^\dagger(y)\) is the desired clean target, then

\[
\|x_k-x^\dagger(y)\|
\leq
\|x_k-x_\theta^\star(y)\|
+
\|x_\theta^\star(y)-x^\dagger(y)\|.
\tag{2}
\]

The first term is optimization error. The second is equilibrium modeling
bias. Increasing the number of solver steps can reduce the first term but not
the second.

---

## 2. General Steady-State Characterization

Before specializing to a ZOH state-space model, we characterize the equilibria
of the general recurrent residual filter (1).

### Assumption 1: Admissible recurrent family

For every \(\xi\in\Xi\):

1. \(A_\xi:\mathcal H\to\mathcal H\),
   \(B_\xi:\mathcal X\to\mathcal H\),
   \(C_\xi:\mathcal H\to\mathcal X\), and
   \(D_\xi:\mathcal X\to\mathcal X\) are linear;
2. \(I-A_\xi\) is invertible; and
3. the selector \(\sigma_\theta\) is defined at every state under
   consideration.

Define the steady memory gain and steady readout gain

\[
L_\xi
:=
(I-A_\xi)^{-1}B_\xi,
\tag{3}
\]

\[
K_\xi
:=
D_\xi+C_\xi L_\xi.
\tag{4}
\]

### Theorem 1: Exact fixed-point characterization

Let \(T_y\) denote the complete transition in (1). A state
\(z=(h,x)\) is a fixed point of \(T_y\) if and only if, with

\[
\xi=\sigma_\theta(h,x;y),
\]

it satisfies

\[
h=L_\xi u_y(x)
\tag{5}
\]

and

\[
K_\xi u_y(x)=0.
\tag{6}
\]

Equivalently,

\[
\operatorname{Fix}(T_y)
=
\left\{
(h,x):
\begin{array}{l}
\xi=\sigma_\theta(h,x;y),\\
h=L_\xi u_y(x),\\
K_\xi u_y(x)=0
\end{array}
\right\}.
\tag{7}
\]

#### Proof

At a fixed point, the memory equation gives

\[
h=A_\xi h+B_\xi u_y(x),
\]

and therefore

\[
(I-A_\xi)h=B_\xi u_y(x).
\]

Invertibility of \(I-A_\xi\) yields (5). Because \(\eta>0\), the image is fixed
if and only if \(p=0\). Substituting (5) into the readout gives

\[
p
=
C_\xi L_\xi u_y(x)+D_\xi u_y(x)
=
K_\xi u_y(x),
\]

which proves (6). Reversing the argument proves sufficiency.
\(\square\)

### Definition 1: Selector-independent steady-state transparency

The recurrent family is steady-state transparent with gain \(K_0\) if

\[
K_\xi=K_0,
\qquad
\forall\xi\in\Xi.
\tag{8}
\]

This is precisely the condition that the selector does not change the
steady-state residual map.

Constant DC gain should not be confused with root preservation. It is stronger:
different gains \(K_\xi\) can still preserve the same roots if every
\(K_\xi\) is injective. Constant DC gain additionally makes the steady-state
scaling independent of the selected recurrent dynamics.

### Corollary 1.1: Exact root preservation

Assume that every admissible steady readout is injective:

\[
\ker K_\xi=\{0\},
\qquad
\forall\xi\in\Xi.
\tag{9}
\]

Then

\[
\boxed{
\operatorname{Fix}(T_y)
=
\{0\}\times\operatorname{zer}(u_y).
}
\tag{10}
\]

In particular, if \(u_y(x)=x-G_{\theta,y}(x)\), then

\[
\operatorname{Fix}(T_y)
=
\{0\}\times\operatorname{Fix}(G_{\theta,y}).
\tag{11}
\]

#### Proof

If \((h,x)\) is a fixed point, (6) and injectivity imply \(u_y(x)=0\), and
(5) then gives \(h=0\). Conversely, if \(u_y(x)=0\), then \(h=0\) makes both
the memory and image equations stationary for every selector value.
\(\square\)

### 2.1 Quantitative restricted injectivity

For robustness it is useful to replace qualitative injectivity with a margin.
Let \(\Omega_y\subseteq\mathcal Z\) be the state domain of interest, and define
the attained innovation set

\[
\mathcal U_y
:=
\{u_y(x):(h,x)\in\Omega_y\}.
\]

Assume

\[
\|K_\xi v\|
\geq
\kappa_K\|v\|,
\qquad
\forall v\in\mathcal U_y,\quad
\forall\xi\in\Xi,
\tag{12}
\]

for some \(\kappa_K>0\).

This condition both excludes spurious roots and quantifies how strongly the
steady readout exposes a nonzero innovation.

### Proposition 1: A full-residual approximate-equilibrium bound

At an arbitrary state \(z=(h,x)\in\Omega_y\), let

\[
\begin{aligned}
h^+&=A_\xi h+B_\xi u_y(x),\\
x^+&=x-\eta\bigl(C_\xi h^++D_\xi u_y(x)\bigr),
\end{aligned}
\]

where \(\xi=\sigma_\theta(h,x;y)\). Define the two blocks of the full
fixed-point residual:

\[
r_h=h^+-h,
\qquad
r_x=x^+-x.
\tag{13}
\]

Suppose (12) holds and

\[
\beta_r
:=
\sup_{\xi\in\Xi}
\left\|
C_\xi A_\xi(I-A_\xi)^{-1}
\right\|
<\infty.
\tag{14}
\]

Then

\[
\boxed{
\|u_y(x)\|
\leq
\frac{1}{\kappa_K}
\left(
\frac{\|r_x\|}{\eta}
+
\beta_r\|r_h\|
\right).
}
\tag{15}
\]

#### Proof

The memory residual satisfies

\[
(I-A_\xi)h=B_\xi u_y(x)-r_h,
\]

so

\[
h=L_\xi u_y(x)-(I-A_\xi)^{-1}r_h.
\]

Consequently,

\[
h^+
=
h+r_h
=
L_\xi u_y(x)
-
A_\xi(I-A_\xi)^{-1}r_h.
\]

The readout therefore obeys

\[
p
=
K_\xi u_y(x)
-
C_\xi A_\xi(I-A_\xi)^{-1}r_h.
\]

Since \(r_x=-\eta p\), restricted injectivity and the triangle inequality give
(15).
\(\square\)

Proposition 1 explains why \(p_k\) alone is not a valid stopping certificate.
A nonzero innovation can temporarily cancel a non-equilibrated memory state.
The complete residual \((r_h,r_x)\) is required.

If the innovation also satisfies an error bound

\[
\operatorname{dist}
\bigl(x,\operatorname{zer}(u_y)\bigr)
\leq
\kappa_u\|u_y(x)\|,
\tag{16}
\]

then (15) immediately becomes a distance-to-solution certificate.

---

## 3. DC-Normalized Time-Scale-Selective ZOH Memory

We now construct a recurrent family whose steady memory gain is automatically
independent of the selected time scale.

### 3.1 Scalar time-scale selection

Consider the stable continuous-time memory system

\[
\dot h(t)=-\Lambda h(t)+Bu,
\tag{17}
\]

where

\[
\operatorname{Re}\lambda_i(\Lambda)>0.
\tag{18}
\]

For a zero-order-held input over an interval of length \(\delta>0\), the exact
discretization is

\[
h^+
=
A_\delta h+B_\delta u,
\tag{19}
\]

with

\[
A_\delta=e^{-\delta\Lambda},
\tag{20}
\]

\[
B_\delta
=
\int_0^\delta e^{-t\Lambda}B\,dt
=
(I-A_\delta)\Lambda^{-1}B.
\tag{21}
\]

Assume throughout that

\[
0<\delta_{\min}
\leq
\delta_k
\leq
\delta_{\max}
<\infty.
\tag{22}
\]

The lower bound is essential. If \(\delta=0\), then \(A_0=I\) and \(B_0=0\);
the memory can freeze at an arbitrary value and create additional equilibria.

Because (18) and \(\delta>0\) imply \(1\notin\sigma(A_\delta)\),
\(I-A_\delta\) is invertible. Moreover,

\[
\boxed{
(I-A_\delta)^{-1}B_\delta
=
\Lambda^{-1}B,
}
\tag{23}
\]

which is independent of \(\delta\).

Equation (23), not ZOH in isolation, is the structural property used by the
equilibrium theory: exact ZOH tying automatically preserves the steady memory
gain across all admissible time scales.

### 3.2 Channelwise time-scale selection

A common SSM parameterization selects one effective time scale per memory
channel. Let

\[
\Lambda
=
\operatorname{diag}(\lambda_1,\ldots,\lambda_r),
\qquad
\lambda_i>0,
\]

\[
\Delta
=
\operatorname{diag}(\delta_1,\ldots,\delta_r),
\qquad
0<\delta_{i,\min}\leq\delta_i\leq\delta_{i,\max}.
\]

Because \(\Delta\) and \(\Lambda\) commute, define

\[
A_\Delta=e^{-\Delta\Lambda},
\tag{24}
\]

\[
B_\Delta=(I-A_\Delta)\Lambda^{-1}B.
\tag{25}
\]

Then the identity

\[
(I-A_\Delta)^{-1}B_\Delta
=
\Lambda^{-1}B
\tag{26}
\]

continues to hold.

For noncommuting matrix-valued selectors, (25) must be treated as an explicit
parameter tying rather than inferred from a scalar ZOH formula. The present
theory therefore uses scalar or commuting diagonal time-scale selection.

### Definition 2: DC-normalized ZOH readout

Fix a desired steady readout \(K_0:\mathcal X\to\mathcal X\), and set

\[
D
=
K_0-C\Lambda^{-1}B.
\tag{27}
\]

The strongest and simplest choice is

\[
\boxed{K_0=I.}
\tag{28}
\]

With (27), the effective direction becomes

\[
\boxed{
p_k
=
K_0u_y(x_k)
+
C\left(
h_{k+1}-\Lambda^{-1}Bu_y(x_k)
\right).
}
\tag{29}
\]

The second term is exactly a transient correction. At steady state it
vanishes, and the readout reduces to \(K_0u_y(x)\).

### Theorem 2: Equilibrium preservation under arbitrary time-scale selection

Consider

\[
\begin{aligned}
h_{k+1}
&=
A_{\Delta_k}h_k+B_{\Delta_k}u_y(x_k),
\\
p_k
&=
Ch_{k+1}
+
\left(K_0-C\Lambda^{-1}B\right)u_y(x_k),
\\
x_{k+1}
&=
x_k-\eta p_k,
\end{aligned}
\tag{30}
\]

where \(\eta>0\), every diagonal entry of \(\Lambda\) is positive, every
selected time scale obeys a strictly positive compact bound, and
\(\Delta_k\) may be any state- and observation-dependent admissible selector.

If \(K_0\) is injective, then

\[
\boxed{
\operatorname{Fix}(T_y)
=
\{0\}\times\operatorname{zer}(u_y).
}
\tag{31}
\]

For the normalized choice \(K_0=I\),

\[
\operatorname{Fix}(T_y)
=
\{0\}\times\operatorname{Fix}(G_{\theta,y})
\]

whenever \(u_y=I-G_{\theta,y}\).

#### Proof

Identity (26) gives

\[
L_\Delta
=
(I-A_\Delta)^{-1}B_\Delta
=
\Lambda^{-1}B
\]

for every admissible selector. Hence

\[
K_\Delta
=
D+CL_\Delta
=
K_0.
\]

The result follows from Corollary 1.1.
\(\square\)

### 3.3 What this theorem does and does not say

The theorem proves that time-scale selection cannot move the fixed points. It
does not prove:

- that the iteration reaches a fixed point;
- that the learned fixed point equals the unknown clean image;
- that every admissible selector is fast; or
- that ZOH is the only possible constant-DC-gain construction.

Other recurrent architectures can preserve equilibria if they are constrained
to have an injective or constant steady readout. ZOH is useful because it
provides a simple exact tying between the transient pole \(A_\Delta\) and the
input map \(B_\Delta\).

If \(B\) and \(C\) are also selected, equilibrium transparency can still be
maintained by enforcing

\[
D_\xi+C_\xi\Lambda^{-1}B_\xi
\equiv
K_0.
\tag{32}
\]

That extension is outside the minimal architecture analyzed below.

---

## 4. The Restoration Operator and Its Residual Geometry

The memory construction preserves the zero set of \(u_y\). Convergence requires
additional geometry of the innovation field.

### Proposition 2: Residual bounds for a contractive restoration map

Suppose \(G_{\theta,y}\) is a \(q_G\)-contraction on a nonempty closed invariant
set \(\mathcal D_y\subseteq\mathcal X\):

\[
\|G_{\theta,y}(x)-G_{\theta,y}(x')\|
\leq
q_G\|x-x'\|,
\qquad
0\leq q_G<1.
\tag{33}
\]

Then \(G_{\theta,y}\) has a unique fixed point \(x^\star\in\mathcal D_y\).
For

\[
u_y(x)=x-G_{\theta,y}(x),
\qquad
e=x-x^\star,
\qquad
w=u_y(x),
\]

we have

\[
(1-q_G)\|e\|
\leq
\|w\|
\leq
(1+q_G)\|e\|.
\tag{34}
\]

Moreover,

\[
\boxed{
q_G^2\|e\|^2-\|e-w\|^2\geq0.
}
\tag{35}
\]

#### Proof

Because

\[
e-w
=
G_{\theta,y}(x)-G_{\theta,y}(x^\star),
\]

(35) follows directly from contraction. The two inequalities in (34) follow
from the triangle and reverse-triangle inequalities.
\(\square\)

Equation (34) supplies the error bound (16) with

\[
\kappa_u=\frac{1}{1-q_G}.
\]

### Alternative innovation class

Instead of assuming that \(u_y=I-G_{\theta,y}\) for a contractive map, one may
assume that, relative to a unique zero \(x^\star\),

\[
\langle e,w\rangle
\geq
m\|e\|^2,
\qquad
m>0,
\tag{36}
\]

and

\[
\|w\|
\leq
L\|e\|.
\tag{37}
\]

These are strong monotonicity and Lipschitz conditions anchored at the zero.
For a general strongly monotone Lipschitz operator, (36) and (37) should be
used as separate quadratic constraints. One must not silently replace them by
a stronger cocoercive or gradient-sector IQC unless the additional structure
has actually been established.

---

## 5. Complete Dynamics as a Switched Lur'e System

Fix a unique zero \(x^\star\) of \(u_y\), and define

\[
e_k=x_k-x^\star,
\qquad
w_k=u_y(x^\star+e_k).
\]

Let

\[
s_k
=
\begin{bmatrix}
h_k\\
e_k
\end{bmatrix}.
\tag{38}
\]

For an admissible selector \(\Delta\), define

\[
\bar A_\Delta
=
\begin{bmatrix}
A_\Delta & 0\\
-\eta CA_\Delta & I
\end{bmatrix},
\tag{39}
\]

\[
\bar B_\Delta
=
\begin{bmatrix}
B_\Delta\\
-\eta(CB_\Delta+D)
\end{bmatrix}.
\tag{40}
\]

Then the complete nonlinear iteration is

\[
\boxed{
s_{k+1}
=
\bar A_{\Delta_k}s_k
+
\bar B_{\Delta_k}w_k,
\qquad
w_k=u_y(x^\star+e_k).
}
\tag{41}
\]

This is a switched Lur'e system: a selector-dependent linear state-space
system in feedback with a static nonlinear innovation field.

It is not correct to call \(\bar A_\Delta\) alone the closed-loop matrix when
\(u_y\) is nonlinear. The feedback constraint on \(w_k\) is an essential part
of the dynamics.

### 5.1 Pointwise quadratic constraints

Let

\[
\zeta
=
\begin{bmatrix}
s\\
w
\end{bmatrix}.
\]

Define

\[
E
=
\begin{bmatrix}
0_{\mathcal X\times\mathcal H} & I_{\mathcal X}
\end{bmatrix},
\qquad e=Es,
\]

and let \(R\) be the linear map satisfying

\[
R\zeta
=
\begin{bmatrix}
e\\
w
\end{bmatrix}.
\tag{42}
\]

Every admissible innovation is assumed to satisfy quadratic constraints

\[
\begin{bmatrix}
e\\w
\end{bmatrix}^{\!T}
Q_j
\begin{bmatrix}
e\\w
\end{bmatrix}
\geq0,
\qquad
j=1,\ldots,J.
\tag{43}
\]

For a \(q_G\)-contractive restoration map, (35) corresponds to

\[
Q_G
=
\begin{bmatrix}
(q_G^2-1)I & I\\
I & -I
\end{bmatrix}.
\tag{44}
\]

For (36) and (37), safe separate constraints are

\[
Q_m
=
\begin{bmatrix}
-mI & \tfrac12 I\\
\tfrac12 I & 0
\end{bmatrix},
\tag{45}
\]

\[
Q_L
=
\begin{bmatrix}
L^2I & 0\\
0 & -I
\end{bmatrix}.
\tag{46}
\]

### Theorem 3: Uniform convergence under arbitrary admissible selection

Let

\[
H_\Delta
:=
\begin{bmatrix}
\bar A_\Delta & \bar B_\Delta
\end{bmatrix},
\qquad
J_s
:=
\begin{bmatrix}
I_{r+n} & 0
\end{bmatrix},
\]

where \(J_s\zeta=s\). Suppose there exist

\[
P\succ0,
\qquad
0\leq\rho<1,
\qquad
\tau_j\geq0,
\]

independent of \(\Delta\), such that

\[
\boxed{
H_\Delta^TPH_\Delta
-
\rho^2J_s^TPJ_s
+
\sum_{j=1}^J
\tau_jR^TQ_jR
\preceq0
}
\tag{47}
\]

for every admissible \(\Delta\).

Then, for every admissible selector sequence, including an arbitrary
state-dependent or discontinuous sequence,

\[
\|s_{k+1}\|_P
\leq
\rho\|s_k\|_P,
\tag{48}
\]

and hence

\[
\boxed{
\|s_k\|_P
\leq
\rho^k\|s_0\|_P.
}
\tag{49}
\]

Combined with Theorem 2, the complete state converges to

\[
(h_k,x_k)\to(0,x^\star).
\]

#### Proof

Evaluate (47) on

\[
\zeta_k
=
\begin{bmatrix}
s_k\\
w_k
\end{bmatrix}.
\]

Because \(s_{k+1}=H_{\Delta_k}\zeta_k\),

\[
\|s_{k+1}\|_P^2
-
\rho^2\|s_k\|_P^2
+
\sum_{j=1}^J
\tau_j
\begin{bmatrix}
e_k\\w_k
\end{bmatrix}^{\!T}
Q_j
\begin{bmatrix}
e_k\\w_k
\end{bmatrix}
\leq0.
\]

Every quadratic-constraint term is nonnegative, so

\[
\|s_{k+1}\|_P^2
\leq
\rho^2\|s_k\|_P^2.
\]

Iteration proves (49).
\(\square\)

### 5.2 Local certificates and invariant regions

If the quadratic constraints hold only on a neighborhood
\(\mathcal N_y\) of \(x^\star\), Theorem 3 is local. One must also establish
that the complete trajectory remains in the certified region.

A convenient sufficient construction is an ellipsoid

\[
\mathcal E_c
=
\{s:s^TPs\leq c\}
\]

such that

\[
\pi_x\mathcal E_c
\subseteq
\mathcal N_y.
\]

Inequality (48) makes \(\mathcal E_c\) forward invariant for every admissible
selector. Without such an invariance argument, sampled local Jacobian or IQC
evidence is not a uniform convergence theorem.

### 5.3 Frozen stability is not switched stability

For a linear innovation

\[
w_k=Qe_k,
\qquad
Q=Q^T\succ0,
\]

and a mode \(\lambda\in\sigma(Q)\), separable state-space parameters yield the
modal matrix

\[
M_\Delta(\lambda)
=
\begin{bmatrix}
A_\Delta & B_\Delta\lambda\\
-\eta CA_\Delta
&
I-\eta(CB_\Delta+D)\lambda
\end{bmatrix}.
\tag{50}
\]

For a fixed \(\Delta\), the condition

\[
\sup_{\lambda\in\sigma(Q)}
\rho\bigl(M_\Delta(\lambda)\bigr)<1
\tag{51}
\]

is the exact asymptotic stability condition for the frozen linear iteration.

It is not sufficient when \(\Delta_k\) switches. Individually Schur matrices
can have unstable products. Arbitrary selection requires a joint spectral
radius bound or a common certificate such as

\[
M_\Delta(\lambda)^TPM_\Delta(\lambda)
\preceq
\gamma^2P
\tag{52}
\]

uniformly over the relevant \((\lambda,\Delta)\).

---

## 6. Finite Certification of a Continuous Selector Set

Condition (47) is a semi-infinite family of matrix inequalities. A finite grid
of selector values gives numerical evidence but is not a proof. The ZOH
parameterization permits a rigorous finite reduction in an important case.

Assume

\[
\Lambda
=
\operatorname{diag}(\lambda_1,\ldots,\lambda_r),
\qquad
\lambda_i>0,
\]

and independent channelwise bounds

\[
\delta_i\in
[\delta_{i,\min},\delta_{i,\max}].
\]

Define

\[
a_i=e^{-\lambda_i\delta_i},
\]

so

\[
\underline a_i
:=
e^{-\lambda_i\delta_{i,\max}}
\leq
a_i
\leq
e^{-\lambda_i\delta_{i,\min}}
=:
\overline a_i.
\tag{53}
\]

The admissible pole vector lies in the hyperrectangle

\[
\mathcal A
=
\prod_{i=1}^r
[\underline a_i,\overline a_i].
\tag{54}
\]

Let

\[
A(a)=\operatorname{diag}(a_1,\ldots,a_r).
\]

Because

\[
B(a)
=
(I-A(a))\Lambda^{-1}B,
\tag{55}
\]

the complete matrix

\[
H(a)
=
\begin{bmatrix}
\bar A(a)&\bar B(a)
\end{bmatrix}
\tag{56}
\]

is affine in \(a\).

Let \(\operatorname{vert}(\mathcal A)\) denote the \(2^r\) vertices of
\(\mathcal A\).

### Theorem 4: Exact vertex reduction for independent pole intervals

Fix the architecture matrices, \(\rho\), \(P\succ0\), and IQC multipliers.
Define

\[
\mathcal L(a)
:=
H(a)^TPH(a)
-
\rho^2J_s^TPJ_s
+
\sum_{j=1}^J\tau_jR^TQ_jR.
\tag{57}
\]

Then

\[
\boxed{
\mathcal L(a)\preceq0
\quad
\forall a\in\mathcal A
}
\tag{58}
\]

if and only if

\[
\boxed{
\mathcal L(v)\preceq0
\quad
\forall v\in\operatorname{vert}(\mathcal A).
}
\tag{59}
\]

#### Proof

Necessity is immediate because every vertex belongs to \(\mathcal A\).

For sufficiency, write any \(a\in\mathcal A\) as a convex combination of
vertices:

\[
a=\sum_v\theta_vv,
\qquad
\theta_v\geq0,
\qquad
\sum_v\theta_v=1.
\]

Affineness gives

\[
H(a)=\sum_v\theta_vH(v).
\]

The map \(H\mapsto H^TPH\) is matrix convex for \(P\succeq0\), because

\[
\sum_v\theta_vH(v)^TPH(v)
-
H(a)^TPH(a)
=
\sum_v\theta_v
\bigl(H(v)-H(a)\bigr)^TP
\bigl(H(v)-H(a)\bigr)
\succeq0.
\]

All remaining terms in (57) are independent of \(a\). Therefore

\[
\mathcal L(a)
\preceq
\sum_v\theta_v\mathcal L(v)
\preceq0.
\]

\(\square\)

### 6.1 Shared selectors and conservative outer boxes

If all channels share one scalar \(\delta\), then

\[
a(\delta)
=
\left(
e^{-\lambda_1\delta},
\ldots,
e^{-\lambda_r\delta}
\right)
\]

traces a one-dimensional curve inside \(\mathcal A\). Vertex verification over
the entire box remains sufficient but is generally conservative because the
box contains pole combinations that a shared scalar selector can never
produce.

If

\[
\Lambda=\lambda_hI
\]

and all channels share \(\delta\), then \(a=e^{-\lambda_h\delta}\) is a scalar
interval and checking its two endpoints is exact.

### 6.2 Certification versus synthesis

For a fixed architecture and a fixed candidate rate \(\rho\), the vertex
conditions are linear matrix inequalities in \(P\) and the IQC multipliers.
The best certified \(\rho\) can be found by scalar bisection over an SDP
feasibility problem.

Jointly optimizing

\[
\Lambda,\ B,\ C,\ \eta,\ P,\ \rho
\]

is generally a bilinear or nonlinear matrix-inequality problem. In particular,
the system matrices and the Lyapunov metric cannot all be treated as variables
of one ordinary convex SDP.

Defensible strategies include:

1. choose or learn the architecture, then certify it with an SDP;
2. alternate between architecture updates and certificate updates;
3. use a differentiable sufficient-condition penalty during training and run
   an exact post-training certificate;
4. restrict \(P\) and the SSM realization to structured blocks; or
5. use dedicated robust-control BMI methods.

The number \(2^r\) is prohibitive for a large number of independently selected
channels. A practical certifiable architecture should tie channels into a
small number of time-scale groups, use a shared scalar selector, or exploit
additional block separability.

---

## 7. Stability Is Not Acceleration

Theorems 3 and 4 prove safe convergence. They do not imply that the state-space
solver is faster than the memoryless method. Acceleration must be defined
relative to:

1. the same innovation oracle;
2. the same number of innovation calls per step; and
3. an explicit baseline rate.

### Definition 3: Certified asymptotic acceleration

For an operator class \(\mathfrak U\), let \(q_{\mathrm{base}}\) be the
worst-case asymptotic factor of a specified one-query memoryless baseline.
A state-space solver is certifiably asymptotically faster on
\(\mathfrak U\) if it has a uniform certified factor
\(\gamma_{\mathrm{SSM}}\) satisfying

\[
\gamma_{\mathrm{SSM}}
<
q_{\mathrm{base}}.
\tag{60}
\]

Norm-equivalence constants affect finite-time bounds but not this strict
asymptotic separation.

### Theorem 5: Strict rate separation on SPD quadratic problems

Consider the innovation

\[
u(x)=Q(x-x^\star),
\qquad
\mu I\preceq Q\preceq LI,
\qquad
0<\mu<L.
\tag{61}
\]

The optimal constant-step memoryless gradient iteration

\[
x_{k+1}=x_k-\alpha u(x_k)
\]

uses

\[
\alpha_{\mathrm{GD}}=\frac{2}{L+\mu}
\]

and has worst-case asymptotic factor

\[
q_{\mathrm{GD}}
=
\frac{L-\mu}{L+\mu}
=
\frac{\kappa-1}{\kappa+1},
\qquad
\kappa=\frac{L}{\mu}.
\tag{62}
\]

Now specialize the normalized one-pole ZOH solver to

\[
\Lambda^{-1}B=I,
\qquad
C=I,
\qquad
D=0,
\]

and use a fixed admissible time scale satisfying

\[
A_\delta=\beta I.
\]

This pole is realizable by the ZOH parameterization: for any
\(\lambda_h>0\), take

\[
\Lambda=\lambda_hI,
\qquad
\delta=-\frac{\log\beta}{\lambda_h}>0,
\]

provided the admissible selector interval contains this fixed value.

Then

\[
h_{k+1}
=
\beta h_k+(1-\beta)u(x_k),
\tag{63}
\]

\[
x_{k+1}
=
x_k-\eta h_{k+1}.
\tag{64}
\]

Choose

\[
\beta
=
\left(
\frac{\sqrt L-\sqrt\mu}
{\sqrt L+\sqrt\mu}
\right)^2,
\tag{65}
\]

\[
\eta
=
\frac{1}{\sqrt{\mu L}}.
\tag{66}
\]

Then the state-space iteration has worst-case modal asymptotic factor

\[
q_{\mathrm{SSM}}
=
\frac{\sqrt L-\sqrt\mu}
{\sqrt L+\sqrt\mu}
=
\frac{\sqrt\kappa-1}{\sqrt\kappa+1},
\tag{67}
\]

and, for every \(\kappa>1\),

\[
\boxed{
q_{\mathrm{SSM}}<q_{\mathrm{GD}}.
}
\tag{68}
\]

Both methods use one evaluation of \(u\) per iteration.

#### Proof

Because

\[
x_k-x_{k-1}=-\eta h_k,
\]

eliminating \(h_k\) from (63)-(64) gives

\[
x_{k+1}
=
x_k
-
\eta(1-\beta)u(x_k)
+
\beta(x_k-x_{k-1}).
\tag{69}
\]

This is the heavy-ball recurrence with effective gradient step

\[
\alpha=\eta(1-\beta).
\]

Let

\[
r
=
\frac{\sqrt L-\sqrt\mu}
{\sqrt L+\sqrt\mu}.
\]

Then \(\beta=r^2\), and (66) gives

\[
\alpha
=
\eta(1-\beta)
=
\frac{4}{(\sqrt L+\sqrt\mu)^2}.
\]

For an eigenmode \(\lambda\in[\mu,L]\), the characteristic polynomial is

\[
z^2-(1+\beta-\alpha\lambda)z+\beta.
\tag{70}
\]

At \(\lambda=\mu\) it equals

\[
(z-r)^2,
\]

and at \(\lambda=L\) it equals

\[
(z+r)^2.
\]

For intermediate eigenvalues the roots form a complex-conjugate pair of
modulus \(r\). Hence the worst modal spectral radius is \(r\), proving (67).
A direct comparison of (62) and (67) gives (68).
\(\square\)

At the endpoint modes, the repeated root can produce a polynomial prefactor
\(kr^k\). Thus (67) is an asymptotic spectral factor. For every
\(\epsilon>0\), it yields a geometric bound with factor \(r+\epsilon\) and a
corresponding finite constant.

### 7.1 Meaning and limitation of Theorem 5

Theorem 5 proves that the DC-normalized ZOH family contains a strict
one-query accelerator on the SPD quadratic class. It does not establish that:

- acceleration holds for every nonlinear contraction;
- every selector schedule is faster than the baseline;
- an adaptive selector is better than the best fixed selector; or
- recovering heavy-ball is itself a novel optimization result.

Its role is to show that equilibrium normalization does not eliminate the
ability to accelerate.

### 7.2 Robust rate synthesis over a selector set

The stronger research objective is

\[
\begin{aligned}
\underset{
\Lambda,B,C,\eta,P,\gamma
}{\operatorname{minimize}}
\quad&
\gamma
\\
\text{subject to}\quad&
\text{DC normalization},
\\
&
P\succ0,
\\
&
\mathcal L(v;P,\gamma)\preceq0,
\qquad
\forall v\in\operatorname{vert}(\mathcal A).
\end{aligned}
\tag{71}
\]

If a feasible design satisfies

\[
\gamma_{\mathrm{cert}}
<
q_{\mathrm{base}},
\tag{72}
\]

then every selector sequence in the certified set has a strictly better
asymptotic Lyapunov factor than the chosen baseline.

Problem (71) is robust/common-Lyapunov synthesis, not an ordinary convex SDP.
The certificate is finite because of Theorem 4, but joint synthesis remains
nonconvex.

Two questions must be reported separately:

1. **selector safety:** are all admissible selector sequences stable?
2. **selector value:** does learned or adaptive selection improve on the best
   fixed time scale?

The common worst-case certificate answers the first question. The second needs
a separate theorem on a restricted operator class or a controlled empirical
comparison.

Until (72) is achieved on a nontrivial selector interval, the conservative
paper title is

> Certified Equilibrium-Preserving Time-Scale-Selective State-Space Solvers.

The word acceleration becomes appropriate when a strict rate separation is
proved and certified for the claimed setting.

---

## 8. Robustness and A-Posteriori Stopping

The common certificate also gives standard but useful consequences for the
complete learned solver.

### Theorem 6: Input-to-state stability for additive state perturbations

Assume Theorem 3 and consider the perturbed iteration

\[
\widetilde s_{k+1}
=
\mathcal T_{\Delta_k}(\widetilde s_k)+d_k,
\tag{73}
\]

where the ideal transition satisfies

\[
\|\mathcal T_\Delta(s)\|_P
\leq
\rho\|s\|_P
\]

for every admissible \(\Delta\). Then

\[
\boxed{
\|\widetilde s_K\|_P
\leq
\rho^K\|\widetilde s_0\|_P
+
\sum_{j=0}^{K-1}
\rho^{K-1-j}\|d_j\|_P.
}
\tag{74}
\]

In particular, if

\[
\|d_k\|_P\leq\varepsilon,
\]

then

\[
\limsup_{K\to\infty}
\|\widetilde s_K\|_P
\leq
\frac{\varepsilon}{1-\rho}.
\tag{75}
\]

#### Proof

The triangle inequality gives

\[
\|\widetilde s_{k+1}\|_P
\leq
\rho\|\widetilde s_k\|_P+\|d_k\|_P.
\]

Unrolling this scalar recursion proves the result.
\(\square\)

The perturbation channel must be stated explicitly. Innovation error,
quantization error, observation perturbation, and direct state noise generally
enter through different matrices and therefore have different induced
\(P\)-norm gains.

### Theorem 7: Full-state residual stopping certificate

Suppose the ideal selected transition satisfies

\[
\|T_y(z)-z^\star\|_P
\leq
\rho\|z-z^\star\|_P,
\qquad
0\leq\rho<1,
\tag{76}
\]

for the unique certified equilibrium \(z^\star=(0,x^\star)\). Then

\[
\boxed{
\|z-z^\star\|_P
\leq
\frac{\|z-T_y(z)\|_P}{1-\rho}.
}
\tag{77}
\]

#### Proof

\[
\begin{aligned}
\|z-z^\star\|_P
&\leq
\|z-T_y(z)\|_P
+
\|T_y(z)-z^\star\|_P
\\
&\leq
\|z-T_y(z)\|_P
+
\rho\|z-z^\star\|_P.
\end{aligned}
\]

Rearrangement proves (77).
\(\square\)

The stopping residual must include both

\[
h_{k+1}-h_k
\]

and

\[
x_{k+1}-x_k.
\]

Looking only at \(p_k\), the image update, or PSNR change does not certify that
the persistent memory has equilibrated.

Combining (77) with the image projection

\[
\|\pi_x\|_P
:=
\sup_{z\neq0}
\frac{\|\pi_xz\|}{\|z\|_P}
\]

gives

\[
\|x-x^\star\|
\leq
\frac{\|\pi_x\|_P}{1-\rho}
\|z-T_y(z)\|_P.
\tag{78}
\]

Together with (2),

\[
\|x-x^\dagger(y)\|
\leq
\frac{\|\pi_x\|_P}{1-\rho}
\|z-T_y(z)\|_P
+
\|x^\star-x^\dagger(y)\|.
\tag{79}
\]

Equation (79) cleanly separates certified optimization error from unavoidably
task-dependent equilibrium bias.

---

## 9. Architecture Implied by the Theory

The theorems impose concrete design obligations.

### 9.1 Restoration operator

Use a map \(G_{\theta,y}\) or innovation \(u_{\theta,y}\) whose equilibrium has
a specified meaning. For a global certificate, the innovation must satisfy a
global contraction, strong-monotonicity/Lipschitz, or other valid IQC. For a
local certificate, the corresponding invariant region must be constructed.

### 9.2 Stable generator

Use

\[
\Lambda
=
\operatorname{diag}
\bigl(
\lambda_{\min}
+
\operatorname{softplus}(\ell_i)
\bigr),
\qquad
\lambda_{\min}>0.
\]

This makes every continuous-time memory pole strictly stable.

### 9.3 Strictly positive bounded selector

Parameterize

\[
\delta_i
=
\delta_{i,\min}
+
(\delta_{i,\max}-\delta_{i,\min})
\operatorname{sigmoid}(g_i).
\]

The strict lower bound prevents frozen-memory equilibria. A finite upper bound
defines a compact certification set.

### 9.4 Exact input tying

Do not learn \(A_\Delta\) and \(B_\Delta\) independently. Use

\[
A_\Delta=e^{-\Delta\Lambda},
\qquad
B_\Delta=(I-A_\Delta)\Lambda^{-1}B.
\]

This is the parameter tying that makes the steady memory gain independent of
the selected time scale.

### 9.5 Derived feedthrough

Do not independently learn \(D\). Set

\[
D=I-C\Lambda^{-1}B
\]

or, for a chosen injective steady preconditioner \(K_0\),

\[
D=K_0-C\Lambda^{-1}B.
\]

### 9.6 Certifiable selector dimension

Independent selection of thousands of channels produces an intractable vertex
set. Use a small number of tied time-scale groups, a scalar selector, or a
structured separable certificate.

### 9.7 Complete-state stopping

Terminate using

\[
\left\|
\begin{bmatrix}
h_{k+1}-h_k\\
x_{k+1}-x_k
\end{bmatrix}
\right\|_P,
\]

not merely the magnitude of the image direction.

---

## 10. Theory-Driven Validation

Experiments should test each theoretical layer separately.

### 10.1 Steady-state transparency

For many admissible time scales, numerically verify

\[
(I-A_\Delta)^{-1}B_\Delta
\approx
\Lambda^{-1}B
\]

and

\[
D+C(I-A_\Delta)^{-1}B_\Delta
\approx
I.
\]

Compare exact ZOH tying against independently learned \(A_\Delta,B_\Delta\).

### 10.2 Equilibrium preservation

Starting from multiple memory states and image initializations, verify that:

1. the full residual converges to zero;
2. the limiting memory converges to zero; and
3. different selector policies approach the same learned image equilibrium.

### 10.3 Full-loop certificate

Report:

- the certified \(\rho\);
- the selector interval or pole box;
- the Lyapunov condition number;
- the number and structure of verified vertices; and
- whether the certificate is global or restricted to an invariant region.

Sampled Jacobian norms may accompany this result but cannot replace the
uniform certificate.

### 10.4 Rate separation

Under an equal one-innovation-query budget, compare:

1. the memoryless baseline;
2. fixed-time-scale normalized ZOH memory;
3. adaptive time-scale normalized ZOH memory;
4. reset-memory ablation;
5. unconstrained recurrent memory; and
6. standard fixed-point acceleration baselines.

Report both empirical image error and the full-state residual. A lower finite
depth loss is not, by itself, a proof of a better asymptotic rate.

### 10.5 Necessary ablations

The following ablations isolate the claimed structure:

- remove DC normalization;
- set \(\delta_{\min}=0\);
- learn \(B_\Delta\) independently of \(A_\Delta\);
- replace the time-scale selector by a fixed pole;
- stabilize only \(A_\Delta\) without a full-loop certificate;
- reset \(h_k\) at every step; and
- stop using the image residual instead of the full-state residual.

---

## 11. Claim Boundary and Related Work Position

The following claims are background facts, not publication-level novelty:

- recurrent hidden state can summarize optimization history;
- a shared recurrent solver can be evaluated for additional steps;
- state-space filters include momentum and heavy-ball methods;
- exact ZOH preserves the steady response of a continuous linear system under
  the stated conditions;
- common Lyapunov functions certify arbitrary switching;
- IQCs analyze feedback interconnections; and
- fixed-point accelerators can preserve the fixed point of a base map.

The closest conceptual neighbors include:

1. recurrent inference machines and recurrent learned optimizers;
2. history-aware algorithm unrolling;
3. state-space/IQC analyses of first-order optimization;
4. stationary multi-step methods;
5. deep equilibrium models and learned equilibrium solvers;
6. Anderson and learned fixed-point acceleration; and
7. accelerated learned inverse-problem solvers.

### 11.1 Selected references for positioning

The following primary references should be treated as mandatory comparison
points rather than optional background:

- [Recurrent Inference Machines](https://arxiv.org/abs/1706.04008), for a
  persistent recurrent state that learns an inference procedure for inverse
  problems;
- [Learning to Learn by Gradient Descent by Gradient
  Descent](https://arxiv.org/abs/1606.04474), for shared recurrent learned
  optimization;
- [History-Cognizant Algorithm
  Unrolling](https://arxiv.org/abs/1912.07197), for explicit cross-iteration
  history in inverse problems;
- [Analysis and Design of Optimization Algorithms via Integral Quadratic
  Constraints](https://arxiv.org/abs/1408.3595), for the state-space/IQC
  analysis of first-order algorithms;
- [On the Iteration Complexity of Oblivious First-Order Optimization
  Algorithms](https://arxiv.org/abs/1605.03529), for stationary multi-step
  methods and modal complexity;
- [Deep Equilibrium Models](https://arxiv.org/abs/1909.01377), for weight-tied
  implicit equilibrium representations;
- [Anderson-acceleration rate
  analysis](https://arxiv.org/abs/1810.08455), for strict fixed-point
  acceleration results;
- [Neural Fixed-Point
  Acceleration](https://arxiv.org/abs/2107.10254), for learned fixed-point
  accelerators;
- [Neural Deep Equilibrium
  Solvers](https://openreview.net/forum?id=B0oHOwT5ENL), for learning a solver
  separately from the equilibrium map;
- [Anderson-accelerated learned inverse
  problems](https://arxiv.org/abs/2312.12693), for the nearest
  inverse-problem acceleration setting;
- [Mamba](https://arxiv.org/abs/2312.00752), to distinguish general
  input-dependent selectivity from the narrower time-scale selectivity studied
  here; and
- [sampled-data steady-state preservation in control
  systems](https://doi.org/10.1109/CDC.2006.377528), for the classical control
  context of steady-gain preservation under sampling.

The defensible candidate contribution is the combined construction

\[
\boxed{
\begin{array}{c}
\text{DC-normalized time-scale-selective ZOH realization}
\\[2mm]
+
\text{continuous-selector common certificate}
\\[2mm]
+
\text{finite vertex verification}
\\[2mm]
+
\text{certificate-constrained rate synthesis}.
\end{array}
}
\tag{80}
\]

No single row of (80) should be presented as independently unprecedented
without a dedicated literature audit.

### 11.2 Invalid implications

\[
\rho(A_\Delta)<1
\Longrightarrow
\text{stable complete solver},
\]

\[
\sup_\Delta\rho(M_\Delta)<1
\Longrightarrow
\text{stability under switching},
\]

\[
\text{constant DC gain}
\Longrightarrow
\text{dynamical convergence},
\]

\[
\text{linear convergence}
\Longrightarrow
\text{acceleration},
\]

\[
\text{safe arbitrary selection}
\Longrightarrow
\text{adaptive selection is beneficial},
\]

\[
\text{convergence to a learned equilibrium}
\Longrightarrow
\text{zero restoration bias},
\]

and

\[
\|p_k\|\approx0
\Longrightarrow
\|(h_k,x_k)-T_y(h_k,x_k)\|\approx0.
\]

---

## 12. Main-Paper Theorem Chain

The main paper can be organized around the following compact chain.

### Result A: Steady-state characterization

Every selected recurrent residual filter has steady gains

\[
L_\xi=(I-A_\xi)^{-1}B_\xi,
\qquad
K_\xi=D_\xi+C_\xi L_\xi.
\]

Its fixed points satisfy

\[
h^\star=L_{\xi^\star}u(x^\star),
\qquad
K_{\xi^\star}u(x^\star)=0.
\]

### Result B: Equilibrium-transparent ZOH construction

Exact time-scale selection with

\[
B_\Delta=(I-A_\Delta)\Lambda^{-1}B
\]

and

\[
D=I-C\Lambda^{-1}B
\]

gives

\[
\operatorname{Fix}(T_y)
=
\{0\}\times\operatorname{zer}(u_y)
\]

for every admissible selector.

### Result C: Uniform switched nonlinear convergence

A common \(P\)-metric and valid IQC multipliers satisfying (47) give

\[
\|s_k\|_P\leq\rho^k\|s_0\|_P
\]

for arbitrary admissible state-dependent time-scale selection.

### Result D: Finite continuous-set certification

For independent diagonal pole intervals, the continuous family of LMIs is
equivalent to the finite set of vertex LMIs.

### Result E: Rate separation

The normalized ZOH family contains the optimally tuned heavy-ball recurrence
on SPD quadratics and therefore has a strictly better asymptotic factor than
the optimal constant-step memoryless gradient method. A stronger
all-selectors acceleration claim requires a feasible common certificate with
\(\gamma_{\mathrm{cert}}<q_{\mathrm{base}}\).

---

## 13. Open Technical Tasks

Before the theory can be considered complete, the following items must be
resolved rather than assumed:

1. choose the innovation class that the actual restoration architecture can
   genuinely satisfy;
2. determine whether the certificate is global or local and, in the local
   case, construct an invariant ellipsoid;
3. choose a selector grouping for which vertex verification is computationally
   realistic;
4. solve or approximately solve the robust synthesis problem (71);
5. determine whether a nontrivial selector interval admits
   \(\gamma_{\mathrm{cert}}<q_{\mathrm{base}}\);
6. distinguish a theorem showing safe selectivity from evidence that adaptive
   selectivity improves performance;
7. specify the exact perturbation channels used by the ISS analysis; and
8. complete a focused literature audit of learned fixed-point acceleration,
   equilibrium solvers, passivity/IQC-constrained learned dynamics, and
   equilibrium-preserving recurrent architectures.

These are the actual research questions. The broad observation that an SSM can
store optimization history is no longer the center of the theory.

---

## 14. Compact Publication-Facing Statement

For a fixed observation, we separate a restoration operator from the recurrent
mechanism used to solve its equilibrium equation. A general recurrent residual
filter has a selector-dependent steady gain

\[
K_\xi=D_\xi+C_\xi(I-A_\xi)^{-1}B_\xi,
\]

which reveals exactly how spurious equilibria can arise. We construct a
time-scale-selective exact-ZOH realization with derived feedthrough

\[
D=I-C\Lambda^{-1}B
\]

so that every admissible time scale has unit DC gain. Consequently, the
state-space memory is a pure transient correction and the complete recurrent
solver has exactly the same image equilibria as the base restoration operator.
We represent the nonlinear complete dynamics as a switched Lur'e system and
give a common Lyapunov/IQC condition ensuring linear convergence under
arbitrary state-dependent time-scale selection. For diagonal ZOH poles, the
continuous selector family admits a finite vertex certificate. Finally, we
separate safe convergence from acceleration: the normalized family strictly
improves on the memoryless rate for SPD quadratic problems, while general
nonlinear acceleration is claimed only when a certified rate beats the chosen
baseline.
