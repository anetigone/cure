# Optimization-Time State-Space Unfolding

This draft rewrites the theory around the main modeling contribution of CURE:
the state-space recurrence is placed on the restoration-iteration axis, not on
the spatial token axis. The purpose is to make the theoretical section deeper
without overstating standard control or fixed-point tools as new mathematics.

## 1. Modeling Object

Let \(y\) be the degraded observation. CURE maintains an explicit recurrent
restoration state

\[
z_k=(x_k,h_k,d_k,s_k),
\]

where \(x_k\) is the current image estimate, \(h_k\) is the SSM hidden state,
\(d_k\) is the degradation state, and \(s_k\) is the cross-stage feedback
state. The initialization is

\[
z_0=I_\theta(y)=(y,h_0(y),d_0(y),0).
\]

For fixed \(y\), one CURE step defines a controlled transition

\[
z_{k+1}=T_\theta(z_k;y).
\]

The important difference from SSM-based image backbones is the recurrence
index. A spatial SSM scans an ordered image sequence

\[
p_1,p_2,\ldots,p_N,
\]

where each \(p_i\) is a pixel, patch, window, or token. CURE instead scans the
restoration trajectory

\[
z_0,z_1,\ldots,z_K.
\]

Thus the SSM state is a solver state. It stores information about past
restoration updates, not only about earlier spatial locations in a feature map.

### Proposition 1: Axis-Shifted State-Space Recurrence

For a fixed observation \(y\), a shared-stage CURE model defines a
time-homogeneous discrete dynamical system

\[
T_\theta^K(I_\theta(y);y)
=
\underbrace{T_\theta(\cdots T_\theta}_{K\ \text{times}}
(I_\theta(y);y)\cdots;y).
\]

Consequently, the \(K\)-step restoration map is

\[
f_K(y)=\pi_x T_\theta^K(I_\theta(y);y),
\]

and any larger inference depth \(K+L\) is parameter-free.

By contrast, an unshared \(K\)-stage unfolding model has the form

\[
z_K=T_{K-1}\circ\cdots\circ T_0(z_0;y).
\]

It does not define \(z_{K+1}\) unless a new stage map \(T_K\) is supplied.

**Proof.** The first statement is the semigroup law of repeated composition of
one map. The second follows because the unshared model is a finite list of
stage-indexed maps. \(\square\)

**Interpretation.** This proposition is simple, but it identifies the correct
mathematical object. CURE is not only a finite network with an SSM block. It is
a learned restoration dynamical system whose state evolves along optimization
time.

## 2. Shared Parameters Do Not Imply Identical Stage Behavior

A common concern is that sharing \(T_\theta\) across unfolding steps may reduce
expressive power. In CURE, parameter sharing does not mean every step performs
the same image update. The transition is shared as a function, but its input
state evolves:

\[
x_{k+1}
=
x_k+\Phi_\theta(x_k,y,h_k,d_k,s_k).
\]

The effective update rule at step \(k\) is conditioned on the persistent solver
state \((h_k,d_k,s_k)\). If this state changes with \(k\), then the image-level
map changes with \(k\), even though the parameters are tied.

### Proposition 2: Persistent State Induces an Implicit Stage Schedule

Consider the class of shared transitions of the form

\[
c_{k+1}=P(c_k), \qquad
x_{k+1}=x_k+\sum_{i=0}^{K-1} c_{k,i}\Phi_i(x_k,y),
\]

where \(c_k\in\mathbb R^K\) is part of the recurrent state. If
\(c_0=e_0\) and \(P(e_i)=e_{i+1}\) for \(i<K-1\), then the tied transition
emulates the first \(K\) stages of an unshared unfolding model

\[
x_{i+1}=x_i+\Phi_i(x_i,y).
\]

Thus a shared recurrent transition can represent stage-dependent behavior by
using its state as an implicit clock or schedule.

**Proof.** By induction, \(c_i=e_i\) for the first \(K\) steps. Substituting
\(c_i=e_i\) into the image update selects \(\Phi_i\). \(\square\)

**Interpretation.** CURE does not explicitly insert a one-hot clock. Instead,
the continuous state \((h_k,d_k,s_k)\) can learn a softer version of this
schedule. This is why shared-stage CURE should be viewed as a state-conditioned
solver, not as a stage-agnostic repeated CNN.

## 3. Causal Memory Kernel Over Restoration History

At each restoration step, CURE forms an optimization-time input

\[
u_k
=
\operatorname{Concat}
\left(
\mathcal F_x(x_k),
\mathcal F_y(y),
\mathcal F_g(g_k),
d_k,
\mathcal F_s(s_k)
\right),
\]

where

\[
g_k=\mathcal G_\theta(x_k,y,d_k)
\]

is an implicit data-consistency field. The SSM core locally freezes an affine
hidden-state dynamics

\[
\dot h(t)=A_kh(t)+v_k,
\]

with

\[
A_k
=
-\operatorname{diag}
\left(a_{\min}+\operatorname{softplus}(a_\theta(u_k))\right),
\qquad
v_k=v_\theta(u_k).
\]

The exact zero-order-hold update is

\[
h_{k+1}=\bar A_k h_k+\bar b_k v_k,
\]

where

\[
\bar A_k=\exp(\Delta_k A_k),
\qquad
\bar b_k=A_k^{-1}(\bar A_k-I).
\]

Because \(A_k\) is diagonal with strictly negative entries when
\(a_{\min}>0\), this recurrence is stable under frozen input. More importantly,
when placed on the optimization-time axis, the recurrence gives a causal memory
kernel over the restoration trajectory.

### Proposition 3: Optimization-Time History Kernel

Define

\[
\Gamma_{K:t}
=
\bar A_{K-1}\bar A_{K-2}\cdots \bar A_t,
\qquad
\Gamma_{K:K}=I.
\]

Then

\[
h_K
=
\Gamma_{K:0}h_0
+
\sum_{t=0}^{K-1}
\Gamma_{K:t+1}\bar b_t v_t.
\]

If \(a_{\min}>0\) and \(\Delta_k\geq \Delta_{\min}>0\), then

\[
\|\Gamma_{K:t}\|_\infty
\leq
q_h^{K-t},
\qquad
q_h=\exp(-a_{\min}\Delta_{\min})<1.
\]

Thus the influence of an earlier optimization-time input \(v_t\) on the later
state \(h_K\) decays at least geometrically in \(K-t\), before considering
additional learned feedback paths through \(x,d,s\).

**Proof.** Recursively expand the affine recurrence. The product bound follows
from \(\|\bar A_k\|_\infty\leq q_h\) and submultiplicativity. \(\square\)

**Interpretation.** Since

\[
v_t=v_\theta(x_t,y,g_t,d_t,s_t),
\]

the hidden state \(h_K\) is a learned exponentially fading summary of previous
image estimates, implicit data-consistency fields, degradation states, and
feedback features. In this sense, CURE implements a learned causal memory kernel
over the restoration trajectory.

### Relation to Momentum

If \(\bar A_k=qI\) and \(\bar b_k=bI\) are constant, the hidden update reduces
to

\[
h_{k+1}=qh_k+bv_k,
\]

which is an exponential moving average of the optimization-time inputs. CURE
generalizes this idea by making the decay, input transformation, readout, and
image update state-dependent and degradation-conditioned. The SSM state can
therefore be interpreted as a learned momentum-like memory, but with adaptive
per-channel time constants.

## 4. Implicit Data-Consistency as a Pseudo-Gradient

CURE does not assume a known degradation operator \(\mathcal A_d\). Instead, it
learns

\[
g_k=\mathcal G_\theta(x_k,y,d_k),
\]

which plays the role of a degradation-conditioned pseudo-gradient. This field
need not equal the gradient of an explicit analytic energy. Nevertheless, it can
be given an optimization interpretation through an alignment condition.

Let \(E_y(x)\) be an unknown ideal restoration energy for observation \(y\).
Suppose that along a trajectory the learned field satisfies

\[
\langle g_k,\nabla E_y(x_k)\rangle
\geq
\mu \|\nabla E_y(x_k)\|^2,
\qquad
\mu>0.
\]

This says that \(g_k\) has a positive component in the true descent direction.
If the effective image update admits the decomposition

\[
x_{k+1}
=
x_k-\eta_k g_k+r_k,
\]

where \(r_k\) is the learned prior and feedback correction, then standard
smoothness arguments give a descent-style certificate.

### Proposition 4: Approximate Descent Under Field Alignment

Assume \(E_y\) has \(L\)-Lipschitz gradient. If

\[
x_{k+1}=x_k-\eta_k g_k+r_k,
\]

\[
\langle g_k,\nabla E_y(x_k)\rangle
\geq
\mu \|\nabla E_y(x_k)\|^2,
\]

and

\[
\|r_k\|\leq \epsilon_k\|\nabla E_y(x_k)\|,
\]

then

\[
E_y(x_{k+1})
\leq
E_y(x_k)
-
\left(
\eta_k\mu-\epsilon_k-\frac{L}{2}
(\eta_k\|g_k\|/\|\nabla E_y(x_k)\|+\epsilon_k)^2
\right)
\|\nabla E_y(x_k)\|^2.
\]

Therefore, for sufficiently small \(\eta_k\) and sufficiently controlled
correction \(r_k\), the learned field and prior update produce a local energy
decrease.

**Proof sketch.** Apply the smoothness inequality

\[
E_y(x+\Delta)
\leq
E_y(x)+\langle \nabla E_y(x),\Delta\rangle
+\frac{L}{2}\|\Delta\|^2
\]

with \(\Delta=-\eta_k g_k+r_k\), then use the alignment and correction bounds.
\(\square\)

**Interpretation.** This result should not be presented as a guarantee that the
trained network minimizes a known energy. Its role is to clarify what it would
mean for the implicit field to behave as a valid data-consistency direction.
It also suggests diagnostics: measure whether \(g_k\) or the effective image
increment correlates with error reduction along the trajectory.

## 5. Anytime Interpretation and A-Posteriori Residuals

Because shared-stage CURE defines \(T_\theta^K\) for arbitrary \(K\), it can be
evaluated beyond its training depth. Depth extrapolation is meaningful only if
the trajectory remains controlled. The following statements give two levels of
interpretation.

### Proposition 5: Residual Summability Implies Trajectory Convergence

If the image increments satisfy

\[
\sum_{k=0}^{\infty}\|x_{k+1}-x_k\| < \infty,
\]

then \(x_k\) is a Cauchy sequence and converges in any complete image norm.

**Proof.** For \(m>n\),

\[
\|x_m-x_n\|
\leq
\sum_{k=n}^{m-1}\|x_{k+1}-x_k\|.
\]

The tail of a convergent series goes to zero. \(\square\)

**Interpretation.** This does not identify the limit as the ground truth image.
It gives an anytime stability criterion: if later updates become summably
small, running more steps does not destabilize the restoration.

### Theorem 1: A-Posteriori Fixed-Point Residual Under Contraction

Assume that for fixed \(y\), \(T_\theta(\cdot;y)\) is a contraction on a
complete invariant set \(\mathcal Z\) under norm \(\|\cdot\|\):

\[
\|T_\theta(z;y)-T_\theta(z';y)\|
\leq
q\|z-z'\|,
\qquad
q<1.
\]

Then there is a unique fixed point \(z^\star(y)\), and every iterate satisfies

\[
\|z_K-z^\star(y)\|
\leq
\frac{1}{1-q}\|z_{K+1}-z_K\|.
\]

**Proof.** Banach's fixed-point theorem gives existence and uniqueness. Also,

\[
\|z^\star-z_K\|
\leq
\sum_{j=K}^{\infty}\|z_{j+1}-z_j\|
\leq
\sum_{j=0}^{\infty} q^j \|z_{K+1}-z_K\|
=
\frac{1}{1-q}\|z_{K+1}-z_K\|.
\]

\(\square\)

**Interpretation.** The relative step residual is not only a heuristic curve.
Under a contraction certificate, it becomes an a-posteriori bound on the
remaining distance to equilibrium. Even without a certified global \(q\), the
observed residual is a useful dynamical diagnostic.

## 6. Block Small-Gain Certificate for the Full System

The hidden SSM contraction alone does not prove convergence of CURE. The full
transition includes feedback through image updates, degradation updates, and
SAM-style cross-stage features. We therefore view the complete model as a
four-block nonlinear feedback system.

For two states \(z,z'\), define block distances

\[
r(z,z')
=
\begin{bmatrix}
\|x-x'\|_x\\
\|h-h'\|_h\\
\|d-d'\|_d\\
\|s-s'\|_s
\end{bmatrix}.
\]

Suppose there is a nonnegative matrix \(M\in\mathbb R_+^{4\times4}\) such that

\[
r(T_\theta(z;y),T_\theta(z';y))
\preceq
M r(z,z')
\]

on a closed invariant domain. Lemma-level SSM stability contributes to the
hidden self-gain, but the learned CNN paths determine the cross-block gains.

### Theorem 2: Small-Gain Fixed-Point Certificate

If

\[
\rho(M)<1,
\]

then \(T_\theta(\cdot;y)\) is a contraction in a weighted block maximum norm.
Consequently, the shared CURE transition has a unique fixed point in the
domain and converges geometrically to it.

**Proof sketch.** Choose \(q\in(\rho(M),1)\). Since \(\rho(M/q)<1\), the
Neumann series is nonnegative. Let

\[
w=(I-M/q)^{-1}\mathbf 1>0.
\]

Then \(Mw\prec qw\). The weighted norm

\[
\|z-z'\|_w=\max_i r_i(z,z')/w_i
\]

satisfies

\[
\|T_\theta(z;y)-T_\theta(z';y)\|_w
\leq q\|z-z'\|_w.
\]

Banach's theorem applies. \(\square\)

**Interpretation.** This theorem is a standard small-gain certificate, not the
mathematical novelty of CURE. Its purpose is to show how the proposed
optimization-time solver can be audited. The current model can report empirical
directional gains, but a fully certified version would need spectral
normalization or explicit operator-norm control to upper-bound every entry of
\(M\).

## 7. Position Relative to Existing Families

### Spatial SSM Restoration Models

SSM/Mamba restoration backbones use state-space layers as spatial or token
mixers. Their recurrence order is induced by a scan over image tokens, windows,
directions, frequency bands, or multi-scale feature sequences. Such models
improve long-range visual modeling, but their SSM state is tied to spatial
ordering.

CURE changes the recurrence axis. The SSM state persists across solver
iterations:

\[
(x_0,h_0,d_0,s_0)
\rightarrow
(x_1,h_1,d_1,s_1)
\rightarrow
\cdots
\rightarrow
(x_K,h_K,d_K,s_K).
\]

The state-space model no longer says "remember previous pixels"; it says
"remember previous restoration updates."

### Mamba-Unfolding Hybrids

Recent Mamba-unfolding methods combine physical unfolding with Mamba-style
image priors or selective scan modules. These works are close and should be
cited carefully. The distinction is that their SSM component is typically an
intra-stage feature prior or scan-based restoration module, while CURE makes
the SSM hidden variable part of the persistent optimization-time state.

Therefore the claim should not be "SSM has never been used with unfolding."
The safer claim is:

> CURE formulates the restoration process itself as an optimization-time SSM,
> where the SSM state is carried across unfolding iterations as a solver
> memory.

### DEQ and Shared-Weight Fixed-Point Networks

Shared-stage CURE is structurally related to DEQ models because repeated
application of one transition can be interpreted through a fixed point. The
difference is not the fixed-point theorem. The difference is the restoration
state being certified: CURE couples image, degradation, feedback, and a stable
exponential SSM memory over optimization time.

Thus DEQ tools are used as analysis instruments, not as the source of novelty.

## 8. Publication-Facing Claims

The theory should support the following claims.

1. **Axis shift.** CURE moves the SSM recurrence from spatial scan order to
   optimization time.

2. **Persistent solver memory.** The hidden SSM state is an exponentially
   fading causal memory over past restoration updates.

3. **Shared but stage-adaptive behavior.** Parameter sharing does not force
   identical image updates, because the persistent state induces an implicit
   stage schedule.

4. **Pseudo-gradient interpretation.** The implicit data-consistency field can
   be understood through alignment with an unknown restoration energy, even
   when no analytic degradation operator is available.

5. **Auditable dynamics.** Standard ZOH, hidden contraction, residual, and
   small-gain tools provide stability diagnostics and sufficient convergence
   certificates for the optimization-time transition.

## 9. Suggested Experimental Diagnostics

The experiments should test the theoretical story rather than only final
PSNR/SSIM.

| Diagnostic | What it tests |
|---|---|
| Depth extrapolation \(K>K_{\mathrm{train}}\) | Whether \(T_\theta^K\) remains meaningful beyond training depth |
| Relative step residual \(\|x_{k+1}-x_k\|/\|x_k\|\) | Anytime behavior and approximate fixed-point residual |
| Observed \(\max \bar A_k\) vs. \(q_h\) | Frozen-input hidden SSM contraction |
| Hidden-state reset ablation | Whether persistent \(h_k\) actually carries useful solver memory |
| Degradation-state freeze ablation | Whether \(d_k\) contributes to state-conditioned updates |
| Feedback-state reset ablation | Whether \(s_k\) induces cross-stage adaptation |
| Field-update correlation | Whether \(g_k\) or \(\Delta x_k\) aligns with error reduction |
| Directional block-gain matrix | Local evidence for or against small-gain behavior |

The most important ablation for the theory is not simply "remove SSM." It is:

\[
h_{k+1}\ \text{computed normally, but } h_k \text{ reset between steps}.
\]

If performance or depth extrapolation degrades, it directly supports the
persistent optimization-time memory claim.

## 10. Compact Theory Paragraph for the Main Paper

A concise version for the method or contribution section could be:

> CURE treats image restoration as an optimization-time state-space dynamical
> system. Unlike SSM-based restoration backbones that scan pixels, windows, or
> tokens inside an image feature map, CURE carries a persistent SSM hidden state
> across unfolding iterations. For a fixed observation \(y\), the shared-stage
> model defines a controlled transition \(z_{k+1}=T_\theta(z_k;y)\) over
> \(z_k=(x_k,h_k,d_k,s_k)\). Repeated application gives a parameter-free
> depth-extrapolatable solver \(f_K(y)=\pi_xT_\theta^K(I_\theta(y);y)\). The
> exponential SSM update makes \(h_k\) a stable causal memory kernel over past
> data-consistency fields, degradation states, image estimates, and feedback
> features. This persistent state also lets a tied transition induce
> stage-dependent behavior through an implicit schedule. Standard ZOH,
> contraction, and small-gain arguments are used to audit the resulting
> nonlinear feedback system; the novelty lies in the optimization-time SSM
> formulation rather than in the fixed-point tools themselves.

