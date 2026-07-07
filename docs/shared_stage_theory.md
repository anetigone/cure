# Shared-Stage CURE: Optimization-Time SSM Theory

## 1. What the theory should claim

The main theoretical contribution is **not** the zero-order-hold
discretization, the hidden-state contraction proof, or the small-gain
fixed-point argument. Those are standard tools from control theory and
fixed-point network analysis.

The contribution is the modeling move:

> CURE places the SSM on the **optimization-time axis** \(k\), shares the same
> transition across unfolding steps, and treats the SSM state as a persistent
> solver state. The SSM is therefore the dynamics of the restoration process,
> not a spatial scan over image pixels.

This gives a different mathematical object from both ordinary \(K\)-stage
unrolling and SSM/Mamba-style image restoration blocks.

- An unshared unfolded model is a finite composition
  \(T_{K-1}\circ\cdots\circ T_0\). It has no canonical behavior beyond its
  trained depth unless new stage maps are specified.
- A spatial SSM image-restoration block scans pixels, windows, rows, columns,
  or tokens inside a feature map. Its recurrent index is spatial.
- Shared-stage CURE defines one controlled transition
  \(T_\theta(\cdot;y)\) over restoration state and repeatedly applies it along
  optimization time:

\[
z_{k+1}=T_\theta(z_k;y),\qquad z_k=(x_k,h_k,d_k,s_k).
\]

Here \(x_k\) is the image estimate, \(h_k\) is the exponential SSM state,
\(d_k\) is the degradation state, and \(s_k\) is the SAM feedback state. The
observation \(y\) is a fixed control input.

The theory should therefore be organized around the consequences of this
optimization-time shared transition. The standard control and DEQ tools should
be presented as supporting guarantees and certificates, not as novel theorems.

## 2. Shared transition as an optimization-time dynamical system

For fixed observation \(y\), define the state initialization

\[
z_0=I_\theta(y)=(y,h_0(y),d_0(y),0),
\]

and write one CURE transition as

\[
z_{k+1}=T_\theta(z_k;y).
\]

The transition computes an implicit data-consistency field

\[
g_k=\mathcal G_\theta(x_k,y,d_k),
\]

forms the optimization-time SSM input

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

updates the hidden SSM state, and then updates the image, degradation state,
and SAM feedback:

\[
h_{k+1}
=
\bar A_\theta(z_k,y)\odot h_k
+
\bar b_\theta(z_k,y)\odot v_\theta(z_k,y),
\]

\[
(x_{k+1},d_{k+1},s_{k+1})
=
\mathcal R_\theta(x_k,h_{k+1},d_k,s_k,y).
\]

The important point is that \(h_k\) persists across restoration iterations. It
is not reset for each image row, patch, feature map, or stage. Thus the SSM
state summarizes the **history of the optimization trajectory**.

### Proposition 1: optimization-time semigroup and depth extension

Assume `shared_stage=true`, so the same map \(T_\theta\) is used at every
restoration step. Then for any fixed \(y\), any initial state \(z\), and any
integers \(m,n\geq 0\),

\[
T_\theta^{m+n}(z;y)
=
T_\theta^n(T_\theta^m(z;y);y).
\]

Consequently, the \(K\)-step CURE output is

\[
f_K(y)=\pi_x T_\theta^K(I_\theta(y);y),
\]

and inference at depths \(K+L\), \(K+2L\), or any other larger depth is defined
without introducing new parameters.

For an unshared \(K\)-stage model,

\[
z_K=T_{K-1}\circ\cdots\circ T_0(z_0;y),
\]

there is in general no parameter-free definition of \(z_{K+1}\). Moreover, the
map applied after state \(z_m\) is \(T_m\), not a time-independent
\(T_\theta\), so the future evolution depends on the absolute stage index.

**Proof.** The shared-stage result is the semigroup law of repeated composition
of the same map. The unshared statement follows because the composition uses a
different map at each stage; a transition after stage \(K-1\) is undefined
unless an additional map is supplied. \(\square\)

**Interpretation.** This proposition is simple, but it is the architectural
fact that makes CURE a dynamical solver rather than merely a finite-depth
network. It is also the reason fixed points, depth extrapolation, and
trajectory diagnostics are meaningful for the shared model.

## 3. Optimization-time fading memory

At each step, CURE locally freezes an affine hidden-state system over the
optimization-time interval \([t_k,t_k+\Delta_k]\):

\[
\dot h(t)=A_k h(t)+v_k,
\]

where

\[
A_k
=
-\operatorname{diag}
\left(a_{\min}+\operatorname{softplus}(a_\theta(u_k))\right),
\qquad
v_k=v_\theta(u_k).
\]

The implemented exact update is

\[
\bar A_k=\exp(\Delta_k A_k),
\qquad
\bar b_k=A_k^{-1}(\bar A_k-I),
\]

\[
h_{k+1}=\bar A_k h_k+\bar b_k v_k.
\]

The standard ZOH formula gives the local update. The CURE-specific
interpretation is that the resulting hidden state is a stable memory over past
restoration updates.

### Proposition 2: hidden state is a fading memory over optimization history

Along any CURE trajectory, define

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
\Gamma_{K:t+1}(\bar b_t\odot v_t).
\]

If \(a_{\min}>0\) and \(\Delta_k\geq \Delta_{\min}>0\), then

\[
\|\Gamma_{K:t}\|_\infty
\leq
q_h^{K-t},
\qquad
q_h=\exp(-a_{\min}\Delta_{\min})<1.
\]

Therefore the influence of an optimization-time input \(v_t\) on \(h_K\)
decays at least geometrically with the distance \(K-t\), before considering
additional learned feedback paths through \(x,d,s\).

**Proof.** Recursively expand
\(h_{k+1}=\bar A_kh_k+\bar b_kv_k\). The product bound follows from
\(\|\bar A_k\|_\infty\leq q_h\) and submultiplicativity. \(\square\)

**Interpretation.** This is the central state-space role in CURE: \(h_k\) is an
exponentially stable summary of previous implicit data-consistency fields,
degradation states, image corrections, and feedback features along solver time.
A spatial SSM has an analogous memory over token order; CURE moves that memory
to the restoration trajectory.

## 4. Standard implementation guarantees

This section should be cited as standard control theory. It is useful because
it explains why the implemented SSM core is stable, but it should not be sold
as a new theorem.

Relevant background includes zero-order-hold discretization and stability
preservation for state-space systems, e.g. the
[UW control lecture notes on ZOH discretization](https://faculty.washington.edu/chx/teaching/me547/1-8_zohSS_slides.pdf)
and formal treatments of
[ZOH state-space models](https://academic.oup.com/imamci/article/39/2/708/6574615).
[Mamba-style selective SSMs](https://arxiv.org/abs/2312.00752) also use this
exact-discretization backbone.

### Lemma 1: standard ZOH exact discretization

If \(A_k\) and \(v_k\) are constant on
\([t_k,t_k+\Delta_k]\), then the implemented update equals
\(h(t_k+\Delta_k)\).

**Proof.** Variation of constants gives

\[
h(t_k+\Delta_k)
=
e^{\Delta_k A_k}h(t_k)
+
\int_0^{\Delta_k}e^{(\Delta_k-\tau)A_k}v_k\,d\tau.
\]

Because every diagonal entry of \(A_k\) is strictly negative, \(A_k\) is
invertible. Evaluating the integral gives

\[
\int_0^{\Delta_k}e^{(\Delta_k-\tau)A_k}d\tau
=
A_k^{-1}(e^{\Delta_kA_k}-I),
\]

which is exactly the implemented formula. \(\square\)

### Lemma 2: standard frozen-input hidden-subsystem contraction

Assume

\[
a_{\min}>0,
\qquad
0<\Delta_{\min}\leq\Delta_k.
\]

Define

\[
q_h=\exp(-a_{\min}\Delta_{\min})<1.
\]

If a finite \(\Delta_{\max}\) is configured, define

\[
\beta_h=\min\{\Delta_{\max},a_{\min}^{-1}\};
\]

otherwise use \(\beta_h=a_{\min}^{-1}\). Then for every admissible frozen input
\(u_k\),

\[
\|\bar A_k\|_\infty\leq q_h,
\qquad
\|\bar b_k\|_\infty\leq\beta_h.
\]

Consequently,

\[
\|h_{k+1}\|_\infty
\leq
q_h\|h_k\|_\infty+\beta_h\|v_k\|_\infty,
\]

and

\[
\|h_K\|_\infty
\leq
q_h^K\|h_0\|_\infty
+
\frac{\beta_h}{1-q_h}
\sup_{0\leq k<K}\|v_k\|_\infty.
\]

For two hidden states driven by the same frozen input sequence,

\[
\|h_{k+1}-h'_{k+1}\|_\infty
\leq
q_h\|h_k-h'_k\|_\infty.
\]

**Proof.** Each diagonal entry satisfies

\[
\bar A_{k,i}
=
\exp(-\Delta_{k,i}a_{k,i})
\leq
\exp(-\Delta_{\min}a_{\min})=q_h.
\]

Moreover,

\[
\bar b_{k,i}
=
\frac{1-\exp(-\Delta_{k,i}a_{k,i})}{a_{k,i}}
\leq
\min\{\Delta_{k,i},a_{k,i}^{-1}\}
\leq
\beta_h.
\]

The one-step inequality follows by the triangle inequality; recursive expansion
gives the geometric-series bound. For two states with the same frozen input,
the affine input terms cancel. \(\square\)

**Limitation.** Lemma 2 controls only the frozen hidden subsystem. It does not
prove contraction of the full CURE transition, because \(u_k\) depends on
\(x_k,d_k,s_k\), and those blocks feed back into \(h_k\).

## 5. Full-system convergence certificate

The full system is a four-block nonlinear feedback loop. A rigorous global
convergence statement needs a bound on the entire transition \(T_\theta\), not
only on the diagonal hidden SSM.

The following certificate is deliberately presented as a standard
small-gain/DEQ-style sufficient condition. It is closely related to the
toolchain used in Deep Equilibrium Models, Multiscale DEQs, Lipschitz
Multiscale DEQs, CerDEQ, and monotone/Lipschitz DEQ analyses.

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

The norms may be scaled to account for different units and channel counts.

### Assumption A: block gain bound

For fixed observation \(y\), there exists a nonnegative matrix
\(M\in\mathbb R_+^{4\times4}\) such that

\[
r(T_\theta(z;y),T_\theta(z';y))
\preceq
M r(z,z')
\]

for all states in a closed invariant domain \(\mathcal Z\). Assume
\(\mathcal Z\) is complete under the corresponding product norm.

The entry \(M_{ij}\) bounds how perturbations in input block \(j\) affect output
block \(i\). Lemma 2 gives an architectural contribution to the hidden
self-gain \(M_{hh}\), but the learned paths through
\(\mathcal G_\theta,\mathcal R_\theta\), the prior, degradation update, and SAM
feedback must also be controlled.

### Theorem 1: small-gain fixed-point certificate

Under Assumption A, if

\[
\rho(M)<1,
\]

then \(T_\theta(\cdot;y)\) has a unique fixed point \(z^\star(y)\) in
\(\mathcal Z\). There exist positive block weights \(w\) and a number \(q<1\)
such that

\[
\|T_\theta(z;y)-T_\theta(z';y)\|_w
\leq
q\|z-z'\|_w,
\]

where

\[
\|z-z'\|_w
=
\max_i \frac{r_i(z,z')}{w_i}.
\]

Thus

\[
\|z_K-z^\star(y)\|_w
\leq
q^K\|z_0-z^\star(y)\|_w,
\]

and the a-posteriori estimate

\[
\|z_K-z^\star(y)\|_w
\leq
\frac{q^K}{1-q}\|z_1-z_0\|_w
\]

also holds.

**Proof.** Choose any \(q\in(\rho(M),1)\). Since
\(\rho(M/q)<1\), the Neumann series for \((I-M/q)^{-1}\) is nonnegative. Let

\[
w=(I-M/q)^{-1}\mathbf 1>0.
\]

Then

\[
Mw=q(w-\mathbf 1)\prec qw.
\]

The block inequality and \(Mw\prec qw\) imply contraction in the weighted
maximum norm. The fixed-point result and geometric convergence follow from the
Banach fixed-point theorem. The a-posteriori estimate follows by summing the
geometric tail of consecutive iterate differences. \(\square\)

**Positioning.** The proof technique is not new. Its purpose here is to make
the shared optimization-time transition mathematically auditable: if the learned
cross-block gains can be bounded so that \(\rho(M)<1\), then the shared CURE
solver has a well-defined equilibrium restoration map.

### Corollary 1.1: stability to observation perturbations

Suppose, in addition, that a nonnegative vector \(c\) satisfies

\[
r(T_\theta(z;y),T_\theta(z;y'))
\preceq
c\|y-y'\|_y.
\]

Then

\[
r(z^\star(y),z^\star(y'))
\preceq
(I-M)^{-1}c\|y-y'\|_y.
\]

For finite depth \(K\),

\[
r(z_K(y),z_K(y'))
\preceq
M^K r(z_0(y),z_0(y'))
+
\sum_{j=0}^{K-1}M^j c\|y-y'\|_y.
\]

**Proof.** Apply the two gain inequalities to the two fixed-point equations,
move the \(M\)-term to the left, and use the nonnegative Neumann series
\((I-M)^{-1}=\sum_{j=0}^{\infty}M^j\). The finite-depth result follows by
induction. \(\square\)

## 6. What is new versus what is inherited

The clean claim boundary should be:

| Component | Status | How to phrase it |
|---|---|---|
| ZOH discretization | Standard control result | "We use the exact ZOH discretization of the locally frozen affine SSM." |
| Hidden contraction \(q_h<1\) | Standard spectral-mapping / negative-diagonal stability | "The parameterization gives a guaranteed stable hidden subsystem." |
| Small-gain matrix and weighted max norm | Standard fixed-point / DEQ certificate | "This gives a sufficient certificate for full-system convergence." |
| Shared transition \(T_\theta\) over \((x,h,d,s)\) | CURE modeling contribution | "The restoration process is a time-homogeneous optimization-time dynamical system." |
| Persistent SSM state \(h_k\) over solver iterations | CURE architectural contribution | "The SSM is a fading memory over optimization history, not a spatial pixel scan." |
| Depth extrapolation \(T_\theta^K\) | Consequence of sharing | "Inference at arbitrary depth is defined by repeated application of the same learned solver." |

The theory section should lead with the last three rows. The first three rows
support the construction but should be cited as known tools.

## 7. Relation between assumptions and code

The shared configuration provides the following constructive properties:

1. `shared_stage=true` defines one transition \(T_\theta\), so arbitrary
   inference depth is well-defined.
2. `transition_state` applies that same transition to the explicit recurrent
   state \((x,h,d,s)\), where \(s\) is `sam_feedback`.
3. `ssm_min_decay_rate` and `ssm_delta_min` give the strict hidden-state bound
   \(q_h<1\) when both are positive.
4. `ssm_delta_max` bounds the local integration interval and tightens the input
   gain bound for \(\bar b_k\).
5. `ssm_readout_bound` bounds the dynamic \(C_k,D_k\) readout multipliers.
6. `degrad_update_max_step` bounds each degradation-state increment.
7. `sam_image_delta_bound` and `sam_image_step_size` bound each image
   increment.
8. The U-Net prior bounds its residual branch through
   `unet_prior_max_scale` and `unet_prior_delta_bound`.

These constraints make Assumption A more plausible and prevent individual
state increments from becoming unbounded. They do not by themselves certify
\(\rho(M)<1\), because the convolutional feature encoders, implicit
consistency field, U-Net prior, degradation update, and SAM feedback head still
have learned cross-state gains.

A fully certified version would apply spectral normalization or explicit
operator-norm constraints to those learned modules, compose their Lipschitz
bounds into \(M\), and enforce either

\[
\rho(M)<1
\]

or the tractable weighted row inequalities

\[
Mw\preceq q w,\qquad q<1.
\]

The current implementation separates:

- an optimization-time shared-transition formulation, which is the modeling
  contribution;
- standard hidden-subsystem guarantees from exact exponential discretization;
- a standard sufficient full-system fixed-point certificate;
- empirical diagnostics for whether a trained checkpoint appears locally
  contractive.

An empirical directional gain below one is evidence, not a proof of a global
Lipschitz bound.

## 8. Validation protocol

The experiments should validate the modeling claim, not merely the standard
lemmas.

| Run | Configuration | Purpose |
|---|---|---|
| Unshared | `configs/derain_cure.json` | Finite-depth unfolded reference |
| Shared/free | `configs/derain_cure_shared_unconstrained.json` | Isolate parameter sharing without stability floors |
| Shared/stable | `configs/derain_cure_shared.json` | Test the optimization-time stable SSM parameterization |
| Shared/stable H | `configs/derain_cure_shared_rain100h.json` | Repeat under heavy rain |

The key publication-facing hypotheses are:

1. **Depth extrapolation:** the shared model can be evaluated at
   \(K> K_{\mathrm{train}}\), while the unshared model has no parameter-free
   extension.
2. **Optimization-time stability:** measured \(\max \bar A_k\) remains below
   \(q_h=\exp(-a_{\min}\Delta_{\min})\).
3. **Fading-memory behavior:** perturbations to earlier hidden states have
   decreasing influence at later optimization steps.
4. **Anytime behavior:** the relative step residual
   \(\|x_{k+1}-x_k\|/\|x_k\|\) decreases or remains bounded beyond training
   depth.
5. **Local gain diagnostic:** the stable shared model has lower observed
   block-gain spectral radius than the unconstrained shared control.
6. **Restoration quality:** PSNR/SSIM do not collapse when running beyond the
   training depth.

Train the stable shared model:

```bash
python train.py --config configs/derain_cure_shared.json
```

Train the shared but unconstrained control:

```bash
python train.py --config configs/derain_cure_shared_unconstrained.json
```

Evaluate depths beyond the training depth, input perturbations, observed SSM
decay, and a directional \(4\times4\) small-gain matrix:

```bash
python validate_dynamics.py \
  --checkpoint runs/cure_shared_rain100l/best.pt \
  --steps 0,1,2,4,6,8,12,16 \
  --perturbations 0.001,0.003,0.01
```

The script estimates the small-gain matrix using random directional finite
differences at the initial state, the last nominal training-depth transition,
and extrapolated transitions. This matrix must be described as an empirical
local diagnostic. It is not a certified upper bound because random directions
need not recover the worst-case operator norm.

The supplied dataset configuration still uses the repository's deterministic
random \(75/15/10\) split. These experiments are appropriate for internal
mechanism validation. Publication-facing restoration tables must additionally
use the official Rain100L/Rain100H train/test protocol and must not compare
numbers across incompatible splits.

## 9. Position relative to prior work

### Algorithm unrolling

[Momentum-Net](https://arxiv.org/abs/1907.11818),
[convergent unrolled HQS](https://arxiv.org/abs/2402.12872),
[unfolded forward-backward stability bounds](https://arxiv.org/abs/2412.17888),
and
[statistical analyses of unrolling](https://arxiv.org/abs/2311.06395) study
when learned iterative networks preserve convergence or robustness properties
of optimization algorithms. These works are relevant because CURE is also an
iterative restoration model. The distinction is that CURE places a selective
exponential SSM inside the optimization-time state transition and shares that
transition across steps.

### DEQ and fixed-point networks

[Deep Equilibrium Models](https://arxiv.org/abs/1911.07880) and
[Multiscale DEQs](https://arxiv.org/abs/2006.08656) already frame repeated
neural updates as implicit fixed-point systems.
[Lipschitz Multiscale DEQ](https://arxiv.org/abs/2602.03297),
[CerDEQ](https://proceedings.mlr.press/v162/li22t/li22t.pdf), and
[monotone/Lipschitz DEQ analyses](https://openreview.net/forum?id=VcB4QkSfyO)
already use small-gain or spectral-norm-style contraction certificates. CURE
should therefore not claim novelty for the small-gain proof. The difference to
emphasize is the architecture being certified: a restoration solver whose SSM
state is a persistent optimization-time memory coupled to image, degradation,
and SAM feedback states.

### SSM / Mamba for image restoration

[A Simple Baseline for Image Restoration with State-Space Model](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/02740.pdf),
[MaIR](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_MaIR_A_Locality-_and_Continuity-Preserving_Mamba_for_Image_Restoration_CVPR_2025_paper.pdf),
and related SSM-for-restoration models use state-space layers as spatial or
token-sequence feature mixers. They improve long-range image modeling, but
their SSM recurrence is over image order. CURE instead uses the SSM recurrence
over the sequence of restoration updates:

\[
(x_0,h_0,d_0,s_0)
\rightarrow
(x_1,h_1,d_1,s_1)
\rightarrow
\cdots
\rightarrow
(x_K,h_K,d_K,s_K).
\]

This axis shift is the central theoretical distinction. The SSM no longer says
"scan the pixels"; it says "evolve the solver state."

## 10. Suggested paper wording

A concise contribution statement could be:

> We propose an optimization-time state-space unfolding framework for
> all-in-one image restoration. Unlike SSM-based restoration backbones that use
> state-space layers as spatial token mixers, CURE treats the SSM state as a
> persistent hidden state of the restoration trajectory. By sharing the same
> transition across unfolding steps, CURE defines a time-homogeneous controlled
> dynamical system \(z_{k+1}=T_\theta(z_k;y)\), enabling depth extrapolation,
> fixed-point interpretation, and trajectory-level stability diagnostics. The
> exact ZOH discretization and small-gain analysis are standard tools used to
> audit this optimization-time transition, not the claimed mathematical novelty.
