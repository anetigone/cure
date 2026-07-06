# Shared-Stage CURE: Optimization-Time SSM Theory

## 1. Scope

This note analyzes CURE when one transition module is shared across unfolding
steps. The state-space model acts along optimization time \(k\), not along a
one-dimensional scan of image pixels.

The implementation has four recurrent state blocks:

\[
z_k=(x_k,h_k,d_k,s_k),
\]

where \(x_k\) is the restored image, \(h_k\) is the exponential SSM state,
\(d_k\) is the degradation state, and \(s_k\) is the SAM feedback feature. The
observation \(y\) is a constant control input. With stage sharing, inference is
the repeated application of one nonlinear controlled transition

\[
z_{k+1}=T_\theta(z_k;y).
\]

This distinction matters: an unshared \(K\)-stage network is a finite
composition \(T_{K-1}\circ\cdots\circ T_0\), whereas a shared-stage network
defines one dynamical system whose fixed point and behavior beyond the training
depth are mathematically meaningful.

## 2. Exponential hidden-state transition

For a fixed stage input \(u_k\), CURE locally freezes the affine dynamics

\[
\dot h(t)=A_k h(t)+v_k,
\qquad
A_k=-\operatorname{diag}
\left(a_{\min}+\operatorname{softplus}(a_\theta(u_k))\right).
\]

The step size is constrained by

\[
\Delta_k
=
\Delta_{\min}
+(\Delta_{\max}-\Delta_{\min})\,
\sigma(\delta_\theta(u_k)),
\]

when a finite \(\Delta_{\max}\) is configured. The implementation uses

\[
\bar A_k=\exp(\Delta_k A_k),
\qquad
\bar b_k=A_k^{-1}(\bar A_k-I),
\]

and

\[
h_{k+1}=\bar A_k h_k+\bar b_k v_k.
\]

This is the exact zero-order-hold solution of the locally frozen affine system,
not merely a forward-Euler approximation.

### Proposition 1: exact local discretization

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

## 3. Guaranteed stability of the hidden subsystem

Assume

\[
a_{\min}>0,
\qquad
0<\Delta_{\min}\leq\Delta_k\leq\Delta_{\max}.
\]

Define

\[
q_h=\exp(-a_{\min}\Delta_{\min})<1,
\qquad
\beta_h=\min\{\Delta_{\max},a_{\min}^{-1}\}.
\]

All norms in the next theorem are elementwise \(\ell_\infty\) norms.

### Theorem 1: frozen-input contraction and input-to-state stability

For every admissible \(u_k\),

\[
\|\bar A_k\|_\infty\leq q_h
\quad\text{and}\quad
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

For two hidden states driven by the same \(u_k\),

\[
\|h_{k+1}-h'_{k+1}\|_\infty
\leq
q_h\|h_k-h'_k\|_\infty.
\]

**Proof.** Every diagonal entry has the form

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
\leq\beta_h,
\]

where \(1-e^{-r}\leq r\) is used for the first bound. The one-step inequality
follows by the triangle inequality. Recursively expanding it gives the
geometric-series bound. When the input is shared, the affine input terms cancel,
leaving only \(\bar A_k(h_k-h'_k)\). \(\square\)

### What Theorem 1 does not prove

The input \(u_k\) depends on \(x_k,d_k,s_k\), and these variables depend on
\(h_k\). Therefore \(q_h<1\) alone does **not** prove contraction of the full
CURE transition. The remaining feedback loop must satisfy a coupling or
small-gain condition.

## 4. Full coupled-system convergence

For two states \(z,z'\), define the vector of block distances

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

The norms may be scaled to account for the different channel counts and units
of the four blocks.

### Assumption A: block gain bound

There exists a nonnegative matrix \(M\in\mathbb{R}_+^{4\times4}\) such that,
for fixed observation \(y\),

\[
r(T_\theta(z;y),T_\theta(z';y))
\preceq
M r(z,z')
\]

for all states in a closed invariant domain \(\mathcal Z\). Assume
\(\mathcal Z\) is complete under the corresponding product norm.

Each entry \(M_{ij}\) bounds how perturbations in input state block \(j\)
affect output state block \(i\). The hidden self-gain satisfies
\(M_{hh}\leq q_h\) before accounting for paths that leave \(h\) and return
through the learned feedback modules.

### Theorem 2: small-gain fixed-point convergence

Under Assumption A, if

\[
\rho(M)<1,
\]

then \(T_\theta(\cdot;y)\) has a unique fixed point \(z^\star(y)\) in
\(\mathcal Z\). There are positive block weights \(w\) and a number \(q<1\)
such that

\[
\|T_\theta(z;y)-T_\theta(z';y)\|_w
\leq
q\|z-z'\|_w.
\]

Thus

\[
\|z_K-z^\star(y)\|_w
\leq
q^K\|z_0-z^\star(y)\|_w,
\]

and the computable a-posteriori estimate

\[
\|z_K-z^\star(y)\|_w
\leq
\frac{q^K}{1-q}\|z_1-z_0\|_w
\]

also holds.

**Proof.** Choose any \(q\in(\rho(M),1)\). Since
\(\rho(M/q)<1\), the Neumann series for \((I-M/q)^{-1}\) is nonnegative.
Let

\[
w=(I-M/q)^{-1}\mathbf 1>0.
\]

Then \(Mw=q(w-\mathbf 1)\prec qw\). Define

\[
\|z-z'\|_w=\max_i\frac{r_i(z,z')}{w_i}.
\]

The block inequality and \(Mw\prec qw\) imply that \(T_\theta\) is a
contraction in this weighted maximum norm. The fixed-point statement and
geometric bound follow from the Banach fixed-point theorem. Summing the
geometric distances between consecutive iterates yields the a-posteriori
bound. \(\square\)

### Corollary 2.1: stability to observation perturbations

Suppose, in addition, that a nonnegative vector \(c\) satisfies

\[
r(T_\theta(z;y),T_\theta(z;y'))
\preceq c\|y-y'\|_y.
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

## 5. Relation between assumptions and code

The shared configuration provides the following constructive properties:

1. `shared_stage=true` defines one transition \(T_\theta\), so arbitrary
   inference depth is well-defined.
2. `ssm_min_decay_rate` and `ssm_delta_min` give the strict hidden-state bound
   \(q_h<1\).
3. `ssm_delta_max` bounds the local integration interval and the input gain
   \(\bar b_k\).
4. `ssm_readout_bound` bounds the dynamic \(C_k,D_k\) multipliers.
5. `degrad_update_max_step` bounds each degradation-state increment.
6. `sam_image_delta_bound` and `sam_image_step_size` bound each image
   increment.
7. The U-Net prior already bounds its residual branch with
   `unet_prior_max_scale` and `unet_prior_delta_bound`.

These constraints make Assumption A more plausible and prevent individual
state increments from becoming unbounded. They do not automatically certify
\(\rho(M)<1\), because the convolutional feature encoders, implicit
consistency field, U-Net, and SAM feedback head still have learned cross-state
gains.

A fully certified version can be obtained by applying spectral normalization
or explicit operator-norm constraints to those modules, composing their
Lipschitz bounds into \(M\), and enforcing either \(\rho(M)<1\) or the more
tractable weighted row inequalities

\[
Mw\preceq q w,\qquad q<1.
\]

The current implementation deliberately separates:

- a guaranteed theorem for the exponential hidden subsystem;
- a rigorous sufficient theorem for the complete coupled system;
- empirical diagnostics for whether a trained checkpoint appears to satisfy
  the complete-system condition locally.

An empirical directional gain below one is evidence, not a proof of a global
Lipschitz bound.

## 6. Validation protocol

Use the following minimum comparison matrix:

| Run | Configuration | Purpose |
|---|---|---|
| Unshared | `configs/derain_cure.json` | Existing finite-depth reference |
| Shared/free | `configs/derain_cure_shared_unconstrained.json` | Isolate stage sharing |
| Shared/stable | `configs/derain_cure_shared.json` | Test the stability parameterization |
| Shared/stable H | `configs/derain_cure_shared_rain100h.json` | Repeat the main conclusion under heavy rain |

The first three runs use the same width, nominal six-step compute, prior, loss,
and Rain100L data protocol. The unshared model has more parameters by design;
parameter count and wall-clock inference time should therefore be reported
alongside PSNR and SSIM.

Train the stable shared model:

```bash
python train.py --config configs/derain_cure_shared.json
```

Train the shared but unconstrained control:

```bash
python train.py --config configs/derain_cure_shared_unconstrained.json
```

Evaluate depths beyond the training depth, input perturbations, the observed
SSM decay, and a directional \(4\times4\) small-gain matrix:

```bash
python validate_dynamics.py \
  --checkpoint runs/cure_shared_rain100l/best.pt \
  --steps 0,1,2,4,6,8,12,16 \
  --perturbations 0.001,0.003,0.01
```

The primary hypotheses are:

1. The measured maximum \(\bar A_k\) never exceeds the theoretical
   \(q_h=\exp(-a_{\min}\Delta_{\min})\).
2. The relative step residual
   \(\|x_{k+1}-x_k\|/\|x_k\|\) decreases or remains bounded beyond the training
   depth.
3. PSNR does not collapse immediately for \(K>6\).
4. Output perturbation grows approximately linearly with small input
   perturbations.
5. The stable model has lower observed gain and better depth extrapolation than
   the unconstrained shared control.

The supplied dataset configuration still uses the repository's deterministic
random \(75/15/10\) split. These experiments are appropriate for internal
mechanism validation. Publication-facing restoration tables must additionally
use the official Rain100L/Rain100H train/test protocol and must not compare
numbers across incompatible splits.

The script estimates the small-gain matrix using random directional finite
differences at the initial state, the last nominal training-depth transition,
and the last requested extrapolation transition. It reports the spectral radius
of the elementwise maximum over states, samples, and probes. This matrix must be
described as an empirical local diagnostic. It is not a certified upper bound
because random directions need not recover the worst-case operator norm.

## 7. Position relative to prior work

- [Momentum-Net: Fast and convergent iterative neural network for inverse
  problems](https://arxiv.org/abs/1907.11818) studies convergence of iterative
  neural reconstruction under asymptotic conditions.
- [Deep, convergent, unrolled half-quadratic splitting for image
  deconvolution](https://arxiv.org/abs/2402.12872) shows how stage-dependent
  learned parameters can otherwise destroy the convergence inherited from an
  optimizer.
- [Stability Bounds for the Unfolded Forward-Backward
  Algorithm](https://arxiv.org/abs/2412.17888) analyzes robustness of an
  unfolded inverse map to observation perturbations.
- [A statistical perspective on algorithm unrolling models for inverse
  problems](https://arxiv.org/abs/2311.06395) relates useful unfolding depth to
  sample size and the convergence rate of the underlying algorithm.

The intended distinction of shared-stage CURE is that the SSM itself models the
optimization-time state transition. It is not inserted as a spatial image scan
inside an otherwise conventional unfolding stage.
