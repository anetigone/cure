# Method: Continuous-Time Exponential Unfolding with Implicit Degradation Fields

We study all-in-one image restoration, where a degraded observation \(y\) is
generated from an unknown clean image \(x^\ast\) by a possibly complex,
mixed, or non-differentiable degradation process:

\[
y = \mathcal{A}_{d}(x^\ast) + n .
\]

Here, \(d\) denotes a latent degradation state. In classical model-based
restoration, one often assumes an explicit degradation operator
\(\mathcal{A}_{d}\) and solves

\[
\min_x \; \mathcal{D}(\mathcal{A}_{d}x,y) + \lambda \mathcal{R}(x),
\]

where \(\mathcal{D}\) is a data-fidelity term and \(\mathcal{R}\) is an image
prior. However, in all-in-one restoration, the degradation may be unknown,
mixed, spatially varying, or non-differentiable, such as JPEG artifacts, rain,
haze, low-light corruption, and real camera artifacts. Therefore, requiring a
fixed explicit \(\mathcal{A}_{d}\) for every degradation is too restrictive.

Our key idea is to replace the fixed data-consistency gradient with an implicit
degradation-conditioned data-consistency field. Instead of explicitly deciding
which degradation type is present and switching to a corresponding formula, the
model predicts a continuous degradation state and uses it to generate or compose
the data-consistency field used by the unfolding dynamics.

The method combines three ingredients:

1. continuous-time optimization-inspired unfolding;
2. a continuously updated degradation token \(d_k\);
3. an exponential state-space update driven by a learned implicit
   data-consistency field.

---

## Continuous-Time Unfolding

A generic proximal-gradient unfolding step can be written as

\[
x_{k+1}
=
x_k
- \eta_k \nabla_x \mathcal{D}(\mathcal{A}_{d_k}x_k,y)
+ \mathcal{P}_{\theta}(x_k,y,d_k),
\]

where \(\mathcal{P}_{\theta}\) is a learned prior or proximal correction. In the
continuous-time limit, this becomes

\[
\frac{dx(t)}{dt}
=
-\alpha(t,d)
\nabla_x \mathcal{D}(\mathcal{A}_{d(t)}x(t),y)
+
\beta(t,d)
\mathcal{P}_{\theta}(x(t),y,d(t),t).
\]

This equation is useful as a motivation, but it assumes that
\(\mathcal{A}_{d}\) and its gradient are available. We therefore replace the
explicit physical gradient with a degradation-conditioned field:

\[
\frac{dx(t)}{dt}
=
-\alpha(t,d) g(t)
+
\beta(t,d)
\mathcal{P}_{\theta}(x(t),y,d(t),t),
\]

\[
g(t)
=
\mathcal{G}_{\theta}(x(t),y,d(t)).
\]

Here, \(g(t)\) is an implicit data-consistency field. It plays the role of a
generalized gradient direction, but it does not require the degradation to be
explicitly identified or written as an analytic operator.

The degradation state also evolves during restoration:

\[
\frac{dd(t)}{dt}
=
\mathcal{Q}_{\phi}(d(t),x(t),y,t),
\]

with initial conditions

\[
x(0)=y,
\qquad
d(0)=\mathcal{E}_{\phi}(y).
\]

Thus, the degradation representation is not a fixed class label. It is a
continuous state that can encode degradation severity, mixture, spatial
statistics, and latent corruption information.

---

## Implicit Data-Consistency Field

The central design is the data-consistency field

\[
g_k =
\mathcal{G}_{\theta}(x_k,y,d_k).
\]

Instead of using a hard switch such as "blur uses a blur formula, JPEG uses a
learned module", we directly learn a degradation-conditioned pseudo-gradient.
The field is generated from the current estimate, the observation, and the
continuous degradation token:

\[
g_k =
\mathcal{F}_{\mathrm{dc}}
\left(
x_k,y,d_k
\right).
\]

This gives a unified formulation. For known degradations, the field can learn a
direction similar to the corresponding physical gradient. For complex or unknown
degradations, it can learn a residual-consistency direction directly from data.
No explicit degradation-type decision is required at inference time.

Equivalently, the fixed operator \(\mathcal{A}_{d}\) is replaced by an implicit
degradation-conditioned residual field. The method still preserves the spirit of
data consistency, but the consistency direction is learned and degradation
adaptive.

---

## HQS/ADMM View

For HQS or ADMM, one introduces an auxiliary variable \(z\):

\[
\min_{x,z}
\mathcal{D}(\mathcal{A}_{d}x,y)
+
\lambda \mathcal{R}(z),
\qquad
\text{s.t. } x=z.
\]

A simplified continuous-time relaxation can be written as

\[
\frac{dx(t)}{dt}
=
-\alpha(t,d)g(t)
-\rho(t,d)(x(t)-z(t)),
\]

\[
\frac{dz(t)}{dt}
=
-\gamma(t,d)
\left[
z(t)
-
\mathcal{P}_{\theta}(x(t),y,d(t),t)
\right].
\]

The variable \(x(t)\) follows the implicit data-consistency field \(g(t)\), while
\(z(t)\) represents the learned clean-image prior state. The coupling term
\(x(t)-z(t)\) keeps the optimization-unfolding interpretation without requiring
an exact degradation operator for every corruption.

---

## Latent State Formulation

Maintaining all variables \((x(t),z(t),d(t))\) explicitly at image resolution can
be expensive. We introduce a latent restoration state

\[
h(t)
=
\mathcal{T}_{\theta}(x(t),z(t),d(t),y),
\]

initialized as

\[
h_0 = \mathcal{H}_{\phi}(y).
\]

The hidden state \(h_k\) stores the evolving restoration trajectory, including
the image estimate, data-consistency field, prior correction, and degradation
state.

In the shared-stage version, the recurrent optimization-time state is written
as

\[
z_k=(x_k,h_k,d_k,s_k),
\]

where \(s_k\) is the SAM feedback feature passed from one restoration step to
the next. This feedback is part of the solver state; it is not merely a
within-stage feature.

---

## Exponential State-Space Update

Over a local interval \([t_k,t_k+\Delta_k]\), we approximate the latent dynamics
as

\[
\frac{dh(t)}{dt}
=
A_k h(t) + B_k u_k,
\]

where

\[
u_k =
\operatorname{Concat}
\left(
\mathcal{F}_x(x_k),
\mathcal{F}_y(y),
\mathcal{F}_g(g_k),
d_k,
\mathcal{F}_s(s_k)
\right).
\]

The SSM parameters are generated conditionally:

\[
A_k,B_k,C_k,D_k,\Delta_k
=
\Psi_{\theta}(u_k,d_k).
\]

Assuming \(A_k\) and \(B_ku_k\) are locally constant within the interval, the
closed-form exponential Euler solution is

\[
h_{k+1}
=
\exp(\Delta_k A_k)h_k
+
A_k^{-1}
\left[
\exp(\Delta_k A_k)-I
\right]
B_ku_k.
\]

For efficiency and stability, \(A_k\) is parameterized as diagonal with negative
entries:

\[
A_k = -\operatorname{softplus}(a_k).
\]

Let

\[
v_k = B_k u_k,
\qquad
\bar{A}_k = \exp(\Delta_k A_k),
\qquad
\bar{b}_k =
\frac{\bar{A}_k-1}{A_k}.
\]

Then the element-wise update is

\[
h_{k+1}
=
\bar{A}_k \odot h_k
+
\bar{b}_k \odot v_k.
\]

The image state and degradation state are updated by

\[
x_{k+1}
=
x_k
+
\mathcal{O}_{\theta}(C_kh_{k+1},D_ku_k),
\]

\[
s_{k+1}
=
\mathcal{S}_{\theta}(C_kh_{k+1},D_ku_k,d_k),
\]

\[
d_{k+1}
=
d_k
+
\sigma_k
\mathcal{Q}_{\phi}(x_{k+1},x_k,y,d_k).
\]

The gate \(\sigma_k\) constrains the update magnitude of the degradation state
and prevents uncontrolled drift.

---

## Overall Algorithm

Given a degraded image \(y\), initialize

\[
x_0=y,
\qquad
d_0=\mathcal{E}_{\phi}(y),
\qquad
h_0=\mathcal{H}_{\phi}(y),
\qquad
s_0=0.
\]

For \(k=0,\ldots,K-1\):

\[
g_k
=
\mathcal{F}_{\mathrm{dc}}(x_k,y,d_k),
\]

\[
u_k =
\operatorname{Concat}
\left(
\mathcal{F}_x(x_k),
\mathcal{F}_y(y),
\mathcal{F}_g(g_k),
d_k,
\mathcal{F}_s(s_k)
\right),
\]

\[
A_k,B_k,C_k,D_k,\Delta_k
=
\Psi_{\theta}(u_k,d_k),
\]

\[
h_{k+1}
=
\bar{A}_k \odot h_k
+
\bar{b}_k \odot (B_ku_k),
\]

\[
x_{k+1}
=
x_k
+
\mathcal{O}_{\theta}(C_kh_{k+1},D_ku_k),
\]

\[
s_{k+1}
=
\mathcal{S}_{\theta}(C_kh_{k+1},D_ku_k,d_k),
\]

\[
d_{k+1}
=
d_k
+
\sigma_k
\mathcal{Q}_{\phi}(x_{k+1},x_k,y,d_k).
\]

The final output is

\[
\hat{x}=x_K.
\]

---

## Training Objective

To avoid unstable optimization from too many coupled objectives, we use a compact
training loss as the default:

\[
\mathcal{L}
=
\mathcal{L}_{\mathrm{rec}}(x_K,x^\ast)
+
\lambda_{\mathrm{dc}}
\mathcal{L}_{\mathrm{dc}}
+
\lambda_{\mathrm{step}}
\mathcal{L}_{\mathrm{step}}.
\]

The reconstruction term is the main supervision:

\[
\mathcal{L}_{\mathrm{rec}}
=
\|x_K-x^\ast\|_1.
\]

For synthetic tasks where a differentiable physical degradation model is known,
we optionally add

\[
\mathcal{L}_{\mathrm{dc}}
=
\mathcal{D}(\mathcal{A}_{d}x_K,y).
\]

For unknown or non-differentiable tasks, this term is omitted:

\[
\mathcal{L}_{\mathrm{dc}}=0.
\]

The trajectory smoothness term is

\[
\mathcal{L}_{\mathrm{step}}
=
\frac{1}{K}
\sum_{k=0}^{K-1}
\|x_{k+1}-x_k\|_1.
\]

Additional terms, such as perceptual loss, frequency loss, degradation-state
smoothness, or time-step penalties, are treated as optional ablations rather
than default components.

---

## Experimental Protocol

Because the role of data consistency differs across degradations, experiments
should be organized by task rather than training everything in one setting from
the beginning.

1. Known single degradation:
   Train and evaluate on degradations with useful explicit priors, such as
   Gaussian noise, blur, or super-resolution. This verifies whether the physical
   residual bank improves restoration.

2. Mixed synthetic degradation:
   Train on combinations of known synthetic degradations. This tests whether the
   continuous degradation token learns soft composition instead of hard
   degradation classification.

3. Unknown or non-differentiable degradation:
   Train on JPEG, rain, haze, low-light, or real artifacts where no reliable
   differentiable operator is assumed. This tests whether the learned
   data-consistency field can replace a fixed physical model.

4. Ablation:
   Compare the full model with variants that freeze \(d_k\), remove the
   exponential SSM update, replace the implicit field with a plain CNN feature,
   or remove the learned trajectory update.

---

## Optional Physical-Prior Extension

The default method does not require explicit physical priors. This keeps the
main claim focused: the data-consistency direction is an implicit
degradation-conditioned pseudo-gradient learned from data.

For known synthetic degradations, physical information can still be explored as
an optional extension. One may compute a bank of weak residual fields

\[
\mathcal{B}_k
=
\left[
b_k^{(1)},\ldots,b_k^{(M)}
\right],
\qquad
b_k^{(m)}
=
\nabla_x
\mathcal{D}_m(\mathcal{A}_m x_k,y),
\]

and feed it to the field generator:

\[
g_k
=
\mathcal{G}_{\theta}(x_k,y,d_k,\mathcal{B}_k).
\]

This variant should be treated as an ablation or future direction rather than
the core formulation. If it improves known-degradation tasks, it suggests that
weak physical priors can complement the implicit field. If it does not improve
performance, the main method remains independent of explicit degradation
experts.

---

## Core Claim

Classical unfolding relies on fixed discrete solver stages and usually assumes
an explicit degradation model. Neural ODE unfolding provides a continuous-time
view but requires expensive numerical solvers. Our method keeps the
continuous-time unfolding interpretation, replaces the fixed degradation
operator with an implicit degradation-conditioned data-consistency field, and
implements the dynamics using a closed-form exponential SSM update.

The key novelty is that the SSM block is not merely inserted as a visual
backbone. In the shared-stage theory, it is placed on the optimization-time
axis and reused as the state transition of the restoration solver. The closed
form exponential update is the stable implementation of this dynamics, while
the data-consistency direction is generated from a continuous degradation state
and optional physical residual priors.

---

## Shared-Stage Theoretical Variant

For optimization-time analysis, the same `UnfoldingStep` can be shared across
all stages. The actual recurrent state is

\[
z_k=(x_k,h_k,d_k,s_k),
\]

where \(s_k\) is the SAM feedback passed to the next stage. The shared model
therefore applies one controlled nonlinear transition repeatedly:

\[
z_{k+1}=T_\theta(z_k;y).
\]

Positive floors on the SSM decay rate and time step give a uniform
frozen-input hidden-state contraction

\[
q_h=\exp(-a_{\min}\Delta_{\min})<1.
\]

This hidden-state result does not by itself imply convergence of the complete
CNN--SSM feedback system. A sufficient full-system condition is a nonnegative
block gain matrix \(M\) satisfying \(\rho(M)<1\). Under that condition, the
shared transition has a unique fixed point, converges geometrically, and is
stable to observation perturbations. The full statements, proofs, precise
assumptions, and validation protocol are provided in
`docs/shared_stage_theory.md`.
