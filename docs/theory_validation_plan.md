# Validation Plan for Optimization-Time SSM Theory

This document maps each theoretical claim in
`docs/optimization_time_ssm_theory_draft.md` to a concrete validation
experiment. The goal is not to prove the theorems empirically, but to show that
the trained model exhibits the behaviors that the theory is meant to explain.

## 1. Do We Need to Retrain?

Short answer: yes, at least for the core shared-stage story.

The current available checkpoints in `runs/` are mainly unshared CURE and
baseline runs. They are useful for restoration-quality comparison, but they do
not validate the optimization-time semigroup, depth extrapolation, persistent
shared transition, or full shared-stage dynamics.

Minimum checkpoints needed:

| Checkpoint | Config | Need retraining? | Purpose |
|---|---|---:|---|
| Unshared CURE | `configs/derain_cure.json` | no, if existing checkpoint is acceptable | Finite-depth restoration reference |
| Shared/stable CURE | `configs/derain_cure_shared.json` | yes, if checkpoint absent | Main theory model |
| Shared/unconstrained CURE | `configs/derain_cure_shared_unconstrained.json` | yes, if checkpoint absent | Control for stability floors and bounded updates |
| Shared/stable Rain100H | `configs/derain_cure_shared_rain100h.json` | optional but recommended | Repeat under heavier degradation |

The most important retraining target is:

```bash
python train.py --config configs/derain_cure_shared.json
```

The most important matched control is:

```bash
python train.py --config configs/derain_cure_shared_unconstrained.json
```

Publication-facing claims should not compare official-baseline numbers across
incompatible splits. The theory diagnostics can use the current deterministic
split, but final restoration tables should clearly state the protocol.

## 2. Claim-by-Claim Validation

## Proposition 1: Axis-Shifted State-Space Recurrence

### Claim

Shared-stage CURE defines

\[
f_K(y)=\pi_xT_\theta^K(I_\theta(y);y),
\]

so inference at depths beyond training depth is parameter-free. An unshared
model has no such extension.

### Validation

This is mainly an architectural validation plus a depth-extrapolation
experiment.

1. Confirm the shared model stores one transition block.
2. Run the shared model at \(K=\{0,1,2,4,6,8,12,16\}\).
3. Confirm the unshared model rejects \(K>K_{\mathrm{train}}\), or report it
   only up to \(K_{\mathrm{train}}\).
4. Report PSNR/SSIM and relative step residual at each depth.

### Training Need

Requires a trained shared-stage checkpoint. No extra ablation training is
needed.

### Command

```bash
python validate_dynamics.py \
  --checkpoint runs/cure_shared_rain100l/best.pt \
  --steps 0,1,2,4,6,8,12,16 \
  --perturbations 0.001,0.003,0.01 \
  --output runs/cure_shared_rain100l/dynamics_depth.json
```

### Main Figure/Table

Depth vs. PSNR, SSIM, and relative step residual.

Expected interpretation:

- Good: quality does not collapse beyond \(K_{\mathrm{train}}=6\), and residuals
  remain bounded or decrease.
- Bad: PSNR collapses or residual explodes after training depth. Then the
  semigroup is defined but not useful as a stable solver.

## Proposition 2: Persistent State Induces an Implicit Stage Schedule

### Claim

Parameter sharing does not force identical stage behavior, because the evolving
state \((h_k,d_k,s_k)\) conditions the next update.

### Validation

Use inference-time state interventions on the same trained shared checkpoint.
No retraining is required for the main diagnostic.

For each stage \(k\), compare:

1. **Normal:** carry all states normally.
2. **Reset hidden:** replace \(h_k\) by \(h_0(y)\) or zeros before each
   transition.
3. **Freeze degradation:** keep \(d_k=d_0(y)\) for all steps.
4. **Reset feedback:** replace \(s_k\) by zero before each transition.
5. **Reset all solver memory:** reset \(h,d,s\) while keeping only \(x_k\).

Report PSNR/SSIM at \(K=6,8,12,16\), residual trajectory, and the update
diversity

\[
\operatorname{cos}(\Delta x_i,\Delta x_j),\qquad
\Delta x_k=x_{k+1}-x_k.
\]

### Training Need

No extra retraining for the primary intervention. Optional stronger control:
train a model with state reset during training, but this is not necessary for
the first paper version.

### Main Figure/Table

Table: normal vs. reset/freeze variants.

Expected interpretation:

- If reset hidden or reset all memory hurts depth extrapolation or final PSNR,
  it supports the persistent solver-memory claim.
- If freezing \(d\) hurts more on Rain100H than Rain100L, it supports the
  degradation-state adaptation claim.

## Proposition 3: Optimization-Time History Kernel

### Claim

The hidden SSM state is a learned causal memory kernel over restoration history,
with frozen-input decay bounded by

\[
q_h=\exp(-a_{\min}\Delta_{\min}).
\]

### Validation A: Observed SSM Bounds

Existing `validate_dynamics.py` already reports:

- theoretical frozen-input contraction bound;
- observed \(\max \bar A_k\);
- observed \(\max \bar b_k\);
- whether the configured bounds are satisfied.

This validates the implementation-level frozen-input SSM bound.

### Validation B: Hidden Perturbation Decay

Inject a perturbation into \(h_t\) at a selected step \(t\), then continue both
trajectories and measure

\[
R_{t\rightarrow K}
=
\frac{\|x_K^{\mathrm{pert}}-x_K\|}
{\|h_t^{\mathrm{pert}}-h_t\|}.
\]

Repeat for \(t=0,1,2,4,6\) and \(K=8,12,16\). Earlier perturbations should have
weaker influence than later perturbations when the stable memory dominates.

### Training Need

No retraining. Requires a trained shared-stage checkpoint.

### Main Figure/Table

Heatmap: perturbation insertion step \(t\) vs. final readout step \(K\).

Expected interpretation:

- Good: effect decreases with longer optimization-time distance, or at least
  remains bounded.
- Important caveat: full feedback through \(x,d,s\) can amplify or reshape this
  effect, so this is evidence for the memory story, not a proof of global
  contraction.

## Proposition 4: Approximate Descent Under Field Alignment

### Claim

The implicit data-consistency field \(g_k\) can be interpreted as a
pseudo-gradient if it aligns with an ideal descent direction.

For real deraining we do not know the true restoration energy. Since test pairs
provide \(x^\ast\), use the proxy supervised energy

\[
E_k=\frac{1}{2}\|x_k-x^\ast\|_2^2.
\]

Then

\[
\nabla E_k=x_k-x^\ast.
\]

If the model update uses \(x_{k+1}\approx x_k-\eta g_k+r_k\), then a useful
field should roughly satisfy

\[
\cos(g_k, x_k-x^\ast)>0
\]

or the effective update should satisfy

\[
\cos(\Delta x_k, x^\ast-x_k)>0.
\]

### Validation

For each step \(k\), report:

1. \(E_k-E_{k+1}\), the supervised energy drop.
2. \(\cos(g_k, x_k-x^\ast)\), field alignment with proxy gradient.
3. \(\cos(-g_k, x^\ast-x_k)\), equivalent descent-direction alignment.
4. \(\cos(\Delta x_k, x^\ast-x_k)\), effective update alignment.
5. Correlation between alignment and actual PSNR improvement.

### Training Need

No retraining. This is an offline diagnostic on a trained checkpoint.

### Main Figure/Table

Per-step table:

| Step | Energy drop | Field-gradient cosine | Update-target cosine | PSNR gain |
|---|---:|---:|---:|---:|

Expected interpretation:

- Strongest evidence is not necessarily that \(g_k\) alone aligns perfectly,
  because the prior and feedback path also shape the update.
- If \(\Delta x_k\) aligns well with \(x^\ast-x_k\), the solver trajectory has
  a clear descent-like interpretation even if \(g_k\) is only one component.

## Proposition 5 and Theorem 1: Anytime Residual and A-Posteriori Behavior

### Claim

If residuals become small or summable, the trajectory behaves like an anytime
solver. Under contraction, the residual bounds distance to equilibrium.

### Validation

Run beyond training depth and report:

\[
r_k=\frac{\|x_{k+1}-x_k\|}{\|x_k\|}.
\]

Also report quality at each depth:

\[
\mathrm{PSNR}(x_k,x^\ast),\qquad
\mathrm{SSIM}(x_k,x^\ast).
\]

Optional: estimate an empirical local contraction ratio

\[
\hat q_k=
\frac{\|z_{k+1}^{(1)}-z_{k+1}^{(2)}\|}
{\|z_k^{(1)}-z_k^{(2)}\|}
\]

from random paired state perturbations.

### Training Need

No extra retraining beyond the shared-stage checkpoint.

### Main Figure/Table

Line plot:

- PSNR vs. depth;
- relative residual vs. depth;
- optional empirical \(\hat q_k\) vs. depth.

Expected interpretation:

- Good: residual remains bounded and preferably decreases; PSNR/SSIM plateau or
  improve modestly beyond training depth.
- Bad: residual and output error grow quickly beyond \(K=6\).

## Theorem 2: Block Small-Gain Certificate

### Claim

If a block gain matrix \(M\) satisfies \(\rho(M)<1\), then the full transition
is contractive in a weighted block norm. The trained model is not certified,
but directional gains can diagnose whether it behaves locally like a stable
feedback system.

### Validation

Existing `validate_dynamics.py` estimates a directional gain matrix over

\[
(x,h,d,s).
\]

Run the same protocol on:

1. shared/stable checkpoint;
2. shared/unconstrained checkpoint.

Report:

- directional gain matrix;
- spectral radius;
- state order;
- trajectory steps where the gains were estimated.

### Training Need

Requires both stable and unconstrained shared checkpoints for a convincing
comparison.

### Main Figure/Table

Matrix heatmap plus scalar \(\rho(\hat M)\).

Expected interpretation:

- Good: stable shared model has lower directional spectral radius than the
  unconstrained control.
- Important caveat: \(\hat M\) is a random-direction local diagnostic, not a
  certified upper bound. Never call it a proof of small-gain contraction.

## 3. Recommended Experiment Groups

## Unified Diagnostic Script

The theorem-level diagnostics are implemented in `validate_theory.py`. Run it
with the same Python environment used for training.

Stable shared model:

```bash
python validate_theory.py \
  --checkpoint runs/cure_shared_rain100l/best.pt \
  --steps 0,1,2,4,6,8,12,16 \
  --max-samples 10 \
  --gain-samples 8 \
  --gain-probes 4 \
  --history-samples 8 \
  --output runs/cure_shared_rain100l/theory_test.json
```

Unconstrained shared control:

```bash
python validate_theory.py \
  --checkpoint runs/cure_shared_unconstrained_rain100l/best.pt \
  --steps 0,1,2,4,6,8,12,16 \
  --max-samples 10 \
  --gain-samples 8 \
  --gain-probes 4 \
  --history-samples 8 \
  --output runs/cure_shared_unconstrained_rain100l/theory_test.json
```

The script reports both the original directional state-gain matrix and an
increment-gain matrix over

\[
(\Delta x,\Delta h,\Delta d,\Delta s).
\]

The increment matrix is useful because the full state map contains identity-like
additive paths \(x_{k+1}=x_k+\Delta x_k\) and \(d_{k+1}=d_k+\Delta d_k\), which
make the state-gain spectral radius naturally hover near one.

## Group A: Core Shared-Stage Dynamics

Run on Rain100L shared/stable.

Outputs:

- depth extrapolation table;
- relative residual curve;
- observed hidden SSM bound;
- input perturbation gain.

This group validates Proposition 1, Proposition 3A, Proposition 5, and part of
Theorem 1.

## Group B: Persistent-State Intervention

Run on the same checkpoint with inference-time resets/freezes:

- reset \(h\);
- freeze \(d\);
- reset \(s\);
- reset all memory.

This group validates Proposition 2 and the solver-memory interpretation.

## Group C: History and Pseudo-Gradient Diagnostics

Offline diagnostics:

- hidden perturbation decay;
- field/update alignment with \(x^\ast\);
- energy drop per stage.

This group validates Proposition 3B and Proposition 4.

## Group D: Stable vs. Unconstrained Control

Run `validate_dynamics.py` on both shared/stable and shared/unconstrained
checkpoints.

This group validates the practical relevance of the stability parameterization
and the small-gain diagnostic.

## Group E: Restoration Quality Context

Report final PSNR/SSIM against DGUNet and AirNet on the same split. This is not
the main theoretical evidence, but it shows the model is not only dynamically
interesting but also restoration-capable.

## 4. Suggested Paper Tables

### Table 1: Depth Extrapolation

| Model | K | PSNR | SSIM | Relative residual |
|---|---:|---:|---:|---:|

Rows:

- shared/stable at \(K=0,1,2,4,6,8,12,16\);
- shared/unconstrained at the same depths;
- unshared only up to \(K=6\).

### Table 2: State Intervention

| Inference mode | PSNR@6 | PSNR@12 | Residual@12 | Interpretation |
|---|---:|---:|---:|---|
| Normal | | | | Full solver memory |
| Reset \(h\) | | | | Tests SSM memory |
| Freeze \(d\) | | | | Tests degradation adaptation |
| Reset \(s\) | | | | Tests cross-stage feedback |
| Reset all | | | | Tests state-conditioned schedule |

### Table 3: Hidden SSM and Small-Gain Diagnostics

| Model | \(q_h\) | Observed max \(\bar A\) | Input-gain bound | Observed max \(\bar b\) | \(\rho(\hat M)\) |
|---|---:|---:|---:|---:|---:|

### Table 4: Pseudo-Gradient Alignment

| Step | Energy drop | \(\cos(g_k,x_k-x^\ast)\) | \(\cos(\Delta x_k,x^\ast-x_k)\) | PSNR gain |
|---|---:|---:|---:|---:|

## 5. What Not to Claim

Avoid these statements:

- "The experiment proves global convergence."
- "The directional gain matrix certifies \(\rho(M)<1\)."
- "The implicit field is the true degradation gradient."
- "Shared parameters make the solver equivalent to an optimizer with known
  objective."

Safer statements:

- "The diagnostics are consistent with the optimization-time dynamical-system
  interpretation."
- "The hidden SSM satisfies its configured frozen-input bound."
- "The trained checkpoint shows bounded depth extrapolation under the tested
  protocol."
- "The stable model has lower observed directional feedback gain than the
  unconstrained control."
- "The effective update aligns with supervised error reduction on paired test
  data."

