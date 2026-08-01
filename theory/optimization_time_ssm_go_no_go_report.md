# Optimization-Time SSM Selector Shield: Go/No-Go Report

## Verdict

The minimal experiment gives a **hard GO for the theory direction**, with an
important scope condition:

- a shared scalar selector gives certified safety and strong empirical value,
  but not a resolved full-state strict-rate margin;
- a two-group exact P-greedy selector has a rational full-state 64-step
  certificate with factor at most \(0.66<2/3\), strictly beating the true best
  fixed spectral factor on this quadratic instance.

Thus a policy-specific acceleration theorem is feasible. It currently applies
to the exact grouped greedy policy, not automatically to an arbitrary learned
proposal passed through the safety shield.

The positive result is not just a favorable trajectory:

- the asymptotic-rate-optimal fixed selector is recovered analytically and numerically;
- its complete-state Lyapunov inequality has an exact rational witness;
- a non-degenerate continuous selector interval has an exact two-vertex
  certificate;
- the statewise shields have no observed rate violations over 721 initial
  error directions;
- all three adaptive policies beat the asymptotic-rate-optimal fixed selector
  \(a=4/9\) on all 721 tested directions at the equal 60-query budget; and
- the selectors vary over optimization time instead of collapsing to the
  fixed optimum or one endpoint.

The shared-pole gap is still important: a 100,000-direction full-state search
does not establish a numerically meaningful uniform one-step advantage margin.
The successful strict result is therefore a grouped, multi-step theorem—not a
global shared-selector one-step theorem.

## 1. Exact test system

The innovation is the SPD quadratic

\[
u(e)=Qe,\qquad Q=\operatorname{diag}(1,25),\qquad e=x-x^\star,
\]

and the DC-normalized one-pole solver is

\[
h_{k+1}=a_k h_k+(1-a_k)Qe_k,
\qquad
e_{k+1}=e_k-0.2h_{k+1}.
\]

For each Hessian eigenvalue \(\lambda\), the complete modal state
\([h_i,e_i]\) follows

\[
M(a,\lambda)=
\begin{bmatrix}
a &(1-a)\lambda\\
-0.2a&1-0.2(1-a)\lambda
\end{bmatrix}.
\]

The full \(4\times4\) transition is the direct sum of the \(\lambda=1\) and
\(\lambda=25\) modes. The proposal interval is deliberately broad:

\[
a\in[0.02,0.95].
\]

This broad interval is not safe under arbitrary selection; it is used to test
whether a statewise shield can safely exploit otherwise unsafe proposals.

The transient identities were also checked directly:

\[
q_k=h_k-Qe_k,
\qquad
q_{k+1}=a_kq_k-(u_{k+1}-u_k),
\qquad
p_k=u_k+a_kq_k.
\]

Their maximum numerical errors over 1,000 random probes were respectively
\(5.68\times10^{-14}\) and \(7.11\times10^{-15}\).

## 2. Decision gates

The experiment is a GO only if all of the following hold.

1. **Fixed-baseline recovery:** recover the normalized heavy-ball optimum
   \(a_b=4/9\) and spectral factor \(2/3\).
2. **Real complete-state certificate:** find \(P\succ0\), \(\rho_b<1\) with
   \(M_Q(a_b)^TPM_Q(a_b)\preceq\rho_b^2P\), and verify it independently of
   sampled trajectories.
3. **Shield safety:** on every tested step,
   \(V(s_{k+1})\le\rho_b^2V(s_k)\), with the fixed selector always feasible.
4. **Non-collapse:** the selected pole must have standard deviation above
   \(10^{-3}\) and differ from \(a_b\) on more than 5% of active steps.
5. **Comparator audit:** finite-horizon results must also be compared with fixed
   selectors tuned for that horizon and stopping metric, not only with the
   asymptotic-rate optimum.
6. **Hard rate gate:** a full-state, repeatable \(T\)-step policy bound must be
   strictly below the true best constant-selector factor \(2/3\).

For a one-step shared-pole claim, the estimated full-state policy factor must
improve on the fixed induced \(P\)-factor by more than \(10^{-4}\). That gate
did not pass. The stronger alternative gate is a rational full-state \(T\)-step
bound below the true fixed rate \(2/3\); the grouped policy passes this gate.

## 3. Fixed baseline and exact certificates

The search returns

\[
a_b=\frac49,
\qquad
r_b=\frac23.
\]

Because the endpoint modes have defective repeated roots, a quadratic
certificate cannot attain \(\rho_b=2/3\). We use

\[
\rho_b=\frac7{10}.
\]

Solving the scaled discrete Lyapunov equation gives an exact rational block
diagonal \(P\). For both modes,

\[
M(a_b,\lambda)^TP_\lambda M(a_b,\lambda)
-\left(\frac7{10}\right)^2P_\lambda
=-\left(\frac7{10}\right)^2I.
\]

All exact leading principal minors of both \(P_\lambda\) blocks are strictly
positive. The floating implementation has

- maximum LMI eigenvalue: \(-2.07\times10^{-6}\);
- induced baseline \(P\)-factor: \(0.6999996301\); and
- \(\kappa(P)=1.68\times10^5\).

The large condition number is expected near the defective \(2/3\) endpoint
and must be reported, not hidden.

The same exact rational \(P\) also verifies both endpoints of

\[
a\in\left[\frac{441}{1000},\frac{56}{125}\right]
=[0.441,0.448]
\]

with common factor \(99/100\). All four modal endpoint gaps are strictly
positive definite over the rationals. Since \(M_Q(a)\) is affine in \(a\),
matrix convexity extends the two endpoint inequalities to the entire continuous
interval. This is a real, though narrow, non-degenerate continuous-selector
certificate.

It is not a certificate for the broad proposal box \([0.02,0.95]\). Broad-box
rollouts are protected by the statewise policy shield, not by arbitrary-
switching common-P certification.

## 4. Policies compared

- **Asymptotic-rate-optimal fixed:** \(a_k=a_b\).
- **P-greedy + rate shield:** propose the pole minimizing
  \(V(M_Q(a)s_k)\), then impose
  \(V(s_{k+1})\le\rho_b^2V(s_k)\).
- **Residual-greedy + rate shield:** propose the pole minimizing the next
  innovation norm, then impose the same certified-rate constraint.
- **Residual-greedy + dominance shield:** additionally impose

  \[
  V(M_Q(a)s_k)\le V(M_Q(a_b)s_k).
  \]

The last version distinguishes "not worse than the certified envelope" from
the stronger "not worse than the actual fixed update at this state."

The current proposals are analytic oracles, not trained networks. Their role
is to test whether safe adaptive value exists before spending effort learning a
proposal policy.

## 5. Shared-pole results and comparator correction

The evaluation uses 721 evenly spaced zero-memory initial error directions,
60 optimization steps, tolerance \(\|e_k\|/\|e_0\|\le10^{-8}\), and a separate
100,000-direction full-state sphere search.

The first table uses \(a=4/9\), the fixed selector with optimal asymptotic
spectral radius. It is not the fixed selector tuned for the 60-step endpoint.

| Policy | Mean iterations | Mean saving vs \(a=4/9\) | Terminal error ratio vs \(a=4/9\) | Win fraction | Selector std. | Max certified-rate violation |
|---|---:|---:|---:|---:|---:|---:|
| Asymptotic-rate fixed | 55.86 | 0.00 | 1.0000 | — | 0 | \(-3.72\times10^{-7}\) |
| P-greedy + shield | 47.87 | 7.99 | 0.0288 | 1.000 | 0.0507 | \(-7.15\times10^{-4}\) |
| Residual-greedy + shield | 44.40 | 11.46 | 0.0116 | 1.000 | 0.1754 | \(1.44\times10^{-14}\) |
| Residual-greedy + dominance | 45.45 | 10.41 | 0.0112 | 1.000 | 0.1604 | \(-1.07\times10^{-4}\) |

For the stronger dominance shield, the pole differs from \(a_b\) on 66.5% of
active steps. Only 7.46% of active selections land on a proposal-box endpoint,
so the result is not endpoint collapse. Its maximum observed ratio to the
actual fixed-baseline next-state energy is \(1+1.55\times10^{-13}\), i.e. the
constraint holds to numerical precision.

That comparison alone gives a false impression of "best fixed" superiority.
The \(a=4/9\) endpoint modes are defective and carry a polynomial transient.
Retuning a fixed pole for the actual protocols gives:

| Protocol-matched fixed comparator | Pole | Metric |
|---|---:|---:|
| Minimum geometric-mean error at step 60 | 0.468494 | \(3.94\times10^{-12}\) |
| Minimum worst-direction error at step 60 | 0.468517 | \(6.67\times10^{-12}\) |
| Minimum mean time to \(10^{-8}\) | 0.454952 | 44.847 steps |

Against the terminal-geometric comparator, P-greedy, residual-greedy, and the
dominance policy are respectively 12.10, 4.88, and 4.72 times worse at step 60.
Against the tolerance-time comparator, they save \(-3.02\), \(+0.45\), and
\(-0.60\) mean iterations. Thus the shared-pole test establishes safety and
nontrivial selection, but only the residual oracle retains a very weak
tolerance-reaching signal after matched-fixed tuning. It does not establish a
robust adaptive-value result.

There is also a metric-gauge issue. Scaling the slow and fast modal blocks of
\(P\) relative to one another preserves the baseline LMI but changes a shared
selector and shield. At a valid relative scale of \(10^8\), the P-greedy
terminal ratio versus \(a=4/9\) rises above one and its win fraction falls to
about 42.5%. The grouped theorem below avoids this ambiguity: each modal
\(P_i\) has trace one, the pole decisions separate, and relative full-state
block scaling does not change either modal policy.

## 6. Negative controls

The broad proposal interval cannot be interpreted as an arbitrary-switching
safe set:

- \(a=0.02\) has spectral factor 3.875;
- alternating \(0.02\) and \(0.95\) has a per-step two-cycle factor 2.750;
- after 60 steps their representative errors grow to
  \(1.40\times10^{35}\) and \(1.63\times10^{26}\), respectively.

An unshielded residual-greedy oracle happens to converge on the representative
trajectory, but its maximum one-step \(P\)-factor is 3.29. This is exactly the
distinction the shield is meant to enforce: favorable empirical selection is
not itself a certificate.

## 7. Hard rate gate: exact two-group certificate

To remove the Jordan-transient and zero-memory-init confounds, a second
experiment gives the two Hessian modes separate pole groups. Use normalized
modal state

\[
z_i=(v_i,e_i),\qquad v_i=\eta h_i,
\]

so for \(t_i=\eta\lambda_i\in\{1/5,5\}\),

\[
A_{t_i}(a)=
\begin{bmatrix}
a&t_i(1-a)\\
-a&1-t_i(1-a)
\end{bmatrix}.
\]

For each mode, solve the \(a_b=4/9,\rho_b=7/10\) Lyapunov equation over the
rationals and normalize \(\operatorname{tr}P_i=1\). The grouped certified
policy is

\[
a_{i,k}=\arg\min_{a\in[391/900,409/900]}
V_i(A_{t_i}(a)z_{i,k}).
\]

This policy is homogeneous piecewise linear. In each modal projective line it
has only three branches: the lower endpoint matrix, the upper endpoint matrix,
or a fixed rank-one interior map. The implementation pulls the three rational
branch boundaries back through the exact matrix product at every step. After
64 steps it obtains 193 rational conic cells per mode.

For each cell with product \(F\) and endpoint-ray matrix \(R\), it checks exact
copositivity of

\[
R^T\left[
\left(\frac{33}{50}\right)^{128}P_i-F^TP_iF
\right]R.
\]

All 386 cells pass using exact `Fraction` sign arithmetic. Therefore, for every
complete initial state,

\[
\boxed{
V(s_{k+64})
\le
\left(\frac{33}{50}\right)^{128}V(s_k)
}
\]

and hence

\[
\boxed{
\Gamma_{64}\le0.66<\frac23=r_{\rm best\ fixed}.
}
\]

Here

\[
V(s)=c_1V_1(z_1)+c_2V_2(z_2),\qquad c_1,c_2>0.
\]

The two poles are independent and the dynamics are a direct sum, so the modal
greedy problems separate and the two modal inequalities add to the full-state
bound. Conversely, setting the other mode to zero shows that the full factor is
the maximum modal factor.

The exact slow-mode bracket is

\[
0.6528<\Gamma_{64}\le0.6529,
\]

while the fast mode is below 0.635. Floating maxima (0.652885 and 0.634147) are
only locators; the hard claim uses rational copositivity because some fast-mode
cells are too narrow for reliable float angles.

The comparator \(2/3\) is not hard-coded convenience: for either endpoint mode,
every constant pole has spectral radius at least \(2/3\), with equality at
\(a=4/9\). Indeed, \(\det A_t(a)=a\), so \(a\ge4/9\) gives
\(\rho(A_t(a))\ge\sqrt a\ge2/3\); for \(a<4/9\), the slow-mode characteristic
polynomial satisfies \(p_{1/5}(2/3)=(9a-4)/45<0\), forcing a root beyond
\(2/3\). Thus the 64-step full-state bound strictly beats every constant
grouped selector in the same architecture.

The policy is autonomous and the bound covers every complete state, so it can
be repeated blockwise. With the one-step \(0.7\) shield for remainder steps,

\[
\|s_{64n+r}\|_P
\le 0.7^r\,0.66^{64n}\|s_0\|_P.
\]

This is a genuine policy-specific asymptotic rate, not endpoint cancellation at
one chosen horizon. Antipodal symmetry covers the projective wrap-around, and
the lower/interior/upper maps agree on every clipping boundary, so the closed
conic partition includes all boundary states.

This closes the toy-instance policy-specific acceleration loop. It does not
yet prove acceleration for a learned proposal, an unaligned Hessian basis, or
a nonlinear operator. A learned selector inherits only the \(0.7\) shield
unless its projected closed loop receives the same multi-step verification or
a robust policy-tube certificate.

## 8. Certificate sensitivity

The conclusion is stable over \(\rho_b\in[0.68,0.90]\). The dominance-shield
policy remains safe and nonconstant in all tested settings. Tight certificates
near \(2/3\) become badly conditioned, while very loose certificates reduce
the useful protection.

| \(\rho_b\) | \(\kappa(P)\) | Mean iteration saving vs \(a=4/9\) | Selector std. |
|---:|---:|---:|---:|
| 0.68 | \(1.08\times10^6\) | 12.56 | 0.151 |
| 0.69 | \(3.47\times10^5\) | 11.50 | 0.157 |
| 0.70 | \(1.68\times10^5\) | 10.41 | 0.160 |
| 0.72 | \(6.39\times10^4\) | 11.38 | 0.174 |
| 0.75 | \(2.53\times10^4\) | 11.10 | 0.185 |
| 0.80 | \(9.39\times10^3\) | 11.57 | 0.193 |
| 0.90 | \(2.84\times10^3\) | 7.90 | 0.121 |

## 9. What is and is not established

Established for this exact quadratic instance:

- DC-normalized transient factorization;
- the asymptotic-rate-optimal fixed selector and its exact complete-state certificate;
- a finite exact certificate for a continuous pole interval;
- online feasibility and safety of the scalar shield;
- nonconstant adaptive selection;
- finite-horizon improvements over the asymptotic-rate-optimal fixed pole
  \(a=4/9\), with the matched-fixed correction reported explicitly; and
- a strict full-state \(T=64\) rate separation for the exact two-group
  P-greedy policy.

Not established:

- a nonlinear/IQC certificate;
- generalization to an operator class or unseen Hessian spectra;
- learnability of the proposal without oracle knowledge; or
- inheritance of the grouped \(0.66\) factor by an arbitrary shielded learner.

For the shared selector, the estimated full-state P-greedy factor is 0.69997309
versus the fixed induced factor 0.69999963, a gap of only
\(2.65\times10^{-5}\). This is below the
chosen \(10^{-4}\) numerical-resolution gate and is only a nonconvex search.
Therefore the shared-pole result must not be promoted to a strict-rate theorem.

The next experiment should train a small two-group proposal network on state
features, keep the shield frozen, and verify either a proposal tube around the
certified greedy policy or the projected learned closed loop itself. It should
then test held-out spectra and nonlinear monotone innovations.

## 10. Reproduction

From the repository root, using the requested environment:

```powershell
& 'H:\anaconda3\envs\py312\python.exe' `
  'experiments\optimization_time_ssm_go_no_go.py' `
  --horizon 60 `
  --angle-samples 721 `
  --sphere-samples 100000 `
  --output-dir 'runs\optimization_time_ssm_go_no_go'

& 'H:\anaconda3\envs\py312\python.exe' -m pytest -q `
  'tests\test_optimization_time_ssm_go_no_go.py' `
  'tests\test_grouped_selector_rate_certificate.py' `
  -p no:cacheprovider

& 'H:\anaconda3\envs\py312\python.exe' `
  'experiments\grouped_selector_rate_certificate.py' `
  --horizon 64 `
  --target-factor 0.66 `
  --output 'runs\grouped_selector_rate_certificate\exact_results.json'
```

Machine-readable shared-pole results and the representative trajectory plot are
written to `runs/optimization_time_ssm_go_no_go/`; the exact grouped certificate
is written to `runs/grouped_selector_rate_certificate/exact_results.json`.
