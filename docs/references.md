# References for Shared-Stage CURE Theory

Collected for [shared_stage_theory.md](shared_stage_theory.md). Organized by theme
to make the novelty positioning explicit: which works are already cited, and which
gaps must be filled to defend the claims in Section 7.

## 1. Already cited in Section 7 (algorithm unrolling)

These four papers cover convergence and stability of unrolled optimization
networks. They do **not** cover the DEQ / fixed-point line or the SSM-for-IR
line — both gaps need filling.

| # | Title | Link | Topic |
|---|---|---|---|
| 1 | Momentum-Net: Fast and convergent iterative neural network for inverse problems | https://arxiv.org/abs/1907.11818 | Asymptotic convergence of iterative neural reconstruction |
| 2 | Deep, convergent, unrolled half-quadratic splitting for image deconvolution | https://arxiv.org/abs/2402.12872 | How stage-dependent learned parameters destroy convergence inherited from an optimizer |
| 3 | Stability Bounds for the Unfolded Forward-Backward Algorithm | https://arxiv.org/abs/2412.17888 | Robustness of an unfolded inverse map to observation perturbations |
| 4 | A statistical perspective on algorithm unrolling models for inverse problems | https://arxiv.org/abs/2311.06395 | Useful unfolding depth vs. sample size and underlying convergence rate |

## 2. Deep Equilibrium / Fixed-Point Networks (critical gap)

A shared stage reapplying $T_\theta$ to convergence is, structurally, a DEQ.
Reviewers will ask the DEQ comparison first — these must be cited and
distinguished explicitly.

| # | Title | Link | Why cite |
|---|---|---|---|
| 5 | Deep Equilibrium Models (Bai et al., NeurIPS 2019) | https://arxiv.org/abs/1911.07880 | Foundational DEQ paper; direct reference frame for shared-stage |
| 6 | Multiscale Deep Equilibrium Models (Bai et al., NeurIPS 2020) | https://arxiv.org/abs/2006.08656 | Multi-block coupled state + fixed point; closest to the four-block $(x,h,d,s)$ setup |
| 7 | Lipschitz Multiscale Deep Equilibrium Models | https://arxiv.org/abs/2602.03297 | Uses essentially the same toolkit (small-gain + multi-block + weighted max-norm contraction); must be distinguished |
| 8 | Estimating Lipschitz Constants of Monotone Deep Equilibrium Models | https://openreview.net/forum?id=VcB4QkSfyO | Enforces Lipschitz at training time for convergence; contrast with the architecture-guaranteed $M_{hh}$ bound |
| 9 | CerDEQ: Certifiable Deep Equilibrium Models | https://proceedings.mlr.press/v162/li22t.pdf | Spectral-norm constraints for contractivity; corresponds to the "fully certified version" in Section 5 |
| 10 | Fixed-Point RNNs: Interpolating from Diagonal to Dense (NeurIPS 2025) | https://arxiv.org/abs/2503.10799 | SSM/Mamba as a fixed-point iteration; closest setting to "SSM on optimization time" |

## 3. SSM / Mamba for Image Restoration (critical gap)

Existing SSM-for-IR work all uses the SSM as a spatial scan. These are the
objects the "SSM models optimization time, not pixel scan" claim must be
distinguished from.

| # | Title | Link | Topic |
|---|---|---|---|
| 11 | A Simple Baseline for Image Restoration with State-Space Model (ECCV 2024) | https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/02740.pdf | SSM as spatial scan for IR; canonical reference |
| 12 | MaIR: Locality- and Continuity-Preserving Mamba for Image Restoration (CVPR 2025) | https://openaccess.thecvf.com/content/CVPR2025/papers/Li_MaIR_A_Locality-_and_Continuity-Preserving_Mamba_for_Image_Restoration_CVPR_2025_paper.pdf | Multi-scale spatial Mamba scanning for IR |
| 13 | Mamba: Linear-Time Sequence Modeling with Selective State Spaces (Gu & Dao) | https://arxiv.org/abs/2312.00752 | Source of $\Delta$, selective SSM, and the ZOH discretization used in Section 2 / Proposition 1 |

## 4. ZOH discretization and SSM stability (foundational for Proposition 1 / Theorem 1)

Cite these to honestly position the hidden-subsystem result as a standard tool
applied to the implementation, not a novel theorem.

| # | Title | Link | Topic |
|---|---|---|---|
| 14 | Discretization of State-Space System Models (UW lecture notes) | https://faculty.washington.edu/chx/teaching/me547/1-8_zohSS_slides.pdf | $A_d=e^{AT}$, spectral mapping theorem; standard statement that ZOH preserves stability |
| 15 | Zero-order hold discretization of general state space systems with input delay (IMA J. Math. Control Info.) | https://academic.oup.com/imamci/article/39/2/708/6574615 | Formal treatment of exact ZOH discretization |

## 5. Small-gain theorem in neural-network stability (foundational for Theorem 2)

| # | Title | Link | Topic |
|---|---|---|---|
| 16 | Neural Networks: Standard Representation and Unified Stability (Kim & Braatz) | https://web.mit.edu/braatzgroup/Kim_NeuNet_2018.pdf | Scaled small-gain theorem applied to neural-network stability |
| 17 | Small gain theorem coupled with input-output approach | https://arxiv.org/abs/2507.05036 | Small-gain + input-output analysis for interconnected system stability |

## Priority for integration into Section 7

- **Must add (defensive)**: #5, #6, #7, #11, #12, #13. These are the first
  works a reviewer reaches for when assessing novelty.
- **Strongly recommended**: #8, #9, #10, #14. They support the honest
  positioning of Theorem 1 / Theorem 2 as known tools.
- **Optional**: #15, #16, #17 as footnote-level tool references.

When integrated, Section 7 should be reorganized into three sub-themes —
algorithm unrolling / DEQ & fixed-point / SSM for IR — so the distinction of
shared-stage CURE reads cleanly.
