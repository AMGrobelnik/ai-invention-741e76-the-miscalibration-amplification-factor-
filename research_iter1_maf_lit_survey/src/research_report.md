# MAF Lit Survey

## Summary

Comprehensive 8-step literature survey for the MAF experiment covering: (1) performative prediction survey confirming no existing quantitative calibration stability threshold — Taori's uniform faithfulness is qualitative, Bertrand's Jacobian is for parameter not calibration stability; (2) exact ACI formula α_{t+1} = α_t + γ(α - err_t) with γ=0.005 and DtACI dynamic variant; (3) Bertrand Theorem 1 with full comparison table (parameter vs calibration stability); (4) Smooth ECE (relplot) as primary metric with 10-bin ECE vector for Jacobian; (5) finite difference Jacobian procedure with h=0.02, K=10 replicates, central differences; (6) three feedback simulation types with code; (7) seven documented pitfalls including ensemble diversity loss and calibration noise floor. 24 sources cited with exact formulas and parameter values.

## Research Findings

## MAF Experiment Literature Survey: Implementation Specifications

### 1. Executive Summary

This survey confirms the core novelty of the Miscalibration Amplification Factor (MAF): **no existing work provides a quantitative, per-method stability threshold for uncertainty calibration under feedback loops**. The closest works — Taori & Hashimoto (2023) on "uniform faithfulness" [2] and Bertrand et al. (2024) on parameter stability via Jacobian spectral norm [5] — address related but distinct problems. The MAF fills a genuine gap by proposing a computable criterion (analogous to epidemiology's R_0) that predicts whether specific uncertainty estimation methods remain calibrated under iterative retraining with feedback.

---

### 2. Performative Prediction Literature Survey — Novelty Confirmation

**Perdomo et al. (2020)** [1] established the performative prediction framework, defining performative stability as an equilibrium where predictions are calibrated against future outcomes that manifest from acting on the prediction. The paper provides convergence conditions for retraining to performatively stable points (requiring smooth, strongly convex loss and sufficiently Lipschitz distribution map), but **does not study uncertainty calibration or confidence intervals under feedback** [1]. Grepping the full paper for "uncertainty", "confidence", and "coverage" yields only 2 matches, both discussing calibration in the conceptual sense of "predictions calibrated to future outcomes" rather than statistical calibration metrics.

**Taori & Hashimoto (2023)** [2] formalize data feedback loops and identify **uniform faithfulness** as a sufficient condition for stability. Their Theorem 1 states: if a learning algorithm A is (δ_n, φ, P_0(x), n)-uniformly faithful, then under data feedback, the excess bias for all time t is bounded by (m+k)/m · δ_{n_0}, where m is new human-annotated samples and k is model-annotated samples per round [2]. **CRITICAL DISTINCTION**: This is a *qualitative* condition — it says "if the model is faithful, stability holds" — but does NOT provide a quantitative threshold like MAF < 1. The bound (m+k)/m · δ_{n_0} depends on the faithfulness error δ_{n_0}, which itself depends on the specific model and dataset. There is no spectral radius, no Jacobian, and no per-method differentiation. The paper studies *bias amplification* (gender bias, toxicity), NOT *calibration error propagation*. This confirms the MAF's novelty [2].

**Performative Prediction: Past and Future (Hardt & Mendler-Dünner, 2023)** [3] surveys the field and identifies future directions including performative confidence bounds. The survey mentions Taori & Hashimoto's consistent calibration result but lists **no work on uncertainty quantification under performative dynamics** [3]. Conformal prediction is not mentioned.

**Góis et al. (2025)** [4] study performative prediction with trust dynamics — agents lose trust in predictions that are inaccurate. They find that pursuing stable accurate predictions can paradoxically minimize social welfare. Addresses a complementary but different problem [4].

**Gap confirmed**: No existing work combines (a) uncertainty calibration metrics (ECE, coverage) with (b) feedback loop dynamics with (c) a quantitative stability threshold. The MAF fills all three.

---

### 3. Conformal Prediction: Adaptive Quantile Update Rule

**ACI Core Formula (Gibbs & Candès, 2021)** [6]:
```
α_{t+1} = α_t + γ(α - err_t)
```
where α_t is the current significance level, α is target miscoverage (e.g., 0.1), err_t = 1{Y_t ∉ Ĉ_t(α_t)} is the binary miscoverage indicator, and γ > 0 is the step size (γ = 0.005 recommended) [6].

**Online Gradient Descent Interpretation**: This is exactly online gradient descent on the pinball loss ρ_α(u) [6].

**Step Size**: Theorem 4.2 gives: E[(M(α_t|A_t) - α)²] ≤ L(1+γ)/γ · E[|α*_{A_{t+1}} - α*_{A_t}|] + L²γ, optimized by γ ∝ √|α*_{t+1} - α*_t| [6].

**DtACI (Gibbs & Candès, 2022)** [7]: Dynamically-tuned ACI running multiple ACI experts in parallel with different γ values, selected via exponential weights with parameters η (learning rate) and σ (mixing).

**Fannjiang et al. (2022)** [8]: Conformal prediction under feedback covariate shift using likelihood ratio weighting v(X; D) = p̃_{X;D}(X) / p_X(X). Finite-sample coverage guarantee under FCS [8].

---

### 4. Bertrand et al. (2024): Contraction Mapping Stability

**Theorem 1** [5]: If λ(1 + Lε/α) < 1/2, then:
```
||J_θ G^∞_λ(θ*)||_2 ≤ λ(α + εL) / (α - λ(α + εL)) < 1
```
with convergence rate Õ((contraction_factor)^t).

**CRITICAL COMPARISON**: Bertrand studies *parameter* stability (θ convergence) with one Jacobian for the entire model in generative settings. MAF studies *calibration* stability (e convergence) with different Jacobians per uncertainty method in discriminative settings. **Parameter stability ≠ calibration stability** [5].

---

### 5. ECE Variant Recommendations

**PRIMARY: Smooth ECE (smECE)** [9] — consistent calibration measure with automatic bandwidth, hyperparameter-free. Install: `pip install relplot`. Usage: `rp.smECE(f, y)` [22].

**SECONDARY: 10-bin equal-mass ECE vector** — for Jacobian estimation, creates 10-dimensional e vector [10].

**CKCE** [11] — more robust to covariate shift via RKHS conditional mean operators, use for robustness checks.

---

### 6. Jacobian Estimation

**Empirical MAF** (simple): MAF(t) = ||e_{t+1}||₂ / ||e_t||₂, smoothed over w=5 rounds.

**Full Jacobian**: Central differences with h=0.02 (optimal for noise σ ≈ 0.01: h* ∝ ε_f^{1/3}) [12], K=10 replicates, spectral radius via `np.linalg.eigvals(J)`.

**Cost**: ~21 retraining runs per Jacobian × 10 replicates × 7 checkpoints = ~1,470 runs/method. 4 methods: ~5,880 total (~3-5 hours) [12].

---

### 7. Feedback Simulation Design

Three types implemented: (1) **Outcome-dependent** (healthcare): treatment changes labels, inspired by Adam et al. [14]; (2) **Selection bias**: only high-scoring items labeled; (3) **Covariate shift**: strategic agents game the model. Common: n=2000, d=10, T=50 rounds. Code resources: performative-prediction repo [1], WhyNot [15], model collapse code [16].

---

### 8. Pitfalls (7 documented)

1. Ensemble diversity loss → false low uncertainty [17]
2. Conformal exchangeability violation → ACI handles via adaptive α [6, 20]
3. Calibration noise floor ≈ 0.07 at n=2000/B=10 [9]
4. Jacobian cost: ~5,880 retraining runs total [12]
5. Nonlinear dynamics defeating spectral analysis
6. Quantile crossing in CQR → isotonization [19]
7. Post-hoc calibration instability under shift [18]

## Sources

[1] [Performative Prediction (Perdomo et al., ICML 2020)](https://proceedings.mlr.press/v119/perdomo20a.html) — Established performative prediction framework with stability equilibrium and convergence conditions. Does NOT study uncertainty calibration under feedback.

[2] [Data Feedback Loops: Model-driven Amplification of Dataset Biases (Taori & Hashimoto, ICML 2023)](https://proceedings.mlr.press/v202/taori23a.html) — Defines uniform faithfulness as qualitative stability condition. Theorem 1 bounds excess bias by (m+k)/m·δ. Studies bias amplification, not calibration error propagation. No quantitative threshold like MAF.

[3] [Performative Prediction: Past and Future (Hardt & Mendler-Dünner, 2023)](https://arxiv.org/pdf/2310.16608) — Comprehensive survey listing no work on uncertainty quantification under performative dynamics. Conformal prediction not mentioned.

[4] [Performative Prediction on Games and Mechanism Design (Góis et al., AISTATS 2025)](https://proceedings.mlr.press/v258/gois25a.html) — Studies trust dynamics in performative prediction. Complementary but different problem from calibration stability.

[5] [On the Stability of Iterative Retraining of Generative Models (Bertrand et al., ICLR 2024 Spotlight)](https://proceedings.iclr.cc/paper_files/paper/2024/file/339cab2a98edcba2d4ac42e5f8b64218-Paper-Conference.pdf) — Proves parameter stability via Jacobian spectral norm with contraction condition λ(1+Lε/α)<1/2. Applies to generative models, not calibration stability.

[6] [Adaptive Conformal Inference Under Distribution Shift (Gibbs & Candès, NeurIPS 2021)](https://arxiv.org/pdf/2106.00170) — Core ACI formula α_{t+1}=α_t+γ(α-err_t) with γ=0.005. Online gradient descent on pinball loss. Theorems 4.1-4.2 for coverage bounds.

[7] [Conformal Inference for Online Prediction (Gibbs & Candès, JMLR 2024)](https://jmlr.org/papers/volume25/22-1218/22-1218.pdf) — DtACI: dynamically-tuned ACI using exponential weight experts over candidate γ values. Removes fixed step size requirement.

[8] [Conformal Prediction Under Feedback Covariate Shift (Fannjiang et al., PNAS 2022)](https://arxiv.org/pdf/2202.03613) — Weighted conformal prediction using likelihood ratios for feedback covariate shift. Finite-sample coverage guarantee under FCS.

[9] [Smooth ECE: Principled Reliability Diagrams via Kernel Smoothing (ICLR 2024)](https://proceedings.iclr.cc/paper_files/paper/2024/file/06cf4bae7ccb6ea37b968a394edc2e33-Paper-Conference.pdf) — Consistent calibration measure with automatic bandwidth. pip install relplot. Hyperparameter-free with bootstrapped CIs.

[10] [On Calibration of Modern Neural Networks (Guo et al., ICML 2017)](https://arxiv.org/pdf/1706.04599) — Foundational ECE with binning paper. Defines standard calibration metrics and temperature scaling.

[11] [CKCE: Comparing Calibration with Conditional Mean Operators (2025)](https://arxiv.org/abs/2502.11465) — CKCE more robust to covariate shift via RKHS. Less sensitive to marginal distribution changes.

[12] [Adaptive Finite-Difference Interval Estimation for Noisy Optimization (Shi et al., SIAM 2022)](https://optimization-online.org/wp-content/uploads/2021/10/8633.pdf) — Optimal step size for noisy functions: central difference h*∝ε_f^{1/3}. Bisection search for near-optimal interval.

[13] [scipy.optimize.approx_fprime — SciPy documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.approx_fprime.html) — SciPy finite difference implementation. Default step √machine_epsilon. Can compute full Jacobian since v1.9.0.

[14] [Error Amplification When Updating Deployed ML Models (Adam et al., MLHC 2022)](https://proceedings.mlr.press/v182/adam22a/adam22a.pdf) — Healthcare error amplification via treatment-corrupted labels. Simulations on MIMIC-IV. Low error rate prevents critical corruption threshold.

[15] [WhyNot: Python sandbox for decision making in dynamics](https://github.com/zykls/whynot) — Dynamical systems simulation environments for causal inference with feedback.

[16] [AI models collapse when trained on recursively generated data (Shumailov et al., Nature 2024)](https://www.nature.com/articles/s41586-024-07566-y) — Model collapse from iterative training on synthetic data. Code on Zenodo.

[17] [Improving Robustness and Calibration in Ensembles with Diversity Regularization (2022)](https://link.springer.com/chapter/10.1007/978-3-031-16788-1_3) — Diversity regularization improves calibration. Without it, ensemble members correlate under shift.

[18] [Platt Scaling and post-hoc calibration literature](https://en.wikipedia.org/wiki/Platt_scaling) — Post-hoc calibration degrades under distribution shift. Frequent recalibration with few samples causes instability.

[19] [Solution to Non-Monotonicity and Crossing in Quantile Regression](https://arxiv.org/pdf/2111.04805) — Quantile crossing solutions: isotonization, MCQRNN, constrained joint regression.

[20] [Conformal Prediction Beyond Exchangeability (Barber et al., AoS 2023)](https://www.stat.cmu.edu/~ryantibs/papers/nexcp.pdf) — Extends conformal prediction to non-exchangeable data with weighted approaches.

[21] [Mathematical Model of Hidden Feedback Loop Effect in ML Systems (2024)](https://arxiv.org/abs/2405.02726) — Formalizes hidden feedback loops as dynamical systems with convergence and divergence conditions.

[22] [relplot: Calibration measurement utilities (Apple ML)](https://github.com/apple/ml-calibration) — Python package for Smooth ECE. pip install relplot. API: rp.smECE(f,y) and rp.rel_diagram(f,y).

[23] [Bertrand et al. ICLR 2024 reproduction code](https://github.com/qb3/gen_models_dont_go_mad) — Code for iterative retraining stability experiments on CIFAR10/FFHQ with diffusion models.

[24] [MAPIE: Conformal Prediction for scikit-learn](https://github.com/scikit-learn-contrib/MAPIE) — Python conformal prediction library with split conformal, jackknife+, CQR. Scikit-learn compatible.

## Follow-up Questions

- Can the MAF framework be extended to detect when ensemble diversity collapse is imminent (i.e., before it fully manifests in calibration degradation), and could this serve as an early-warning indicator complementary to the spectral radius criterion?
- How does the relationship between Taori & Hashimoto's uniform faithfulness error δ and the MAF spectral radius behave empirically — is there a monotonic mapping between δ and ρ(J_e), or can methods be faithful yet calibration-unstable?
- What is the minimum number of retraining rounds T needed before the Jacobian estimate becomes reliable, given that the feedback system may exhibit transient behavior before reaching its asymptotic dynamics?

---
*Generated by AI Inventor Pipeline*
