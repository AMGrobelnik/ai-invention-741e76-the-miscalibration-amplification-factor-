# MAF Positioning

## Summary

Comprehensive positioning research for the MAF (Miscalibration Amplification Factor) framework paper. Covers competitive differentiation from PRC (NeurIPS 2025) and Bertrand et al. (ICLR 2024), gap verification confirming no existing work does comparative uncertainty method stability analysis under feedback loops, framing strategy for mixed results drawing on exemplar papers, venue analysis ranking TMLR > ICML 2026 > workshops, and three title/abstract framings with the Recalibration Contraction Theorem as recommended headline.

## Research Findings

## Phase 1: PRC Differentiation — PRC Does NOT Compete with MAF

Performative Risk Control (PRC) by Li et al. [1, 16] is a NeurIPS 2025 poster that provides iterative threshold calibration for a **single blackbox model** under performative distribution shift. It proves monotone convergence guarantees (Theorem 3.3) under γ-sensitivity assumptions, handling expected risk and quantile-based risk measures (β-VaR, β-CVaR) [1].

**Critical finding: PRC does NOT compare different uncertainty methods.** It uses a single framework (conformal risk control) and adjusts decision thresholds post-hoc on a fixed model — it does NOT retrain models [1]. PRC's τ parameter serves as a global safety margin, NOT a per-method stability diagnostic like MAF. You cannot use PRC to answer "which uncertainty method is most stable under feedback?"

**Differentiation is clear and strong.** PRC answers "how to make one method safe under performativity"; MAF answers "which uncertainty methods remain stable under feedback loops and why" [1]. They are complementary: PRC could use MAF's analysis to choose WHICH method to apply its calibration to. Recommended citation language: *"Unlike PRC [Li et al., 2025], which calibrates a single method's risk threshold under performative shift, our framework compares the inherent stability of different uncertainty quantification methods."*

## Phase 2: Bertrand et al. Differentiation — Parameter Stability ≠ Calibration Stability

Bertrand et al. [2] at ICLR 2024 analyze the stability of iterative retraining of **generative models** on mixed real+synthetic data. Their stability condition λ(1 + Lε/α) < 1/2 operates entirely in **parameter space** (θ ∈ Θ), measuring convergence via ‖θ_t - θ*‖ [2]. They study normalizing flows, DDPM, and diffusion models — all generative — and **do not study uncertainty estimation or calibration whatsoever** [2].

**Key novel insight for the MAF paper:** Parameter stability (Bertrand) can coexist with calibration instability (MAF > 1). A model's weights may converge while its uncertainty estimates become increasingly unreliable. This is a fundamentally important gap that MAF addresses. Bertrand's contraction maps model parameters; MAF's contraction maps calibration errors — these are different mathematical objects with potentially divergent stability properties [2].

## Phase 3: Gap Verification — CONFIRMED OPEN

Exhaustive search across arxiv, NeurIPS 2025, ICML 2025, Google Scholar, and Semantic Scholar confirms that **no existing paper performs comparative stability analysis of different uncertainty methods under feedback loops** [1, 2, 6, 7, 8, 9, 10]. Specifically:

- **"Miscalibration amplification"** does not appear as an established term anywhere
- **"Recalibration contraction"** is not used as a formal concept in any published work
- **No 2024-2025 paper** compares ensemble vs. conformal vs. calibrated probabilities vs. quantile regression under feedback loops

The closest works address adjacent problems:
- **Fannjiang et al. (2022)** [6]: Conformal under feedback covariate shift — single method, coverage guarantees, no comparative analysis
- **Gibbs & Candès (2021)** [7]: Adaptive conformal inference — online recalibration, single method, foundation for the Recalibration Contraction Theorem
- **Taori & Hashimoto (2023)** [8]: Bias amplification under feedback — identifies uniform faithfulness as stability condition, but studies bias metrics, not calibration error across methods
- **Adam et al. (2022)** [9]: Error amplification in healthcare — closest conceptual predecessor, but studies prediction error, not calibration error, and no method comparison
- **Shumailov et al. (2024)** [10]: Model collapse — generative focus, no calibration analysis

At NeurIPS 2025 and ICML 2025, the relevant accepted papers (PRC, Conformal Risk Training, Clipped SGD for Performative Prediction) are all single-method or algorithmic — none perform comparative uncertainty stability analysis [1, 16].

## Phase 4: Framing Strategy for Mixed Results

Three exemplar papers provide framing templates for mixed/negative results:

1. **Schaeffer et al. (2023)** [3] — NeurIPS Outstanding Paper: "Emergent abilities appear due to researcher's choice of metric rather than fundamental changes in model behavior." The negative finding IS the contribution. Pattern: *Conventional wisdom → Alternative explanation → Three tests → Evidence that X evaporates with Y.*

2. **RLVR Paper (NeurIPS 2025 Runner-Up)** [4, 17]: "Challenges the prevailing narrative that RLVR elicits genuinely new reasoning capabilities." Key reframe: "RL improves sampling efficiency but does not expand fundamental reasoning boundary." Uses "recalibration of narrative" language — the contribution is methodological clarity about what X actually does vs. what was assumed [4].

3. **Raghu et al. (2021)** [5] — NeurIPS: "We find striking differences between the two architectures." Comparative framework with nuanced findings. Pattern: *Question → Analytical comparison → Striking findings → Mechanistic explanation.*

**Recommended framing for MAF:** Follow the RLVR paper's "recalibration of narrative" pattern. Frame mixed results as: *"We find that uncertainty methods exhibit fundamentally different stability properties under feedback — conformal methods with recalibration provably contract calibration error, while ensemble methods can amplify it. We also identify that runtime monitoring without ground truth remains fundamentally limited, a negative result that provides practical guidance: MAF-based method selection should occur pre-deployment."* The limitation becomes a practical insight, not a failure [3, 4, 5].

## Phase 5: Venue Analysis

**Contribution profile:** Novel theory (MAF + Recalibration Contraction Theorem) + comprehensive empirics (4 methods) + negative results (runtime monitoring) + practical diagnostic tool.

**Ranked venue recommendations:**

| Rank | Venue | Fit | Deadline |
|------|-------|-----|----------|
| 1 | **TMLR** | 9/10 | Rolling |
| 2 | **ICML 2026** | 7/10 | Jan 29, 2026 |
| 3 | **NeurIPS workshop** | 8/10 | ~Jun 2026 |
| 4 | **NeurIPS 2026** | 6/10 | ~May 2026 |

**TMLR is the strongest fit** [11]: No page limit allows full development of theory + comprehensive experiments + honest limitations. Acceptance criteria ("supported claims" + "audience interest" + "even modest contributions") perfectly match the paper's profile. Rolling submission removes deadline pressure. Featured TMLR papers can be presented at ICLR [11]. AISTATS 2026 [14] and ICLR 2026 [13] deadlines have passed.

**ICML 2026** [12] is the stretch target: 8-page limit is tight but workable if the Recalibration Contraction Theorem leads. Deadline Jan 29, 2026 gives time to strengthen results.

**Overall strategy:** Submit full paper to TMLR + 4-page workshop paper to NeurIPS 2026 A2EI/BDU workshop [15] for visibility.

## Phase 6: Title and Abstract Recommendations

**Option 1 — Theorem-centric:** *"The Recalibration Contraction Theorem: Why Conformal Methods Maintain Calibration Under Feedback Loops"*
- Best for ICML/NeurIPS where a single strong theorem matters

**Option 2 — Framework-centric (RECOMMENDED):** *"Miscalibration Amplification: A Stability Framework for Uncertainty Methods Under Feedback Loops"*
- Best for TMLR where space allows full comparative framework development
- Leads with MAF as unifying concept, includes theorem as key result, honest about limitations

**Option 3 — Comparative-centric:** *"Which Uncertainty Methods Survive Feedback Loops? Stability Analysis via Calibration Error Dynamics"*
- Question-based title is engaging; best for workshops or applied venues

**Core principle:** The Recalibration Contraction Theorem should appear in EVERY version — it is the most defensible contribution. MAF as a diagnostic framework is the more memorable/citable contribution. The paper needs both.

## Phase 7: Key Related Work Positioning

The paper should differentiate from five key works with specific language [1, 2, 6, 7, 8, 9]:
- **PRC** [1]: "Unlike PRC, which calibrates a single method's threshold, our framework compares inherent stability of different methods"
- **Bertrand** [2]: "Bertrand et al. establish parameter-space contraction; our analysis reveals calibration error follows different dynamics"
- **Fannjiang** [6]: "Our Recalibration Contraction Theorem extends Fannjiang's coverage guarantees by proving the recalibration step forms a contraction"
- **Gibbs & Candès** [7]: "The adaptive recalibration mechanism is central to our contraction proof"
- **Adam** [9]: "Our MAF provides theoretical characterization of when and why error amplification occurs for different uncertainty methods"

## Confidence Assessment

- **PRC differentiation**: HIGH (95%) — full paper confirms single-method scope
- **Bertrand differentiation**: HIGH (95%) — clearly parameter space, generative only
- **Gap is open**: HIGH (90%) — extensive search found no comparative uncertainty stability paper
- **Recalibration Contraction Theorem as headline**: HIGH (90%) — most defensible contribution
- **TMLR as best venue**: MEDIUM-HIGH (80%) — best cultural fit, but ICML possible if theorem is strong

## Sources

[1] [Performative Risk Control (Li et al., NeurIPS 2025)](https://arxiv.org/abs/2505.24097) — Single-method threshold calibration under performativity. Does NOT compare uncertainty methods. NeurIPS 2025 poster.

[2] [On the Stability of Iterative Retraining of Generative Models (Bertrand et al., ICLR 2024)](https://arxiv.org/abs/2310.00429) — Parameter-space stability of generative models under self-consuming loops. No calibration analysis.

[3] [Are Emergent Abilities of Large Language Models a Mirage? (Schaeffer et al., NeurIPS 2023)](https://arxiv.org/abs/2304.15004) — NeurIPS Outstanding Paper. Exemplar for framing surprising/negative findings as contributions.

[4] [Does RL Really Incentivize Reasoning in LLMs? (NeurIPS 2025 Runner-Up)](https://arxiviq.substack.com/p/neurips-2025-does-reinforcement-learning) — Exemplar for 'recalibration of narrative' framing. Negative finding about RLVR as best paper runner-up.

[5] [Do Vision Transformers See Like CNNs? (Raghu et al., NeurIPS 2021)](https://arxiv.org/abs/2108.08810) — Template for comparative analysis framework with nuanced findings across architectures.

[6] [Conformal Prediction Under Feedback Covariate Shift (Fannjiang et al., PNAS 2022)](https://www.pnas.org/doi/10.1073/pnas.2204569119) — Single-method conformal under feedback. Coverage guarantees but no comparative analysis of methods.

[7] [Adaptive Conformal Inference Under Distribution Shift (Gibbs & Candès, NeurIPS 2021)](https://arxiv.org/abs/2106.00170) — Online recalibration for conformal prediction. Foundation for Recalibration Contraction Theorem.

[8] [Data Feedback Loops: Model-driven Amplification of Dataset Biases (Taori & Hashimoto, ICML 2023)](https://proceedings.mlr.press/v202/taori23a/taori23a.pdf) — Identifies uniform faithfulness as stability condition for bias amplification under feedback loops.

[9] [Error Amplification When Updating Deployed ML Models (Adam et al., MLHC 2022)](https://proceedings.mlr.press/v182/adam22a/adam22a.pdf) — Error amplification in healthcare under feedback. Closest conceptual predecessor to MAF.

[10] [AI Models Collapse When Trained on Recursively Generated Data (Shumailov et al., Nature 2024)](https://www.nature.com/articles/s41586-024-07566-y) — Model collapse under self-consuming loops. Generative model focus; no calibration analysis.

[11] [TMLR Submission Guidelines and Editorial Policies](https://jmlr.org/tmlr/editorial-policies.html) — Accepts papers with supported claims even if modest. Values analytical frameworks. No page limit.

[12] [ICML 2026 Call for Papers](https://icml.cc/Conferences/2026/CallForPapers) — Deadline Jan 29, 2026. 8 pages + unlimited appendix. Broad ML scope.

[13] [ICLR 2026 Call for Papers](https://iclr.cc/Conferences/2026/CallForPapers) — Deadline Sept 24, 2025 (passed). Includes uncertainty quantification in scope.

[14] [AISTATS 2026 Call for Papers](https://virtual.aistats.org/Conferences/2026/CallForPapers) — Deadline Oct 2, 2025 (passed). Statistical/theoretical focus.

[15] [NeurIPS 2024 Workshop on Bayesian Decision-making and Uncertainty](https://gp-seminar-series.github.io/neurips-2024/) — Workshop covering uncertainty quantification and decision-making. Model for MAF workshop submission.

[16] [PRC OpenReview Page (NeurIPS 2025)](https://openreview.net/forum?id=wiWNpjcYWH) — Confirms PRC as NeurIPS 2025 poster by Victor Li, Baiting Chen, Yuzhen Mao, Qi Lei, Zhun Deng.

[17] [NeurIPS 2025 Best Paper Awards Announcement](https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/) — RLVR paper as Best Paper Runner-Up. Exemplar for negative finding framing.

[18] [Data Feedback Loops (Taori & Hashimoto, arXiv)](https://arxiv.org/abs/2209.03942) — Consistent calibration as sufficient stability condition under data feedback.

## Follow-up Questions

- What specific proof technique should be used for the Recalibration Contraction Theorem — does the contraction follow from Gibbs & Candès' ACI update rule directly, or does it require a novel argument about calibration error monotonicity?
- Could the runtime MAF estimation limitation be partially addressed by using conformal p-values or other distribution-free proxies as surrogate stability indicators, avoiding the need for ground-truth labels?
- Should the paper include a head-to-head experimental comparison with PRC to demonstrate complementarity (e.g., showing that applying PRC to a conformal method selected by MAF outperforms applying PRC to an ensemble method), or would this overextend the paper's scope?

---
*Generated by AI Inventor Pipeline*
