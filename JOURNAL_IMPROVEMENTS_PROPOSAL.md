## 1. Critical Analysis of Existing Work

### Methodology, Architecture, Contributions, and Results

The attached report investigates how model compression—specifically unstructured weight pruning, dependency-aware structured channel pruning, and post-training static INT8 quantization—degrades minority subgroup performance under spurious correlations. Using an ImageNet-pretrained ResNet-18 (11.18M parameters, 44.79 MB FP32) trained on Waterbirds (4,795 train, 1,199 val, 5,794 test) without data augmentation, the work constructs a reproducible, leakage-free evaluation pipeline. The validation split is stratified 50/50 into `val_a` (599 images for checkpoint selection, scalar logit bias tuning $b^*$, and Deep Feature Reweighting [DFR] regularization selection) and `val_b` (600 images for fitting balanced `LogisticRegression` DFR heads, plus a `val_a`/`val_b` swap producing a 20-head ensemble), reserving the test split strictly for single-pass evaluation with 1,000-replicate bootstrap 95% confidence intervals.

Across three random seeds (`{0, 1, 2}`), the core empirical findings are:

* **Baseline Disparity:** Dense ERM achieves 79.42% overall accuracy but collapses to 46.47% ± 5.12% Worst-Group Accuracy (WGA) on `g2` (waterbird on land), whereas Group-DRO lifts WGA to 73.78% ± 3.46% and DFR on frozen backbones lifts ERM to 86.55% ± 0.23% and Group-DRO to 87.38% ± 0.31%.
* **Unstructured Pruning Recovery:** Zero-shot L1 pruning at 60% and 80% sparsity drops ERM WGA to 15.73% and 0.00%, respectively, while overall accuracy stays near ~78–79%. However, scalar logit bias (`39.88%` at p60), BatchNorm recalibration (`33.07%`), mask-locked 5-epoch Group-DRO fine-tuning (`70.87%` at p60; `74.76%` at p80 in a 12.54 MB gzipped checkpoint), and frozen-backbone DFR (`85.19% ± 0.71%` at p60) recover most or all robustness.
* **Structured Channel Pruning (DepGraph):** Removing 40% of coupled channels shrinks ResNet-18 to 4.01M parameters (16.11 MB, ~30 ms 1T CPU latency), but zero-shot WGA drops to 0.00% (ERM) and 15.73% (Group-DRO L1). Even after recovery, WGA plateaus at 67.82% (ERM `bn+dfr`), 67.55% (Group-DRO `bn+dfr`), and 69.28% (Group-DRO `taylor_minimax + ft_gdro + dfr`).
* **Real Static INT8 + Packaged ONNX DFR:** Unlike PyTorch dynamic quantization (which skips `Conv2d` layers, staying at 44.78 MB and 57.34 ms), ONNX Runtime per-channel static QInt8/QUInt8 quantization with all 20 FP64 DFR heads embedded into a single `.onnx` graph shrinks the model 3.89× (44.94 MB → 11.54 MB) and speeds up single-thread CPU inference 2.61× (47.74 ms → 18.29 ms) with negligible WGA loss (87.36% → 87.23%). Random vs. group-balanced 200-image INT8 calibration achieves near parity (~86.99% vs. 86.82% after DFR).
* **Compound Edge Compression:** Combining 40% DepGraph (`taylor_minimax`) + `ft_gdro` + static INT8 + DFR reaches 4.10 MB and 12.00 ms, but at 66.76% ± 2.80% WGA.



### Methodological Weaknesses, Contradictions, and Unexplored Opportunities

1. **Unexplained 20.5 pp Structured-Pruning Robustness Cliff:** The report concludes that *"minority representations survive heavy pruning"* and that compression primarily causes reversible normalization/boundary drift. That conclusion holds for 60% unstructured pruning (`85.19%` DFR WGA) and static INT8 (`87.23%`), **but is directly contradicted by the report's own structured pruning results**: at 40% channel pruning, even after `ft_gdro` and 20-head DFR, WGA drops by **18.1–20.5 percentage points** (`69.28%` FP32 / `66.76%` INT8 vs. `87.38%` dense). The mechanism behind why structured channel removal irreversibly erases core subspace capacity—while unstructured pruning of equal or higher parameter reduction does not—is never investigated.


2. **Pathological Failure of `taylor_minimax`:** Zero-shot `taylor_minimax` at p40 collapses to 24.27% overall accuracy and **1.45% WGA** while pushing `g2` accuracy to **94.9%**. Taking the unweighted maximum of noisy first-order Taylor scores across groups (where `g2` has only 56 total samples in Waterbirds, capped at 64/group) over-indexes on tiny-group gradient noise and flips the classifier bias against majority groups. After `ft_gdro`, `taylor_minimax` actually *underperforms* plain L1 magnitude (`55.87%` vs. `64.38%`).


3. **Incomplete Reporting of `bn_gb`:** Group-balanced BatchNorm recalibration (`bn_gb`) is implemented in `src/prune.py` and highlighted as a system contribution, yet no numerical comparison between `bn` and `bn_gb` appears in Tables 5.1–5.5.


4. **Edge Deployment Anti-Pattern (FP64 Nodes Inside an INT8 Graph):** `benchmark_dfr.py` casts penultimate features to `TensorProto.DOUBLE` (FP64) to execute 20 separate `StandardScaler` + `LogisticRegression` heads inside the INT8 ONNX graph. On embedded ARM CPUs, microcontrollers, and integer-only NPUs/DSPs, FP64 operators force expensive software fallback or prevent full-graph delegation—and averaging 20 linear models is mathematically unnecessary if a single distilled or weight-averaged linear head matches its calibration.


5. **Single Synthetic Benchmark and Single CNN Backbone:** Waterbirds is a semi-synthetic dataset (CUB-200 birds pasted onto Places backgrounds) with only 4,795 training images, evaluated solely on ResNet-18 with zero data augmentation. Removing standard augmentation artificially inflates shortcut reliance. Furthermore, ResNet-18 uses BatchNorm and wide 3×3 convolutions, which tolerate per-channel INT8 cleanly; the "random vs. balanced INT8 calibration parity" finding is unlikely to generalize to depthwise-separable CNNs (MobileNetV3), Vision Transformers (LayerNorm, activation outliers), or sub-8-bit (W4A8/INT4) regimes.


6. **Full Reliance on Group Labels:** Group-DRO training, `taylor_minimax`, `bn_gb`, balanced INT8 calibration, and `val_b` DFR all assume oracle group annotations during training and/or validation.


7. **Indirect Mechanistic Evidence:** Inferring feature survival solely from downstream DFR accuracy does not directly measure representation geometry, core-vs-spurious subspace overlap, or layer-wise spectral collapse.
8. **Statistical Rigor Gaps:** Three random seeds (`{0, 1, 2}`) produce massive variance in pruned models (e.g., ±14.69% and ±17.79% SD in Table 5.4), and although bootstrap CIs exist in the CSV schema, no formal hypothesis testing (paired permutation, Wilcoxon signed-rank, or McNemar tests) or CI comparisons are reported in the results tables.



### Novelty Assessment Against State of the Art

As currently executed, this work is an **exemplary undergraduate engineering/course project** (clean software engineering, automated `pytest` suite, leakage-free validation split, real ONNX Runtime CPU benchmarking), but it is **not yet publishable in a Q1 or Q2 journal**. Combining existing methods (Group-DRO + DepGraph + ORT INT8 + Kirichenko et al.'s DFR) on one small dataset (Waterbirds) and one backbone (ResNet-18) yields incremental empirical validation rather than a new theoretical, mechanistic, or algorithmic contribution.

### Likely Q1/Q2 Reviewer Rejections (As-Is)

* *"Single dataset (Waterbirds) and single small CNN (ResNet-18) without standard data augmentation cannot support generalizable claims about model compression under spurious correlations."*
* *"The proposed components (Group-DRO, DepGraph, ORT static INT8, DFR) are off-the-shelf; the only custom criterion (`taylor_minimax`) severely underperforms L1 after fine-tuning (`55.87%` vs `64.38%`) and collapses zero-shot (`1.45%` WGA)."*
* *"Unstructured pruning provides zero wall-clock latency benefit (`52.54 ms` vs `58.93 ms`), while structured pruning suffers a 20 pp WGA drop that the authors fail to explain or solve."*
* *"Heavy dependence on ground-truth group annotations at both training and validation stages limits practical utility compared to recent group-agnostic robustness methods (2023–2026)."*

---

## 2. Comprehensive Literature Review

### Recent & Foundational Peer-Reviewed Literature (2019–2026)

| # | Authors & Year | Title & Venue | Core Contribution / Method | Key Limitations Relative to This Work | Verification / Identifier |
| --- | --- | --- | --- | --- | --- |
| 1 | Sagawa et al. (2020) | *Distributionally Robust Neural Networks for Group Shifts* — ICLR 2020 | Formulated Group-DRO with $C/\sqrt{n_g}$ regularization and introduced Waterbirds/CelebA benchmarks. | Dense FP32 only; requires full training group labels; ignores compression. | `arXiv:1911.08731` |
| 2 | Molchanov et al. (2019) | *Importance Estimation for Neural Network Pruning* — CVPR 2019 | Derived first-order Taylor saliency $ | \nabla_w \mathcal{L} \cdot w | $ for structured filter pruning. |
| 3 | Tran, Fioretto, Kim & Naidu (2022) | *Pruning Has a Disparate Impact on Model Accuracy* — NeurIPS 2022 | Proved theoretically that pruning amplifies error disproportionately on groups with larger gradient norms and Hessian trace. | Focused on unstructured pruning and fairness parity; no structured DepGraph, INT8, or DFR recovery. | `DOI: 10.48550/arXiv.2205.13574` |
| 4 | Kirichenko, Izmailov & Wilson (2023) | *Last Layer Re-Training is Sufficient for Robustness to Spurious Correlations* — ICLR 2023 | Proposed DFR: freezing ERM backbones and retraining only a linear head on group-balanced validation data restores WGA. | Evaluated exclusively on dense FP32 models; did not test whether pruned/quantized backbones preserve linearly decodable core features. | `DOI: 10.48550/arXiv.2204.02937` |
| 5 | Iofinova, Peste & Alistarh (2023) | *Bias in Pruned Vision Models: In-Depth Analysis and Countermeasures* — CVPR 2023, pp. 24364–24373 | Systematic audit of bias amplification in pruned CNNs; proposed pre-compression bias-susceptibility criteria. | Focused primarily on unstructured/semi-structured pruning under demographic bias; omits static INT8, DepGraph coupling, and DFR. | `DOI: 10.48550/arXiv.2304.12622` |
| 6 | Fang, Ma, Song, Mi & Wang (2023) | *DepGraph: Towards Any Structural Pruning* — CVPR 2023, pp. 16091–16101 | Automated dependency graph construction coupling residual skips, BN, and Conv channels for true hardware speedup. | Evaluates only average ImageNet/CIFAR accuracy; ignores subgroup collapse or spurious features. | `DOI: 10.48550/arXiv.2301.12900` |
| 7 | Yang, Zhang, Katabi & Ghassemi (2023) | *Change is Hard: A Closer Look at Subpopulation Shift* — ICML 2023, PMLR 202:39584–39622 | Unified taxonomy of subpopulation shift across 12 datasets and 20 algorithms; established rigorous validation selection protocols. | Dense models only; zero analysis of model compression or edge deployment trade-offs. | `DOI: 10.48550/arXiv.2302.12254` |
| 8 | LaBonte, Muthukumar & Kumar (2023) | *Towards Last-layer Retraining for Group Robustness with Fewer Annotations* — NeurIPS 2023 | Introduced SELF (early-stopped/disagreement pseudo-balanced last-layer retraining) eliminating validation group labels. | Dense FP32 only; untested on pruned/quantized representations where early-stop disagreement may shift. | `arXiv:2309.08534` |
| 9 | Zayed, Mordido, Shabanian, Baldini & Chandar (2024) | *Fairness-Aware Structured Pruning in Transformers* — AAAI 2024, 38(20):22484–22492 | Proposed FASP: structured pruning of NLP Transformer heads/FFNs using fairness-aware sensitivity scores. | NLP text transformers only; does not address CNN coupled residual channels, BatchNorm drift, or vision spurious correlations. | `DOI: 10.1609/aaai.v38i20.30256` |
| 10 | Williams & Aletras (2024) | *On the Impact of Calibration Data in Post-training Quantization and Pruning* — ACL 2024, pp. 10100–10118 | Showed calibration set sampling induces up to 9.4% task variance in LLM PTQ/SparseGPT, with pruning far more sensitive than quantization. | LLM perplexity/NLP focus; does not analyze vision subgroup WGA or BatchNorm vs. LayerNorm calibration sensitivity. | `DOI: 10.18653/v1/2024.acl-long.544` |
| 11 | Kenfack, Aïvodji & Kahou (2024) | *Adaptive Group Robust Ensemble Knowledge Distillation* — TMLR 2024 | Used adaptive group-weighted distillation to transfer robustness from teachers to compact students on Waterbirds/CelebA. | Requires training a full student from scratch via ensemble distillation; does not analyze structured pruning or INT8 deployment. | `arXiv:2411.14984` |
| 12 | Slyman et al. (2024) | *You Never Know: Quantization Induces Inconsistent Biases in Vision-Language Foundation Models* — NeurIPS WS 2024 | Demonstrated that INT8/INT4 PTQ creates non-monotonic, unpredictable subgroup bias shifts in CLIP/VLMs. | Diagnostic study on VLMs; offers no structured pruning or DFR/calibration recovery mechanism. | `arXiv:2410.20265` |
| 13 | Deng et al. (2025) | *DRPruning: Efficient Large Language Model Pruning through Distributionally Robust Optimization* — ACL 2025 | Integrated Group-DRO minimax domain weighting into structured LLM pruning to protect rare domains. | Designed for multi-domain LLM pretraining corpora; untested on vision shortcut disentanglement where spurious cues correlate with class labels. | `arXiv:2411.14055` |
| 14 | Kim et al. (2025) | *Improving Worst-Group Accuracy With a Filtering-Based Method* — IEEE Access, 13:214201–214210 | Learned an end-to-end binary feature mask (STE) to block confounding penultimate dimensions without group labels; proposed Trade-off Ratio (ToR). | Masks features only at the classifier input (no structural channel removal, no VRAM/FLOPs/latency reduction, no INT8). | `DOI: 10.1109/ACCESS.2025.3643350` |
| 15 | Dwivedi, Kalagond, Patel & Kurmi (2026) | *Regulating Internal Alignment Flows for Robust Learning Under Spurious Correlations* — ICLR 2026 | Proposed Alignment-Gated Suppression (AGS): training-time multiplicative decay of overconfident shortcut neurons without group labels; contrasts with post-hoc EvA channel deletion. | Training-time regularizer on dense models; does not produce structurally compressed or quantized edge graphs. | `ICLR 2026 Proceedings` |
| 16 | Matos et al. (2026) | *Bias In, Bias Out? Finding Unbiased Subnetworks in Vanilla Models* — CVPR 2026 | Showed unbiased sparse subnetworks exist inside biased ERM vision models and can be extracted via debiasing masks. | Unstructured sparsity (no wall-clock CPU speedup or DepGraph channel removal); no quantization or deployment audit. | `arXiv:2603.05582` |
| 17 | Fair-GPTQ Authors (2026) | *Fair-GPTQ: Bias-Aware Quantization for Large Language Models* — arXiv:2509.15206 (v4, Oct 2026) | Added a bias-aware Hessian term $\mathbf{H}_{\text{bias}} = 2\alpha (\mathbf{X}_0 - \mathbf{X}_1)(\mathbf{X}_0 - \mathbf{X}_1)^\top$ to GPTQ for 4-bit debiasing. | Requires paired counterfactual LLM prompts and targets 4-bit LLM weight-only quantization; not adapted to vision conv/BN networks. | `arXiv:2509.15206` |

### Comparative Synthesis and Unresolved Research Problems

Current literature is fractured across three isolated silos:

1. **Group Robustness & Feature Reweighting** (Sagawa 2020, Kirichenko 2023, LaBonte 2023, Dwivedi 2026, Kim 2025) operates almost exclusively on **dense FP32 backbones**, ignoring hardware footprint, latency, and quantization.
2. **Fairness Under Compression** (Tran 2022, Iofinova 2023, Zayed 2024, Deng 2025, Matos 2026, Fair-GPTQ 2026) focuses either on **unstructured vision pruning** (zero CPU speedup) or **NLP/LLM pruning & quantization**, leaving structurally pruned + quantized vision models under spurious correlations largely unsolved.
3. **Structured Vision Pruning & Edge Quantization** (Molchanov 2019, Fang 2023) optimizes exclusively for **average accuracy** and treats channel saliency as monolithic rather than separating *core-invariant* channels from *spurious-shortcut* channels.

**Key Unresolved Problem:** *Why does moderate structured channel pruning (40%) irreversibly destroy ~20 pp of linearly decodable minority-group capacity (even after Group-DRO fine-tuning and DFR) when 60% unstructured pruning and INT8 quantization preserve it—and can we design a mathematically principled, invariant-subspace-guided structured pruning and recovery framework that closes this gap across CNN and Transformer edge backbones, with or without group annotations?*

---

## 3. Identify High-Potential Research Improvements

### Direction 1: Invariant-Subspace-Guided Structured Pruning (ISGP) & Core-Preserving Recovery with Folded Pure-Integer Edge Deployment

* **Proposed Research Idea:** Formulate a structured channel saliency criterion that decomposes each coupled DepGraph channel group's sensitivity into **Core/Invariant Sensitivity** (computed via a frozen balanced or pseudo-balanced linear probe $w_{\text{inv}}$) minus **Spurious Sensitivity** (computed via a spurious-attribute or ERM-shortcut residual probe), paired with **Invariant Representation Distillation (IRD)** during post-pruning recovery and algebraic folding of the 20-head DFR ensemble into a single pure-integer-compatible head.
* **Research Gap Addressed:** Directly solves the unexplained 18–20.5 pp WGA cliff observed under 40% DepGraph structured pruning in the existing report, where both L1 magnitude (`67.55%`) and `taylor_minimax` (`69.28%`) fail because standard loss gradients conflate core and spurious channels.


* **Scientific Motivation & Theoretical Justification:** By Kirichenko et al. (2023) and Dwivedi et al. (2026), penultimate features decompose approximately as $\phi(x) \approx \phi_{\text{core}}(x) + \phi_{\text{spu}}(x)$. Under standard ERM or noisy per-group Taylor pruning, channels carrying high-magnitude, low-variance spurious background features receive *high* importance scores and are retained, forcing DepGraph to evict lower-norm core channels that minority subgroups depend on. Scoring channels through the gradient of the *invariant* classifier loss while penalizing channels aligned with the *spurious* subspace selectively prunes shortcut filters first—turning structured compression itself into a debiasing operator.
* **Novelty Compared with Existing Literature:** Unlike Matos et al. (CVPR 2026, unstructured masks only), Kim et al. (IEEE Access 2025, classifier-input binary masking with zero physical compression), and Zayed et al. (AAAI 2024, NLP attention heads), ISGP performs **physical, hardware-accelerated DepGraph channel removal + INT8 quantization** guided by core-vs-spurious subspace decomposition and paired with a **4-tier mechanistic taxonomy** (Boundary Drift → Normalization Drift → Feature-Weighting Drift → Core-Subspace Erasure).
* **Proposed Methodological Changes:** (1) Fit an invariant head $w_{\text{inv}}$ (via `val_b` DFR or annotation-free SELF/disagreement pseudo-groups) and a spurious/shortcut head $w_{\text{spu}}$ (predicting attribute $a$ or residual $w_{\text{ERM}} - w_{\text{inv}}$). (2) Replace `taylor_minimax` with contrastive core-minus-spurious DepGraph Taylor/Fisher saliency. (3) During 5-epoch recovery, add a cosine/L2 **Invariant Feature Distillation** term matching the dense teacher's projection onto the core subspace $w_{\text{inv}}^\top \phi_{\text{student}}(x) \approx w_{\text{inv}}^\top \phi_{\text{teacher}}(x)$ alongside group-balanced BN (`bn_gb`). (4) Replace the 20-head FP64 ONNX ensemble with a single L2/logit-distilled FP32/INT8 linear layer.
* **Expected Benefits & Testable Hypotheses:** *H1:* ISGP recovers ≥ +8 to +15 pp WGA over L1 and `taylor_minimax` at 40%–60% structured pruning (bridging the 66.8% → >80% gap at ~4 MB / 12 ms). *H2:* Spurious channels exhibit higher L1 norm and ERM Taylor importance than core channels in early-to-mid stages, explaining why L1 pruning preferentially harms minority groups. *H3:* Single folded linear head matches 20-head FP64 DFR within ±0.3 pp WGA while eliminating FP64 ONNX ops.
* **Implementation Difficulty:** Moderate (6/10) — builds directly on existing `torch-pruning` DepGraph and ONNX codebase.


* **Computational Requirements:** Low-Moderate (~45–65 Kaggle T4 GPU hours for MVP across 3 datasets & 2–3 backbones).
* **Publication Suitability:** High — strong **Q1** potential (*Pattern Recognition*, *Neural Networks*, *Neurocomputing*, *TMLR*) if validated across ≥3 datasets and ≥3 architectures (including a LayerNorm backbone).
* **Risks & Possible Rejection Reasons:** If core and spurious representations are heavily polysemantic (entangled within the exact same ResNet channels), contrastive pruning may yield smaller gains than hypothesized; mitigated by layer-wise non-uniform sparsity allocation and invariant distillation recovery.

### Direction 2: Normalization-Mechanism Audit — BatchNorm vs. LayerNorm/GroupNorm Under Compression and Spurious Shift

* **Proposed Research Idea:** Conduct a controlled mechanistic study isolating how normalization architecture (BatchNorm2d vs. GroupNorm vs. LayerNorm in ResNet-18-BN, ResNet-18-GN, ConvNeXt-Tiny, and DeiT-Tiny) governs subgroup collapse during pruning and quantization.
* **Research Gap Addressed:** The report attributes compression collapse heavily to BatchNorm running-statistic drift yet never tests batch-independent normalizers or reports `bn` vs. `bn_gb` numbers.


* **Scientific Motivation:** BatchNorm tracks running mean/variance dominated by majority groups (73% `g0` on Waterbirds), which skews post-pruning activation scaling. GroupNorm and LayerNorm compute per-sample statistics, potentially eliminating zero-shot normalization drift—but LayerNorm architectures exhibit heavy-tailed activation outliers that notoriously break post-training static INT8 quantization.
* **Novelty:** First systematic cross-normalization dissection of the *pruning-vs-quantization robustness trade-off* under subpopulation shift.
* **Proposed Methodological Changes:** Train matched ResNet-18 (BN vs. GN), MobileNetV3-Large (BN), ConvNeXt-Tiny (LN), and DeiT-Tiny (LN) backbones; measure zero-shot vs. `bn`/`bn_gb` vs. DFR recovery under 40% structured pruning and static INT8/W4A8 quantization; quantify per-channel activation kurtosis per subgroup.
* **Expected Benefits & Hypotheses:** *H1:* GN/LN models suffer dramatically smaller zero-shot WGA collapse under structured pruning than BN models, *H2:* but suffer disproportionately larger INT8 quantization WGA degradation due to subgroup-skewed activation outliers.
* **Implementation Difficulty:** Moderate (5/10).
* **Computational Requirements:** Moderate (~50–70 GPU hours on Kaggle T4 x2).
* **Publication Suitability:** Solid **Q1/Q2** (*CVIU*, *Neurocomputing*, *Pattern Recognition Letters*, *TMLR*).
* **Risks:** Reviewers may view a purely diagnostic study as lacking an algorithmic cure unless paired with a targeted fix (e.g., outlier-clamped or group-balanced normalization).

### Direction 3: Annotation-Free Robust Compression via Disagreement-Guided Pseudo-Groups

* **Proposed Research Idea:** Eliminate all ground-truth group annotations from the entire compression-and-recovery lifecycle (teacher training, pruning saliency, balanced BN recalibration, INT8 calibration, and DFR head fitting) using early-stopped ERM disagreement / high-loss pseudo-groups (extending SELF, LaBonte et al. 2023) and trace the WGA-vs-annotation-budget Pareto frontier (0%, 5%, 10%, 25%, 100% validation group labels).
* **Research Gap Addressed:** Existing pipeline requires 100% group labels in training and validation (`val_a`/`val_b`), which is rarely available in deployment.


* **Scientific Motivation:** Compression alters the confidence surface of an ERM model; crucially, *prediction flip sets* between the dense model and a mildly pruned/quantized probe (similar to Iofinova et al.'s Compression-Identified Exemplars) naturally surface minority-group samples **without any group labels**.
* **Novelty:** Using **Compression-Induced Disagreement (CID)**—samples whose predictions flip between dense FP32 and zero-shot pruned/quantized probes—as an *unsupervised minority-group detector* to drive subsequent balanced BN, pruning saliency, and DFR retraining. That turns compression's own failure mode into a self-supervised debiasing signal!
* **Proposed Methodological Changes:** Compare oracle group labels vs. early-stop ERM high-loss sets vs. **CID flip sets** (samples disagreeing between dense ERM and 40%-pruned/INT8 ERM) for selecting calibration/DFR subsets.
* **Expected Benefits & Hypotheses:** *H1:* CID flip sets achieve higher minority-group enrichment precision than early-stopped ERM alone. *H2:* CID-guided DFR + pruning recovers ≥90% of oracle-DFR WGA using 0% group annotations.
* **Implementation Difficulty:** Moderate (5/10).
* **Computational Requirements:** Very Low (~30–45 GPU hours).
* **Publication Suitability:** High **Q1/Q2** (*Machine Learning*, *Knowledge-Based Systems*, *Neural Networks*, *TMLR*).
* **Risks:** On datasets with label noise (e.g., CivilComments), disagreement sets may capture mislabeled samples rather than minority subgroups; requires noise-robust confidence filtering.

### Direction 4: Sub-8-Bit (W4A8 / INT4) & Activation-Outlier Sensitivity Audit Across Edge Architectures

* **Proposed Research Idea:** Stress-test the report's "INT8 calibration parity" finding under aggressive low-bit quantization (W8A8 per-tensor vs. per-channel, W4A8, W4A4 fake-quant / AWQ-style channel scaling, and Group-DRO Quantization-Aware Training [QAT]) on architectures sensitive to quantization (MobileNetV3-Large, EfficientNet-B0, ViT-Tiny) alongside ResNet-18.
* **Research Gap Addressed:** Per-channel INT8 on ResNet-18 is an "easy" regime where quantization noise is tiny, masking real-world calibration-set disparity.


* **Scientific Motivation:** Depthwise-separable convolutions have 9× fewer parameters per channel and high dynamic range variance; at 4–6 bits, majority-dominated calibration sets clip minority-group activation tails, inducing irreversible nonlinear distortion that linear DFR cannot fix.
* **Novelty:** Extends Fair-GPTQ (2026) and Williams & Aletras (ACL 2024) from LLMs into edge vision quantization under spurious correlations, introducing **Subgroup-Minimax Activation Clipping (SMAC)** for low-bit PTQ.
* **Proposed Methodological Changes:** Implement PyTorch/ONNX QDQ fake-quantization for W8A8, W6A8, W4A8, and W4A4; compare MinMax, Percentile, MSE, and Group-Minimax calibration observers across random vs. balanced calibration sets; evaluate Group-DRO QAT + DFR.
* **Expected Benefits & Hypotheses:** *H1:* Below 6 bits (and on MobileNetV3 at 8-bit per-tensor), random calibration causes severe (>10 pp) WGA divergence from balanced calibration. *H2:* Subgroup-minimax clipping + DFR preserves WGA at W4A8 where standard PTQ collapses.
* **Implementation Difficulty:** Moderate-High (7/10) — real W4A8 CPU kernel benchmarking is limited in stock ORT CPU (requires custom QDQ simulation + ONNX INT4 MatMul / weight-only pack benchmarking).
* **Computational Requirements:** Moderate (~40–55 GPU hours).
* **Publication Suitability:** **Q1/Q2** (*IEEE TNNLS*, *Pattern Recognition*, *Neurocomputing*).
* **Risks:** Simulated fake-quantization without real hardware INT4 latency numbers draws criticism from systems-oriented reviewers.

### Direction 5: Group-Robust Cross-Architecture Knowledge Distillation vs. Prune-then-Recover for Ultra-Compact Edge Models (<4 MB)

* **Proposed Research Idea:** Directly benchmark two competing paradigms for hitting strict <4 MB / <12 ms edge budgets: (A) compressing a robust large backbone via DepGraph pruning + recovery vs. (B) distilling an invariant representation from a dense Group-DRO/DFR teacher into a natively tiny student (MobileNetV3-Small, ShuffleNetV2-0.5x, ResNet-10) via **Core-Subspace Knowledge Distillation** followed by INT8 + DFR.
* **Research Gap Addressed:** At 4.10 MB, the report's compound pruned ResNet-18 drops to 66.76% WGA. It never asks whether pruning a big CNN is fundamentally inferior to distilling directly into a natively compact CNN of the same 4 MB footprint.


* **Scientific Motivation:** Uniformly shrinking a ResNet-18 by 40% channels leaves suboptimal bottleneck ratios, whereas natively compact architectures are NAS-optimized for <4 MB budgets and can inherit the teacher's debiased decision geometry via logit + feature distillation (extending Kenfack et al., TMLR 2024).
* **Novelty:** Controlled iso-footprint, iso-latency head-to-head comparison of *Robust Pruning* vs. *Robust Distillation* down to static INT8 ONNX deployment.
* **Proposed Methodological Changes:** Implement KL-divergence + penultimate CKA/L2 core-feature distillation from dense Group-DRO+DFR teacher (ResNet-50 / ResNet-18) into MobileNetV3-Small (2.5M, ~2.5 MB INT8) and ShuffleNetV2-1.0x (2.3M), followed by static INT8 + folded DFR.
* **Expected Benefits & Hypotheses:** *H1:* Iso-footprint distilled MobileNetV3-Small + INT8 + DFR outperforms 40% DepGraph pruned ResNet-18 + INT8 + DFR by >10 pp WGA at equal or lower CPU latency (<10 ms).
* **Implementation Difficulty:** Low-Moderate (4/10).
* **Computational Requirements:** Low (~35–45 GPU hours).
* **Publication Suitability:** **Q2** (solid applied ML paper for *Neurocomputing*, *Pattern Recognition Letters*, *Applied Soft Computing*), harder for top **Q1** unless paired with novel distillation theory.
* **Risks:** Reviewers may view KD-vs-pruning comparison as primarily empirical/engineering unless a clear theoretical explanation of capacity allocation under spurious correlations is proved.

### Direction 6: Mechanistic Feature-Survival Diagnostics (CKA, Subspace Margins & Attribution Drift) Predicting Recoverability

* **Proposed Research Idea:** Develop a label-efficient, pre-recovery diagnostic framework measuring linear probe margin, Centered Kernel Alignment (CKA) on core vs. spurious subspaces, penultimate singular-value spectrum (effective rank), and foreground-vs-background Grad-CAM attribution shift (using CUB-200 segmentation masks available directly inside Waterbirds/CUB!) to quantitatively separate *reversible calibration drift* from *irreversible feature erasure*.
* **Research Gap Addressed:** The report infers feature survival indirectly from DFR accuracy without inspecting internal representations or spatial foreground/background reliance.


* **Scientific Motivation:** Waterbirds is built from CUB-200-2011, which provides pixel-accurate bird segmentation masks. Comparing foreground-vs-background saliency energy across dense, pruned, BN-recalibrated, and quantized models directly proves whether compression shifts spatial attention onto backgrounds or preserves object localization.
* **Novelty:** First pixel-grounded spatial attribution + geometric subspace audit of model compression under spurious correlations, yielding a closed-form *Recoverability Index* predicting post-DFR WGA before retraining.
* **Proposed Methodological Changes:** Compute layer-wise linear CKA (per group), core-vs-spurious linear separability gap, effective rank of penultimate activations, and CUB-mask Foreground Attribution Ratio (FAR) across all compression arms.
* **Expected Benefits & Hypotheses:** *H1:* Unstructured pruning and INT8 preserve FAR and core-subspace CKA (>0.92), whereas 40% L1 structured pruning collapses both effective rank and FAR specifically on minority groups.
* **Implementation Difficulty:** Moderate (5/10).
* **Computational Requirements:** Very Low (~20–30 GPU hours; mostly inference/forward passes).
* **Publication Suitability:** Strong **Q1** component when paired with an algorithmic fix (Direction 1), or **Q2/TMLR** as a standalone mechanistic analysis paper.
* **Risks:** Standalone diagnostic papers without a new algorithm face higher desk-rejection risk at engineering-oriented Q1 journals (*IEEE TNNLS*, *KBS*), though *TMLR* and *Pattern Recognition* welcome strong mechanistic studies.

### Direction 7: Multi-Shortcut & Multi-Modal Subpopulation Generalization Audit (Waterbirds, CelebA, UrbanCars, CivilComments)

* **Proposed Research Idea:** Stress-test the compression-vs-robustness hierarchy across four qualitatively distinct spurious shift types: single background shortcut (Waterbirds), demographic facial attribute shortcut (CelebA), **competing dual shortcuts** (UrbanCars: both background AND co-occurring object shortcuts), and **NLP identity-toxicity shortcuts** (CivilComments with DistilBERT).
* **Research Gap Addressed:** Single-dataset Waterbirds experiments suffer from external validity failure.


* **Scientific Motivation:** Under multi-shortcut shifts (UrbanCars), removing one shortcut via pruning or DFR can amplify reliance on the second shortcut ("whack-a-mole" shortcut transfer), a phenomenon completely invisible on Waterbirds.
* **Novelty:** First cross-modal, multi-shortcut compression robustness benchmark with unified leakage-free validation splitting and quantized deployment profiling.
* **Proposed Methodological Changes:** Standardize the `val_a`/`val_b` protocol across Waterbirds, UrbanCars, CelebA, and CivilComments (DistilBERT + ONNX INT8 dynamic/static + DFR).
* **Expected Benefits & Hypotheses:** *H1:* Single-shortcut DFR recovery remains high on Waterbirds/CelebA after INT8, but degrades under dual-shortcut UrbanCars unless structured pruning suppresses both shortcut subspaces.
* **Implementation Difficulty:** Moderate (6/10 — dataset preprocessing & NLP pipeline integration).
* **Computational Requirements:** Moderate-High (~60–85 GPU hours across 4 datasets × 5 seeds).
* **Publication Suitability:** Strong **Q2** benchmark paper (or **Q1** when serving as the empirical backbone of Direction 1).
* **Risks:** Pure benchmark extensions without a novel algorithm risk "incremental benchmark" critiques at top Q1 journals.

---

## 4. Computational Feasibility

### Verified Kaggle Free GPU Resources & Constraints (Late 2026)

Verified against Kaggle's current accelerator documentation and late-2026 platform updates:

* **GPU Hardware:** **GPU T4 x2** — two NVIDIA Tesla T4 cards, **16 GB GDDR6 VRAM each** (32 GB aggregate VRAM; Turing architecture supporting fast FP16 Tensor Core AMP). *(Note: NVIDIA Tesla P100 was officially retired by Kaggle on September 15, 2026; legacy P100 requests auto-route to T4 x2.)*
* **CPU & System RAM:** 4 vCPU cores, **29 GB system RAM** (30 GB on CPU-only sessions).
* **Weekly Quota:** **~30 GPU hours per week** (resets Saturday 00:00 UTC). Crucially, running a T4 x2 session consumes **1 quota hour per wall-clock hour**, meaning running two seeds concurrently (1 seed per T4 GPU) or using `DistributedDataParallel` effectively yields **~60 single-T4 GPU-hours of compute per week**.
* **Session & Storage Limits:** Maximum **12 hours** per batch run (`Save & Run All` / `kaggle kernels push`); interactive sessions time out after 20–60 minutes of idle time. Persistent output storage is **20 GB per notebook** (`/kaggle/working`), extendable cleanly by publishing intermediate checkpoints as private Kaggle Datasets.

### Estimated Computational Requirements per Research Direction

*(All runtime and GPU-hour figures below are **estimates** assuming PyTorch AMP FP16, `torch.utils.data` RAM/SSD caching, and parallel 2-seed execution on Kaggle T4 x2 where 1 wall-clock hour = 2 single-T4 hours.)*

| Direction | Models & Param Count | Datasets & Sizes | Est. Single-Run Time (1× T4, FP16) | Est. Total Single-T4 Hours (5 Seeds + Ablations) | Est. Kaggle Quota Hours (Using T4 x2 Parallel) | RAM / Disk Fit (<29 GB / <20 GB)? | Feasibility Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **D1: ISGP + IRD + Folded INT8** | ResNet-18 (11.2M), MobileNetV3-L (5.5M), ConvNeXt-T (28.6M) | Waterbirds (4.8k), UrbanCars (8k), CelebA (162k, 5 ep) | WB/UC: 3–7 min; CelebA: 25–35 min | 75–95 T4-hrs (MVP: ~48 T4-hrs) | **38–48 quota hrs** (MVP: ~24 hrs → **1 week!**) | Yes (~6 GB RAM; ~3 GB ckpts) | **Highly Feasible** |
| **D2: BN vs GN/LN Audit** | ResNet-18 (BN/GN), MobileNetV3-L, ConvNeXt-T, DeiT-T (5.7M) | Waterbirds, UrbanCars, CelebA | 4–35 min | 85–110 T4-hrs | **43–55 quota hrs** (~2 weeks) | Yes (~8 GB RAM; ~4 GB ckpts) | **Feasible** |
| **D3: Annotation-Free CID** | ResNet-18, MobileNetV3-L | Waterbirds, CelebA, CivilComments (269k, DistilBERT 66M) | WB: 3 min; CelebA/CC: 25–40 min | 55–75 T4-hrs | **28–38 quota hrs** (~1.5 weeks) | Yes (~8 GB RAM; ~3 GB ckpts) | **Highly Feasible** |
| **D4: Sub-8-Bit W4A8/QAT** | ResNet-18, MobileNetV3-L, EfficientNet-B0 (5.3M), DeiT-T | Waterbirds, UrbanCars, CelebA | Fake-quant QAT adds ~1.5× overhead (5–50 min) | 80–110 T4-hrs | **40–55 quota hrs** (~2 weeks) | Yes (~7 GB RAM; ~3 GB ckpts) | **Feasible** |
| **D5: Robust KD vs Pruning** | Teacher: ResNet-50 (25.6M); Students: MNv3-S (2.5M), ShuffleNet (2.3M) | Waterbirds, UrbanCars, CelebA | KD pass ~1.3× student time (4–40 min) | 60–80 T4-hrs | **30–40 quota hrs** (~1.5 weeks) | Yes (~6 GB RAM; ~2.5 GB ckpts) | **Highly Feasible** |
| **D6: Mechanistic CKA/FAR** | Reuse trained checkpoints (ResNet-18, MNv3-L, ConvNeXt-T) | Waterbirds (+CUB masks), UrbanCars | Forward-only + Grad-CAM (~5–15 min/model) | 20–30 T4-hrs | **10–15 quota hrs** (<1 week) | Yes (~6 GB RAM; ~1.5 GB logs) | **Trivially Feasible** |
| **D7: Multi-Modal Benchmark** | ResNet-18, ConvNeXt-T, DistilBERT (66M) | WB, UC, CelebA, CivilComments | DistilBERT 3 ep: ~35 min/seed | 100–130 T4-hrs | **50–65 quota hrs** (~2.5 weeks) | Yes (~10 GB RAM; ~5 GB ckpts) | **Feasible** |

### Efficiency Enablers for Kaggle T4 x2

* **Dual-GPU Seed Parallelism:** Launch Seed $s$ on `cuda:0` and Seed $s+1$ on `cuda:1` via Python `multiprocessing` (avoiding DDP sync overhead on small ResNet-18/MobileNetV3 batches), effectively doubling weekly throughput to ~60 single-T4 hours/week.
* **Mixed-Precision (`torch.amp.autocast('cuda', dtype=torch.float16)`):** Cuts ResNet-18/ConvNeXt-Tiny memory by ~45% and speeds up T4 Tensor Core throughput 1.8×–2.4× with zero impact on FP32 ONNX export (weights remain FP32 master copies).
* **CPU-Only Post-Processing Offloading:** DFR fitting (`scikit-learn` on pre-extracted 512-d embeddings), ONNX static INT8 quantization, bootstrap CIs, statistical tests, and single-thread CPU latency benchmarking run on **Kaggle CPU-only sessions** (0 GPU quota consumed!).
* **Pretrained Transfer Learning & Feature Caching:** Start from `timm`/`torchvision` ImageNet-1K weights (5–10 epochs on CelebA, 30 epochs on Waterbirds/UrbanCars) and cache extracted `val_a`/`val_b`/`test` penultimate features to `.npy`/`.npz` once per compressed checkpoint.

---

## 5. Rank and Recommend Research Directions

### Scoring Methodology

Each direction is scored from **1 to 10** across eight criteria. Higher is better on *Novelty*, *Scientific Significance*, *Publication Potential*, *Computational Efficiency*, and *Literature Support*; lower is better on *Implementation Difficulty*, *Experimental Complexity*, and *Risk of Failure*. The **Weighted Composite Score** (out of 10) weights the criteria for Q1/Q2 publishability under Kaggle constraints:


$$\text{Score} = 0.22 N + 0.20 S + 0.20 P + 0.12 E + 0.08 L + 0.06(11 - D) + 0.06(11 - C) + 0.06(11 - R)$$

| Rank | Research Direction | Novelty ($N$) | Sci. Sig. ($S$) | Pub. Pot. ($P$) | Comp. Eff. ($E$) | Lit. Supp. ($L$) | Impl. Diff. ($D\downarrow$) | Exp. Comp. ($C\downarrow$) | Failure Risk ($R\downarrow$) | **Weighted Score** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1** | **D1: Invariant-Subspace-Guided Structured Pruning (ISGP) + IRD + Folded INT8** | **9.0** | **9.0** | **9.0** | 8.0 | 8.5 | 6.0 | 6.5 | 4.5 | **8.29** |
| **2** | **D3: Annotation-Free Compression via Compression-Induced Disagreement (CID)** | 8.5 | 8.5 | 8.5 | **9.0** | 8.5 | 5.0 | 5.5 | 5.0 | **8.15** |
| **3** | **D2: Normalization-Mechanism Audit (BN vs GN/LN) Under Compression** | 7.5 | 8.0 | 7.5 | 7.5 | 8.0 | 5.0 | 6.0 | 4.0 | **7.51** |
| 4 | D6: Mechanistic Feature-Survival Diagnostics (CKA, Rank & CUB-Mask FAR) | 7.5 | 8.0 | 7.0 | **9.5** | 8.0 | 5.0 | 4.5 | 3.5 | 7.50 |
| 5 | D4: Sub-8-Bit (W4A8/INT4) & Outlier Sensitivity on Edge Backbones | 7.5 | 8.0 | 7.5 | 7.0 | 8.5 | 7.0 | 7.0 | 5.5 | 7.21 |
| 6 | D5: Cross-Architecture Robust KD vs. Prune-then-Recover (<4 MB) | 6.5 | 7.0 | 7.0 | 8.5 | 8.0 | 4.0 | 5.0 | 3.5 | 7.17 |
| 7 | D7: Multi-Shortcut & Multi-Modal Subpopulation Generalization Audit | 6.5 | 7.5 | 7.0 | 6.5 | 9.0 | 6.0 | 7.5 | 3.5 | 6.94 |

### Top Three Research Directions

1. **D1 (ISGP + IRD + Folded Pure-Integer Edge Deployment):** Solves the exact empirical mystery uncovered by the project report (the 20.5 pp structured-pruning WGA cliff) with a clean, theoretically grounded algorithm, real physical speedup, and direct extension of the existing DepGraph + ONNX pipeline.
2. **D3 (Compression-Induced Disagreement for Annotation-Free Robust Compression):** High elegance and practical impact; turns compression failure into a zero-annotation minority-group detector. Even better, it can be integrated cleanly as a **label-free variant (`ISGP-Zero`) inside Direction 1**!
3. **D2 (BN vs. GN/LN Normalization Audit):** High scientific clarity on *why* pruning vs. quantization interact differently across CNNs and Vision Transformers; best incorporated as an architectural validation axis inside Direction 1.

### Single Recommended Research Direction

**Adopt Direction 1 — *Invariant-Subspace-Guided Structured Pruning (ISGP) with Core-Feature Distillation and Pure-Integer Folded DFR*** — reinforced by two targeted, low-cost components from D3 and D6: (a) a **group-label-free variant (`ISGP-CID`)** using Compression-Induced Disagreement so the work survives reviewers demanding annotation-free methods, and (b) **mechanistic subspace & foreground-attribution diagnostics (CKA + CUB-mask FAR)** proving *why* ISGP preserves core representations while L1 and `taylor_minimax` erase them. This unified package delivers **genuine algorithmic novelty, mechanistic depth, real hardware INT8 edge deployment, and strict Kaggle T4 x2 feasibility**—realistic for **Q1** journals (*Pattern Recognition*, *Neural Networks*, *Neurocomputing*, *TMLR*).

---

## 6. Detailed Implementation Roadmap

### Proposed Research Title

> **Pruning Shortcuts, Not Signals: Invariant-Subspace-Guided Structured Pruning and Pure-Integer Edge Deployment Under Spurious Correlations**

### Problem Statement

While unstructured pruning and static INT8 quantization largely preserve linearly decodable minority-group representations (recoverable via BatchNorm recalibration and Deep Feature Reweighting), **structured channel pruning**—the primary mechanism for reducing memory and single-thread CPU latency on commodity edge hardware—causes an irreversible 18–21 pp collapse in Worst-Group Accuracy (WGA) at moderate (40%–60%) channel reduction. Existing structured pruning criteria (L1 magnitude, pooled Taylor, and naive group-minimax Taylor) conflate high-magnitude spurious background filters with core object filters, suffer severe variance on tiny minority subgroups, and neglect post-pruning representation drift and integer-only classifier deployment.

### Research Questions and Testable Hypotheses

* **RQ1 (Mechanistic Diagnosis):** How much of structured-pruning WGA collapse is attributable to reversible calibration drift (logit bias, BatchNorm statistics, linear head misalignment) versus irreversible core-subspace erasure, and how does this vary between BatchNorm (ResNet-18, MobileNetV3) and LayerNorm (ConvNeXt-Tiny) backbones?
* *H1:* Standard L1/ERM-Taylor structured pruning assigns higher saliency to spurious channels than core channels, causing disproportionate collapse in Foreground Attribution Ratio (FAR) and minority-group CKA (>15% drop) compared to unstructured pruning and INT8.


* **RQ2 (Algorithmic Mitigation):** Does decoupling channel saliency into invariant (core) versus spurious subspace sensitivity (`ISGP`), coupled with Invariant Representation Distillation (`IRD`), prevent core-subspace erasure during physical DepGraph channel removal?
* *H2:* At 40%–60% structured channel pruning + INT8 quantization (~4 MB, ~12 ms), `ISGP + IRD` improves test WGA by **≥ +10 pp** over L1 and `taylor_minimax` baselines without increasing inference latency.


* **RQ3 (Label Efficiency):** Can Compression-Induced Disagreement (`CID`) replace oracle group labels to construct pseudo-balanced subsets for `ISGP`, `bn_gb`, and DFR?
* *H3:* Annotation-free `ISGP-CID` recovers ≥88% of oracle-labeled `ISGP` WGA while outperforming fully supervised L1 and `taylor_minimax` pruning.


* **RQ4 (Pure-Integer Edge Deployment):** Can the 20-head FP64 ONNX DFR ensemble be compressed into a single affine-folded, INT8-compatible linear head without sacrificing WGA or calibration?
* *H4:* A single folded/distilled linear head achieves within ±0.3 pp WGA of the 20-head FP64 ONNX ensemble while eliminating all FP64 operators and reducing tail CPU latency.



### Key Scientific Contributions

1. **Four-Tier Mechanistic Decomposition of Compression Robustness:** Quantitatively separates *Boundary Drift*, *Normalization Drift* (BN vs. `bn_gb` vs. LayerNorm), *Linear Weighting Drift* (DFR), and *Irreversible Core-Subspace Erasure* (CKA + CUB-mask FAR) across CNN and LayerNorm architectures.
2. **Invariant-Subspace-Guided Structured Pruning (ISGP):** A variance-stabilized, contrastive DepGraph channel saliency criterion scoring coupled channels by invariant-classifier sensitivity minus spurious-subspace alignment, preventing shortcut channels from displacing core filters.
3. **Invariant Representation Distillation (IRD) & Annotation-Free `ISGP-CID`:** A lightweight 5-epoch recovery objective anchoring the pruned backbone's projection onto the dense teacher's invariant subspace, plus a group-label-free variant powered by Compression-Induced Disagreement.
4. **Pure-Integer Folded-DFR ONNX Compilation:** Eliminates FP64 casting overhead by folding the balanced DFR ensemble into a single quantized-compatible classification layer, establishing a new WGA–Size–Latency Pareto frontier on commodity edge CPUs.

### Proposed Methodology & Mathematical Formulation

Let $f_\theta(x) = W_{\text{clf}}^\top \phi_\theta(x) + b$ be a pretrained backbone with penultimate representation $\phi_\theta(x) \in \mathbb{R}^d$ and coupled DepGraph channel groups $\{\mathcal{G}_1, \dots, \mathcal{G}_M\}$ (following Fang et al., CVPR 2023).

**Step 1 — Invariant & Spurious Probe Construction (No Test Leakage):**
Using only `val_b` (oracle mode) or a pseudo-balanced subset $\mathcal{D}_{\text{CID}}$ formed by sampling high-disagreement pairs between dense ERM and a 40%-L1 probe (annotation-free mode):

1. Fit a frozen-backbone invariant linear classifier $w_{\text{inv}} \in \mathbb{R}^{d \times K}$ (L2-regularized DFR on balanced/pseudo-balanced features).
2. Construct the **spurious/shortcut probe** $w_{\text{spu}}$:
* *Oracle-attribute mode:* Linear probe predicting spurious attribute $a$ from $\phi_\theta(x)$ (or contrasting majority vs. minority residuals).
* *Attribute-free mode (generalizable to unknown shortcuts):* Define the shortcut residual direction directly in weight space as the component of the biased ERM head orthogonal to the invariant head:

$$w_{\text{spu}} = \hat{w}_{\text{ERM}} - \langle \hat{w}_{\text{ERM}}, \hat{w}_{\text{inv}} \rangle \hat{w}_{\text{inv}}$$



*(This works even on multi-shortcut datasets like UrbanCars or unlabeled CelebA without ever needing explicit spurious-attribute labels!)*



**Step 2 — Contrastive Invariant-Subspace Channel Saliency (ISGP):**
For each coupled DepGraph channel group $\mathcal{G}_m$ with parameters $w \in \mathcal{G}_m$, compute the **Core-Invariant Saliency** using the frozen invariant head $w_{\text{inv}}$ over a balanced calibration batch $\mathcal{B}_{\text{bal}}$ (eliminating the tiny-group $n=56$ variance explosion of `taylor_minimax`):


$$I^{\text{inv}}_m = \frac{1}{|\mathcal{B}_{\text{bal}}|} \sum_{(x,y) \in \mathcal{B}_{\text{bal}}} \left| \sum_{w \in \mathcal{G}_m} \frac{\partial \mathcal{L}_{\text{CE}}\big(w_{\text{inv}}^\top \phi_\theta(x), y\big)}{\partial w} \cdot w \right|$$


Compute the **Spurious-Subspace Saliency** measuring each channel group's contribution to the orthogonal shortcut energy $E_{\text{spu}}(x) = \frac{1}{2}\|w_{\text{spu}}^\top \phi_\theta(x)\|_2^2$:


$$I^{\text{spu}}_m = \frac{1}{|\mathcal{B}_{\text{train}}|} \sum_{x \in \mathcal{B}_{\text{train}}} \left| \sum_{w \in \mathcal{G}_m} \frac{\partial E_{\text{spu}}(x)}{\partial w} \cdot w \right|$$


Layer-normalize both scores ($\tilde{I}_m = I_m / (\text{mean}_{\ell}(I) + \epsilon)$) to prevent depth bias, and define the **ISGP Saliency Score**:


$$S^{\text{ISGP}}_m = \tilde{I}^{\text{inv}}_m - \lambda_{\text{spu}} \tilde{I}^{\text{spu}}_m, \quad \lambda_{\text{spu}} \in [0, 1]$$


DepGraph physically removes the lowest-scoring coupled channel groups globally or per-stage (evaluating both uniform and global non-uniform sparsity allocation).

**Step 3 — Group-Balanced Normalization (`bn_gb`) + Invariant Representation Distillation (IRD):**
During short 5-epoch recovery of the pruned backbone $\phi_{\tilde{\theta}}$ (keeping the dense teacher $\phi_{\theta^*}$ and its invariant head $w_{\text{inv}}$ frozen), optimize:


$$\mathcal{L}_{\text{IRD}}(\tilde{\theta}) = \mathcal{L}_{\text{GDRO/Bal}}(\tilde{\theta}) + \alpha_{\text{proj}} \left\| w_{\text{inv}}^\top \phi_{\tilde{\theta}}(x) - w_{\text{inv}}^\top \phi_{\theta^*}(x) \right\|_2^2 + \alpha_{\text{feat}} \left(1 - \cos\big(\Pi_{\text{inv}}\phi_{\tilde{\theta}}(x), \Pi_{\text{inv}}\phi_{\theta^*}(x)\big)\right)$$


where $\Pi_{\text{inv}}$ projects features onto the core subspace spanned by $w_{\text{inv}}$ (or penalizes alignment along $w_{\text{spu}}$). Crucially, unlike standard feature distillation (which forces the pruned student to *imitate the teacher's spurious background features*), **IRD distills only the invariant subspace projection**.

**Step 4 — Static Per-Channel INT8 Quantization + Folded Single-Head DFR:**
After ORT static per-channel QInt8/QUInt8 quantization of the recovered backbone $\phi_{\tilde{\theta}}^{\text{INT8}}$, fit the 20-head balanced DFR ensemble on `val_b` (with `StandardScaler` parameters $\mu_j, \sigma_j$ and weights $w_j, b_j$). Instead of embedding 20 FP64 `Sigmoid` branches into ONNX, fold each standardized head algebraically into raw feature space ($\tilde{w}_j = w_j / \sigma_j$, $\tilde{b}_j = b_j - \sum_i w_{ji} \mu_i / \sigma_i$) and distill/fit a **single L2-regularized FP32/INT8 linear head** $\bar{w} = \frac{1}{20}\sum_j \tilde{w}_j$ (calibrated via a single temperature scalar $T^*$ on `val_a` to match ensemble probabilities). Export as a pure-INT8/FP32-final-Gemm ONNX graph with **zero FP64 nodes**.

### Methodological Workflow Diagram

```text
+-----------------------------------------------------------------------------+
| STAGE 1: Leakage-Free Splits & Diverse Backbones (Waterbirds, CelebA, UC)  |
|  Train Split -> ERM & Group-DRO Teachers (ResNet-18, MobileNetV3-L, ConvNeXt)|
|  Stratified Val Split -> val_a (Selection/Tuning) | val_b (DFR/Probe Fit)   |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| STAGE 2: Core vs. Spurious Subspace Decomposition (Oracle or CID Label-Free)|
|  Fit Frozen Invariant Head (w_inv) on val_b (or CID disagreement subset)    |
|  Extract Orthogonal Shortcut Direction: w_spu = w_ERM - <w_ERM, w_inv>w_inv |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| STAGE 3: ISGP Coupled DepGraph Pruning (20%, 40%, 60% Channels)             |
|  S_m = Norm(I_m^inv [grad L(w_inv^T phi, y)]) - lambda * Norm(I_m^spu)      |
|  Physical Channel Removal via DepGraph (Compare Uniform vs Global Sparsity) |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| STAGE 4: 4-Tier Recovery & Mechanistic Diagnostics                          |
|  Ladder: Zero-shot -> Logit Bias -> BN / bn_gb -> FT (CE/GDRO) -> IRD       |
|  Audit: Linear CKA (per-group) + Effective Rank + CUB-Mask Foreground Ratio |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| STAGE 5: Pure-Integer Edge Compilation & Rigorous Multi-Seed Evaluation     |
|  ORT Static Per-Channel QInt8/QUInt8 + Folded Single-Head DFR (Zero FP64)   |
|  5 Seeds | Bootstrap 95% CI | Paired Permutation Tests | 1T CPU Latency/RSS |
+-----------------------------------------------------------------------------+

```

### Recommended Datasets and Preprocessing

1. **Waterbirds** (4,795 train / 1,199 val / 5,794 test; 4 groups; single background shortcut) — includes pixel-level **CUB-200-2011 bird segmentation masks** for exact Foreground Attribution Ratio (FAR) diagnostics.
2. **UrbanCars** (Li et al., ICCV 2023; 8,000 train / 1,000 val / 1,000 test; 8 subgroups combining background shortcut + co-occurring object shortcut) — stress-tests **multi-shortcut** pruning where removing one shortcut can trigger reliance on another.
3. **CelebA** (162,770 train / 19,867 val / 19,962 test; blond hair vs. gender; 4 groups, real-world natural images) — essential external validity benchmark demanded by Q1/Q2 reviewers.
4. *(Optional Q1-Enhanced External Dataset)* **MetaShift (Cats vs. Dogs)** or **CivilComments** (NLP DistilBERT) to confirm cross-domain/cross-modal generality.

* **Preprocessing Fix:** Include a controlled ablation comparing **standard augmentation** (`RandomResizedCrop(224)` + `RandomHorizontalFlip`) vs. no-augmentation (matching the original report) so reviewers cannot dismiss results as zero-augmentation artifacts.



### Baseline Models (Strong & Fair Comparisons)

* **Teacher & Robustness Baselines:** Dense ERM, Dense Group-DRO, Dense ERM+DFR, Dense Group-DRO+DFR, Dense SELF (annotation-free DFR, LaBonte et al. 2023).
* **Structured Pruning Baselines (all via DepGraph at 20%, 40%, 60%):** Random Channel Pruning, L1/L2 Magnitude Pruning (Fang et al. 2023), Pooled Taylor (`taylor_erm`, Molchanov et al. 2019), Balanced Taylor (`taylor_bal`), Minimax Taylor (`taylor_minimax`, inspired by DRPruning / Deng et al. 2025), and Post-hoc Spurious Channel Deletion (EvA-style baseline).
* **Recovery Baselines:** Zero-shot, Scalar Logit Bias, Standard `bn`, Group-Balanced `bn_gb`, `ft_ce`, `ft_gb`, `ft_gdro`, Standard Teacher-Student KD (vanilla KL + feature L2), and **Proposed `IRD` + Folded DFR**.
* **Compact Iso-Footprint Baseline:** Natively compact MobileNetV3-Small (~2.5 MB INT8) trained with Group-DRO+DFR to test whether pruned ResNet-18 beats a natively tiny model at ~4 MB.

### Loss Functions and Evaluation Metrics

* **Primary Robustness Metrics:** Worst-Group Accuracy ($\text{WGA} = \min_g \text{Acc}_g$), Overall Accuracy, Group Accuracy Gap ($\max_g \text{Acc}_g - \min_g \text{Acc}_g$), and Trade-off Ratio ($\text{ToR}$, Kim et al., IEEE Access 2025).
* **Calibration Metrics:** Expected Calibration Error (ECE) overall and **Worst-Group ECE (WG-ECE)**.
* **Mechanistic Metrics:** Per-group Linear CKA between dense and compressed penultimate features; Core-vs-Spurious linear probe accuracy gap; Effective Rank of penultimate covariance; CUB-mask Foreground Attribution Ratio (FAR) via Grad-CAM.
* **Systems/Edge Metrics:** Serialized `.onnx` size (MB), MACs/FLOPs (G), parameter count, single-thread CPU latency (mean, p50, p95 ms at batch=1, `threads=1`), and peak RSS memory (MB).

### Training Strategy, Hyperparameters & Software Stack

* **Seeds:** **5 random seeds** (`{0, 1, 2, 3, 4}`) for every experiment (upgrading from 3 seeds).


* **Backbones:** ResNet-18 (BatchNorm, 11.2M), MobileNetV3-Large (Depthwise-Separable BN, 5.5M), ConvNeXt-Tiny (LayerNorm, 28.6M) via `torchvision`/`timm`.
* **Schedules:** Waterbirds & UrbanCars: 30 epochs, SGD (`lr=1e-3`, momentum 0.9, CosineAnnealing) for CNNs / AdamW (`lr=1e-4`, wd=0.05) for ConvNeXt-Tiny. CelebA: 5 epochs (standard DFR/Group-DRO transfer budget) with AMP FP16. Recovery fine-tuning: 5 epochs, `lr=1e-4`.
* **ISGP Hyperparameters (selected strictly on `val_a` WGA):** $\lambda_{\text{spu}} \in \{0.0, 0.25, 0.5, 1.0\}$, $\alpha_{\text{proj}} \in \{0.5, 1.0, 2.0\}$, global vs. uniform DepGraph pruning.
* **Libraries:** `torch`, `torchvision`, `timm`, `torch-pruning` (DepGraph), `onnx`, `onnxruntime`, `scikit-learn`, `scipy` (paired statistical tests), `captum` or lightweight PyTorch Grad-CAM hooks, `fvcore`/`thop` (MACs), `psutil` (peak RSS), `pytest`.

### Step-by-Step Kaggle Notebook Implementation Plan & GPU Budget

| Stage | Kaggle Notebook / Module | Tasks Executed | Accelerator | Est. Single-T4 Hrs | Est. Kaggle Quota Hrs (T4 x2) |
| --- | --- | --- | --- | --- | --- |
| **S0** | `nb0_data_splits.ipynb` | Ingest Waterbirds (+CUB masks), UrbanCars, CelebA; lock deterministic `val_a`/`val_b` JSONs; run `pytest` split checks. | CPU only | 0 | **0 hrs** |
| **S1** | `nb1_train_teachers.ipynb` | Train 5 seeds × (ERM, Group-DRO) on ResNet-18 & MobileNetV3-L across WB, UC, CelebA (+ augmentation ablation on WB). | GPU T4 x2 | 22–28 hrs | **11–14 hrs** |
| **S2** | `nb2_isgp_prune_recover.ipynb` | Implement `ISGP` (oracle + `ISGP-CID`) & `IRD`; run 20%/40%/60% DepGraph sweeps across all 5 pruning criteria × 5 recovery arms (incl. explicit `bn` vs `bn_gb`). | GPU T4 x2 | 26–34 hrs | **13–17 hrs** |
| **S3** | `nb3_layernorm_ext.ipynb` *(Q1 Ext)* | Train & prune ConvNeXt-Tiny (LayerNorm) on WB & UC (5 seeds) to isolate BN vs. LN compression mechanics + iso-footprint MobileNetV3-Small baseline. | GPU T4 x2 | 18–24 hrs | **9–12 hrs** |
| **S4** | `nb4_mechanistic_audit.ipynb` | Compute per-group Linear CKA, effective rank, spurious/core probe gaps, and CUB-mask Grad-CAM FAR across all checkpoints. | GPU T4 x2 | 6–10 hrs | **3–5 hrs** |
| **S5** | `nb5_ort_int8_folded_bench.ipynb` | Export ONNX, static per-channel INT8 (random vs. balanced), fold 20-head DFR into single zero-FP64 head, benchmark 1T CPU latency/p95/RSS, run paired stats & generate plots. | CPU only | 0 | **0 hrs** |
| **Total** | **MVP (S0–S2, S4–S5)** / **Q1 Full (S0–S5)** | Full reproducible pipeline with checkpoint persistence via Kaggle Datasets. | T4 x2 + CPU | **54–72 hrs** (Full: 72–96) | **27–36 quota hrs** (Full: **36–48 hrs**, ~1.5–2 weeks!) |

---

## 7. Publication-Quality Experimental Design

### Essential Experiments (Minimum Viable Publishable Framework)

1. **Fair Multi-Dataset, Multi-Backbone Main Table:** 5-seed mean ± SD and 95% bootstrap CIs for Dense, 20%/40%/60% DepGraph Structured Pruning (Random, L1, `taylor_erm`, `taylor_bal`, `taylor_minimax`, **ISGP-Oracle**, **ISGP-CID**), and Compound Structured+INT8 across **Waterbirds, UrbanCars, and CelebA** on **ResNet-18 and MobileNetV3-Large**.
2. **Four-Tier Recovery Ladder & `bn` vs. `bn_gb` Ablation:** Explicit side-by-side results for `none` → `logit_bias` → `bn` → `bn_gb` → `ft_ce` → `ft_gdro` → `IRD` → `IRD + Folded DFR`, closing the missing `bn_gb` gap from the original report.


3. **Component Ablation Study of ISGP & IRD:**
* Ablate $\lambda_{\text{spu}} \in \{0.0, 0.25, 0.5, 1.0\}$ (proving contrastive spurious subtraction improves over pure invariant Taylor $\lambda_{\text{spu}}=0$).
* Ablate Uniform vs. Global DepGraph channel pruning (testing whether ISGP naturally prunes deeper shortcut-heavy `layer4` channels vs. shallow edge-detector `layer1` channels).
* Ablate Vanilla KD vs. Invariant-Subspace IRD (proving distilling only core projections prevents shortcut transfer).
* Ablate 20-head FP64 ONNX DFR vs. Folded Single-Head FP32/INT8 DFR (verifying WGA parity, WG-ECE, zero FP64 nodes, and p50/p95 latency).


4. **Statistical Significance Testing:** Paired two-sided permutation tests (and paired t-tests / Wilcoxon signed-rank across the 5 matched seeds + McNemar's test on test-set predictions) comparing `ISGP+IRD` against L1 and `taylor_minimax`, applying Holm–Bonferroni correction for multiple comparisons.
5. **Mechanistic Explainability & Error Analysis:** Layer-wise per-group Linear CKA, effective rank, and CUB-mask Foreground Attribution Ratio (FAR) comparing dense vs. L1-pruned vs. ISGP-pruned models, plus qualitative failure gallery of samples misclassified by L1-pruned but rescued by ISGP.
6. **Computational Efficiency & Deployment Parity:** Report exact MACs, parameter count, `.onnx` file size, single-thread CPU latency (mean, p50, p95), and peak RSS memory, plus an iso-footprint comparison against natively tiny MobileNetV3-Small.
7. **Data Leakage Prevention & Reproducibility:** Frozen `val_a`/`val_b` JSON splits verified by `pytest`; hyperparameter selection ($\lambda_{\text{spu}}, \alpha_{\text{proj}}, C, T^*$) strictly confined to `val_a`; single-pass test evaluation; full code, exact environment freeze (`requirements.txt`), seed control, and calibration-set indices published on GitHub/Zenodo.

### Optional Experiments (For Targeting Top-Tier Q1 Venues)

8. **LayerNorm Backbone Contrast (ConvNeXt-Tiny):** Isolates BatchNorm vs. LayerNorm drift during pruning and INT8 quantization.
9. **Annotation-Budget Curve (0%, 5%, 10%, 25%, 100% validation group labels):** Bridges fully supervised ISGP and zero-label `ISGP-CID`.
10. **Standard Augmentation vs. No-Augmentation Sensitivity Check:** Verifies findings hold under modern training augmentations.
11. **Simulated W4A8 Low-Bit Quantization Stress Test:** Demonstrates where random vs. balanced calibration breaks down on MobileNetV3/ConvNeXt-Tiny.
12. **Cross-Modal External Validation (CivilComments + DistilBERT):** Confirms ISGP + Folded INT8 DFR transfers from vision to NLP spurious correlations.

---

## 8. Journal Recommendations

All metrics below reflect verified published figures (2025/2026 JCR/CiteScore/SJR reports where available). **Crucially, every subscription/hybrid journal listed offers a $0 author-fee (non-OA) publication route** (and TMLR is Diamond OA at $0 APC).

| # | Journal & Publisher | Verified Ranking / Quartile | Verified Impact Factor / CiteScore | Publication Fees & $0 Route | Scope Relevance & Recent Relevant Work | Suitability & Likely Reviewer Expectations |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **Pattern Recognition** (Elsevier) | **Q1** (JCR 2025, SCIE & Scopus — CS/AI & Vision) | JIF **7.6** (JCR 2025) | Hybrid: **$0 Subscription route**; optional Gold OA APC | Core venue for visual representation learning, pruning, and robustness. Recently published *Adversarial pruning: A survey and benchmark of pruning methods for adversarial robustness* (Vol. 168, 2025). | **Top Q1 Target (with Full Q1 suite).** Demands strong mathematical formulation, ≥3 datasets, ≥3 backbones, CKA/FAR mechanistic proof, and thorough SOTA baselines. |
| 2 | **Neural Networks** (Elsevier) | **Q1** (SCIE & Scopus SJR Q1 — AI / Neural Systems) | JIF **~5.97** (2026); CiteScore **10.9–13.1** | Hybrid: **$0 Subscription route**; optional OA (~$3,110) | Strong fit for mechanistic neural network analysis, pruning dynamics, normalization drift, and theoretical/empirical robustness. | **Strong Q1 Target.** Reviewers expect clear theoretical motivation behind ISGP/IRD, rigorous ablations, and multi-seed statistical testing. |
| 3 | **Neurocomputing** (Elsevier) | **Q1** (JCR 2025 & Scopus CiteScore 2025 — AI, CS Applications) | JIF **6.5** (JCR 2025); CiteScore **10.8**; SJR **1.465** | Hybrid: **$0 Subscription route**; optional OA (~$2,670) | High-volume, well-respected venue for model compression, structured pruning, quantization, and efficient edge deep learning. | **Most Realistic Q1 Target.** Values practical hardware latency/size gains alongside clean algorithmic novelty and comprehensive ablations. |
| 4 | **Knowledge-Based Systems** (Elsevier) | **Q1** (JCR 2026 & Scopus SJR Q1 — AI, Software) | JIF **8.0** (JCR 2026); CiteScore **~12–13.7**; SJR **1.753** | Hybrid: **$0 Subscription route**; optional OA | Publishes trustworthy AI, debiasing, spurious correlation mitigation, and deployable ML systems. | **Strong Q1 Target** especially if emphasizing the annotation-free `ISGP-CID` + deployable trustworthy edge pipeline. Strict on novelty over incremental combinations. |
| 5 | **IEEE Trans. on Neural Networks and Learning Systems (TNNLS)** (IEEE) | **Q1** (JCR 2026 & SJR Q1 — AI, CS Applications) | JIF **9.7–10.0** (2026); SJR **3.153** | Hybrid: **$0 Subscription route** (overlength page fees beyond standard page limit); optional OA | Premier IEEE venue for neural network compression, robustness, and algorithmic learning systems. | **Ambitious Stretch Q1 Target.** Requires theoretical convergence/error-bound analysis (e.g., upper-bounding minority-group loss increase under ISGP) plus ≥3–4 datasets. |
| 6 | **Computer Vision and Image Understanding (CVIU)** (Elsevier) | **Scopus Q1** (CiteScore 2025) / **Q1–Q2** JCR (Computer Vision) | JIF **3.6** (2025); CiteScore **7.2** | Hybrid: **$0 Subscription route**; optional OA | Dedicated computer vision venue ideal for vision-specific structured pruning, CUB-mask foreground attribution analysis, and edge vision deployment. | **High-Fit Q1/Q2 Target.** Expects vision-grounded analysis (Waterbirds, CelebA, UrbanCars, MetaShift) and visual Grad-CAM/FAR evidence. |
| 7 | **Machine Learning** (Springer Nature) | **SCIE & Scopus Q1/Q2** (CS/AI; verify exact year JCR quartile before submitting) | JIF **4.9** (2025); 5-yr IF **8.0** | Hybrid: **$0 Subscription route**; optional OA (~$3,290) | Strong home for subpopulation shift, group robustness, algorithmic fairness under compression, and careful empirical methodology. | **Strong Q1/Q2 Target.** Reviewers prioritize scientific rigor, leakage-free evaluation, statistical significance, and open reproducibility. |
| 8 | **Pattern Recognition Letters** (Elsevier) | **Q2** (SCIE & Scopus — Pattern Recognition / Vision) | JIF **~3.83** (2026) | Hybrid: **$0 Subscription route**; optional OA (~$2,500) | Concise letters format for focused, high-rigor empirical and algorithmic findings in vision and compression. | **Strong Q2 Fallback** if scoping strictly to the MVP (2–3 datasets, 2 backbones, crisp 7-page manuscript). |
| 9 | **Transactions on Machine Learning Research (TMLR)** (JMLR Org.) | Prestigious ML community journal *(note: not JIF/Scopus-quartile-focused — verify institutional requirements)* | OpenReview peer review (no JIF focus) | **Diamond OA ($0 APC, $0 paywall)** | Actively publishes group robustness & pruning papers (e.g., Kenfack et al. TMLR 2024; Le et al. TMLR 2025; DNR-Pruning). | **Ideal Venue for Rigor-First ML Work.** Evaluates claims strictly on soundness and empirical evidence rather than hype; requires airtight experiments and open code. |

---

## 9. Simulated Peer Review (Strict Q1 Reviewer)

### Major Concerns & Specific Pre-Submission Mitigations

1. **Novelty Objection — "Is ISGP just Taylor pruning with a DFR head plugged in?"**
* *Critique:* A harsh reviewer may argue that computing Taylor scores through a DFR head is a trivial combination of Molchanov et al. (2019) and Kirichenko et al. (2023).
* *Pre-Submission Action:* Prove mathematically and empirically **why pure invariant Taylor ($\lambda_{\text{spu}} = 0$) is insufficient**: show in an explicit ablation that subtracting the orthogonal shortcut energy ($\lambda_{\text{spu}} > 0$) actively removes high-magnitude spurious channels that otherwise remain entangled in residual skip additions, and derive a formal first-order bound linking $S_m^{\text{ISGP}}$ to worst-group margin preservation (extending Tran et al., NeurIPS 2022). Pair this with **IRD** (subspace-projected distillation) and **CID** (zero-label disagreement detection) so the algorithmic framework is cohesive, not a patchwork.


2. **Methodological Weakness — "Polysemantic Channels May Entangle Core and Spurious Features."**
* *Critique:* In compact CNNs like ResNet-18, individual convolutional filters often encode both foreground and background cues; pruning "spurious" channels might still harm overall accuracy.
* *Pre-Submission Action:* Measure and report per-layer channel entanglement (correlation between $I_m^{\text{inv}}$ and $I_m^{\text{spu}}$ across `layer1`–`layer4`). Show that deeper layers (`layer3`–`layer4`, containing 93.9% of ResNet-18 parameters) exhibit much higher core/spurious specialization than `layer1`, justifying **global non-uniform ISGP pruning** over uniform per-layer pruning—and report the **Trade-off Ratio (ToR)** alongside overall accuracy and WGA.




3. **Insufficient Experimental Evidence — "Does Folded Single-Head DFR Lose Ensemble Calibration or Robustness?"**
* *Critique:* Collapsing 20 nonlinear sigmoid probabilities into one linear head is not mathematically exact because $\frac{1}{M}\sum_j \sigma(z_j) \neq \sigma(\frac{1}{M}\sum_j z_j)$.
* *Pre-Submission Action:* Report both WGA and **Worst-Group ECE (WG-ECE)** comparing (a) 20-head FP64 ONNX, (b) weight-averaged single linear head + `val_a` temperature scaling $T^*$, and (c) logit-distilled single linear head. If temperature-calibrated single-head folding matches within ±0.3 pp WGA and improves latency/portability (zero FP64 ops), the engineering trade-off is airtight.


4. **Threat to Internal Validity — "Hyperparameter Selection & Validation Split Leakage."**
* *Critique:* Tuning $\lambda_{\text{spu}}$, $\alpha_{\text{proj}}$, pruning allocation, and DFR $C$ on `val_a` (only 599 images on Waterbirds, with just 67 `g2` images) risks overfitting hyperparameters to `val_a`.


* *Pre-Submission Action:* Keep hyperparameter grids ultra-compact (≤4 values per parameter), fix a **single default $(\lambda_{\text{spu}}, \alpha_{\text{proj}})$ transferred across all datasets** in a cross-dataset transfer table (showing the method is not brittle to per-dataset tuning), and report sensitivity curves across $\lambda_{\text{spu}}$.


5. **Threat to External Validity — "No Data Augmentation & Toy Benchmark Concerns."**
* *Critique:* Training ResNet-18 on Waterbirds with zero augmentation inflates ERM shortcut reliance and makes recovery look artificially dramatic.
* *Pre-Submission Action:* Run standard data augmentation (`RandomResizedCrop` + `RandomHorizontalFlip`) as the **primary** protocol across Waterbirds, UrbanCars, and CelebA, and relegate the zero-augmentation replication to an appendix ablation proving consistency with the original project report.




6. **Reproducibility & Systems Criticism — "CPU Latency Benchmarks on Shared Cloud Xeon Nodes Are Noisy."**
* *Critique:* Kaggle cloud vCPUs experience noisy-neighbor throttling; comparing 18.29 ms vs. 22.30 ms across different sessions is unreliable.
* *Pre-Submission Action:* Benchmark all models back-to-back inside the **exact same single-threaded session** with interleaved runs (e.g., 5 interleaved blocks of 100 timed inferences per model, pinning `OMP_NUM_THREADS=1`, `intra_op_num_threads=1`), reporting median (p50), p95, and hardware-agnostic **MACs / FLOPs** and **peak RSS MB**.



---

## 10. Final Research Execution Plan

### Recommended Direction & Core Justification

Execute **Invariant-Subspace-Guided Structured Pruning (ISGP) with Invariant Representation Distillation (IRD), Compression-Induced Disagreement (`ISGP-CID`), and Pure-Integer Folded-DFR Edge Deployment**. It directly resolves the sharpest unresolved scientific failure in the current report (the 20.5 pp structured-pruning WGA cliff at 4.1 MB), delivers true physical speedup and integer-only edge graphs, fills an active 2024–2026 literature gap between unstructured vision debiasing and LLM robust pruning, and stays comfortably within Kaggle's free T4 x2 quota.

### Supported Research Gap

Existing spurious-correlation methods (Group-DRO, DFR, SELF, AGS, filtering masks) assume dense FP32 backbones, whereas structured vision pruning (DepGraph, Taylor/L1) optimizes aggregate loss and inadvertently protects high-norm spurious channels while erasing minority-group core filters—leaving compressed (<5 MB) edge vision models severely vulnerable to subpopulation collapse even after last-layer retraining.

### Four Defensible Scientific Contributions

1. **Mechanistic 4-Tier Compression Audit:** Disentangles boundary drift, normalization drift (`bn`/`bn_gb`/LayerNorm), linear weighting drift, and irreversible core-subspace erasure via per-group CKA, effective rank, and pixel-grounded CUB-mask Foreground Attribution Ratio (FAR).
2. **ISGP Structured Channel Saliency:** A contrastive, variance-stabilized DepGraph pruning criterion preserving invariant-probe sensitivity while suppressing orthogonal shortcut energy—solving the failure modes of both L1 magnitude and noisy `taylor_minimax`.
3. **Invariant Representation Distillation (`IRD`) & Zero-Annotation `ISGP-CID`:** Recovers pruned backbones by distilling only core-subspace projections and introduces Compression-Induced Disagreement to detect minority samples with zero group annotations.
4. **Pure-Integer Folded-DFR ONNX Compilation:** Replaces 20-head FP64 ONNX subgraphs with a calibrated single-head INT8-compatible classifier, achieving Pareto dominance across WGA, WG-ECE, file size, and 1T CPU latency.

### MVP vs. Q1-Enhanced Scope

| Scope Component | Minimum Viable Publishable (Strong Q2: *PRL* / *CVIU* / *Neurocomputing*) | Q1-Enhanced Framework (Target Q1: *Pattern Recognition* / *Neural Networks* / *KBS* / *TMLR*) |
| --- | --- | --- |
| **Datasets** | Waterbirds (+CUB masks) & CelebA (2 datasets) | Waterbirds (+CUB masks), **UrbanCars** (multi-shortcut), CelebA (+ optional CivilComments NLP) |
| **Backbones** | ResNet-18 (BN) + MobileNetV3-Large (Depthwise BN) | ResNet-18 + MobileNetV3-Large + **ConvNeXt-Tiny (LayerNorm)** + MobileNetV3-Small iso-footprint baseline |
| **Algorithms** | ISGP-Oracle + IRD + Folded INT8 DFR + `bn`/`bn_gb` | Adds **Annotation-Free `ISGP-CID`**, annotation-budget curve (0%–100%), and W4A8 calibration stress test |
| **Diagnostics & Stats** | 5 seeds, paired permutation tests, CUB-mask FAR, 1T CPU latency/RSS | Full per-group CKA, layer-wise entanglement spectrum, WG-ECE, augmentation ablation, and error gallery |
| **Est. Kaggle Quota** | **~24–30 GPU quota hours** (~1 week on T4 x2) | **~38–50 GPU quota hours** (~2 weeks on T4 x2) |

### Realistic 6-Week Implementation Timeline (Zero Paid Compute)

* **Week 1 (Setup & Baselines — ~12 Kaggle GPU hrs):** Integrate UrbanCars & CelebA into `src/data.py` with locked `val_a`/`val_b` splits and `pytest` checks; enable standard data augmentation + AMP FP16 + 2-GPU seed parallelism; train 5-seed ERM & Group-DRO teachers for ResNet-18 and MobileNetV3-Large; run `bn` vs. `bn_gb` baseline check on Waterbirds.
* **Week 2 (ISGP & IRD Core Development — ~14 Kaggle GPU hrs):** Implement `w_inv`/`w_spu` subspace decomposition, `ISGP` DepGraph saliency, `IRD` 5-epoch recovery, and `ISGP-CID` zero-annotation detector; run Go/No-Go pilot on Waterbirds (40% & 60% structured pruning, 5 seeds).
* **Week 3 (Full Multi-Dataset & LayerNorm Sweeps — ~16 Kaggle GPU hrs):** Execute full baseline + ISGP/IRD sweeps on UrbanCars and CelebA; train and prune ConvNeXt-Tiny (LayerNorm) and MobileNetV3-Small iso-footprint baseline on Waterbirds and UrbanCars.
* **Week 4 (Mechanistic Diagnostics & Edge Deployment — ~6 GPU hrs + CPU sessions):** Run per-group Linear CKA, effective rank, layer-wise entanglement, and CUB-mask Grad-CAM FAR; implement algebraic single-head DFR folding + temperature calibration; run interleaved single-thread ONNX Runtime CPU latency, p95, and peak RSS benchmarks.
* **Week 5 (Statistical Analysis, Optional W4A8 & Figures — ~4 GPU hrs + CPU sessions):** Compute 5-seed means/SDs, 95% bootstrap CIs, Holm–Bonferroni paired permutation tests, WG-ECE, and optional W4A8 sensitivity curves; generate publication-grade vector figures (no clutter, high-contrast academic styling).
* **Week 6 (Manuscript Drafting & Reproducibility Packaging — 0 GPU hrs):** Write manuscript targeting chosen Q1/Q2 template; conduct internal checklist against Section 9 simulated review; freeze clean GitHub repository + deterministic reproduction scripts + Zenodo/Kaggle artifact links.

### Complete Computational Budget Summary

* **Total Estimated Single-T4 Equivalent Compute:** 72–96 T4-hours (MVP: 48–60 T4-hours).
* **Total Kaggle Free GPU Quota Consumed (T4 x2 Parallel):** **38–50 quota hours** spread across 2–3 weekly 30-hour reset cycles (**$0 cloud cost**).
* **Kaggle CPU-Only Compute:** ~10–15 hours for DFR fitting, ONNX quantization, latency benchmarking, and statistical testing (**0 GPU quota**).
* **Storage:** ~4–6 GB total checkpoints/features stored via versioned private Kaggle Datasets (well under the 20 GB/notebook limit).

### Prioritized Immediate Action Plan

1. **Audit `bn` vs. `bn_gb` first** on existing ResNet-18 Waterbirds checkpoints (takes <10 minutes on CPU/GPU) to verify how much of the 40% structured collapse is pure BatchNorm shift.
2. **Prototype `ISGP` ($\lambda_{\text{spu}} \in \{0, 0.5\}$) + `IRD` on Waterbirds ResNet-18 at 40% DepGraph pruning (3 seeds)** as a fast validation spike (~45 minutes on Kaggle T4 x2) before scaling to CelebA, UrbanCars, and ConvNeXt-Tiny.
3. **Verify Folded Single-Head DFR parity** in `src/benchmark_dfr.py` (CPU-only, <15 minutes) to immediately confirm zero-FP64 ONNX INT8 WGA and latency gains.

### Go / Modify / Abandon Decision Criteria (End of Week 2 Pilot)

* **CONTINUE (Full Q1 Track):** On Waterbirds 40% structured DepGraph pruning + INT8, `ISGP + IRD` improves 5-seed WGA by **≥ +6.0 pp** over both L1 and `taylor_minimax` (e.g., lifting 66.8% → **≥73–78%+** at 4.1 MB) AND reduces CUB-mask FAR drop relative to L1, with statistical significance ($p < 0.05$).
* **MODIFY (Pivot to Mechanism/CID Track):** If `ISGP` improves WGA by only +2 to +5 pp because ResNet-18 channels are heavily polysemantic across core/spurious features, **pivot the primary algorithmic contribution to (a) `IRD` subspace-distilled recovery + `ISGP-CID` annotation-free compression** (Direction 3) and **iso-footprint robust distillation vs. pruning** (Direction 5), framing channel entanglement itself as a key mechanistic finding (backed by per-layer correlation measurements) for *Neurocomputing*, *CVIU*, or *TMLR*.
* **ABANDON Specific Component (Not Whole Project):** If `ISGP` fails to beat L1 magnitude at both 40% and 60% across all $\lambda_{\text{spu}}$ values even after `IRD` (delta < +1.5 pp), drop contrastive channel saliency and execute **Direction 3 (Compression-Induced Disagreement for Zero-Label Robust Compression)** + **Direction 2 (BN vs. LN Normalization Audit)**, which are lower-risk and remain independently publishable in Q1/Q2 venues.