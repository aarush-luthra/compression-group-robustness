# Journal research implementation plan

**Working title:** Retain or Refit? Understanding Classifier Recovery after Structured Pruning under Spurious Correlations

**Target:** Defensible Q1 Scopus-indexed computer vision or neural computing journal submission.

**Document status:** Active implementation plan. The [repository audit](AUDIT.md) maps its proposed study numbers to the actual Kaggle archives. Waterbirds mechanism diagnostics are complete through the representation probes. The repaired MobileViTv3 pilot established a viable second backbone and left the pruning-specific effect uncertain.

**Primary target:** Neurocomputing. Consider Image and Vision Computing for an empirical vision-focused paper, or Knowledge-Based Systems if a generalizable classifier-selection or adaptation contribution emerges. Recheck the relevant Scopus CiteScore category before submission.

---

## 0. Read this before implementing

### Objective and current evidence

Determine when physical channel pruning and subsequent recovery change the value of last-layer refitting for group robustness. Characterize the mechanism, assess generalization, and give a practical recommendation for classifier recovery at deployment.

The reported three-seed Waterbirds result on identical L1-pruned, Group-DRO-recovered ResNet-18 backbones is 77.78% WGA with the existing classifier and 67.82% with a single fixed-C DFR fit, a difference of −9.96 percentage points. The historical dense result (73.78% → 87.38%) came from a separate protocol. Comparing these results cannot establish a pruning-induced reversal. ISGP did not demonstrate an advantage over minimax Taylor, and projected distillation has an uncertain gain.

### Research priorities

1. Audit checkpoints, splits, training history and DFR correctness.
2. Test strong classifier refitting baselines and a matched dense control.
3. Quantify the compression × classifier-refit interaction across severity and recovery regimes.
4. Distinguish statistical estimation, objective mismatch, representation change, and co-adaptation.
5. Replicate on CelebA, then a multiclass benchmark and a second backbone.
6. Develop a simple intervention only if the evidence warrants it.
7. Lock the protocol, evaluate on test sets, benchmark deployment and write the paper.

### Operating principles

- [ ] Inspect the actual repository and experiment artifacts before adopting any proposed path, command, config key, dependency version, or seed.
- [ ] Preserve historical results and notebooks. Create new numbered studies or versioned configs and archives.
- [ ] Reuse existing utilities and pinned Kaggle inputs when verified; avoid retraining identical checkpoints.
- [ ] Separate hypothesis generation from confirmation. Keep a dated decision log.
- [ ] Do not manufacture positive results or selectively omit unfavorable datasets, seeds or groups.
- [ ] Treat compute targets in this plan as starting defaults. Adapt to resource constraints and record deviations before final testing.
- [ ] Never compare val_a results with historical test results as if they were matched observations.

## 1. Hypotheses and estimands

For model seed s, dataset d, pruning level p, pruning method m, recovery regime r and head h, define

\[
A_g(h)=\frac{1}{n_g}\sum_{i:g_i=g}\mathbf{1}[h(x_i)=y_i],\qquad W(h)=\min_g A_g(h).
\]

On the exact same frozen backbone and scoring examples:

\[
\Delta_s(p,r)=W_s(\mathrm{refit};p,r)-W_s(\mathrm{keep};p,r)
\]

and

\[
I_s(p,r)=\Delta_s(p,r)-\Delta_s(0,r).
\]

Use percentage points for reported differences. Average seed-level minima and differences, rather than taking the minimum of average group accuracies. The principal question is whether I differs from zero under matched conditions.

| ID | Hypothesis | Main comparison | Result |
|---|---|---|---|
| H1 | Compression alters refit effectiveness | I(40%, Group-DRO) for tuned DFR | +3.25 pp in repository Study 06 (five seeds, crossed 95% interval −13.49 to +18.57 pp) |
| H2 | The interaction depends on recovery | I(p, Group-DRO) − I(p, ERM) | At 40%, −0.22 pp in repository Study 06 (crossed 95% interval −14.77 to +16.01 pp) |
| H3 | DFR sensitivity arises from fit size, regularization or scaling | DFR learning curves and repeated refits | Study 07 found non-monotonic fit-size sensitivity. The effect of scaling remains open. |
| H4 | Balanced logistic loss may sacrifice minimax accuracy | DFR vs last-layer Group-DRO | The archived last-layer Group-DRO refit did worse than tuned DFR on the fixed-epoch pruned cohort. Matched optimization checks remain open. |
| H5 | Recovery induces useful classifier–representation co-adaptation | Keep vs intercept-only vs anchored vs full refit | Threshold tuning helped the fixed-epoch pruned cohort. The historical direction control lost WGA in all three seeds. Intervals for the extra full-refit gain span zero in both cohorts. |
| H6 | Compression changes accessible core/shortcut information | Matched probes and paired background intervention | TBD |
| H7 | Observed patterns generalize or have identifiable limits | Matched replications | TBD |

Primary confirmatory endpoint: I(40%, Group-DRO) using a strong tuned DFR baseline and L1 pruning on Waterbirds. Retain the original fixed-C comparison as a replication endpoint. Define the desired effect threshold before locked testing (provisional material effect: 3 pp). Report uncertainty regardless of magnitude and sign. Treat other severities, recovery effects and methods as secondary unless pre-registered otherwise.

## 2. Repository and experiment infrastructure

### 2.1 Audit existing project

- [ ] Read README, journal review, historical results CSVs, packaged ONNX benchmark, Study 01/02 logs and manifests, and the planned CelebA notebook.
- [ ] Locate existing train, prune, recovery, eval, DFR, export and benchmark utilities.
- [ ] Check checkpoint availability and provenance. Identify exact seed, architecture, weight initialization, group-DRO hyperparameters, snapshot selection criterion and training budget.
- [ ] Check that the three historical seed pairs use the same backbone, scoring rows, class mappings and preprocessing.
- [ ] Identify notebook inputs, pinned Kaggle dataset versions, package versions, any local-only paths and available GPU quotas.
- [ ] Verify whether val_a and val_b were used for checkpoint selection or other tuning in earlier runs. Document historical test exposure.
- [ ] Write `AUDIT.md` with confirmed facts, discrepancies, and adaptations to the plan.

### 2.2 Suggested organization

Integrate with existing project structure. Names below are proposals, not assumptions about current files.

```text
configs/journal/
  datasets/
  models/
  study_04_dfr.yaml
  study_05_factorial.yaml
  study_06_mechanisms.yaml
  study_07_replications.yaml
  study_08_adaptation.yaml
  final_locked.yaml
notebooks/
  journal_03_celeba_classifier_replication_kaggle.ipynb  # existing per overview
  journal_04_protocol_and_dfr_kaggle.ipynb
  journal_05_compression_recovery_kaggle.ipynb
  journal_06_mechanisms.ipynb
  journal_07_external_replication_kaggle.ipynb
  journal_08_classifier_adaptation.ipynb
  journal_09_final_evaluation_and_deployment.ipynb
src/ or existing package/
  data, models, pruning, recovery, heads, metrics, statistics, export
results/journal/
  exploratory/
  confirmation/
outputs/
  journal_study_XX.zip
docs/
  AUDIT.md
  DECISION_LOG.md
  PROTOCOL_LOCK.md
  JOURNAL_RESEARCH_IMPLEMENTATION_PLAN.md
```

### 2.3 Configuration schema

Implement config-driven execution. Resolve actual keys against existing code.

```yaml
study: study_05_factorial
protocol_version: v1
dataset: waterbirds
architecture: resnet18
pretraining: imagenet
training_seeds: [0, 1, 2, 3, 4]  # provisional; preserve existing seed identifiers
source_checkpoint_id: REQUIRED
pruning:
  method: l1_structured
  target_channel_fraction: [0.0, 0.2, 0.4, 0.6]
  dependency_aware: true
recovery:
  objective: [erm, group_dro]
  epochs: REQUIRED_FROM_AUDIT
  optimizer: REQUIRED_FROM_AUDIT
  learning_rate: REQUIRED_FROM_AUDIT
  weight_decay: REQUIRED_FROM_AUDIT
  bn_recalibration: REQUIRED_FROM_AUDIT
heads: [keep, dfr_fixed, dfr_tuned, balanced_l2, last_layer_dro]
split_manifest_id: REQUIRED
head_fit_seed: 1000
head_subsample_seeds: [1000, 1001, 1002, 1003, 1004]
evaluation_partition: development_score
allow_final_test: false
```

Resolve every REQUIRED field before launch. Record realized channel widths, MACs, trainable parameter counts, actual epochs and wall time.

### 2.4 Shared functions and checks

- [ ] Dataset adapter returns image, task label, spurious attribute, group ID and stable sample ID.
- [ ] Model adapter returns logits and exact penultimate features used by the linear classifier.
- [ ] Compression routine returns physically pruned model plus deletion/dependency manifest and effective compute.
- [ ] Recovery routine supports ERM and Group-DRO with common training budget, sampling policy and logged checkpoint selection.
- [ ] Feature extraction freezes parameters and BatchNorm statistics, uses eval mode and deterministic preprocessing.
- [ ] Head fitting consumes cached features only and records solver convergence, intercept, coefficients, preprocessing and exact sample IDs.
- [ ] Metric function computes all group accuracies from predictions and checks for absent groups.
- [ ] Test numerical equivalence of original model logits and extracted embeddings passed through the existing head.
- [ ] Verify model hash and ordered sample IDs agree between matched head runs.
- [ ] Add a smoke test for one batch, then one seed and one configuration before full sweeps.

## 3. Data handling and split protocol

### 3.1 Datasets

| Dataset | Task | Groups | Role |
|---|---|---|---|
| Waterbirds | landbird/waterbird | label × land/water background | main discovery and matched confirmation |
| CelebA | Blond_Hair | label × annotated Male attribute | real-world attribute replication |
| SpuCo Animals | multiclass animal recognition | task label × documented spurious attribute | additional robustness benchmark |
| Optional MetaShift | selected task with predefined environments | benchmark-specific | only if third dataset is unsuitable |

- [ ] Verify published split sizes and exact dataset versions against loaded manifests. Expected Waterbirds train/val/test counts from overview: 4,795 / 1,199 / 5,794.
- [ ] Document CelebA's attribute semantics and limitations. Do not interpret annotation as a definitive gender identity.
- [x] For SpuCo, verify the four class and eight background-group definitions, official split counts, and v1 archive endpoints against the pinned implementation. [Official dataset reference](https://spuco.readthedocs.io/en/latest/user-guide/spuco_datasets.html)
- [ ] Record class/group counts in every partition; ensure nonzero coverage for all evaluated groups.
- [ ] Use dataset-specific preprocessing consistent across conditions.

### 3.2 Splits and leakage prevention

Use available training groups for Group-DRO. For heads, keep separate data for fitting, head hyperparameter selection and exploratory scoring. Where validation is small, use stratified inner cross-validation within the fitting partition and a disjoint score partition, with folds chosen according to the smallest group count. Retain val_a/val_b for compatibility if they meet these requirements. If prior checkpoint selection used a proposed scoring partition, label its use as development, or construct a clean prospective alternative. Do not claim it is independent.

| Partition | Permitted use |
|---|---|
| train | Dense training, pruning calibration using training examples, backbone recovery |
| checkpoint_dev | Training hyperparameter and checkpoint selection |
| head_fit | Head fitting and inner-fold tuning |
| development_score | Exploratory head comparison and method design |
| final_test | Locked evaluation; no tuning or intervention selection |

- [ ] Generate immutable manifests containing sample ID, split, y, spurious attribute, group, fold and seed.
- [ ] Assert disjoint IDs and group coverage. Record overlap with any training or prior selection data.
- [ ] Fit StandardScaler or any transform inside each fitting fold; transform scoring examples using fitted statistics.
- [ ] Keep all fitting samples, hyperparameter trials and selected values in logs.
- [ ] Preserve identical partitions and sampling draws for paired comparisons.
- [ ] Report the available group-label budget for each method (training labels vs held-out labels).
- [ ] Acknowledge previous Waterbirds test exposure. Treat genuinely untouched replication tests as stronger prospective evidence.

## 4. Study 03 — CelebA pilot (already planned)

If the existing notebook has been launched, finish that run and keep its original protocol unchanged for comparison. Otherwise audit before running. This is exploratory replication of the original fixed-C observation.

- [ ] Verify dense ERM/Group-DRO controls and identical L1-pruned 40% backbone with Group-DRO recovery.
- [ ] Compare keep and fixed-C DFR heads on identical embeddings and score rows for every available seed.
- [ ] Save embeddings from both dense and pruned backbones, group labels, IDs, existing classifier parameters and matched predictions so later DFR studies can run on CPU.
- [ ] Record whether dense and pruned controls have equivalent recovery budgets.
- [ ] Keep distillation secondary; avoid enlarging the design until primary comparisons are interpretable.
- [ ] Export `journal_study_03.zip`; record exact nested files and missing artifacts.
- [ ] Summarize effect per seed, per group, and dense–pruned interaction if matched.
- [ ] Classify outcome as positive, negative, heterogeneous or inconclusive. Do not alter the protocol to force replication.

Result: The pruned Group-DRO arm gained 1.75 pp in validation WGA after fixed-C DFR. The historical dense teacher gained 1.82 pp and had a different recovery budget. [Verified CelebA results](JOURNAL_IMPROVEMENTS_REVIEW.md#celeba-development-replication)

Decision: Completed an additional matched CelebA pilot with tuned DFR, saved as repository Study 05. The pruned arm gained 1.70 pp and the dense arm gained 4.51 pp. The −2.81 pp mean interaction changed sign across seeds. [Matched CelebA results](JOURNAL_IMPROVEMENTS_REVIEW.md#matched-dense-and-pruned-comparison-on-celeba)

## 5. Study 04 — DFR correctness and sensitivity (highest priority)

**Compute:** CPU after deterministic feature extraction. Recover historical checkpoint features if unavailable. Use matched dense and 40% L1-pruned models with equivalent recovery. Reuse Study 03 embeddings if their protocol is compatible.

### 5.1 Head baselines

| Head | Definition |
|---|---|
| Keep | Existing classifier jointly trained with backbone; inference only |
| DFR fixed | Reproduce exact prior fixed-C, single-fit balanced protocol |
| DFR reference | Faithful published DFR protocol, including its documented preprocessing, regularization tuning and repeated fitting |
| DFR tuned | Balanced regularized logistic fit with C selected inside head-fit data |
| Balanced L2 | Same balanced fitting data, L2 regularization |
| Weighted logistic | Use all fit samples with weights proportional to 1/n_g; normalize total weight and tune C |
| Last-layer Group-DRO | Frozen embeddings; minimize maximum empirical group loss, with regularization selected on inner validation |
| Intercept-only | Freeze existing weight vector, adjust intercept using fit data |
| Warm start | Initialize from existing classifier; same objective and regularization as full refit |
| Classifier interpolation | Put both classifiers in identical feature/logit coordinates and tune interpolation on development folds |

Warm starting a convex objective with a unique optimum should converge to the same solution as a cold start; use equivalent convergence checks. Early-stopped adaptation must be labeled separately.

### 5.2 Efficient tuning sequence

1. Reproduce fixed-C results and inspect the official DFR implementation for the exact reference settings. Document all deviations.
2. Compare raw and standardized features, L1 vs L2, and C grid [0.0001, 0.001, 0.01, 0.1, 1, 10, 100].
3. Choose C by inner-fold WGA with predefined tie-breakers (mean group accuracy then stronger regularization). Use a coarser grid if samples are too scarce; log it.
4. Compare balanced sample sizes (25%, 50%, 100% of feasible per-group count; 10% only if stable) and 1, 5, 20 repeated fits.
5. Compare subsampling with inverse-group-frequency weighting using all fitting examples.
6. Apply chosen head protocols on held-out development examples. Do not tune from development score repeatedly without logging exploration.
7. Examine differences in fitting sample size, convergence, nonzero coefficients, feature scales and per-group margins.

### 5.3 Implement repeated refits correctly

- [ ] Construct balanced subset by drawing without replacement up to equal count per group; retain IDs and fit seed.
- [ ] Reuse draws across conditions to isolate backbone effects.
- [ ] Use published coefficient averaging and preprocessing where applicable; if each repeat uses a different scaler, convert coefficients and bias to common raw-feature coordinates before averaging.
- [ ] For a standardizer with mean μ and scale σ, raw weights are w_std/σ and bias is b_std − sum(w_raw × μ). Verify logits.
- [ ] Do not silently average probabilities, logits and weights interchangeably.
- [ ] For a two-logit binary classifier, use the difference of class-1 and class-0 logits for signed-margin comparisons.
- [ ] Verify solver convergence and record warnings or failed fits.

### 5.4 Exit decision

| Observed outcome | Next step |
|---|---|
| Strong DFR removes decline | Study regularization, fit-size sensitivity and whether the interaction remains; revise claim |
| Dense and pruned deteriorate similarly | Drop claim of pruning-specific reversal; focus on recovery/refit interaction if worthwhile |
| Last-layer DRO outperforms DFR | Study objective mismatch |
| All refits underperform keep | Study information availability and co-adaptation; evaluate anchoring |
| Effect persists with tuned DFR only after pruning | Prioritize severity/recovery interaction |
| Wide intervals or unstable direction | Add independent seeds and report inconclusiveness |

- [ ] Save `journal_study_04.zip`, including all hyperparameter trials, fitting IDs, paired predictions, estimates and decision log.
- [ ] Record conclusion before expanding GPU workloads.

Result: The matched Waterbirds 0% and 40% comparison found a −4.89 pp mean interaction for tuned DFR under Group-DRO recovery. The 95% interval conditional on the three seeds was −11.44 to +4.21 pp. [Verified Waterbirds results](JOURNAL_IMPROVEMENTS_REVIEW.md#matched-waterbirds-and-tuned-dfr-study)

Decision: Expand the central contrast to five independent parents and the planned severity matrix. Fit-size, inverse-frequency weighting, and full published-protocol replication remain open.

## 6. Study 05 — Matched compression and recovery factorial

**Repository numbering:** Run this section as [Study 06 on Kaggle](notebooks/journal_06_waterbirds_factorial_kaggle.ipynb). Repository Study 05 already identifies the completed matched CelebA pilot. Section 7’s mechanisms are the following phase.

### 6.1 Core matrix

Start from common parent checkpoints within seed. For each recovery regime, include a dense sham-recovery control that receives the same extra training budget, optimizer policy, augmentation, sampling and checkpoint-selection rule as its pruned counterpart. A historical dense checkpoint without equivalent recovery is a separate reference.

| Factor | Core levels |
|---|---|
| Dataset/backbone | Waterbirds/ResNet-18 |
| Pruning method | L1 structured |
| Target severity | 0%, 20%, 40%, 60% |
| Recovery | ERM, Group-DRO |
| Heads | Keep, fixed-C DFR, tuned DFR, strongest diagnostic refit |
| Independent parent/training seeds | 5 initially, aim for 8–10 for key contrast |

Nominally 4 × 2 × 5 = 40 backbone/recovery configurations for one parent-checkpoint strategy. Heads are cheap offline fits. If both ERM and Group-DRO parent checkpoints are varied, that is an additional factor; explicitly separate parent training objective from recovery objective. Start with one common parent per seed (choose based on the original L1 pipeline), extend if necessary.

- [ ] Record baseline checkpoint and parent objective for each run.
- [ ] Obtain pruning indices from training data only, including any group-aware calibration.
- [ ] Propagate channel deletion across convolution, normalization, residual connections and classifier input dimension.
- [ ] Prune the existing classifier consistently with final-channel deletions, ensuring a valid comparison.
- [ ] Log parameter count, actual channel fraction, MACs, and recovery budget. Match realized compute when comparing methods.
- [ ] Evaluate before removal, post-removal/BN recalibration, and after recovery where head compatibility allows.
- [ ] Use consistent BN recomputation policy and calibration data; isolate BN effects if they explain differences.
- [ ] Cache post-recovery embeddings and heads; avoid duplicate training.

### 6.2 Targeted secondary baselines

At 40% (and another severity if a crossover is observed):

- [ ] Random structured pruning using the same layerwise widths.
- [ ] Ordinary Taylor structured pruning.
- [ ] Minimax Taylor under identical widths, calibration and fine-tuning.
- [ ] External group-aware pruning baseline, e.g. FairGRAPE, with any structured adaptation clearly labeled and evaluated at matched budget.
- [ ] ISGP as documented negative-result control; no additional method search unless justified by mechanism.
- [ ] Naturally narrow dense ResNet with comparable width/MACs and comparable training/pretraining. Disclose initialization limitations.
- [ ] Unstructured pruning as compression-type control, reporting sparsity and actual deployed cost separately.
- [ ] INT8 PTQ as precision control; focus on deployment rather than full factorial.

### 6.3 Analysis

- [x] Calculate seed-level Δ and I, including I(40%, Group-DRO).
- [ ] Plot Δ by realized removed MAC fraction, separate recovery panels; dense reference line, mean and paired uncertainty.
- [ ] Plot WGA, mean group accuracy, each group accuracy and identity of worst group across severity.
- [ ] Compare parent checkpoint, immediate prune and recovered stages.
- [ ] Compare matched-width networks to distinguish capacity from pruning history.
- [x] Save `journal_study_06.zip` and record the observed variation.

Result: All five seeds and 40 configurations completed. The primary 40% Group-DRO interaction was +3.25 pp with a seed-and-example 95% interval of −13.49 to +18.57 pp. Tuned DFR improved the pruned arm by +15.42 pp on average and the dense arm by +12.16 pp. The interaction remains unresolved at the 3 pp threshold. [Verified results](JOURNAL_IMPROVEMENTS_REVIEW.md#waterbirds-pruning-and-recovery-factorial)

Decision (23 December 2026): Run a fixed 40-configuration L1 matrix using fresh Waterbirds parent seeds 3–7 and a final-epoch Group-DRO teacher schedule. The historical Waterbirds checkpoints were selected on `val_a`, so their three seeds remain development history outside this new cohort. Stage scores use inherited BN statistics immediately after pruning and use updated statistics after recovery. Evaluate separate BN recalibration and matched-capacity controls in the follow-up phase if the central results justify them. The primary contrast, 3 pp materiality threshold, and validation partitions are set before the run. Return partial archives for troubleshooting only and review the central result once all five seeds are available.

Follow-up decision: Preserve the two Waterbirds cohorts as separate development results. Use the saved group transitions, head coefficients, and private caches for the Section 7 threshold and head-direction checks. Compare fit-size sensitivity against stronger head baselines using the same fitting rows. Treat any association with parent protocol as exploratory until a controlled parent comparison can separate training and checkpoint selection. Keep official test data reserved.

## 7. Study 06 — Mechanistic analysis

**Repository numbering:** Run this phase as [Study 07 on Kaggle](notebooks/journal_07_waterbirds_mechanisms_kaggle.ipynb). Start with paired margins, threshold-only and full refits on the cached 0% and 40% Group-DRO backbones across both Waterbirds development cohorts.

Study 07 verified all six historical and ten fixed-epoch caches from the saved Study 04 and Study 06 outputs. The [Study 04 cache recovery notebook](notebooks/journal_04_waterbirds_cache_recovery_kaggle.ipynb) is available for reproducing the historical caches if the saved output becomes inaccessible.

Use cached embeddings and paired predictions. Select hypotheses based on Study 04 and 05 rather than running every diagnostic indiscriminately.

### 7.1 Group error redistribution and margins

- [x] Compute per-group Δ accuracy, change in WGA, maximum group deterioration, best–worst gap and worst-group switching with near-tie tolerance.
- [x] For each group count correct→incorrect and incorrect→correct transitions; record denominators.
- [ ] Compute signed binary margins y(w·z+b) with labels mapped to ±1; for multiclass use correct-class logit minus largest competing logit.
- [ ] Report quantiles (10th/25th/50th) and empirical CDF of margins per group, fraction below zero.
- [ ] Compare normalized margins in common feature coordinates when scale differs.
- [ ] Report intercept changes, angle/cosine between compatible head vectors, norms, and where example scores cross zero.
- [ ] Compare threshold sweep and intercept-only refit. Tune threshold on development data and freeze before test.

### 7.2 Representation quality and conditioning

Run [repository Study 08 on Kaggle CPU](notebooks/journal_08_waterbirds_representation_probes_kaggle.ipynb) with the same saved Study 04 and Study 06 notebook outputs used for Study 07. Compare 0% and 40% pruning after Group-DRO recovery. Use group-balanced L2 probes for bird identity and separate background probes within each bird class. Report bird-type WGA and background balanced accuracy separately. Tune within `val_b`, score on `val_a`, and keep both parent cohorts separate. Use raw and standardized features, fixed and tuned regularization, and fitting-split covariance diagnostics. The analysis covers post-recovery representations. Pre-recovery probes require separate caches.

Study 08 completed all 16 cached arms. The bird-type probe changed by −14.68 pp in the historical cohort and +1.27 pp in the fixed-epoch cohort. Background probe results also varied by cohort and bird class. In historical models, lower background predictability occurred alongside substantially lower bird-type WGA. Keep the explanation specific to the tested linear probes and post-recovery representations. [Verified Study 08 results](JOURNAL_IMPROVEMENTS_REVIEW.md#waterbirds-representation-probes)

- [ ] Train equally regularized and separately tuned probes for labels, then spurious attributes conditioned on task label using matched sample budgets.
- [ ] Compare per-group probe metrics and class separability pre/post pruning and recovery.
- [ ] Calculate embedding covariance spectrum, effective rank (entropy of normalized nonnegative eigenvalues), feature variances and conditioning; handle small samples and zero eigenvalues.
- [ ] Analyze how standardization or L2 changes the fit gap.
- [ ] Do not infer causal feature removal from linear predictability, rank, attribution or accuracy alone.
- [ ] Recognize that a strong retained linear classifier demonstrates existing accessible decision information; a failed refit alone does not prove representation insufficiency.

### 7.3 Co-adaptation and objective mismatch

- [ ] Compare matched ERM/Group-DRO recovery and matched refit objectives.
- [ ] Compare keep, intercept-only, converged warm/cold starts, constrained/anchored refit and interpolation.
- [ ] Sweep α = 0, 0.1, …, 1 between retained and refit weights and biases after converting to common logits.
- [ ] Check whether scale normalization changes interpolation results.
- [ ] Report group-wise logistic loss and group accuracy separately: minimizing group surrogate loss does not guarantee maximum WGA.

### 7.4 Counterfactual background sensitivity (Waterbirds)

- [ ] Verify foreground masks and valid alternative land/water background assets; use unused or predefined assets consistent with split policy.
- [ ] Construct matched pairs with identical bird pixels, size, position and preprocessing and differing background type.
- [ ] Audit masks and composites manually for edge artifacts or label ambiguity. Document construction and exclusion criteria.
- [ ] Compute paired prediction-flip rate, correct-class margin shift, per-background accuracy and group-conditioned shift.
- [ ] Compare dense/pruned and keep/refit at the same pairs; report paired uncertainty.
- [ ] Interpret results as controlled counterfactual sensitivity within the synthetic intervention, not proof of all real-world causal dependencies.

### 7.5 Optional simple theoretical result

For binary linear heads in a common coordinate system, a prediction can change only if |(w_refit−w_keep)·z + (b_refit−b_keep)| is at least the magnitude of the retained logit (ties need a fixed convention). By Cauchy–Schwarz, the perturbation is bounded by ||w_refit−w_keep||₂ ||z||₂ + |b_refit−b_keep|. Use this to motivate group-wise small-margin risk and an anchored head. Test tightness and predictive usefulness against observed transitions. This elementary bound is explanatory, not a novelty claim by itself.

- [ ] Define which evidence supports or undermines each mechanism; indicate unresolved alternatives.
- [x] Save `journal_study_07.zip` with plots, paired diagnostics, and fit records.

Result: Study 07 verified all 16 backbones. In the fixed-epoch pruned cohort, threshold tuning gained +11.18 pp in WGA over the retained head, and full DFR added an estimated +4.24 pp (crossed interval −1.76 to +11.03 pp). In the historical pruned cohort, full DFR was −5.81 pp relative to threshold-only (crossed interval −13.17 to +0.86 pp). [Verified results](JOURNAL_IMPROVEMENTS_REVIEW.md#waterbirds-threshold-and-classifier-direction-diagnostics)

Decision (23 December 2026): Use the private Study 04 and Study 06 outputs for the eight dense–pruned pairs. Keep the cohorts separate. Tune the threshold and 25%, 50%, and 100% balanced fitting budgets inside `val_b`. Compare retained and archived full refits with threshold-only and a direction control that preserves the fitting score mean and scale. Score on the paired `val_a` examples and report seed-and-example uncertainty. The fitting-budget sweep uses a common unlabeled scaling pool within each fit fold. Defer anchored refitting, probe and covariance analyses, and counterfactual background swaps until the initial diagnostics are reviewed.

Follow-up decision: Use paired label and background probes on the saved 0% and 40% embeddings to evaluate whether the group trade-offs coincide with differences in accessible label and background information. Use identical fit and score rows across matched conditions. Follow with a controlled classifier objective comparison if the probe and group-loss evidence warrants it. Keep anchoring and counterfactual work conditional on that evidence.

## 8. Study 07 — Cross-dataset and architecture replication

Proceed after head protocols and main contrasts are interpretable.

**Next repository study:** Start with MobileViTv3-XS on Waterbirds. Verify the authors' pretrained checkpoint, input preprocessing and physical pruning support before committing a training budget. Match recovery within the architecture and report realized parameters and MACs. Carry forward the retained head, threshold-only adjustment, and tuned DFR. Keep development and held-out evaluation separate. [Authors’ MobileViTv3 repository](https://github.com/micronDLA/MobileViTv3)

Run [repository Study 09 on Kaggle](notebooks/journal_09_mobilevitv3_waterbirds_kaggle.ipynb). The notebook uses the released XS ImageNet checkpoint and a pinned draft timm adapter and converter. Its runtime check requires strict weight loading, finite forward and backward passes, equivalence to an explicitly masked dense model, and reduced physical parameters and counted convolution/linear MACs. If these checks pass, it trains five final-epoch Group-DRO parents and compares dense with physically pruned recovery across the same matched validation rows. Pruning removes 40% of eligible internal expansion channels by L1 magnitude and preserves transformer and block interface widths. Use measured compute for cross-architecture context and interpret the comparison as a new architecture and pruning-scope replication. [Adapter and converter](https://github.com/huggingface/pytorch-image-models/pull/2874)

Study 09 completed the five-seed pilot. Pruning removed 8.71% of parameters and 21.60% of counted convolution/linear MACs. Every retained head predicted waterbird for all scoring examples. The next step is to identify whether the collapse begins in parent training or recovery, then check regularization and parent training length with a 30 versus 60 epoch comparison under a viable optimizer setting. Training length alone is an untested explanation. Keep the Study 09 results as a documented failed baseline and reserve all official test data. [Verified Study 09 results](JOURNAL_IMPROVEMENTS_REVIEW.md#mobilevitv3-xs-waterbirds-pilot)

The Study 09 diagnosis verified collapse in all five parents before recovery. Their median convolution-kernel norm was about 2.9% of initialization, close to the scalar decay-only calculation under the original optimizer configuration. Run the existing [Study 09 notebook](notebooks/journal_09_mobilevitv3_waterbirds_kaggle.ipynb) in repair mode. Change only parent weight decay from 0.3 to 0.0001 and retain 30 parent epochs, five recovery epochs, architecture, data, initialization, and seeds. Log learning curves and stop at any failed baseline check on `val_b`. Keep the old result separate and defer the 60-epoch sensitivity run until the base recipe is viable. [Study 09 diagnosis](JOURNAL_IMPROVEMENTS_REVIEW.md#mobilevitv3-xs-waterbirds-pilot)

The repaired Study 09 passed all parent and recovery checks across five seeds. Tuned DFR changed validation WGA by +4.54 pp on dense and +1.62 pp on pruned MobileViTv3. The paired interaction was −2.92 pp (95% interval −12.92 to +10.74 pp). Keep this as the fixed 30-epoch architecture result. The [same Study 09 notebook](notebooks/journal_09_mobilevitv3_waterbirds_kaggle.ipynb) now also runs a separately scheduled 60-epoch parent comparison with matched pruning and recovery. It embeds the audited 30-epoch predictions and checks the matching scoring rows and recovery draws. Report the 60-minus-30 change in the pruning/refit interaction with paired seed-and-image uncertainty. A partial or nonviable run remains diagnostic. [Repaired Study 09 results](JOURNAL_IMPROVEMENTS_REVIEW.md#repaired-mobilevitv3-training-baseline)

The 60-epoch sensitivity check completed all five matched seeds. The longer schedule gave lower mean WGA across the four head-by-pruning cells. The change in the pruning/refit interaction was +1.42 pp (95% paired interval −13.40 to +12.58 pp). Keep the planned 30-epoch comparison as primary and retain the 60-epoch result in sensitivity analyses. Advance to the planned SpuCo Animals replication. [Verified duration results](JOURNAL_IMPROVEMENTS_REVIEW.md#mobilevitv3-parent-training-duration-sensitivity)

[Repository Study 11](notebooks/journal_11_spuco_animals_kaggle.ipynb) used the original UCLA v1 archives and the official 42,000 training and 2,100 validation rows. It split validation by group into 1,048 fitting rows and 1,052 reporting rows and reserved the official test split. Five pretrained ResNet-18 parents used final-epoch checkpoints after 30 rounds of 4,795 group-balanced draws and weight decay 0.0001. Dense and 40% L1-pruned recovery used five identical rounds of draws per pair. The compared heads were retained, tuned 20-draw one-vs-rest L1 DFR, and multiclass intercept-only. State the draw budget and multiclass head variant when comparing to the binary benchmarks. [Official SpuCo project](https://github.com/BigML-CS-UCLA/SpuCo)

All five SpuCo seeds completed. Tuned DFR changed validation WGA by +2.31 pp dense and −10.77 pp pruned. The paired pruning/refit interaction was −13.08 pp (95% interval −41.54 to +12.31 pp). The 13 scoring images in each minority group limit development precision. Freeze the held-out evaluation protocol and classifier policy before using the official tests. [Verified Study 11 results](JOURNAL_IMPROVEMENTS_REVIEW.md#spuco-animals-multiclass-replication)

| Dataset/backbone | Conditions | Priority |
|---|---|---|
| Waterbirds/ResNet-18 | full factorial and mechanisms | existing anchor |
| CelebA/ResNet-18 | dense, 40%, additional severity if justified; both recovery objectives if interaction requires | high |
| SpuCo Animals/ResNet-18 | dense and 40% equivalent compute, tuned DFR, keep and diagnostic refit | high |
| Waterbirds/MobileViTv3 | matched dense and structured-pruned recovery; keep and tuned DFR | high |
| Waterbirds/ResNet-50 | within-family scale control if resources allow | optional |
| CelebA/second backbone | focused replication | optional |

- [x] Confirm exact MobileViTv3 implementation, classifier interface, pretrained weights and structured pruning support. Use dependency-aware CNN/hybrid channel pruning with architecture-specific constraints; avoid arbitrary transformer-unit removal.
- [x] Establish a viable dense MobileViTv3 parent protocol and verify that retained-head predictions remain non-degenerate after matched recovery. Repaired Study 09 met both checks in all five seeds.
- [ ] Measure realized MACs and params. Compare within each architecture first; equal nominal pruning ratios need not imply equal compute reduction.
- [ ] If the chosen hybrid architecture is infeasible, document reason and use a supported MobileNetV3 or ResNet-50 alternative.
- [ ] For multiclass DFR, use multiclass logistic regression configured consistently across conditions, preserving exact class ordering.
- [ ] Use at least five seeds for central confirmation when feasible; three-seed transfer pilots remain exploratory.
- [ ] Keep methods and fitting rules fixed between datasets while tuning allowed hyperparameters with the same per-dataset protocol.
- [ ] Interpret heterogeneous or null effects as boundary conditions. Avoid claiming universal harm.
- [ ] Save `journal_study_07.zip` with each dataset/architecture manifest and a replication summary.

Result: TBD
Decision: TBD

## 9. Study 08 — Intervention or practical decision rule

Only pursue if there is evidence of systematic refit failure or meaningful selection uncertainty. A simple validated rule may be more useful than a complex new method.

### 9.1 Anchored classifier refitting

For frozen features z, retained weights W₀ and bias b₀, consider

\[
\min_{W,b}\;\max_g\widehat L_g(W,b)+\lambda\|W-W_0\|_F^2+\lambda_b\|b-b_0\|_2^2.
\]

Also implement a mean-group-loss variant. Use binary or multiclass cross-entropy consistently. Compare against ordinary zero-centered regularization, warm starts, interpolation, and last-layer Group-DRO without anchoring. Try λ in [0, 0.001, 0.01, 0.1, 1, 10] as an initial grid; specify feature scaling and loss normalization before tuning. If features are standardized, transform retained coefficients consistently before anchoring. Tune on inner validation; ensure stable solver behavior.

### 9.2 Classifier selection

Candidate set: keep, tuned DFR, interpolated classifier and anchored classifier. Compare:

- Always keep.
- Always DFR.
- Pick highest validation WGA.
- Pick highest validation average accuracy.
- Optional conservative rule: replace only when a pre-specified paired improvement criterion is satisfied.

Use the same annotation/validation budget across decision rules. To learn any meta-rule, train only on development models and test on disjoint datasets/architecture or model families where practicable. A simple validation-WGA rule is a mandatory comparator.

Retrospective oracle regret on locked test:

\[
R=\max_{h\in\mathcal H}W_{test}(h)-W_{test}(h_{selected}).
\]

The oracle is only for evaluation. Report regret, fraction of harmful replacements, average/WGA trade-off, robustness gain, worst-group changes, fitting cost, and uncertainty. Evaluate generalization to other datasets and severities. Do not call anchoring novel without a related-work comparison.

- [ ] Implement/test simple baselines first.
- [ ] Retain intervention only if it provides reproducible value over validation-based selection.
- [ ] Save `journal_study_08.zip` and record whether methodological or empirical paper positioning is justified.

Result: TBD
Decision: TBD

## 10. Metrics and statistical analysis implementation

### 10.1 Required per-run metrics

| Metric | Definition/reporting |
|---|---|
| WGA | minimum accuracy across predefined groups |
| Overall accuracy | total correct / total sample count; note natural vs balanced distribution |
| Mean-group accuracy | unweighted mean of group accuracies |
| Group accuracies/counts | all groups, correct and total |
| Gap | max group accuracy − min group accuracy |
| Worst group | group ID(s) attaining minimum; define near-tie reporting |
| Maximum group deterioration | max_g(A_keep,g − A_refit,g), also report clipped nonnegative harm if desired |
| Prediction transitions | paired correct↔incorrect counts by group |
| Classifier effects | Δ and interaction I in pp |
| Error rates | group-conditioned correctness and demographic-attribute-stratified FPR/FNR where denominators exist |
| CelebA fairness | equal opportunity and equalized-odds difference across annotated attribute values, if making fairness claims |
| Calibration | optional ECE/Brier, preferably group-wise with adequate counts |
| Efficiency | parameters, MACs, artifact bytes, latency, memory where measurable |

Equal opportunity compares TPR across attribute values; equalized odds includes both TPR and FPR disparities. Define handling of multiclass and empty denominators. For Waterbirds emphasize subgroup robustness, not social fairness.

### 10.2 Statistical procedure

- [ ] Keep independently trained backbone/recovery seeds as the unit of between-model variation. Repeated heads and duplicated controls are not independent backbone seeds.
- [ ] Save per-seed Δ and I, mean, sample SD, all raw scores and 95% intervals.
- [ ] Use paired stratified example bootstrap within groups, identical draws across classifiers and shared evaluation images across seeds. Recompute WGA in every resample.
- [ ] Report example-only intervals as conditional on fixed trained models.
- [ ] For combined uncertainty, implement crossed bootstrap of paired seeds and within-group example IDs, preserving all model/refit pairing. If refit draws vary, average within backbone or model their nested variation.
- [ ] Suggested bootstrap replicates: 10,000 after profiling; record RNG seed and method.
- [ ] For independent paired seeds use exact sign test or a paired randomization analysis with documented assumptions. With three same-direction seeds, two-sided sign-test p = 0.25. Small-n and bootstrap limitations must be explicit.
- [ ] Distinguish confidence interval including zero from equivalence. If using an equivalence claim, predefine margin and test accordingly.
- [ ] Report primary contrast separately; Holm-correct a defined family of secondary tests if making multiple significance claims.
- [ ] Use pilot variability to estimate needed seed count and achievable interval width; avoid post-hoc stopping based on significance.
- [ ] Report effect size, uncertainty and practical relevance together.

### 10.3 Output schemas

Use stable columns, with separate summary and example-level data. Include IDs for artifacts when applicable.

```text
runs.csv:
study_id,run_id,dataset,dataset_version,architecture,parent_id,train_seed,
parent_objective,prune_method,target_prune,realized_prune,macs,params,
recovery_objective,recovery_steps,checkpoint_id,head_method,head_fit_seed,
head_config_id,split_id,eval_split,checkpoint_hash,wga,overall_acc,mean_group_acc,
worst_group_id,status

group_metrics.csv:
run_id,group_id,label,attribute,n,correct,accuracy

predictions.parquet:
run_id,sample_id,y,group_id,pred,logit(s),probability_if_used

head_trials.csv:
head_config_id,run_id,fold,fit_seed,regularization,C,scaler,fit_n,score_wga,
score_mean_group,convergence,selected

paired_effects.csv:
dataset,arch,seed,prune_method,prune_level,recovery,head_refit,delta_pp,
dense_delta_pp,interaction_pp

deploy.csv:
run_id,hardware,runtime,threads,batch,precision,artifact_bytes,macs,params,
latency_mean_ms,latency_p50_ms,latency_p95_ms,wga,max_abs_logit_error
```

Feature caches require dataset, checkpoint, split and extractor hashes plus ordered IDs.

## 11. Kaggle execution strategy and artifact contract

### 11.1 Notebook template

- [ ] Setup dependency versions and deterministic seeds.
- [ ] Assert input datasets/checkpoints and validate manifests.
- [ ] Print resolved config and estimated job count.
- [ ] Smoke test data, model, pruning dependencies and metrics.
- [ ] Run by seed/config with checkpointing, explicit resume behavior and failure logs.
- [ ] Cache embeddings; run offline head fitting and stats without GPU if possible.
- [ ] Generate study tables and diagnostic plots.
- [ ] Validate outputs and pack archive before session ends.

Use one notebook per coherent study, split long GPU sweeps by seed or condition, and merge using manifest IDs. Ensure repeated runs do not overwrite historical output. Skip a completed run only after validating its config/hash and expected outputs. Estimate runtime from the first configuration. Batch notebook jobs according to the available Kaggle GPU quota rather than assuming a fixed runtime.

### 11.2 Required archive contents

```text
journal_study_XX/
  manifest.json
  resolved_configs/
  dataset_splits/
  checkpoints/           # or precise immutable input checkpoint references
  pruning_manifests/
  embeddings/            # if feasible; otherwise regenerate from pinned references
  heads/
  results/
  predictions/
  plots/
  logs/
  environment.txt
  checksums.sha256
  SUMMARY.md
```

- [ ] Manifest includes Git commit or source hash, study ID, dataset versions, run IDs, seeds, dependencies, hyperparameters, data split IDs, device, timing and failures.
- [ ] Validate schema, expected run count, no duplicate keys, finite predictions, group counts, matching IDs, checkpoint hashes and zip integrity.
- [ ] Save plot sources, not only images.
- [ ] Record failed/skipped jobs and reasons; do not silently filter.
- [ ] Maintain a local copy or immutable Kaggle artifact with checksum.

## 12. Study 09 — Locked final test and deployment

### 12.1 Protocol lock

The [Study 12 preflight](AUDIT.md) passed for all 36 frozen models. The notebook replayed validation scores and checked feature extraction before writing its receipt. Run the same [Study 12 notebook](notebooks/journal_12_locked_heldout_evaluation_kaggle.ipynb) in test mode with the saved private Study 05, Study 06, repaired 30-epoch Study 09, and Study 11 outputs. Test mode must reproduce the preflight receipt before scoring the official test splits. The repaired run completed all 36 models and the final archive was verified. [Final run audit](AUDIT.md)

- [x] Write [the held-out evaluation protocol](PROTOCOL_LOCK.md) before final test evaluation.
- [x] Specify the primary endpoint, model list, seeds, splits, pruning methods, fitting policy, statistical procedure, and failure rules. The [model and policy manifest](configs/journal/locked_test_arms.json) records the 36 development-selected arms.
- [ ] Commit or hash configs and analysis code.
- [x] Freeze head selection rules and per-model choices using development data.
- [ ] Evaluate all specified final runs once; document any bug-related rerun and its scope.
- [ ] Produce primary tables with per-seed results and group sample counts.

### 12.2 Deployment comparison

[Study 13](notebooks/journal_13_deployment_kaggle.ipynb) implements this comparison on Waterbirds with the five frozen Study 12 seeds. Compare both archived heads on each dense and pruned ResNet-18 in FP32 and static convolution INT8, and on dense FP32 MobileViTv3-XS. INT8 convolutions use one shared train-only calibration set of 192 images (48 per group). The head runs inside the artifact in the precision of the saved coefficients. Check FP32 parity against PyTorch validation logits and Study 12 test predictions. Time one thread on one CPU core with 50 warm-ups and 500 measured calls across three shuffled rounds. Report peak process RSS with a separate worker baseline. Use the stored per-seed paired results and group metrics when interpreting the mean Pareto frontier. The timed input starts at the normalized 224x224 tensor and the measured CPU is the Kaggle host.

Matched conditions only, where export is feasible:

| Configuration | Head policy |
|---|---|
| Dense FP32 | keep / tuned DFR |
| Dense static INT8 | equivalent selected or predefined head |
| Structured FP32 | keep / tuned DFR |
| Structured static INT8 | equivalent selected or predefined head |
| Naturally compact model | same selection protocol |

- [ ] Export an end-to-end ONNX model including actual classifier and preprocessing assumptions. If a separate FP32 head is required, label mixed precision and report entire pipeline.
- [ ] Use static PTQ calibration examples from permitted training/calibration data only; document count, distribution, backend and quantization settings.
- [ ] Check floating-point export vs PyTorch on fixed examples. Record maximum logit difference, accuracy and group prediction agreement.
- [ ] Compare quantized predictions and group metrics with actual FP32 counterpart.
- [ ] Benchmark identical hardware, runtime, thread count, batch size, input shape, preprocessing boundary, warm-up and repetition count.
- [ ] Suggested start: one CPU thread, batch 1, 50 warm-ups and 500 measured inferences; record repeated timing sessions and operating conditions.
- [ ] Measure full artifact bytes, mean/p50/p95 latency and peak memory if reliable. MACs and zeros are proxies, not latency.
- [ ] Plot WGA vs empirical latency and WGA vs full artifact bytes; identify Pareto-dominated configurations.
- [ ] Include dense INT8 as strong practical baseline, given historical near-preservation of WGA and substantial speedup.
- [ ] Report full end-to-end model metrics separately from backbone-only measurements.

Result: Study 13 completed and verified all 50 artifacts. Report group accuracy, one-thread Kaggle CPU latency, and full artifact size. The RSS measurements were identical across all workers and do not support a memory comparison. [Verified deployment results](AUDIT.md#study-13-deployment-results)

Decision: Use the frozen deployment results in the manuscript and limit hardware claims to the measured Kaggle CPU and preprocessing boundary.

## 13. Figures, tables and manuscript plan

| Item | Content |
|---|---|
| Figure 1 | Dense/pruned → matched recovery → keep/refit design |
| Figure 2 | Δ vs retained MACs, recovery curves, uncertainty |
| Figure 3 | Per-group transitions and signed-margin distributions |
| Figure 4 | DFR fit-size, C and normalization sensitivity |
| Figure 5 | Counterfactual background flip rates and margin shifts |
| Figure 6 | Replication of I across datasets/backbones |
| Figure 7 | WGA vs measured latency/size and Pareto frontier |
| Table 1 | Related work and precise differentiated research question |
| Table 2 | Datasets, task/group definitions and partition counts |
| Table 3 | Factorial results with WGA, average and individual groups |
| Table 4 | Strong head baselines and sensitivity |
| Table 5 | Mechanism intervention/selection results and regret |
| Table 6 | Deployment results |
| Appendix | All seed results, configs, ISGP and distillation negative results, folding/export validation, additional baseline details |

### Claims checklist

- [ ] Abstract states the actual supported interaction and its limits.
- [ ] Intro explains why existing DFR reductions after Group-DRO are known and identifies what structured compression adds.
- [ ] Methods fully specify split, pruning dependencies, group-aware labels and compute budgets.
- [ ] Results report matched controls and uncertainty, not comparisons across incompatible protocols.
- [ ] Discussion distinguishes sampling/regularization sensitivity, objective mismatch, geometry and co-adaptation.
- [ ] Avoid claiming causal shortcut removal based on accuracy or probes alone.
- [ ] Discuss limited benchmarks, annotations, pretraining, compute, seed variability and test exposure.
- [ ] Include code/data availability, reproduction config, and artifact integrity information.
- [ ] Revise existing Word manuscript only after core findings and structure are settled.

## 14. Literature and positioning checklist

Verify cited metadata and read complete method sections before writing the final manuscript. These sources were identified during the review.

| Reference | Action |
|---|---|
| Hooker et al., [What Do Compressed Deep Neural Networks Forget?](https://arxiv.org/abs/1911.05248) | Cite disparate example effects of compression |
| Hooker et al., [Characterising Bias in Compressed Models](https://arxiv.org/abs/2010.03058) | Position subgroup degradation |
| Lin et al., [FairGRAPE](https://arxiv.org/abs/2207.10888) | Compare fairness-aware gradient pruning |
| Izmailov et al., [On Feature Learning in the Presence of Spurious Correlations](https://arxiv.org/abs/2210.11369) | Compare Group-DRO vs ERM feature probes; note prior DFR degradation after robust training |
| Kirichenko et al., [Last Layer Re-Training is Sufficient for Robustness to Spurious Correlations](https://openreview.net/forum?id=THOOBy1uWVH) and [official implementation](https://github.com/PolinaKirichenko/deep_feature_reweighting) | Reproduce and describe strong DFR |
| Park et al., [Training Debiased Subnetworks With Contrastive Weight Pruning](https://openaccess.thecvf.com/content/CVPR2023/papers/Park_Training_Debiased_Subnetworks_With_Contrastive_Weight_Pruning_CVPR_2023_paper.pdf) | Discuss subnetworks and pruning for shortcut mitigation |
| [Is Last Layer Re-Training Truly Sufficient for Robustness to Spurious Correlations?](https://arxiv.org/abs/2308.00473) | Discuss known limitations and medical-domain evidence |
| Le et al., [Out of Spuriousity](https://openreview.net/forum?id=EEeVYfXor5) | Discuss subnetwork extraction, tuning and last-layer controls |
| [An XAI-Based Analysis of Shortcut Learning in Neural Networks](https://link.springer.com/chapter/10.1007/978-3-032-08327-2_20) | Closely related DFR, neuron pruning and architecture analysis |
| Hill et al., [On the Unreasonable Effectiveness of Last-layer Retraining](https://openreview.net/forum?id=h81ztbrkFb) | Discuss held-out group balance, fitting-set construction and competing explanations |
| [Towards Mitigating More Challenging Spurious Correlations](https://arxiv.org/abs/2306.11957) | Verify SpuCo benchmark protocol |

- [ ] Check any newer directly overlapping work before submission.
- [ ] Do not claim first-ever DFR failure, first compression bias study, or first shortcut pruning study.
- [ ] Explain what can be established specifically about physical channel compression, recovery, matched head comparisons and mitigation.

## 15. Decision gates and resource priorities

| Gate | Evidence to review | Decision (fill in) |
|---|---|---|
| A — baseline validity | Reproduced fixed-C result and strong DFR controls, matched dense control | TBD |
| B — central interaction | Seed-level I, severity and recovery effects | Complete initial matrix. Interaction remains inconclusive across five seeds. Advance to targeted diagnostics before choosing additional confirmation runs. |
| C — mechanism | Distinguishing experiments for leading alternatives | Threshold and direction diagnostics complete. Representation probes and objective checks remain open. |
| D — generalization | CelebA, third benchmark and alternate architecture | TBD |
| E — useful intervention | External performance, simple-baseline comparison and regret | TBD |
| F — final submission | Locked results, code and deployment benchmarks, reviewed claims | TBD |

If the fixed-C finding disappears under stronger controls, pivot to the documented sensitivity or objective-mismatch result only if it is systematic and useful. If compression adds no material interaction, remove the pruning-specific claim. If the effect varies across datasets, explain boundary conditions.

### Minimum viable expanded study

The priorities are recommended standards rather than formal venue requirements.

- [ ] Strong matched dense/pruned DFR protocols with seed uncertainty.
- [ ] Severity sweep, ERM/Group-DRO recovery and meaningful capacity/pruning controls.
- [ ] Mechanistic discrimination of at least the leading explanations.
- [ ] Two external dataset replications and a different backbone family.
- [ ] A practical conclusion or method that beats or informs simple baselines.
- [ ] Locked final evaluation and measured efficiency.

### Lower-priority work

ISGP tuning, additional distillation variants, detailed head-folding optimization, large architecture collections and unstructured/quantization factorials may be omitted or moved to appendix unless evidence directly supports the central question.

## 16. Blank progress tracker

| Study | Owner | Started | Finished | Archive/checksum | Key result | Status |
|---|---|---|---|---|---|---|
| 03 CelebA pilot | | | | [Study 03 ZIP](outputs/journal_study_03.zip) | +1.75 pp pruned fixed-C refit effect | Completed |
| 04 DFR and protocol | | | | [Study 04 ZIP](outputs/journal_study_04.zip) | −4.89 pp matched primary interaction | Initial comparison complete |
| 05 Matched CelebA pilot (repository number) | | | | [Study 05 ZIP](outputs/journal_study_05.zip) | +1.70 pp pruned tuned refit effect | Completed |
| Waterbirds factorial (repository Study 06) | | 2026-12-23 | 2026-12-23 | [Study 06 ZIP](outputs/journal_study_06.zip) | +3.25 pp primary interaction with wide uncertainty | Completed and audited |
| Mechanisms (repository Study 07) | | 2026-12-23 | 2026-12-23 | [Study 07 ZIP](outputs/journal_study_07.zip) | +11.18 pp threshold gain on fixed-epoch pruned models | Initial diagnostics completed and audited |
| 07 Replication | | | | | | Pending |
| 08 Adaptation | | | | | | Pending |
| 09 Final evaluation | | | | | | Pending |
| Manuscript | | | | | | Pending |

### Decision log template

```text
Date:
Study and protocol version:
Evidence / run IDs:
Observed results with uncertainties:
Alternative explanations:
Decision:
Change to next experiment:
Expected cost:
Impact on claims:
Approved final-test exposure (if any):
```

### Immediate next actions

- [x] Map the existing notebooks and output archives to the planned experiments.
- [x] Complete and verify Study 03 and the matched CelebA follow-up.
- [x] Run Study 04 matched Waterbirds controls and tuned DFR, and review the seed-level interactions.
- [x] Run the Waterbirds factorial on Kaggle and audit all five seeds before selecting mechanism experiments.
- [ ] Use the matched Waterbirds validation caches to compare group transitions, signed margins, fitting budgets, and threshold-only versus full refits.

**Current recommendation:** Expand the project around the classifier-retention/refit interaction. Establish the interaction with strong controls before investing heavily in new architectures or pruning algorithms.
