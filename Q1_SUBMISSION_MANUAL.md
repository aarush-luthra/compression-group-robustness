# Retain, adjust or refit after structured pruning?

## A research and submission manual for the Waterbirds, CelebA and SpuCo Animals study

**Prepared 24 December 2026 · Starting point — Studies 01–13 · Recommended decision — Major revision before submission**

The most valuable next result would explain why changing the decision threshold recovered almost all the observed improvement on one pruned Waterbirds cohort while refitting hurt the pruned SpuCo classifiers. The paper can succeed as a carefully bounded empirical study even if the primary interaction stays uncertain. Its value will depend on how well it distinguishes competing explanations and what readers can decide from the evidence.

**Use this file as the working specification.** Keep the historical plan as a record. Study numbers here follow the December 24 handoff. Studies 14–18 and every new filename, compute allocation and decision rule below are proposals. No new training or test evaluation has been performed. Expected patterns are hypotheses to discriminate, never thresholds that a run must achieve to be kept. No procedure can guarantee acceptance or eliminate editorial judgment.

### First working session

1. Copy the original ZIPs into a read-only evidence directory. Start the [inventory](#section-2) and save the member list. If final files are unavailable, complete the development checks while recovering them.
2. Identify the exact intercept rule in the frozen registry, then map one Waterbirds cohort into the [normalized prediction schema](#section-5).
3. Run the toy test and regenerate the five interactions. Match the original mean and uncertainty before adding new experiments.
4. Open the [tracker](#section-20). Record the first unresolved discrepancy, its owner and the source that can settle it. Start the [head decomposition](#section-6) before committing to more training.

### Evidence boundary

- **Reported** means transcribed from `PROJECT_RESEARCH_HANDOFF.md`. The final numerical tables, locking chronology and deployment claims need reconciliation with the original outputs.
- **Recalculated** means arithmetic on the rounded handoff values. Replace with full-precision output from the supplied analysis recipe before publication.
- **Code-inspected** means the matching [development repository](https://github.com/aarush-luthra/compression-group-robustness) or its embedded notebook source was inspected. The public branch can change. Establish the exact executed version with hashes. It cannot establish what a private Kaggle job ran.
- **Proposed** means the procedure has yet to be executed or confirmed. Mark changes and failures in a dated log.
- The workspace contains the handoff, earlier overview and earlier plan. It lacks the actual final ZIPs, executed final notebooks, private checkpoints, final logs, figures and manuscript. A reference to a file in the handoff does not supply its contents. The public paths checked for the final archive, protocol and notebook were unavailable. Sections 2 and 3 describe how to close this gap locally without another outside audit.

### Navigation

| Work | Sections |
|---|---|
| Set the claim, scope and minimum workload | [1](#section-1) |
| Recover evidence and reproduce the locked experiment | [2](#section-2)–[3](#section-3) |
| Define the statistical analysis and implement verification | [4](#section-4)–[5](#section-5) |
| Analyze existing decisions before spending GPU time | [6](#section-6) · Study 16 |
| Test the low-rank training explanation | [7](#section-7) · Study 14 |
| Test the SpuCo fitting and pretraining explanations | [8](#section-8) · Study 15 |
| Test whether conclusions extend beyond L1 pruning | [9](#section-9) · Study 17 |
| Decide how far to pursue mechanisms or a new method | [10](#section-10) |
| Reconstruct deployment evidence | [11](#section-11) |
| Distinguish this work from the strongest alternatives | [12](#section-12) |
| Budget, execute and freeze follow-up work | [13](#section-13) |
| Build manuscript, tables, figures and supplement | [14](#section-14)–[15](#section-15) · Study 18 |
| Journal selection, data release, ethics and submission | [16](#section-16)–[17](#section-17) |
| Conduct a final independent check and handle revisions | [18](#section-18)–[19](#section-19) |
| Copy-ready study forms and release checklist | [20](#section-20) |

---

<a id="section-1"></a>

## 1. Decide which paper the evidence can support

### 1.1 Preserve the original question

**Primary historical question.** For a fixed parent checkpoint and matched Group-DRO recovery, does physically removing 40% of eligible channels by L1 magnitude change the worst-group benefit of replacing the recovered classifier with tuned deep feature reweighting (DFR)?

**Primary configuration.** Fresh Waterbirds ResNet-18, seeds 3–7, unpruned control with the same additional recovery versus 40% target, 20-fit standardized L1 head. Verify these details against the lock. Keep the originally specified endpoint first even if another result is more exciting.

**Recommended follow-up question.** What portion of the observed performance change can be obtained by moving the operating threshold, what additional benefit comes from a full refit, and how sensitive are both to the parent training recipe and the fitting data?

**Practical question.** At a stated accuracy, WGA, latency or storage constraint, which model and classifier would a practitioner have selected using development data? Evaluate that choice on the frozen candidates. A retrospective test frontier illustrates trade-offs. It cannot validate a new model-selection strategy.

### 1.2 Starting scoreboard

All WGA entries are percentages. Effects and intervals are percentage points (pp). These are reported Study 12 values, rounded separately.

| Cohort | Seeds | Dense native / intercept / DFR | Pruned native / intercept / DFR | DFR gain dense / pruned | Interaction with crossed 95% interval |
|---|---:|---|---|---|---|
| Waterbirds ResNet-18 | 5 | 54.65 / 66.11 / 71.18 | 52.76 / 68.66 / 70.28 | +16.54 / +17.52 | +0.99 [−11.65, +10.88] |
| CelebA ResNet-18 | 3 | 72.22 / 77.96 / 75.74 | 75.00 / 75.00 / 76.11 | +3.52 / +1.11 | −2.41 [−5.90, +1.71] |
| Waterbirds MobileViTv3-XS | 5 | 76.64 / 80.99 / 83.07 | 61.43 / 66.04 / 67.12 | +6.43 / +5.69 | −0.74 [−5.47, +3.60] |
| SpuCo Animals ResNet-18 | 5 | 76.88 / 72.96 / 74.68 | 63.96 / 59.68 / 54.36 | −2.20 / −9.60 | −7.40 [−12.32, −1.64] |

A paired interaction can be near zero when both interventions help substantially. Equally, a large pruning loss can coexist with little change in the value of refitting. On MobileViTv3, the DFR-equipped pruned model trails the corresponding dense model by 15.95 pp WGA, even though the interaction is only −0.74 pp. These are different scientific questions. Report both.

### 1.3 Choose a route before expanding the workload

| Route | Evidence needed | Defensible conclusion | Claim to avoid |
|---|---|---|---|
| Focused empirical paper, preferred | Reproduced final numbers, per-seed decomposition, credible parent control, SpuCo head controls, documented limitations | Head choice changes attainable robustness and utility under specified pipelines. The primary compression interaction is uncertain. | Universal harm, universal preservation, causal removal of shortcuts |
| General structured-pruning study | Focused package plus a width-matched alternative pruning rule and preferably random channel selection | Behavior for the tested criteria and compression budgets | Generalization to all sparse or quantized networks |
| Training-mechanism study | Matched decay intervention, feature diagnostics, independent development replication, competing explanations | Sensitivity to an explicit parent intervention in the tested setting | Causal mediation by effective rank from correlation alone |
| Clean external generalization | Overlap-controlled SpuCo cohort or genuinely independent benchmark and locked analysis | Transfer under stated pretraining and sampling conditions | Uncontaminated transfer from the current SpuCo table |
| New recovery method | Simple baselines, identical label budgets, nested selection, independent evaluation, overhead and failure analysis | Improvement for a defined deployment decision | New algorithm from ordinary regularization alone |

**Stop expanding** once the selected route has an auditable result, an explanation commensurate with the design, and a practical implication. If the central follow-ups all reduce to known effects and provide no useful distinction, consider a replication or lower-risk empirical venue. Adding unmotivated datasets is unlikely to solve that problem.

### 1.4 Priority and completion criteria

| Priority | Action | What counts as completion |
|---|---|---|
| P0 | Recover and validate Studies 12–13 | Every quoted number traces to an artifact, script, run and unrounded value. Any remaining unavailable result is withdrawn or clearly labeled. |
| P0 | Recalculate effects, uncertainty and overall accuracy | One reproducible invocation generates all primary estimates and unit tests pass. |
| P0 | Reconcile head definitions and parent selection | Methods table distinguishes variants and budgets. No historical comparison is presented as matched. |
| P1 | Study 16 decomposition and seed analysis | Both arms, all cohorts, uncertainty, group transitions and utility costs displayed. |
| P1 | Study 14 parent sensitivity | Matched viable reference, spectrum verification, all seeds and failure rates. Without it, narrow to the observed training recipe and expect a substantial baseline objection. |
| P1 | Study 15 SpuCo controls | Sampling, regularization and classifier formulation varied separately. Pretraining limitation handled explicitly. |
| Conditional | Study 17 | Required for a broad pruning-method claim. Otherwise name L1 and its architectural constraints in title or abstract. |
| Conditional | Matched initialization, backgrounds, hardware, new policy | Required only for the corresponding stronger claims in §§8–11. |
| P0 | Study 18 release | Regenerated figures and tables, complete manuscript, compliant release package and journal-specific checks. |

---

<a id="section-2"></a>

## 2. Recover and freeze the original evidence

### 2.1 Retrieve the actual inputs once

Use the original private Kaggle output versions and the local repository. Preserve the contents in a read-only snapshot. The release package should contain only redistributable material.

| Priority | Files to collect | What to verify |
|---|---|---|
| 1 | `journal_study_12_final.zip`, `journal_study_12_final_partial.zip`, `journal_study_12_preflight.zip` | Exact hashes, members, chronological order, 36 backbones, scoring code and model registry |
| 1 | `journal_study_13_deployment (1).zip`, runtime adapter, original ONNX export config | Actual deployment ZIP versus adapter, per-artifact bytes, sessions, prediction keys |
| 1 | `PROTOCOL_LOCK.md`, `configs/journal/locked_test_arms.json`, latest `AUDIT.md`, source snapshots, executed notebooks 12 and 13 and logs | Timestamp before first test access, exact pinned versions, bootstrap program, selection settings, repair diff |
| 2 | Studies 04, 05, 06, 07, 08, repaired 09, 11, plus Study 03 parent and split fingerprints | Development history, labels, parent and feature identities, refit draws, trial scores and group definitions |
| 2 | Original, diagnosis and duration Study 09 archives | Failed baseline, reason for repair, 30- versus 60-epoch decisions |
| 3 | Historical phase CSVs, split JSON, Studies 01–02, code revisions | Original observation, historical controls and discrepancies |
| Private | Frozen checkpoints, cache IDs, features, training scripts, dependency wheels or lock files | Reconstruct inference or rerun head controls locally. Do not publish by default. |

Original archive expectations copied from the handoff. A matching hash establishes file identity with that record. It does not prove the analysis was correct.

| File | Members | Expected SHA-256 |
|---|---:|---|
| Study 12 final | 35 | `e98da75de43e64d9c50ffb08c53b1080612d09ca2293b3dd4780b73dd9f1a131` |
| Study 12 partial | 27 | `14a27c16712aed9d1a3ce30d40bd116d3bd25d132c0663e299caf4d2b953aea5` |
| Study 12 preflight | 3 | `9bef676ca4793554b6ec418cc47650ee8eefa1345edba84f9d4446dfabe19745` |
| Study 13 deployment | 209 | `4d94e7078fe147c888cfc82fdc7c18eef558d144ec6c33e7e194bff28986fa1d` |

### 2.2 Inventory script

Save the following as `inventory.py` in your analysis directory. Run `python inventory.py evidence/original` on the directory containing the four named ZIPs. It reads without extracting. If the browser appended a different suffix, map the filename explicitly after confirming identity.

```python
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from collections import Counter
import sys

def digest(path):
    h = sha256()
    with path.open("rb") as reader:
        for block in iter(lambda: reader.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

expected = {
    "journal_study_12_final.zip": (35, "e98da75de43e64d9c50ffb08c53b1080612d09ca2293b3dd4780b73dd9f1a131"),
    "journal_study_12_final_partial.zip": (27, "14a27c16712aed9d1a3ce30d40bd116d3bd25d132c0663e299caf4d2b953aea5"),
    "journal_study_12_preflight.zip": (3, "9bef676ca4793554b6ec418cc47650ee8eefa1345edba84f9d4446dfabe19745"),
    "journal_study_13_deployment (1).zip": (209, "4d94e7078fe147c888cfc82fdc7c18eef558d144ec6c33e7e194bff28986fa1d"),
}
for name, (count, fingerprint) in expected.items():
    p = Path(sys.argv[1]) / name
    if not p.is_file():
        print("MISSING", name)
        continue
    if digest(p) != fingerprint:
        raise ValueError(f"Different archive version: {name}")
    with ZipFile(p) as z:
        members = [m.filename for m in z.infolist() if not m.is_dir()]
        if len(members) != count or max(Counter(members).values()) != 1:
            raise ValueError(f"Member count or name collision: {name}")
        bad = z.testzip()
        if bad is not None:
            raise ValueError(bad)
        print("MATCH", name, len(members))
        for m in sorted(members):
            print("  ", m)
```

Treat a missing file as an open item. If the correct archive has been repackaged, compare member names and member hashes against the original manifest. Save an explanation of any conversion. Keep the original checksum list unchanged.

### 2.3 Record chronology and provenance

Create a machine-readable ledger with one row per job. Record dates in UTC and job links privately. A notebook file with empty outputs is source evidence only. Download the executed notebook, console log, output receipt and package metadata.

```text
study,cohort,stage,run_id,seed,parent_hash,checkpoint_hash,split_hash,
data_revision,source_commit,embedded_source_hash,notebook_hash,config_hash,
environment_hash,training_draw_hash,head_hash,fit_draw_hash,execution_utc,
test_first_read_utc,selection_basis,archive_hash,status,reason
```

1. Match all 36 Study 12 backbones to Study 05, Study 06, the repaired 30-epoch Study 09 and Study 11. Each pair must share the appropriate parent. Model hashes will generally differ between dense and pruned arms.
2. Verify 5 + 3 + 5 + 5 = 18 parent pairs. Three heads on each of two arms give 108 model/head evaluations. Do not report 108 independent training runs.
3. Confirm the first test scoring attempt followed the lock. Compare all 24 named overlapping result files between the partial and final attempt by content hash. Inspect every difference, including ordering and types. The reported SpuCo graph-construction repair should change gradient tracking during model construction only. Verify evaluation mode, weights, head files and analysis parameters separately.
4. If the lock cannot be established, describe the study as a retrospective reanalysis with frozen artifacts where documented. A newly generated file cannot reconstruct prospective registration.
5. Record earlier exposure to Waterbirds aggregate test results. The new test evaluation may have been locked for the new cohorts while the benchmark itself was previously examined.
6. Resolve the Phase 1–2 versus Phase 3 ERM discrepancy. In the public CSVs, seed 2 changes from 46.42% to 40.65% test WGA while seeds 0 and 1 agree to displayed precision. Label the separate means 48.39% and 46.47% by provenance. If unresolved, omit them from matched comparisons. Likewise keep the two historical unstructured 60% zero-shot values 17.19% and 15.73% separate.
7. Check whether any teacher selection, debugging or retry used the same examples later described as independent evaluation. Record all examined metrics. A failed mode is a run outcome, even if excluded from a predeclared viable cohort.

### 2.4 Do not erase completed work

The original −9.96 pp was a single fixed-C refit on three historical pruned backbones in development. Study 04 tuned DFR also declined for historical dense models. Its matched interaction was −4.89 pp with a conditional interval spanning zero. Fresh Study 06 development gave +3.25 pp, and Study 12 test gave +0.99 pp. These four numbers have different estimands, parent histories or scoring partitions. Use them to explain the research sequence. Never average them together or claim the sign change identifies its cause.


<a id="section-3"></a>

## 3. Reconstruct data, model and head integrity

### 3.1 Expected dataset inventory

| Dataset | Train / validation / test | Head fit / development score | Test groups in encoded order | Expected prediction rows in Study 12 |
|---|---|---|---|---:|
| Waterbirds, each backbone | 4,795 / 1,199 / 5,794 | 600 / 599 | 2,255, 2,255, 642, 642 | 173,820 each |
| CelebA | 162,770 / 19,867 / 19,962 | 9,934 / 9,933 | 9,767, 7,535, 2,480, 180 | 359,316 |
| SpuCo Animals v1 | 42,000 / 2,100 / 4,000 | 1,048 / 1,052 | 500 in each of eight groups | 120,000 |

The total is 826,956 model/head/image predictions. Waterbirds images recur across models. Predictions sharing an image or parent are dependent. Equal totals cannot reveal a duplicated or missing ID.

- **Waterbirds.** Use the pinned mirror revision, original metadata IDs and split codes. Group ID is 2 × bird label + background. Order is landbird/land, landbird/water, waterbird/land, waterbird/water. The historical JSON examined earlier partitioned 1,199 indices into 599 and 600 disjoint rows. Recheck IDs after metadata loading in each notebook. Different sorting can invalidate a valid index file.
- **CelebA.** Match official partition and attribute files on filename, never row position alone. Check the mirror conversion from −1/+1 to 0/1 exactly once. Use Blond_Hair as target and the dataset's binary Male annotation as grouping variable. Verify the fourth group of 180. One error in that group changes its accuracy by about 0.56 pp. Check identity overlap if subject IDs are available. Do not describe this annotation as a complete measure of gender or the study as a general fairness guarantee.
- **SpuCo.** Verify the folder-to-label mapping in [journal_spuco.py](https://github.com/aarush-luthra/compression-group-robustness/blob/main/src/journal_spuco.py). Expected groups 0–7 are landbirds on land/water, waterbirds on land/water, small dogs indoors/outdoors, big dogs indoors/outdoors. Validate class = group // 2 and the majority groups 0, 3, 4 and 7 in development. For the test set check every group independently. Run duplicate-content checks in addition to filename checks.

### 3.2 Split and preprocessing audit

| Check | Exact action | Failure response |
|---|---|---|
| ID isolation | Join on dataset revision and original image ID. Assert pairwise disjoint train, head_fit, development_score and test. Verify no inner-fit ID appears in its fold check. | Rebuild any contaminated fits and invalidate affected evaluation. |
| Duplicate content | Hash original files, confirm candidates using decoded image hashes and review near-duplicate clusters across partitions. Record shared foregrounds/backgrounds or identities separately. | Report counts by split and sensitivity excluding duplicated clusters where permitted. Keep official score identifiable. |
| Source parity | Compare source digest, class map, transform, labels and a fixed image panel at input to backbone for development, final and export scripts. | Fix color order, resize interpolation, crop, dtype, range, layout or normalization discrepancies before interpreting gaps. |
| Data order | Reindex caches by stable IDs and compare labels/groups across seeds and arms. Assert IDs unique inside a model/head evaluation. | Never pair by row number after shuffling or concatenating shards. |
| Augmentation | Inspected ResNet code uses random resized crop and horizontal flip in augmented training, RGB 224 × 224 resize and ImageNet normalization in evaluation. Check actual mobile pretrained config independently. | If a pretrained model expects a different crop/normalization, quantify the discrepancy with a separate development sensitivity. |
| Normalization state | Evaluate with inference mode and model.eval(). Record running BatchNorm statistics before and after prediction. | Any state update on evaluation examples requires corrected inference. If model choices used polluted outputs, disclose and re-evaluate independently. |
| Sampling | Hash the sequence of training IDs, epoch boundaries and realized group counts, plus augmentation seeds. | Repair a mismatched arm. Equivalent update counts alone do not establish equivalent data exposure. |
| Selection | Map every fitted object including scalers, C, threshold and policy to its data partition. | If test results affected a choice, label the choice post hoc and evaluate on new evidence before claiming validation. |

Code distinction to state explicitly — the inspected recovery loop shares inverse-frequency group-balanced sampling across cross-entropy and Group-DRO. Call the former **group-balanced ERM**. It isolates the loss under a shared sampler. Conventional natural-frequency ERM would require a separate run. No additional ERM arm is necessary unless the text claims a comparison with ordinary ERM.

### 3.3 Head identity checks

Define native as the recovered classifier attached to its own backbone. Do not substitute the parent head. In the binary case, if two logits are returned, write the raw margin as logit 1 minus logit 0. Preserve the exact equality rule at zero. For multiclass use ordered raw logits and a specified tie rule.

1. Recompute logits from cached penultimate features and native coefficients. Compare to direct model logits or differences on fixed images from each group. Record the largest discrepancy and decision-flip count. A useful FP32 starting tolerance is absolute and relative 1e−5. Investigate all mismatches, especially ties. Do not silently change tolerances.
2. Trace the exact tuning grid. The inspected binary fitter uses 3 stratified folds on group IDs, C from 10⁻⁴ to 10² by decades, L1/L2 and 1/5/20 fits. The primary is the selected L1 20-fit ensemble. Fit the scaler on inner training rows only. Hold one draw schedule fixed across comparable heads within seed.
3. For z′ = (z − μ)/σ, transform the fitted classifier back via W = W′/σ columnwise and b = b′ − Wμ. Verify averaged raw coefficients reproduce the mean of per-fit logits, including intercepts. A mean of probabilities is a different predictor. Keep the older probability ensemble separate.
4. Inspect convergence warnings, solver iterations, zero coefficients, classes present, intercept scaling and selected C at grid boundaries. If many fits hit a boundary or fail, extend the grid on development data symmetrically or increase iterations and record any changed result as follow-up.
5. **Resolve the threshold discrepancy.** [journal_heads.py](https://github.com/aarush-luthra/compression-group-robustness/blob/main/src/journal_heads.py) uses 81 raw offsets from −4 to 4. [journal_mechanisms.py](https://github.com/aarush-luthra/compression-group-robustness/blob/main/src/journal_mechanisms.py) scales offsets by native score dispersion and uses additional tie breakers. Multiclass SpuCo fits an offset vector by group-weighted cross-entropy with regularization. Inspect each Study 12 head file and record the actual definition, grid, scale source, tie break and fitting objective. Never merge these under a claim that they are identical.
6. Compare the saved Study 12 intercept and DFR parameters to the selected development artifacts. If they differ, explain whether the difference was a prespecified full-data refit or a protocol change. Model hashes alone do not identify a classifier.
7. Verify the binary tie resolution for regularization and offsets from the executed files. A first-maximum tie over an ascending grid can select an extreme offset. Report sensitivity to smallest absolute offset among tied WGA choices. Keep the original locked result.
8. For repeated draws, count unique examples per group, repeated IDs across draws and all head-fitting label usage. Native, threshold and DFR have different extra supervision costs even if the backbone is identical. Report both group-labeled examples available and actually used.

### 3.4 Training and selection history table to include in the supplement

| Cohort | Parent history to verify | Main interpretive restriction |
|---|---|---|
| Historical Waterbirds | Validation-WGA checkpoint selection and earlier test exposure, seeds 0–2 | Exploratory comparisons with selection history |
| Fresh Waterbirds ResNet | 30 fixed SGD/cosine epochs, decay 0.3, group adjustment 1.0, seeds 3–7 | Potentially unusual feature concentration |
| CelebA | 10 epochs of 32,768 draws, seeds 0–2 | Three seeds and a rare fourth group |
| MobileViTv3-XS | Original 0.3 decay failure, repaired 0.0001 at 30 epochs, duration check at 60 | Architecture and training recipe both vary relative to ResNet |
| SpuCo | ImageNet weights, 30 rounds of 4,795 balanced draws, decay 0.0001 | Sampling exposure, multiclass formulation and overlap risk |

The main recovery recipe reportedly uses five rounds of 4,795 draws at batch 32 with the final partial batch retained. That gives 5 × ceil(4,795/32) = 750 updates. Recheck per cohort. A “round” on SpuCo is substantially smaller than its 42,000-example training set. Report draws and updates, not just epochs. Inspect the `acceptable` or viability checks that look at fit-set predictions for MobileViT and SpuCo. Log every failed parent, any exclusion and any change in hyperparameters. Do not count repaired attempts as independent replicates.

---

<a id="section-4"></a>

## 4. Define the analysis before recomputing anything

For classifier h, seed s and pruning arm p, let A_g be the fraction correct for group g. WGA is the minimum A_g within that seed. Express accuracy as a fraction internally. Multiply differences by 100 once for pp.

$$
W_{s,p,h}=\min_g A_{s,p,h,g},\quad
\Delta_{s,p}=W_{s,p,F}-W_{s,p,N},\quad
I_s=\Delta_{s,P}-\Delta_{s,D}.
$$

N denotes native, T the fitted intercept or threshold, F tuned DFR, D the matched dense arm and P the pruned arm. State that F and T use additional labels. Do not combine datasets into one mean without a declared target distribution.

| Quantity | Definition | What it answers |
|---|---|---|
| Refit benefit | F − N, separately by arm | Which classifier has higher WGA on this representation? |
| Pruning cost at a fixed head protocol | P − D, separately for N, T and F | How much does physical compression change WGA under that recovery rule? |
| Primary interaction | (F − N)P − (F − N)D | Does pruning change the gain from refitting? |
| Threshold benefit | T − N | What is accessible by moving the operating point? |
| Additional refit benefit | F − T | What is gained or lost beyond the tested threshold rule? |
| Mean group accuracy | Arithmetic mean of all group accuracies | Does equal-group utility improve? |
| Overall accuracy | Sum of correct divided by total in the actual test set | What is utility under this test distribution? |
| Largest group loss | max over g of A_N,g − A_F,g | Which group pays the largest cost? Also report a zero-clipped version if termed harm. |
| Oracle regret | Best candidate test WGA minus selected candidate WGA for the same arm and seed | How far is a frozen policy from a retrospective reference? |

For Waterbirds, additionally report an explicitly labeled prevalence-adjusted average only when comparing with papers that weight by training prevalence. The observed balanced-background test distribution, equal-group averaging and prevalence adjustment are distinct. Define each denominator. For CelebA, if discussing fairness, calculate TPR and FPR separately for each annotated attribute value, then differences at fixed label and the maximum absolute difference across the two rates. For groups already conditioned on the task label, one rate has an empty denominator. Use NA there, never zero. Do not infer broad demographic fairness from these results.

### 4.1 Statistical policy

- Reproduce the original 10,000-draw analysis using its exact RNG, seed ordering, percentile convention and image draws. The independent implementation below is a cross-check. Two different valid RNG streams need not give identical endpoints.
- **Image-only** resamples within each test group, preserving the original group sizes and sharing sampled indices across all heads, arms and seeds. It conditions on the fitted models.
- **Crossed seed–image** additionally resamples paired seed indices with replacement. Use one common seed draw for all heads and arms of the same pair. Recompute the minimum within every seed, arm and replicate. It still conditions on the available training and fitting datasets, hyperparameter search and saved head fits.
- **Seed sensitivity** gives raw interactions, sample SD, leave-one-out estimates, a seed-only t interval with its distributional caveat, and an exact two-sided sign test excluding exact zeros. The sign test addresses directional balance rather than the mean. Do not treat the three inferential summaries as votes.
- Bootstrap intervals for minima can be sensitive near group ties. Include the identity of the minimum, second-smallest minus smallest accuracy and the frequency with which each group is worst under resampling. For ties, assign equal fractional mass or list all ties. Report the convention.
- If test samples share identities or foregrounds, add a cluster sensitivity using shared IDs where available. When clusters cross groups, resample whole clusters and recompute denominators. Document how missing groups are handled. Do not independently split the same cluster between groups in that analysis.
- For a claim about uncertainty from head estimation, rerun the entire fitting and C-selection procedure across prespecified new fitting splits or resampled training units. Keep repeated copies of a sample together in the same inner fold. Report this analysis separately. Resampling fixed test predictions cannot recover this uncertainty.
- Keep Study 12 primary separate from exploratory contrasts. For any new family of formal secondary tests, define the family before running it, use Holm adjustment and give raw and adjusted p values. Report descriptive intervals for exploratory comparisons and avoid declaring a winner based on any one of many intervals.
- The ±3 pp threshold in the earlier plan was provisional. Establish whether it was frozen and justify it using the intended application. A two-sided interval crossing zero cannot establish equivalence. If a prospective equivalence test is appropriate, prespecify both one-sided tests at α = 0.05 and the corresponding 90% interval for a justified margin. A one-sided preservation claim needs its own justified noninferiority margin and paired contrast. The interaction interval cannot establish preservation of absolute WGA after pruning.

### 4.2 Reference audit values

Recalculated using rounded seed interactions. Report the full-precision results in the manuscript. Approximate seed t intervals condition on the observed images and assume independent seed-level effects with adequate normal approximation.

| Cohort | Per-seed interaction (pp) | SD | Seed-only 95% t interval | Exact sign p |
|---|---|---:|---|---:|
| Fresh Waterbirds ResNet | +4.20, +10.68, −21.62, +14.33, −2.65 | 14.20 | [−16.64, +18.62] | 1.000 |
| CelebA | +0.56, −3.33, −4.44 | 2.63 | [−8.93, +4.12] | 1.000 |
| Waterbirds MobileViTv3 | +3.38, −3.26, −1.75, −0.31, −1.77 | 2.53 | [−3.88, +2.40] | 0.375 |
| SpuCo | −3.80, −13.80, −2.60, −10.80, −6.00 | 4.76 | [−13.31, −1.49] | 0.0625 |

The Waterbirds image-only interaction interval [−0.97, +2.50] is much narrower than the reported crossed [−11.65, +10.88]. This is direct evidence that the scientific conclusion depends on the uncertainty target. Five paired seeds can describe these fits, but the intervals have limited precision for new training runs. Do not let 826,956 prediction rows inflate the training sample size.

### 4.3 Decide whether extra seeds are worth it

For approximate 95% mean precision h and pilot SD s, a first-pass calculation is ceil((1.96s/h)²). At s ≈ 14.2 and h = 3 pp this gives roughly 87 total independent pairs before accounting for image uncertainty. This is a warning about variance, not a recommendation to run 87 jobs. For a prespecified two-sided test with 80% power at mean difference δ, a different large-sample planning expression uses (1.96 + 0.84)²s²/δ². For small samples, simulate the planned estimator and report sensitivity over several plausible SDs.

After Study 14, estimate plausible precision for a new, fixed recipe using a separate planning cohort. Do not pool the original and changed recipes for a smaller standard error. If carrying out a new confirmatory extension, precommit the seed list, maximum compute, endpoint, inclusion criteria and stopping rule before scoring. If compute cannot resolve ±3 pp, present uncertainty honestly. Do not add seeds until a preferred p value appears.


<a id="section-5"></a>

## 5. Independent analysis implementation

### 5.1 Normalize the exports once

Build an adapter named `normalize_study12.py` from the actual per-cohort schema. The exported column names were unavailable here. Never assume that row ordering or column names in different archives match. Generate one file per cohort with the following **proposed normalized schema**.

```text
cohort,seed,arm,head,id,y,g,pred
```

- Use strings `wb_r18`, `celeba_r18`, `wb_mobile`, `spuco_r18` for cohorts. Map arms to `D` and `P`, heads to `N`, `T`, `F`. Store a separate key table mapping each to the original strings and hashes.
- Keep original stable IDs as strings, including leading zeros. Use columns y, g, pred for integer labels, group IDs and decisions. Save logits, scores, thresholds and original member names in an extended companion file. Ensure one row per model, head and image.
- Independently recompute class decisions from saved scores. For binary margins check the tie rule, and for multiclass verify column order against training labels. Compare with stored decisions and correctness. Investigate discrepancies before generating the normalized file.
- Cross-check y and g against an independently loaded official test manifest joined by stable ID. A file can be internally consistent while using an incorrect class map.
- Read each cohort's `paired_effects.csv`, `per_seed_effects.csv`, `metrics.csv`, `groups.csv` and `policies.csv` only after independently calculating the corresponding statistics. Record a rowwise difference table.

### 5.2 Copyable statistical cross-check

Save as `verify_effects.py`. Requires Python, NumPy, pandas and SciPy. Example invocation — `python verify_effects.py normalized/wb_r18.csv 10000 > wb_r18_check.txt`. The routine compresses repeated correctness patterns within each group and samples their counts from a multinomial distribution. This has the same distribution as an ordinary paired image bootstrap for these accuracy effects, provided images are the units of resampling. It does not replace a cluster bootstrap, the original exact RNG replay or the official-label audit.

```python
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest, t

SPECS = {
    "wb_r18": ([3,4,5,6,7], [2255,2255,642,642]),
    "wb_mobile": ([3,4,5,6,7], [2255,2255,642,642]),
    "celeba_r18": ([0,1,2], [9767,7535,2480,180]),
    "spuco_r18": ([3,4,5,6,7], [500]*8),
}

def effects(w):
    # Input last dimensions: arm D,P then head N,T,F. Outputs in pp.
    n, t0, f = [w[..., j] for j in range(3)]
    a, b, c = t0-n, f-t0, f-n
    result = {}
    for name, v in [("T-N", a), ("F-T", b), ("F-N", c)]:
        result[name+"_D"] = 100*v[..., 0]
        result[name+"_P"] = 100*v[..., 1]
        result["I_"+name] = 100*(v[..., 1]-v[..., 0])
    for j, name in enumerate("NTF"):
        result["P-D_"+name] = 100*(w[..., 1,j]-w[..., 0,j])
    if not np.allclose(result["I_F-N"], result["I_T-N"]+result["I_F-T"]):
        raise ValueError("Decomposition failed")
    return result

def prepare(df):
    cols = ["cohort","seed","arm","head","id","y","g","pred"]
    if df[cols].isna().any().any() or df.cohort.nunique()!=1:
        raise ValueError("Expected one complete cohort")
    seeds, counts = SPECS[df.cohort.iloc[0]]
    keys = ["seed","arm","head","id"]
    if df.duplicated(keys).any():
        raise ValueError("Duplicate prediction key")
    for field, allowed in [("seed",seeds),("arm",list("DP")),("head",list("NTF"))]:
        if set(df[field]) != set(allowed):
            raise ValueError(field)
    if not df.pred.isin(range(len(counts)//2)).all():
        raise ValueError("Class outside range")
    if not df.g.isin(range(len(counts))).all() or not (df.y==df.g//2).all():
        raise ValueError("Unexpected group or class map")
    if (df.groupby("id")[["g","y"]].nunique()!=1).any().any():
        raise ValueError("Labels vary across models")
    lab = df.drop_duplicates("id").set_index("id").sort_index()
    if lab.g.value_counts().sort_index().tolist()!=counts:
        raise ValueError("Wrong group sizes")
    order = pd.MultiIndex.from_product([seeds, list("DP"), list("NTF")])
    mat = df.assign(ok=df.pred.eq(df.y)).pivot(
        index="id", columns=["seed","arm","head"], values="ok"
    ).reindex(index=lab.index, columns=order)
    if mat.isna().any().any() or mat.size!=len(df):
        raise ValueError("Incomplete pair")
    return mat.to_numpy(dtype=float).reshape(len(lab),len(seeds),2,3), lab.g.to_numpy()

def audit(df, B=10000, seed=20261224):
    x, g = prepare(df)
    rng = np.random.default_rng(seed)
    k = x.shape[1]
    group_acc, pools = [], []
    for group in np.unique(g):
        block = x[g==group]
        group_acc.append(block.mean(axis=0))
        patterns, freq = np.unique(block.reshape(len(block),-1),axis=0,return_counts=True)
        pools.append((patterns, freq))
    group_acc = np.stack(group_acc)
    w = group_acc.min(axis=0)
    p = effects(w)
    print("WGA, overall and mean group (%), rows D P, columns N T F")
    for arr in [w, x.mean(axis=0), group_acc.mean(axis=0)]:
        print(100*arr.mean(axis=0))
    images = {name: [] for name in p}
    crossed = {name: [] for name in p}
    for start in range(0,B,128):
        m = min(128,B-start)
        worst = np.ones((m,k,2,3))
        for patterns, freq in pools:
            draws = rng.multinomial(freq.sum(),freq/freq.sum(),size=m)
            values = (draws @ patterns / freq.sum()).reshape(m,k,2,3)
            worst = np.minimum(worst,values)
        j = rng.integers(k,size=(m,k))
        for name, v in effects(worst).items():
            images[name].extend(v.mean(axis=1))
            crossed[name].extend(np.take_along_axis(v,j,axis=1).mean(axis=1))
    for name, v in p.items():
        lohi = lambda a: np.percentile(a,[2.5,97.5]).round(4).tolist()
        nz = v[~np.isclose(v,0,atol=1e-10,rtol=0)]
        pv = binomtest(int((nz>0).sum()), len(nz), 0.5).pvalue if len(nz) else 1.
        sd = v.std(ddof=1)
        half = t.ppf(.975,k-1)*sd/np.sqrt(k)
        print(name, dict(mean_pp=v.mean(), seed_pp=v.tolist(), sd_pp=sd,
              image95=lohi(images[name]), crossed95=lohi(crossed[name]),
              seed_t95=[v.mean()-half,v.mean()+half], sign_p=pv,
              leave_one_out=((v.sum()-v)/(k-1)).tolist()))
    return p

if __name__=="__main__":
    frame = pd.read_csv(sys.argv[1], dtype={"id":str})
    audit(frame, int(sys.argv[2]) if len(sys.argv)>2 else 10000)
```

### 5.3 Verification tests and failure handling

The embedded Python blocks were syntax-checked when this manual was prepared. The core cross-check passed the synthetic test below, including the missing-row and duplicate-row checks. The inventory and verification scripts have not been run on the real private ZIPs. The adapter must reflect their actual schema.

Save the next block as `test_verify.py` alongside the preceding script. It uses a contrived two-class cohort. The synthetic interactions are deliberately large to make sign mistakes obvious.

```python
from verify_effects import SPECS, audit, prepare
import numpy as np
import pandas as pd
SPECS["toy"] = ([0,1,2],[4,4,4,4])
rows = []
for s in range(3):
    for a in "DP":
        for h in "NTF":
            for g in range(4):
                for i in range(4):
                    y = g//2
                    errors = {"N":2, "T":1, "F":0 if a=="P" else 1}[h]
                    wrong = g==s and i<errors
                    rows.append(("toy",s,a,h,f"{g}:{i}",y,g,1-y if wrong else y))
df = pd.DataFrame(rows,columns="cohort seed arm head id y g pred".split())
res = audit(df.sample(frac=1,random_state=1), B=128)
np.testing.assert_allclose(res["I_F-N"],25.)
np.testing.assert_allclose(res["I_T-N"],0.)
for broken in [df.iloc[1:], pd.concat([df,df.iloc[:1]])]:
    try:
        prepare(broken)
    except ValueError:
        continue
    raise AssertionError("Bad input accepted")
```

Before release, add tests for all-identical heads, tied group minima, swapped dense/pruned labels, reversed class coding, logits yielding an exact tie, missing groups and a known good real seed. Independently compare with a direct row-resampling implementation on a small slice. Point estimates from full-precision input must agree up to numerical rounding. Reproducing the original exact intervals requires the same code path and RNG. For a separate algorithm compare endpoint variation over several fixed RNG seeds and record Monte Carlo variability. A rounding difference of 0.01 pp between displayed effects is plausible. Resolve discrepancies against unrounded values rather than using that tolerance as a blanket exception.

---

<a id="section-6"></a>

## 6. Study 16 first — Analyze what the saved predictions already say

**Suggested notebook** `journal_16_classifier_effect_decomposition.ipynb`. CPU only. Start here while preparing the parent jobs. Use the locked predictions as retrospective analyses. Do not retune on them.

### 6.1 Decompose the same-model performance difference

Calculate T − N and F − T independently inside each seed. The sum is F − N. Calculate both associated pruning interactions before averaging. Carry the exact same paired resamples through every term. Do not subtract endpoints of separate confidence intervals.

| Cohort | T−N dense | F−T dense | T−N pruned | F−T pruned | Interaction for T−N | Interaction for F−T |
|---|---:|---:|---:|---:|---:|---:|
| Waterbirds ResNet-18 | +11.46 | +5.07 | +15.90 | +1.62 | +4.44 | −3.45 |
| CelebA | +5.74 | −2.22 | 0.00 | +1.11 | −5.74 | +3.33 |
| Waterbirds MobileViTv3 | +4.35 | +2.08 | +4.61 | +1.08 | +0.26 | −1.00 |
| SpuCo | −3.92 | +1.72 | −4.28 | −5.32 | −0.36 | −7.04 |

**New interpretation worth testing.** In the main Waterbirds result, a larger estimated threshold benefit after pruning (+4.44) and a smaller incremental refit benefit (−3.45) partially cancel. On SpuCo the estimated change is concentrated in the incremental refit term. Verify paired uncertainty. These are arithmetic contrasts between trained heads. F−T also varies in fit objective, penalties and bias. It does not isolate rotation of a decision hyperplane.

The nominal 15.90/17.52 ≈ 90.8% on pruned Waterbirds is a ratio of means. Give the additive terms priority. Do not report a universal percentage explained, divide by a near-zero total, or interpret the ratio as causal mediation. If a ratio is retained, present its scope and instability. If the interval for F−T includes zero, say the extra benefit is uncertain. Demonstrating that the simpler rule is sufficiently close requires a predeclared acceptable deficit and appropriate noninferiority analysis.

### 6.2 Separate operating point from direction more rigorously

For binary scores on the same frozen backbone, use four controlled predictions. Define native raw margin n and DFR raw margin f. Estimate both means and standard deviations on the fit rows only. Define a score with the DFR direction and native score location/scale as

$$
d(z)=\mu_n + \sigma_n\frac{f(z)-\mu_f}{\sigma_f}.
$$

Use native score n, threshold-adjusted n, matched-direction score d and threshold-adjusted d. Fit the same threshold family on both directions using the same inner folds and tie policy, refitting DFR and each scaler inside every fold. When score variance is effectively zero, declare the direction comparison undefined and report that degeneracy. A positive scale alone cannot change binary decisions at zero. Matching the mean also changes the intercept. Report both transformations.

- Compare adjusted d against adjusted n to ask whether the direction adds value when both receive the same operating-point search.
- Compare d against n to ask about direction under matched first two score moments. Matching moments does not match score distributions.
- Repeat the reported raw-offset grid and a dimensionless grid in units of fit-score SD. A fixed raw range can disadvantage a high-scale classifier. Report ties and selected boundary offsets.
- For a stronger threshold baseline, search midpoints between sorted distinct fitting scores with both extreme decisions included. Evaluate the threshold selection procedure on independent data. Do not choose a threshold from test examples or use different thresholds per group unless group membership is available at inference and the resulting policy is a separately identified oracle.
- Avoid applying the binary construction unchanged to SpuCo. Use the same class ordering, centered offsets with sum zero, and joint multiclass decision rule. The softmax offset baseline optimizes a different surrogate from the binary grid.

**Expected outcomes and decisions.** A small incremental benefit after matching threshold search supports the practical usefulness of low-cost adjustment for the tested protocol. A persistent advantage warrants direction-specific diagnostics. If the ranking reverses under score normalization, report threshold search sensitivity. If scores are nearly constant, prioritize Study 14.

### 6.3 Investigate seed 5 without excluding it

The rounded primary interactions for seeds 3–7 yield leave-one-out means of +0.19, −1.44, +6.64, −2.35 and +1.90 pp respectively. The third value omits seed 5. Present all five. Do not call any seed anomalous merely because it changes the mean.

1. For all five seeds tabulate parent, pre-recovery and recovered native WGA, dominant predicted class frequency, selected C, nonzero coefficients and threshold. Mark unavailable intermediates.
2. Match each image to the four native/DFR × dense/pruned decisions and both threshold decisions. For each group report both-correct, lost, gained and both-wrong counts. The change in group accuracy must equal (gained − lost)/n.
3. Analyze seed 5 against the full set and equal-sized per-seed panels. The reported net loss of 27 landbird-on-water predictions is from development. Do not attribute it to the test set without matching test evidence.
4. Check feature norms, classifier intercept, conditional background-probe performance and C-grid boundary per seed. With five points, any correlation is exploratory. Avoid high-dimensional predictive regressions.
5. Build a panel of fixed examples selected by a transparent rule, such as a seeded random draw from each transition type within each group. Inspect failures privately. Publish only images that can be redistributed.

### 6.4 Quantify worst-group switching

For each arm/head, report the mean of within-seed minima, the minimum across seed-mean group accuracies and their difference. The second minus the first is nonnegative because a minimum is concave. Its magnitude can reveal the cost of seed-specific worst groups. It is a diagnostic rather than a substitute for WGA.

The pruned ResNet native figures give 62.55 − 52.76 = 9.79 pp. DFR gives 70.87 − 70.28 = 0.59 pp. Thus the measured 17.52 pp WGA gain can also be written as **8.32 pp change in the minimum of the group means plus 9.20 pp reduction in this aggregation gap**. This is an exact descriptive identity up to displayed rounding. The 9.20 pp does not quantify a causal effect of stabilization.

For every cohort, calculate both terms within the same bootstrap draw, group identity transition matrices, the nearest competing group and how often the bottom two groups are separated by less than a prespecified display tolerance. Use exact ties for primary computation. If uncertainty is large, emphasize that observed worst-group identity can change under image sampling.

### 6.5 Utility and robustness

Reconstruct overall accuracy as the count-weighted average of group accuracies for each seed. Report mean-group accuracy separately. The rounded pruned MobileViTv3 group vectors imply a WGA gain of 5.69 pp alongside approximately 7.48 pp lower overall accuracy and 2.15 pp lower mean-group accuracy. Its landbird/land group falls 15.82 pp while waterbird/land rises 12.53 pp. The pruned SpuCo DFR result loses roughly 5.46 pp overall alongside 9.60 pp WGA. Verify these with integer counts.

Plot ΔWGA against Δoverall for every seed. Label the quadrants. State how many runs gain on both, lose on both or trade one against the other. If declaring a practical choice, state a utility constraint before selection. Compare development-based policies to always native, always threshold, always DFR, development WGA and development overall for each arm separately. Include always threshold even if it was missing from the original summary. Compute retrospective regret against the best of exactly the same three candidates. Never use test-oracle identities to train the policy.

**Deliverables** — `head_effects.csv`, `paired_transitions.csv`, `worst_group_switches.csv`, `aggregation_gap.csv`, `leave_one_seed_out.csv`, `policy_by_arm.csv`, uncertainty draws or seeds, and source data for three main figures. Pass when decomposition sums match per seed, transition counts reconstruct every group change, policy choices trace only to development scores, and original locked results remain intact.


<a id="section-7"></a>

## 7. Study 14 — Is the primary result sensitive to parent training?

**Notebook** `journal_14_resnet_parent_sensitivity_kaggle.ipynb`. Run development diagnostics first. This study has higher scientific priority than a new architecture.

### 7.1 What is suspicious and what is known

The handoff reports historical standardized feature effective ranks about 136.9 dense and 82.2 pruned, versus about 1.4 in both fresh arms. The fresh native dense test WGA is 54.65%. The historical dense teacher, recovered dense model and fresh recovered model differed in training, selection and evaluation history. Their direct performance difference is not a weight-decay effect.

The original MobileViTv3 parent failed under weight decay 0.3, and a run at 0.0001 restored viable predictions. This motivates a ResNet sensitivity study. It provides no direct evidence that ResNet has the same failure. A representation useful for a binary task can be nearly one-dimensional. Distinguish class separation along a dominant direction from constant predictions or loss of within-class structure.

### 7.2 Stage A — Rule out measurement errors before training

1. Load the exact historical Study 04 and fresh Study 06 caches referenced by Study 08. Confirm each matrix is examples × penultimate channels and compare the channel dimension to the final classifier input. Accidentally analyzing two logits would be a major error.
2. Compare raw, standardized and centered feature matrices. Log shape, finite fraction, dtype, duplicate-row proportion, min/median/max channel SD, near-zero-channel fraction and number of distinct prediction values. Preserve the original raw features. Check one example per group against direct inference.
3. Reproduce [journal_probes.py](https://github.com/aarush-luthra/compression-group-robustness/blob/main/src/journal_probes.py). Its spectrum routine centers float64 features and forms covariance eigenvalues as singular values squared divided by n−1. It uses eigenvalues above 10⁻¹⁰ of the largest for the normalized entropy spectrum. Check the executed notebook agrees.
4. For positive retained eigenvalues define qᵢ = λᵢ / Σλ and effective rank exp(−Σqᵢ log qᵢ). Record total trace, λ₁/trace, top five shares, numerical rank and participation ratio (Σλ)²/Σλ². A zero-trace matrix is a separate failure case. Report its trace explicitly. Check the theoretical upper bound min(n−1, number of variable channels).
5. Repeat using the same sample IDs, equal per-group subsets and a common sample count across cohorts. Plot raw and standardized spectra. Examine whether results depend on an arbitrary small-variance cutoff. Use several predeclared cutoffs and show all, keeping the original definition primary.
6. Compute rank within each task class, after removing class means, and within each group when sample size permits. Compare a one-principal-component classifier with the full probe. Fit PCA, scaler, C and threshold on fitting folds only. Score on disjoint development examples. If one PC predicts the label well, low rank can reflect task concentration. If one PC primarily predicts background conditional on class and task utility is poor, a shortcut interpretation becomes more plausible but still requires intervention.
7. Test toy inputs through the diagnostic code. Identical rows should have zero trace. A single varying direction should have rank close to 1. k orthogonal directions with equal nonzero variance should have rank close to k. An incorrect axis can pass a shape check yet fail these tests.

**Decision.** If the rank was computed on the wrong tensor or wrong axis, fix the entire affected diagnostic series before spending GPU time. If it survives and the native baseline remains weak, continue to Stage B. If low rank coexists with strong discrimination, describe concentration without calling it collapse.

### 7.3 Stage B — Intervene on the parent only

| Setting | Parent decay | Parent epochs | Development seeds | Dense/pruned recovery |
|---|---:|---:|---|---|
| R0 | 0.3 | 30 | 3–7 | Reuse original with verified provenance |
| R1 | 0.01 | 30 | Pilot 3,4,5 then 6,7 | 0 and 40%, matched Group-DRO |
| R2 | 0.0001 | 30 | Pilot 3,4,5 then 6,7 | 0 and 40%, matched Group-DRO |

These are controlled sensitivity settings, not claimed optima. The pilot deliberately includes the unusual seed 5 and is exploratory. Define the expansion rule now. Prefer running all five seeds for both settings if viable. Use the pilot only to catch technical failures or determine affordability. If constrained, choose a single prespecified contrast such as R2 versus R0 on all five seeds instead of promoting whichever pilot looks best.

**Hold fixed** model initialization including classifier weights, training IDs and augmentation draws, epoch count, learning-rate schedule, batch size, optimizer and momentum, group sampling, adjustment and updates, pruning implementation, recovery schedule, head fitting, validation partition and scoring. Read values from the executed Study 06 runtime manifest. The source suggests parent learning rate 0.001, momentum 0.9, cosine decay and group adjustment 1.0. Preserve the recovery decay of 0.0001 if confirmed. Verify inclusion of biases and normalization parameters in the optimizer. If parameters are put in new groups, label that a separate intervention.

**Implementation sequence**

1. Fork Study 06 into a new output directory. Keep existing commits and hashes read-only. Save initial weights before the first optimizer step and compare initialization hashes across R settings within each seed.
2. Pre-generate sampling IDs. Record augmentation-worker seeds and order, actual per-group draws, optimizer and scheduler states. Keep the random generator for diagnostics independent of training.
3. Log epochs 0, 1, 5, 10, 15, 20, 25, 30. Record training and group losses, Group-DRO weights, learning rate, layer norms, BN running statistics, predicted-class frequencies, margin SD, trace, rank and task metrics on a consistent diagnostic subset. Where exposure matters, use a training diagnostic panel or dedicated parent-development subset. Do not select epochs from the reported test set.
4. Save the fixed final parent for every seed. Use the same L1 dependency-aware pruner and eligible layer policy. Report masks and width allocations. Weight decay may change which channels are selected. This is part of the total recipe effect. A common-mask sensitivity can isolate mask choice if warranted.
5. Build dense and physically pruned models from separate copies of the same parent. Preserve the non-pruned output classes and appropriate surviving input columns. Evaluate inherited heads before any recovery using the same BN policy. If recalibrating BN, apply the same predefined training-only procedure across arms.
6. Apply the matched 750 recovery updates if confirmed, draw by draw. Cache penultimate features and exact head weights. Run the same N, T and F definitions and fold indices. Do not let the preferred decay setting benefit from additional tuning.
7. For each seed compare I(R1) − I(R0) and I(R2) − I(R0), plus native WGA, F−T, the absolute post-DFR pruning cost and representation diagnostics. Keep paired uncertainty. If the native and refit changes are equally large, decay may affect task performance without changing the refit interaction.
8. Plot actual decay-dependent norm trajectories. Avoid presenting a simple product of shrinkage factors as the exact expected norm under momentum, gradient updates or BN rescaling.

**Approximate extra workload.** Two new settings × five seeds = 10 parent trainings and 20 matched recoveries, 15,000 recovery updates plus parent training. A three-seed engineering pilot uses six parents and 12 recoveries. It is part of the total if unchanged. Effects on five reused seed IDs remain exploratory relative to the now-seen results.

### 7.4 Interpret every outcome

| Observation | Most defensible reading | Follow-up or stopping point |
|---|---|---|
| Healthy scores and higher rank at lower decay, DFR gain shrinks | Refitting helped compensate for a weak native recipe | Quantify paired change in F−N and F−T. Describe recipe sensitivity. |
| Higher rank, similar gains | Rank alone does not explain the benefit | Emphasize head objective and thresholds. |
| Low rank and strong one-PC task performance | Concentrated task direction remains useful | Drop degeneration language. Show class-conditional margins. |
| Native or refit arm remains unstable | Sensitivity exceeds apparent mean interaction | Show all seeds and failure rates. Limit generalization. |
| Interaction appears only under one setting | Compression effect is conditional on optimization | Replicate the selected contrast on fresh parent seeds before claiming a reliable moderator. |
| Every setting fails broadly | Pipeline or task mismatch is likely | Check labels, pretrained loading, LR schedules, BN and target mapping. Do not position a failed native model as a strong baseline. |

**If the manuscript explains the historical reversal**, also isolate selection. Use a single new training trajectory with saved epochs. Compare fixed final versus best prespecified parent-development WGA across the same epoch grid. Reserve separate score data. If no disjoint parent-selection partition is available, use nested development folds or clearly label the analysis exploratory. Historical and fresh seeds are different. Do not pair them as if they shared a trajectory.

**Outputs** — `parent_training.csv`, `spectrum_by_stage.csv`, `feature_health.csv`, `norms_by_layer.csv`, `paired_decay_contrasts.csv`, masks, optimizer configs, failure manifest and a rank-versus-performance figure with every seed visible.

---

<a id="section-8"></a>

## 8. Study 15 — Is the SpuCo result a fitting-data or objective effect?

**Notebook** `journal_15_spuco_classifier_controls.ipynb`. CPU first. The strongest negative result is also the one with the largest protocol change.

### 8.1 Establish the actual amount of supervision

Study 11 uses four majority validation groups of 500 and four minority groups of 25. The inspected splitter assigns floor(n/2) to fitting. Thus each majority group contributes 250 and each minority group contributes 12 to fitting, for 1,048 total. The score partition contains 250 and 13 respectively. Verify these counts from logged IDs.

- A balanced final fit uses 12 × 8 = 96 rows, or 24 positives per one-vs-rest class.
- A three-fold training subset normally has eight examples per minority group, so a balanced inner fit uses 64 rows. Inner checks have just four minority examples per group. One error there changes that group's accuracy by 25 pp. This creates a noisy WGA-based C selection problem.
- The same 12 minority images recur in each final draw. Twenty fits cannot create extra independent minority observations. Count unique IDs and overlap per group. Report both total fit exposures and unique examples.
- Each development score minority group contains 13 examples. One flip changes its accuracy by 7.69 pp. The corresponding final group contains 500 examples. More test images do not remove head-estimation uncertainty.

### 8.2 Separate three confounded variables

Use one frozen feature cache per arm and seed. Run rows A–F first. Use a common standardized feature transform fit on the same inner training data, a common development scoring partition, shared fold assignments and comparable tuning effort. Use all five pairs. Store the exact number of fits, solver iteration counts, labels consulted and prediction time.

| ID | Loss and regularizer | Fit observations | Comparison |
|---|---|---|---|
| A | L1 one-vs-rest (OvR) | Original 20 balanced fits | Reproduce historical reference exactly |
| B | L2 OvR | Same balanced draws as A | B−A changes penalty family |
| C | L1 OvR | All rows, equal group weights | C−A changes subsampling and estimator averaging. Include A1 below. |
| D | L2 OvR | All rows, equal group weights | D−C tests penalty, D−B tests data use |
| E | Joint multinomial L2 | Same balanced draws as B | E−B tests joint loss under subsampling |
| F | Joint multinomial L2 | All rows, equal group weights | F−D tests joint loss with full data, F−E tests fitting strategy |
| G | Frozen-feature Group-DRO | All fitting rows | Checks average-loss versus worst-group surrogate mismatch |
| H | Anchored multinomial | Same rows and group weights as F | Optional test of retaining native information |

A1 is a single balanced fit using the first prespecified draw. Include additional draw-specific estimates to separate averaging from subsampling. If resources are limited prioritize A, B, D, E and F. Avoid calling an observed difference a pure objective effect if the solver also changes intercept regularization or stopping tolerance.

### 8.3 Implementation details

1. Lock the class order [0,1,2,3] and group order [0,…,7]. Compare native logits to the frozen features times the stored weight matrix plus bias. Softmax normalization does not affect argmax on the same score vector. Record whether OvR rows are raw scores or transformed probabilities.
2. Reproduce A before adapting it. In [the inspected code](https://github.com/aarush-luthra/compression-group-robustness/blob/main/src/journal_spuco.py), the scaler fits the fitting fold, each OvR linear model uses L1 logistic regression, coefficients return to raw feature coordinates and are averaged, and ties favor mean group accuracy then smaller C. Verify the executed source.
3. Within each training fold compute wᵢ = N/(G n_{gᵢ}) where N counts that fold and G = 8. Assert the weights sum to N and every group's total equals N/G. For equal-sized balanced fits use uniform weights. Never use score or test group frequencies in the optimizer.
4. For comparable regularization define the objective as weighted **mean** loss plus λ times a specified penalty. Total sample weight varies between 64, 96 and full fitting. A fixed library C need not imply comparable regularization. Reproduce the original convention in A and give each alternative its own equal-budget λ or C search. Document scaling and intercept treatment.
5. Implement separate binary classifiers manually if the pinned OvR wrapper does not pass sample weights correctly. Check gradients or compare a small integer-weighted fit against a duplicated-row fit under consistent normalization. Joint multinomial loss must couple the four class logits. Check that the selected solver truly implements the requested loss.
6. Match bias regularization in comparisons claiming only a loss change. A single explicit optimizer with common convergence and intercept rules can isolate the difference. An implementation with separate library solvers can be reported as a practical pipeline comparison.
7. Keep the original three-fold result. As a sensitivity, vary the group-stratified fold seed over a predeclared list, for example 123, 223, 323, 423 and 523. Keep the outer score fixed. Report selected hyperparameters, ties, boundary frequency, SD and unique minority IDs. Repeats are nested within a backbone. They do not increase training seed count.
8. Add one fitting-budget curve varying 4, 8 and 12 examples per group on the final fit. Use available training-fold capacity for tuning and explicitly cap it. If varying only the final count, keep a common selected penalty and label that design. Do not select among these budgets from test results.
9. For G, use full-batch frozen features, per-group mean cross-entropy, normalized exponentiated group weights, a validation-chosen regularizer and a convergence diagnostic. Compare with F on identical data and scaling. Include the exact loss, update count, adjustment and stopping rule.
10. Save confusion matrices per group and per seed. For the group of small dogs indoors, the rounded native-to-DFR average drops from 65.08% to 54.36%. Identify which wrong classes absorb the errors. Compare small→big dog errors with dog→bird errors. Inspect whether background changes account for the difference or whether the classifier has lost class separation.

### 8.4 Expected patterns

| Evidence | Interpretation | Permissible claim |
|---|---|---|
| D or F closes the loss relative to native | Discarding majority data or the chosen estimator contributes | Balanced-subsample protocol sensitivity |
| E and F both improve over corresponding OvR controls | Joint class competition matters | Multiclass formulation sensitivity |
| L2 improves over L1 across matched rows | Sparse readout may discard useful directions | Penalty sensitivity under these features |
| Most variation comes from inner folds or ties | The tuning signal is unstable | Small labeled validation budgets limit reliability |
| All strong refits underperform native | The native decision rule is difficult to recover with available labels | Failure under this supervision budget, with representation loss still unresolved |
| Paired intervals remain broad | Follow-up cannot separate the alternatives | Report estimates and avoid ranking the mechanisms |

A bigger WGA for a new method on a previously examined test benchmark is follow-up evidence. Establish independent support before claiming a reliable remedy.

### 8.5 Address pretraining overlap without overstating certainty

The [SpuCo paper, §6](https://arxiv.org/abs/2306.11957) explicitly flags potential exposure of benchmark images during ImageNet pretraining. Shared initialization helps match the branches but cannot prove the interaction is insensitive to that exposure.

**For a descriptive SpuCo comparison,** name the exact checkpoint, document known provenance, acknowledge possible overlap in the abstract or results where the negative result appears, and show conclusions with SpuCo removed. A change in direction on this benchmark cannot establish a general multiclass effect because class count, dataset, training and head protocol vary together.

**If SpuCo supports a main generalization claim, use the following procedure.**

1. Check whether the benchmark provides source IDs that can be mapped to the precise pretraining corpus. If legally available, compare exact file and decoded-pixel hashes, then inspect candidate perceptual matches under a predefined rule. Document coverage and ambiguity. An absent ID match alone does not prove independence.
2. Define a duplicate-excluded evaluation by an image-provenance rule independent of predictions. Report removed counts by group and re-estimate the entire contrast. If overlap cannot be assessed, say so.
3. Prefer a newly locked matched replication using supervised training from random initialization or a pretraining source with demonstrably disjoint provenance. A different web-pretrained model can reduce one specific risk but cannot guarantee no exposure. Do not equate a different architecture plus pretraining source with a clean one-factor comparison.
4. Train scratch parents with an adequate, development-selected schedule. Copying a short fine-tuning schedule can produce a weak scratch reference. Document changed compute and native accuracy. Match dense/pruned recovery within each new parent.
5. If the alternative parent fails to learn usable class information, retain the failure and qualify the original evidence. Do not use a failed scratch baseline to establish that pretraining exposure explains the result.

**Outputs** — `spuco_fit_coverage.csv`, `head_objective_matrix.csv`, `cv_tie_stability.csv`, `group_confusion.csv`, `overlap_assessment.md`, label-budget plot and paired effects across heads.


<a id="section-9"></a>

## 9. Study 17 — Test whether the finding depends on the pruning rule

**Notebook** `journal_17_pruning_rule_replication_kaggle.ipynb`. Use this for broad structured-pruning claims. A focused L1 paper can instead report the current limitation and omit this extension.

### 9.1 Smallest informative design

Use Waterbirds ResNet-18, one documented parent recipe, five paired parents, original matched dense and L1 controls where compatible, and 40% target. Keep the classifier output classes fixed. Add random structured channel removal and first-order Taylor. Existing Study 01 ranks pruning rules under historical conditions. It cannot directly answer the new interaction under the fresh protocol.

| Method | Implementation | What must match |
|---|---|---|
| Dense | Same extra recovery, no channels removed | Parent, optimization, classifier budget |
| L1 | Current dependency-aware magnitude pruning | Reference list of eligible blocks and actual widths |
| Random | Uniform random within legal channel dependency groups | Same retained width per layer or block as L1 |
| Taylor | Predefine importance, e.g. mean absolute activation × loss gradient per channel with spatial reduction documented | Same candidate channels and retained widths, training-only calibration |
| Optional naturally narrow network | Same reduced architecture trained without inheriting an L1 mask | Report pretraining and total training differences |

1. Save a plan for every coupled dependency group, forbidden layers and expected output shapes. Record actual retained indices. A residual addition cannot have incompatible channel dimensions. Ensure random removal obeys the same constraints as L1.
2. Separate the channel-ranking experiment from layer allocation. If layer widths differ between rules, report actual compute and avoid attributing differences solely to ranking. For matched widths, select dependency groups by a common schedule.
3. For Taylor choose the training-only calibration subset before scoring. Log labels, counts and whether group-balanced calibration is used. Using group labels to rank channels changes supervision. Describe how an activation score is reduced across examples and spatial positions or how a weight-gradient implementation differs. Do not rename a group-aware minimax score as standard Taylor.
4. Use a separate deterministic generator for each random mask. A minimum-budget run uses one mask per parent and estimates a combined recipe effect. Three masks per parent allow a nested mask sensitivity. Average masks within parent before independent-seed inference.
5. Verify physical widths, executable graph, output dimension, parameter count, MAC definitions and a small forward smoke test. Evaluate native after pruning, then after the same recovery, then all three frozen heads.
6. Calculate Δ and I for each rule and paired I(Taylor)−I(L1) and I(random)−I(L1). Shared dense terms cancel in rule differences. Reuse the same parent-level resamples. Include matched widths and per-group changes.
7. Keep development severity results at 0, 20, 40 and 60%. The reported realized ResNet MAC reductions are 0, 35.38, 62.92 and 82.78%. Group-DRO interactions +4.34, +3.25 and +6.32 pp at nonzero levels do not show a simple monotonic trend. Plot the observed levels with intervals. Do not fit a crossover claim through noisy points.

**Expected interpretations.** If only L1 changes refit behavior, narrow the claim to that ranking method. Similar direction across criteria supports transfer to the tested methods but cannot establish equivalence. If random pruning is competitive, investigate whether the width allocation or recovery budget dominates ranking. If a naturally compact architecture performs similarly, do not attribute the result uniquely to destructive channel removal.

**Compute.** One random mask and one Taylor rule add ten recoveries given five reusable parents and no recipe change. Three random masks and one Taylor add twenty. At 750 updates per recovery these add 7,500 or 15,000 updates. Do not count the already completed dense baseline twice.

### 9.2 Cross-architecture distinction

The 40% target removes about 62.92% counted MACs for ResNet-18 versus 21.60% for MobileViTv3-XS. The latter removes eligible expansion channels in seven inverted residual blocks and only about 8.71% of parameters. Verify whether token mixing, attention, normalization and elementwise operations enter the MAC counter. If only convolution and linear layers are counted, label the axis accordingly.

For an architecture-specific claim, first trace feasible widths without using accuracy. Choose an overlapping realized compute-reduction band and a tolerance before evaluating. Report actual values, absolute cost and pruning constraints. If a good match is impossible, keep the architecture panels separate. A 40% target is not an equal intervention across these models.

---

<a id="section-10"></a>

## 10. Mechanisms, optional method and boundaries of interpretation

### 10.1 Decision tree

| If the paper says… | Evidence required | If unavailable |
|---|---|---|
| The classifier relies less on background | Controlled same-foreground background swaps plus accuracy | State changes in background predictability or group errors only |
| Pruning destroys usable feature information | Matched probes, adequate fitting budgets and strong heads, evidence across controls | State observed linear accessibility at the tested sample size |
| Parent decay causes rank-mediated gains | Randomized or matched training intervention plus a design isolating the mediator | State sensitivity to decay and association with rank |
| A head preserves accuracy | Prespecified margin and direct paired noninferiority analysis for the stated outcome | State the estimated difference with uncertainty |
| A selection rule improves deployment | Disjoint design and evaluation tasks or new frozen evidence, fixed resource objective | Report retrospective selection outcomes |
| The approach improves fairness | Defined attribute, populations, harm and relevant error disparities | Use subgroup robustness language |
| It runs faster on edge devices | End-to-end evaluation on named edge hardware | Restrict to measured CPU and input boundary |

### 10.2 Counterfactual visual test when a shortcut claim is central

1. Use lawful foreground masks and background assets. Predefine which original foregrounds are eligible, a minimum mask quality rule, consistent placement, resizing, feathering and edge treatment. Keep held-out foregrounds separate from training and method design.
2. For each bird, construct paired land/water scenes using exactly the same foreground pixels, location and scale. Randomize backgrounds independently of label. Include a same-type replacement and an original-background recomposition as artifact controls. Use multiple backgrounds per foreground if available.
3. Use one shared pair manifest for every head and seed. Blind the visual quality review to the model outcomes. Record excluded IDs and the reason. Avoid cherry-picked illustrative edits.
4. Report prediction disagreement between paired backgrounds, signed correct-class margin change, accuracy on the matching and conflicting scenes, fraction correct in both and fraction wrong in both. A constant classifier has zero flip rate, so invariance alone is insufficient.
5. Aggregate within foreground, then bootstrap foregrounds and paired seeds. If backgrounds recur heavily, add a sensitivity accounting for background reuse. Compare Δ and I on these outcomes. Name the synthetic intervention and limit causal claims to that manipulation.

### 10.3 Optional explanatory mathematics

For a native binary margin m(z)=wᵀz+b and score change δ(z)=Δwᵀz+Δb, a decision flip requires |m(z)| ≤ |δ(z)|, with the tie convention fixed. By Cauchy–Schwarz, |δ(z)| ≤ ‖Δw‖₂‖z‖₂+|Δb|. For an intercept-only change the exact flip region lies between the old and shifted thresholds. Count the mass in this interval by class and group and compare with the actual transition counts. This is a useful consistency check. The elementary bound itself is not a new theoretical contribution. If it is too loose to explain the data, omit it.

### 10.4 Optional anchored refit — only if the simple comparisons justify it

When native is competitive and data are scarce, fit the classifier with a penalty toward the retained coefficients. A representative objective is

$$
\min_{W,b}\; G^{-1}\sum_g \widehat L_g(W,b)
+\lambda\lVert W-W_0\rVert_F^2
+\lambda_b\lVert b-b_0\rVert_2^2 .
$$

Use one raw or standardized coordinate system. If re-expressing a raw native head in standardized coordinates, multiply feature columns of W₀ by σ and add W₀μ to b₀. Center all softmax coefficient rows with respect to their across-class mean for a consistent parameterization. Define intercept penalty separately. Compare equal-group mean and maximum-group surrogate only if this serves the question.

- Reuse N, T, F, unanchored L2, interpolation, full-batch last-layer Group-DRO and warm-started converged refitting. Warm start alone should not change a well-converged unique convex optimum.
- Tune λ over a declared logarithmic grid such as 0, 10⁻³, 10⁻², 10⁻¹, 1 and 10 under a normalized loss. Include the retained classifier explicitly. Avoid using test labels to choose an anchor strength.
- Compare at the same group-label and model-selection budget. Report added fitting time, number of trained candidates and harm rates. Evaluate an independent setting after the method is frozen.
- Drop this as a primary contribution if it fails to beat simple selection or interpolation, or if it requires more supervision than the decision it claims to improve. Keep the controlled negative result in the supplement.

### 10.5 A defensible practitioner recommendation

Report an action under a named constraint, such as maximizing development WGA while limiting overall accuracy loss relative to native. Choose the acceptable loss from an application requirement before validation. If no deployment requirement exists, plot a sensitivity curve and label it exploratory. Include the unconstrained rule.

The handoff's policy averages already caution against a universal selector. Development-WGA selection scores 69.32% versus always-DFR 70.73% for Waterbirds ResNet and 74.07% versus 75.10% for MobileViTv3. On SpuCo always retain scores 70.42% versus 69.48% for development WGA. CelebA favors the development-WGA mean among the four listed rules. Averaging dense and pruned arms can hide opposite decisions. Report per-arm outcomes, number of times each head is chosen, paired regret and harms. A practical recommendation can be to validate a low-cost threshold and retain a no-change option when full refitting is unstable. A universal rule requires independent evidence.

---

<a id="section-11"></a>

## 11. Reproduce and constrain the deployment result

### 11.1 Integrity checks

1. Inventory 50 artifacts. ResNet has two pruning levels × two precision configurations × two heads × five seeds = 40. Dense MobileViTv3-XS has two heads × five seeds = 10. No pruned MobileViTv3, mobile INT8 or threshold-only latency should be implied.
2. Expect 50 × 5,794 = 289,700 prediction rows, 50 × 3 = 150 worker sessions and 150 × 500 = 75,000 measured timings, excluding warm-ups. Match artifact IDs and session IDs. Confirm 50 warm-ups each, session order, isolation, CPU affinity, one thread, batch one, provider and hardware logs.
3. Join all 30 FP32 artifact predictions with Study 12 by dataset, model, seed, arm, head and image ID. Expect 173,820 decisions. Verify reported equality. Recheck max logit and probability errors if recorded. Decision equality on a finite test set is narrower than mathematical equivalence.
4. Check the 192 calibration IDs, 48 per group, are strictly training-only. Record the dependence on group annotations for quantization calibration. Verify static QDQ, signed 8-bit activations and weights, per-channel Conv weights, selected operators and floating-point head from the actual graphs. State which operations remain FP32. If export supports unfused and fused kernels, report the active runtime behavior.
5. Match reported ONNX Runtime 1.24.4, CPUExecutionProvider, recorded Intel Xeon at 2.00 GHz and tensor shape to the environment manifest. Normalized RGB tensor input excludes image decoding, resizing, normalization and I/O. Label the endpoint model inference latency. The entire classifier is included.
6. Exclude memory results. The constant 6,010,624 KiB baseline and peak across sessions cannot distinguish model memory. If memory matters, use independent workers, an isolated load baseline, platform-specific measurement, known allocation positive control and measured sampling interval. Report RSS and peak allocation separately.

### 11.2 Timing estimator and Pareto implementation

For each worker calculate p50 and p95 across measured inferences using a documented quantile convention. For each model seed calculate the median of three session p50s and, separately, three session p95s. Average those seed summaries to reproduce the handoff if confirmed. Label the result as a mean of seed-level summaries. A pooled timing percentile is a different quantity.

Pair timing contrasts at the seed and randomized round level where appropriate. Report the spread across sessions, drift against run order and paired speed ratios. Measurement repetitions estimate runtime variability on one host. Do not use them as independent model or host samples. Avoid declaring two nearly equal configurations faster based solely on point estimates.

For a particular cost c and WGA w, mark row i dominated if some j has cⱼ ≤ cᵢ and wⱼ ≥ wᵢ with at least one strict inequality. Use full-precision cost and WGA. Reconstruct separate frontiers for storage versus WGA and p50 versus WGA. For a three-objective frontier require weak improvement on all three dimensions and strict improvement on at least one. Do not merge two pairwise frontiers and label it three-objective.

- For equal cost and unequal WGA, only the higher-WGA item can be on that pairwise frontier. Equal values on both axes may share a point. Inspect raw bytes for both 7.61 MB MobileViT and 4.11 MB pruned INT8 pairs before interpreting their flags.
- Report exact bytes and MB = bytes/10⁶ or MiB = bytes/2²⁰ consistently. Use the same aggregation over seeds for all frontiers. Show an optional practical-tie analysis with an explicitly justified tolerance.
- If choosing a deployment winner, use validation outcomes and predeclared constraints. A test-set frontier is retrospective. Display uncertainty on neighboring points including the direct WGA contrast between dense and pruned FP32 DFR.

### 11.3 Numbers to reproduce and permissible wording

| Candidate, all with DFR | WGA | p50 ms | MB | Interpretation to check |
|---|---:|---:|---:|---|
| ResNet dense FP32 | 71.18 | 35.37 | 44.70 | Reference for the matched comparison |
| ResNet pruned FP32 | 70.28 | 19.19 | 16.04 | About 45.7% lower p50, observed WGA difference −0.90 pp |
| ResNet dense Conv INT8 | 69.35 | 39.82 | 11.30 | About 12.6% higher p50 despite lower storage |
| ResNet pruned Conv INT8 | 68.72 | 19.04 | 4.11 | Similar measured p50 to pruned FP32, WGA −1.56 pp versus pruned FP32 |
| MobileViTv3 dense FP32 | 83.07 | 39.05 | 7.61 | Highest observed WGA in this matrix |

Recompute ratios from raw aggregates. The −0.90 pp observation cannot be called negligible without the direct uncertainty and a justified margin. The 0.15 ms difference between pruned FP32 and INT8 requires a repeatability check. Remove any assertion that INT8 always accelerates inference. Do not combine the earlier 47.74→18.29 ms mean comparison with this median-based cohort.

**If the paper recommends threshold adjustment for deployment**, either export and time that candidate on the same setup or restrict the recommendation to prediction quality. A bias change may be foldable but its deployed accuracy and artifact still need verification. A second CPU is useful only for broader hardware claims. If unavailable, the present single-host evaluation is adequate as a bounded supporting section.

**Outputs** — `artifact_parity.csv`, `timing_by_session.csv`, `paired_latency.csv`, `frontier_rebuilt.csv`, `frontier_discrepancies.md` and complete measurement settings.


<a id="section-12"></a>

## 12. Competing literature and what would count as progress

### 12.1 Position the question against actual prior results

A credible claim of progress requires a matched test, a new explanation that survives alternative controls, or a more useful measurement under the same constraints. A larger WGA reported under different backbone, supervision or test weighting cannot establish superiority.

| Source and direct link | Overlap | Evidence to provide beyond it |
|---|---|---|
| [Hooker et al., What Do Compressed Deep Neural Networks Forget?](https://arxiv.org/abs/1911.05248) and [Characterising Bias in Compressed Models](https://arxiv.org/abs/2010.03058) | Disproportionate effects of compression can hide in aggregate accuracy. | Show which exact examples and groups move under each classifier while the physically compressed backbone stays fixed. |
| [Sagawa et al., Distributionally Robust Neural Networks for Group Shifts](https://arxiv.org/abs/1911.08731) | Group-DRO and the role of regularization in group generalization. | Report sampler, adjustment, parent selection, regularization and sham recovery. Test the parent sensitivity directly. |
| [FairGRAPE, ECCV 2022](https://arxiv.org/abs/2207.10888) | Fairness-aware gradient pruning for facial attributes. | Compare only under the same group access, task and pruning structure. A structured adaptation must be labeled and separately validated. |
| [Izmailov et al., On Feature Learning in the Presence of Spurious Correlations, NeurIPS 2022](https://arxiv.org/abs/2210.11369) | Strong group-robust training can leave little room for DFR. The paper reports Waterbirds Group-DRO with early stopping at 90.6% and 90.0% after DFR. | Give a credible strong dense control, paired physical pruning difference and uncertainty. Do not claim the first negative refit. Published numbers are context only. |
| [Kirichenko et al., Last Layer Re-Training is Sufficient for Robustness to Spurious Correlations, ICLR 2023](https://arxiv.org/abs/2204.02937) and [code](https://github.com/PolinaKirichenko/deep_feature_reweighting) | Balanced last-layer logistic retraining and averaging. | Specify the exact variant. Compare a closely reproduced reference to your tuned 20-fit protocol with harmonized label budgets. |
| [Park et al., Training Debiased Subnetworks With Contrastive Weight Pruning, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Park_Training_Debiased_Subnetworks_With_Contrastive_Weight_Pruning_CVPR_2023_paper.pdf) | Learns subnetworks to mitigate bias. | Separate pruning designed for debiasing from ordinary structured compression followed by classifier recovery. Compare actual cost if making efficiency claims. |
| [Towards Last-layer Retraining for Group Robustness with Fewer Annotations, NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/hash/265bee74aee86df77e8e36d25e786ab5-Abstract-Conference.html) | Scarcity of additional annotations for last-layer remedies. | Document unique group labels used in training, fitting and selection. A threshold rule can be cheaper in fitting compute without reducing annotation cost. |
| [Is Last Layer Re-Training Truly Sufficient for Robustness to Spurious Correlations?](https://arxiv.org/abs/2308.00473) | DFR limitations outside the usual setting. | Separate limitations of the estimator from effects attributable to channel removal using within-parent contrasts. |
| [SpuCo benchmark](https://arxiv.org/abs/2306.11957) and [dataset documentation](https://spuco.readthedocs.io/en/latest/reference/datasets.html) | Challenging multiclass settings, construction and pretraining overlap concerns. | Report the tiny fitting budget, loss formulation and overlap sensitivity. |
| [Le et al., Out of Spuriousity, TMLR 2025](https://openreview.net/forum?id=EEeVYfXor5) | Subnetwork extraction, recovery and last-layer controls without group annotations in the proposed method. | Contrast the label assumptions and goals. Direct comparisons need an explicit supervision ledger. |
| [An XAI-Based Analysis of Shortcut Learning in Neural Networks, 2025](https://link.springer.com/chapter/10.1007/978-3-032-08327-2_20) | DFR, shortcut-encoding neurons, pruning and architecture differences. | Provide physical channel and dependency changes, a matched dense control and threshold/deployment measurements. |
| [Zhu et al., Project-Probe-Aggregate, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Project-Probe-Aggregate_Efficient_Fine-Tuning_for_Group_Robustness_CVPR_2025_paper.pdf) | Efficient group robustness for image–text foundation models without group annotations. | Distinguish parameter-efficient adaptation from realized inference compression. Do not compare unmatched pretrained models as like-for-like. |
| [Hill et al., On the Unreasonable Effectiveness of Last-layer Retraining, TMLR 2026](https://openreview.net/forum?id=h81ztbrkFb) | Importance of held-out group balance for last-layer retraining. | Keep group balance and unique labels explicit. Compare subsampling with all-data group weighting and test whether a matched compression interaction remains. |

These sources are a targeted map of the closest work, not a systematic review. Check final bibliographic versions, author order, venue, DOI, page and table references directly. Cite the primary paper for empirical figures and the exact code revision for implementation differences. Do not cite this manual as a scientific source.

### 12.2 Build a fair head-to-head comparison

**Direct baseline A — DFR.** Pin a revision of the authors' repository. Record the variant, train/validation mixture, preprocessing fit population, balanced sample selection, number of repetitions, solver, intercept, class weighting, regularization grid, scoring split and coefficient versus probability averaging. The paper describes ten retrains in one procedure while code paths can differ. Compare a faithful reference where feasible and a common-budget adaptation separately. Use identical dense and pruned frozen embeddings. When the published protocol needs additional data, label the difference and avoid calling an adaptation identical.

**Direct baseline B — robust parent.** Report conventional strong Group-DRO development performance under a credible parent schedule and the additional recovery budget. Historical 86.44% recovered dense WGA and the literature's stronger examples establish the importance of testing a healthy parent. They are not a numerical target for selecting test runs. Report how much performance changes due to recovery alone before computing head effects.

**Direct baseline C — inexpensive classifier.** Equalize tuning opportunity for the threshold and DFR baselines. Include the best threshold selected from development and an explicit no-change candidate. Give each the same group-labeled pool. Report training time, selections, and utility loss. A threshold result close to DFR is informative even when the method is elementary.

**Direct baseline D — compression.** Compare L1 with at least one matching physical alternative if making a generic pruning claim. External debiasing methods with incompatible label or compute regimes belong in a separate table. If adapting a mask-based method to physical channels, first validate the original method, disclose the adaptation, and measure realized compression. Avoid converting a method's reported sparsity into assumed latency.

**For each external baseline use this row template.**

| Method/version | Parent/init | Data and splits | Train group labels | Fit/selection labels | Actual retained MACs | Recovery updates | WGA ± interval | Overall | Device latency | Comparable? |
|---|---|---|---|---|---|---|---|---|---|---|
| Fill one row per version | | | | | | | | | | Exact / harmonized / contextual |

**What “better” can mean.** Choose the criterion before looking at the final score. A higher paired WGA at matched overall utility and cost, lower latency at a justified WGA deficit, or a more reliable explanation of failures with stronger controls are distinct ways to contribute. Only the first two are performance-superiority claims. For a claim of improved performance use a direct paired difference with uncertainty against the strongest relevant rerun, disclose extra labels and compute, publish failures, and confirm on evidence independent of the design process. If the method loses, report the boundary. The most plausible success here is explanatory and practical.

### 12.3 Final literature refresh

Within the last week before submission, search Scopus, Google Scholar, CVF Open Access, OpenReview and arXiv. Record search date, exact string and relevant papers. Read the nearest methods and supplements in full. Check whether a conference preprint has since been published.

```text
("channel pruning" OR "structured pruning") AND ("worst-group" OR "group robustness")
("deep feature reweighting" OR "last-layer retraining") AND (pruning OR compression)
(Waterbirds OR CelebA) AND ("threshold adjustment" OR "logit adjustment" OR "intercept")
("SpuCo Animals") AND ("last layer" OR "logistic regression" OR reweighting)
("spurious correlations") AND ("feature rank" OR "regularization" OR "neural collapse")
("model compression" OR quantization) AND ("subgroup performance" OR "worst group")
```

For each close paper fill in whether it physically removes channels, uses the same parent in both arms, matches recovery draws, compares native/threshold/refit, estimates the interaction across seeds, accounts for fitting-set composition and measures deployment. Mark unknowns as unknown. If a paper implements the same design, shift the contribution toward a verified discrepancy, boundary condition or replication. Do not claim “first” based on a keyword search.

---

<a id="section-13"></a>

## 13. Execute efficiently on Kaggle

### 13.1 Recommended order

| Order | Work | Reuse | New computation | Completion decision |
|---|---|---|---|---|
| 1 | Recover original snapshots and run §§2–5 | ZIPs, logs, manifests | CPU | If numbers fail to reproduce, reconcile first |
| 2 | Study 16 and rank audit | Predictions, embeddings | CPU | Identify threshold implementation and check signal |
| 3 | Study 15 fitting controls | Ten SpuCo feature caches | CPU | Decide how to qualify the negative transfer |
| 4 | Study 14 parent sensitivity | R0 and matched draws | GPU | Explain weak baseline or bound recipe dependence |
| 5 | Study 17 if claiming broad pruning | Existing parents and dense controls | GPU | Demonstrate a second rule or narrow claims |
| 6 | Optional overlap, backgrounds or adaptation | Depends on claim | Separate budget | Continue only for a named unresolved claim |
| 7 | Study 18 tables, figures, benchmark verification | Original and new exports | CPU, inference only if needed | All claims reconciled |
| 8 | Write, independently regenerate and submit | Frozen report | Author time | Apply §§16–20 |

Do not postpone the cheap statistical analysis until all training finishes. The unusual seed and geometry checks determine which GPU intervention is informative.

### 13.2 Estimate resources from one complete pilot

Record parent time P, matched recovery time R, feature extraction time E, CPU fitting time H per backbone, overhead O and per-run cache size S. Use measured wall clock for your Kaggle hardware, including checkpoint writes. For two new parent settings and five seeds each, estimate 10P + 20(R+E) GPU time plus overhead if fitting is offloaded. Estimate 20H CPU time for those caches. Study 17 adds 10(R+E) for one mask and Taylor. Count parent-feature dumps and multiple checkpoints separately. Storage for an uncompressed float32 feature matrix is rows × channels × 4 bytes plus metadata. Measure actual compression.

- **CPU-only route.** Reconstruct evidence, perform Study 16, recheck rank and run Study 15 from existing caches. Restrict conclusions to the archived parent protocol and L1. Acknowledge remaining baseline weakness.
- **Small GPU budget.** One lower decay versus verified R0, five parent seeds and ten recovery arms. If only three parents are affordable, call it a sensitivity pilot. Use the saved controls if identical.
- **Preferred budget.** Full two-setting Study 14 plus one alternative pruning rule and random controls on a single recipe. Preserve the same data splits.
- **Expanded budget.** Independently initialized SpuCo or independent fresh validation for a new method. More architectures are a lower priority.

### 13.3 Notebook cell contract

| Cell | Action | Required artifact |
|---|---|---|
| 0 | Print study hypothesis, primary contrast, previous exposure and forbidden test operations | Dated protocol record |
| 1 | Set explicit execution mode, seeds, GPU and CPU limits. Default to dry run and development mode. | Resolved config |
| 2 | Load immutable sources or embedded code. Compare against expected hashes. | Source snapshot and package versions |
| 3 | Verify mounted data and model archive IDs, labels, split hashes and calibration sets | Input manifest |
| 4 | Execute a tiny smoke run, reconstruct head logits and validate shapes | Smoke-test JSON |
| 5 | Enumerate job plan and compute estimates, skip only verified matching results | Jobs table |
| 6 | Train or load fixed parent, run matched recovery and save state atomically | Parent/arm records and logs |
| 7 | Extract deterministic features and save head fits, indices and hyperparameter traces | Private cache and auditable metadata |
| 8 | Generate per-sample predictions, groups, paired effects and error tables | Normalized output tables |
| 9 | Verify expected rows, no duplicate keys, finite scores, matched draws and complete seeds | Validation report |
| 10 | Write public-safe outputs, figures, checksums and separate private archive, test ZIP integrity | Versioned output and receipt |

**Resume rule.** A completion flag alone is insufficient. Compare source, config, seed, dataset, checkpoint, split, sampling and output hashes. If any mismatch, move the run into a new version. Record interrupted runs, retries, failed viability checks and any hardware change. Keep partial and completed archives distinct.

### 13.4 Proposed follow-up configuration

Adapt to the actual repository after inspecting arguments. This is a configuration contract, not an existing executable command.

```yaml
study: 14
stage: development
allow_test_read: false
design_status: follow_up_after_study_12
dataset: waterbirds
architecture: resnet18
seeds: [3, 4, 5, 6, 7]
reference: study_06_verified
parent:
  epochs: 30
  weight_decay: [0.3, 0.01, 0.0001]
  other_settings: inherit_verified_study_06
prune:
  method: physical_l1
  eligible_fraction_removed: [0.0, 0.4]
recovery:
  objective: group_dro
  balanced_draws_per_round: 4795
  rounds: 5
  batch_size: 32
  expected_updates: 750
heads: [native, verified_intercept, tuned_l1_dfr_20]
head_fit: val_b
score: val_a
primary_followup: "interaction at decay 0.0001 minus interaction at decay 0.3"
secondary_followup: "interaction at decay 0.01 minus interaction at decay 0.3"
failures: log_and_retain
```

Use development-only data adapters for follow-ups when possible. Replace inherited settings with the actual numeric values and version hashes in each output. The original registry remains immutable.

### 13.5 Lock a new analysis honestly

Write a timestamped follow-up plan before running new comparisons. Record exactly which original scores are already known, hypotheses, endpoints, seed list, candidate sets, tolerances, tie rules, data access and exclusions. Keep these three types of evidence separate.

1. **Reproduction** of the original frozen outputs. No changes to selected methods.
2. **Retrospective follow-up** on previously viewed data or motivated by observed outcomes. Valid as transparent exploratory evidence.
3. **Independent confirmation** on genuinely untouched evaluation data or a separate prospectively frozen cohort. New random seeds on the same test images examine training reproducibility and retain test-set exposure. A new lock cannot make the old images unseen.

If no fully new evaluation is available, a transparent empirical article can still be valuable. Limit claims accordingly. Do not split a previously viewed test set after the fact and call it an untouched holdout.


<a id="section-14"></a>

## 14. Study 18 — Turn outputs into figures and tables

**Notebook** `journal_18_final_reanalysis.ipynb`. It must run from exported evidence without training. Generate every table, figure and quoted statistic from identified input rows. Store the exact command, software environment and ordering of all categories. Use numeric columns until the final display step.

### 14.1 Main paper exhibit plan

| Exhibit | Build from | Exact design | What the reader should learn |
|---|---|---|---|
| Fig. 1 · Experimental design | Parent and split ledger | One parent → dense sham recovery and physical pruning → identical recovery resources → N/T/F on each → paired score. Mark fitting and test paths separately. | What is controlled and where labels are used |
| Table 1 · Cohort and supervision | Data and model manifests | Dataset totals, group minima, pretraining, seeds, parent selection, eligible channels, realized MACs, labeled fit count | Where comparisons are comparable |
| Table 2 · Main test results | Independent reconstructed metrics | Dense/pruned rows, native/T/F WGA, F−N, P−D and I with intervals. Include overall utility in the same table or adjacent panel. | Positive within-arm effects can coexist with uncertain interaction |
| Fig. 2 · Primary interaction | Per-seed effects and bootstrap outputs | Forest plot, zero line, all seed dots, crossed interval, distinct image-only interval, units in pp. Separate the primary row from secondary rows. | Why uncertainty expands across seeds |
| Fig. 3 · Threshold and full refit | Study 16 | Two panels for T−N and F−T, paired dense/pruned dots and interaction intervals. Same scale. | Whether threshold and incremental effects offset |
| Fig. 4 · Parent intervention | Study 14 | Facet by decay and pruning. Show trajectories, feature spectrum concentration and paired native/refit outcomes. | Whether baseline health alters the interpretation |
| Table 3 · SpuCo controls | Study 15 | A–F, fit labels, WGA, overall, worst group, SD and paired change vs native | Role of sampling and objective |
| Fig. 5 · Utility and group harms | Prediction transitions | Δoverall versus ΔWGA plus annotated group-change matrix, class labels and denominators | Which interventions trade one form of utility for another |
| Fig. 6 · Deployment | Rebuilt frontier | Separate WGA versus p50 and WGA versus bytes. Label architecture, precision and head. Use an inset or table for close points. | Observed model-inference trade-offs on the measured CPU |

For a concise paper combine Figs. 3 and 5 or move the full deployment panel to the supplement. Keep the main interaction and uncertainty in the main text. Move extra hyperparameter plots out before cutting discriminating controls.

### 14.2 Supplement

- **S1** Full training recipes, numerical regularization, initialization, sampler, group adjustment, transforms, decay scope, BN behavior, software and compute.
- **S2** Per-seed unrounded native, threshold and DFR results, subgroup correct/total counts, ties, transition matrices and all data-split fingerprints.
- **S3** Historical experiments separately, including ISGP versus minimax Taylor and uncertain projected distillation gains. Preserve negative outcomes. Include failed and repaired MobileViTv3 controls and duration check.
- **S4** DFR fold scores, regularization grids, fit sizes, solver diagnostics, coefficient averaging and threshold coordinate checks.
- **S5** Severity curves, alternative pruning criteria, width allocations and MAC definitions. Identify development-only points.
- **S6** Rank spectra, probe class mappings, conditional background results, one-PC tests and matched training comparisons.
- **S7** Uncertainty definitions, bootstrap implementation, Monte Carlo checks, all exclusions and seed influence.
- **S8** SpuCo provenance, overlap coverage, multiclass alternatives, policy decisions and any cluster sensitivity.
- **S9** Export parity, calibration IDs or safe hashes, raw timing summaries, processor/provider, practical equivalence caveats and memory measurement failure.
- **S10** Evidence manifest, data availability, reproducibility instructions and change log from the initial protocol.

### 14.3 Graphic quality and accuracy checks

Use vector PDF or another allowed vector format for plots with embedded fonts. Generate figures programmatically from numeric sources. Use high-contrast colors plus point shapes and line styles, stable dense/pruned colors and explicit zero lines. Never encode seed as color alone. Ensure labels remain legible at the journal's print width. Check a grayscale preview. Show raw points for three- and five-seed cohorts. Avoid bars that obscure dispersion and dual axes. Never draw a smooth dose response unsupported by the four measured severities.

Each caption identifies cohort, split, unit, seed count, interval type, whether WGA is averaged after taking minima, training status and conditioning. Label any ±3 pp band as provisional unless documented otherwise. Verify that figures, supplementary data and text agree after rounding. Save a CSV for every plotted panel. Never edit plotted data in an illustration program.

### 14.4 Results ledger

Maintain `claims.csv`. One row corresponds to one manuscript assertion.

```text
claim_id,manuscript_section,claim_text,study,cohort,split,head,arm,seed_count,
metric,unit,point_estimate,interval_low,interval_high,interval_type,comparison,
analysis_status,input_hash,script_version,output_table,row_key,verified_by,verified_on
```

Release checks should fail on a missing source row, a number differing from the rounded ledger, inconsistent seed count, a test score labeled as validation, a cohort with a missing arm, or a changed input digest. Keep full precision in the machine-readable supplement. Use pp for a difference between percentages and % for a relative change. Clearly distinguish mean, median, SD and confidence interval.

---

<a id="section-15"></a>

## 15. Write the manuscript in the order most likely to expose weaknesses

### 15.1 Titles and scope

- **Preferred focused title** — *Retain, Adjust or Refit? Classifier Recovery After L1 Channel Pruning Under Spurious Correlations*.
- **After successful rule replication** — *Classifier Recovery After Structured Channel Pruning Across Group-Robust Vision Models*.
- **If the training intervention dominates** — *How Parent Training Shapes Classifier Recovery in Compressed Vision Models*.
- **If the multiclass controls dominate** — Emphasize the fitting-data budget and multiclass estimator only after the alternative explanation survives controlled replication. Avoid making one secondary dataset the unannounced primary endpoint.

Use “adjust” or “threshold” when evaluating an operating-point shift. Reserve “calibration” for a probability-calibration question supported by appropriate probability metrics and fitting procedures.

### 15.2 Write Methods and Results first

**Methods order**

1. Specify the unit of analysis and potential interventions on a shared parent. Define the population of interest as the tested datasets and training procedures. Explicitly condition on chosen pretraining and labeled split.
2. Describe dataset construction, fold and group counts, labels, source versions and permitted use. Place the historical selection path next to the new fixed-schedule path.
3. Explain sampling, Group-DRO objective, group adjustment, optimizer, augmentation, parent schedule, checkpoint rule and viability failures. Separate parent training from post-pruning recovery.
4. Describe physical channel removal, eligible layers, dependencies, retained dimensions, actual parameter/MAC reductions and 750-update budget where applicable.
5. Define N, T and F mathematically. State how many extra labels and fits each consumes. Describe the multiclass differences, grid, tie handling and what was selected on which data.
6. Define WGA, overall, mean group, absolute pruning cost, interaction, threshold decomposition and uncertainty. State any exploratory analyses by name.
7. Describe deployment boundary, precision scope, timing aggregation, hardware and repeated measures. State memory results were unusable if discussed.
8. Provide reproducibility materials sufficient to rerun the core analysis and regenerate figures.

**Results order**

1. Report the original primary interaction, including its uncertainty. State the two within-arm effects and the direct post-DFR pruning difference next to it.
2. Explain why image-only and crossed intervals differ. Show the seed distribution and leave-one-out analysis.
3. Present threshold and direction comparisons with paired intervals, utility loss and group transitions. Give a counterexample to any broad claim.
4. Present the parent-intervention results and explain what happened to the low-rank signal. State whether the inference changes under a stronger baseline.
5. Present external replications and the SpuCo fitting controls, including the possible overlap. Treat the CelebA three-seed estimate cautiously.
6. Report transfer across compression levels and other rules if tested, separating development and locked evaluation.
7. Report model inference trade-offs and practical selection outcomes under explicitly stated constraints.

### 15.3 Abstract drafting model

Draft after all values are verified. Here is a conservative outline using the handoff only. Replace provisional values with regenerated estimates and add the most important new result if supported. Keep the final abstract within the selected journal's current limit.

> Last-layer refitting can improve worst-group accuracy in visual recognition, but the extent to which physical channel pruning changes its benefit is uncertain. We compare dense and L1-pruned models derived from shared parent checkpoints under matched recovery, using the recovered classifier, an intercept adjustment and tuned deep feature reweighting. Across five Waterbirds ResNet-18 seed pairs, refitting improved worst-group accuracy by 16.54 percentage points on dense and 17.52 points on pruned models. The estimated interaction was +0.99 points with a crossed seed-and-image 95% interval from −11.65 to +10.88. On the pruned arm, intercept adjustment improved the observed mean by 15.90 points. Results varied across backbones and datasets. A secondary SpuCo Animals comparison showed lower accuracy after refitting, subject to limited fitting data and possible pretraining overlap. On one CPU host, the pruned FP32 ResNet-18 with refitting reduced median model-inference latency from 35.37 to 19.19 ms, with an observed 0.90-point decrease in worst-group accuracy. The results motivate evaluating inexpensive threshold adjustment and group-specific utility alongside full refitting. The effect of pruning on the refit gain remains uncertain in the primary comparison.

Do not copy this paragraph unchanged if the verified definitions, values or analysis change. If the chosen claim relies on threshold comparisons, report their actual paired uncertainty. If space is tight remove the deployment sentence before omitting the primary interval.

### 15.4 Introduction and related work

Use four introduction paragraphs. First state the decision faced by a practitioner after physical compression. Second explain how prior work on group robustness and pruning leaves uncertainty about the extra benefit of replacing a recovered classifier. Third define the matched comparison and why the interaction and absolute pruning cost differ. Fourth list at most three contributions supported by finished exhibits.

The following contributions are appropriate if supported by the completed work.

- A paired analysis across specified parents, architectures and datasets, including a direct comparison between image-only and training-seed uncertainty.
- A controlled separation of operating-point adjustment, added refitting benefit and utility redistribution, with training and fitting-budget sensitivities when complete.
- A reproducible comparison of measured storage, model inference time and subgroup outcomes for specific deployed artifacts.

Group related work by scientific question. Connect each group of citations to a changed design choice or comparison. Avoid a chronological paper list. Explain which methods require group annotations at training, at fit time, only for selection or at deployment.

### 15.5 Discussion, limitations and negative outcomes

| Finding | Safe wording | Wording to remove |
|---|---|---|
| Primary interval spans both signs | The data leave the additional pruning effect unresolved. | Pruning has no effect or is equivalent. |
| Positive F−N but uncertain F−T | The observed threshold baseline captures much of the gain in this cohort. | DFR has no benefit beyond bias adjustment. |
| Effective rank near 1.4 | Variance is concentrated under this feature definition. | The model collapsed or lost invariant features. |
| Observed gain on one weak group | Name that group and report losses on others. | Fairness universally improves. |
| SpuCo negative secondary finding | Report small labeled groups, estimator and possible overlap. | Multiclass compression intrinsically causes DFR failure. |
| 0.90 pp observed loss and faster CPU | State both changes and their uncertainty. | Compression preserves robustness with zero cost. |
| New head wins after exploratory tuning | The method is promising in a follow-up analysis. | New state of the art without matching and confirmation. |

Include nonidentical training histories, finite group sizes, minimum-statistic instability, small seed counts, dependence across reused examples, adaptive development decisions, pretrained data uncertainty, different realized compression, binary versus multiclass heads, single-host deployment and limited annotation scope. For each limitation state what inference it restricts. Do not append a generic sentence that more work is needed.

### 15.6 Conclusion and negative-result fallback

The conclusion should identify a decision that the data support. If the controlled interventions show a simple threshold is often competitive, say where, with what uncertainty and utility cost. If the decline disappears under weighted multinomial fitting, report a demonstration of estimator sensitivity. If the parent intervention changes the direction, describe that boundary with the controlled contrast. If all intervals stay broad, a precision and reproducibility study is possible only if the matched protocol, disagreement between uncertainty targets and practical failure cases add sufficient insight. Do not turn an inconclusive interaction into a positive theorem.

---

<a id="section-16"></a>

## 16. Select a journal and satisfy its submission rules

This is a venue-fit recommendation as of the preparation date. Journal scope, ranking and portal fields can change. Verify the current guide on the submission date. No institution's quartile policy was supplied.

| Journal | Why it fits | Likely desk-rejection risk | Recommendation |
|---|---|---|---|
| [Image and Vision Computing](https://www.sciencedirect.com/journal/image-and-vision-computing) · ISSN 0262-8856 | Vision-focused empirical study with visual error analysis and deployment consequences | A sequence of benchmark tables without a vision insight | First choice for the focused empirical route if group/context diagnostics are strong |
| [Neurocomputing](https://www.sciencedirect.com/journal/neurocomputing) · ISSN 0925-2312 | Learning dynamics, effective representations and classifier adaptation | A combination of existing methods without a substantial learning-system contribution | Prefer after a convincing controlled training or classifier result |
| [Knowledge-Based Systems](https://www.sciencedirect.com/journal/knowledge-based-systems) · ISSN 0950-7051 | A broadly useful decision procedure or validated adaptation strategy | Descriptive results without an advance for decision-making | Stretch option only if the method or decision route is independently supported |

### 16.1 Author guidelines checked and remaining checks

- [Image and Vision Computing guide](https://www.sciencedirect.com/journal/image-and-vision-computing/publish/guide-for-authors) · [alternate ISSN entry](https://www.sciencedirect.com/science/journal/02628856/publish/guide-for-authors). The accessible guide excerpt indicated single-anonymized review and a 250-word abstract ceiling. Repeated retrieval was inconsistent. Confirm keywords, highlights, files, data policy and formatting directly in the live guide.
- [Neurocomputing guide](https://www.sciencedirect.com/journal/neurocomputing/publish/guide-for-authors). The guide distinguishes regular contributions and close replications. A regular submission should make a substantive learning-systems contribution. Verify the intended article type and any special conditions before choosing replication.
- [Knowledge-Based Systems guide](https://www.sciencedirect.com/journal/knowledge-based-systems/publish/guide-for-authors). Confirm a decision-oriented contribution before submission.
- The Neurocomputing and Knowledge-Based Systems guides reviewed specify single-anonymized review, an abstract of up to 250 words, 1–7 English keywords, and CRediT contributions. They encourage 3–5 highlights of up to 85 characters each including spaces. Their Option C data instructions ask for repository deposit and a link, or an explanation when sharing is infeasible. Confirm the exact portal fields again. These journal instructions are separate from this manual's scientific recommendations.
- Prepare editable text, editable tables, separate figure originals, a compiled reading PDF and supplement. Before upload check current article limits, source format, equations, line numbering, figure dimensions and file formats, reference style, permitted supplementary formats, mandatory declarations, data statements, optional open-access route and any applicable costs. Do not infer fees from a journal's quartile.

### 16.2 Verify Scopus Q1

1. Open [Scopus Sources](https://www.scopus.com/sources) and search by the ISSN. Match title, publisher and active coverage. If needed use the [official Sources tutorial](https://tutorials.scopus.com/EN/AnalyzeJournals/sc_AnalyzeJournals_textOnly.html).
2. Select the latest completed CiteScore year accepted by your institution. Save the category, rank, denominator, percentile and displayed quartile. Check Computer Vision and Pattern Recognition for Image and Vision Computing and Artificial Intelligence for the other two, or the specific required category.
3. A Scopus Q1 category indicates the top quarter for the selected subject and year. Confirm whether your institution instead uses SCImago SJR or JCR and whether the year of submission, acceptance or publication governs. Do not substitute one measure for another.
4. Store a dated record with source URL and proof of active indexing. If the journal changes category or quartile, resolve institutional eligibility before paying any fee. A live authenticated Scopus record has not been independently verified here.

### 16.3 Submission assets

**Suggested keywords** — structured pruning, group robustness, spurious correlations, last-layer retraining, visual recognition, model compression. Adapt to the selected journal.

**Candidate highlights.** Use only those supported after reproduction. Recount all characters after editing.

- Matched recovery isolates how pruning changes the benefit of classifier refits.
- Training seeds widen uncertainty in the primary Waterbirds comparison.
- Threshold adjustment recovers much of the observed gain in one pruned cohort.
- Worst-group gains can coincide with lower overall accuracy.
- CPU measurements reveal different storage and latency trade-offs.

**Cover letter outline.** Address the editor of the chosen journal. Identify the article type and exact title. Explain the unresolved question in two sentences, state the paired design and main result with uncertainty, distinguish it from two closest papers, and say why the journal's audience benefits. Mention the reproducibility package and any prior dissemination. Confirm originality, author approval and exclusive consideration only when true. Avoid claiming that submission to a Q1 venue is itself the purpose of the work.

**Author information.** Verify author order, contribution agreement, corresponding author, institutional affiliations, ORCIDs if requested, conflicts, funding, acknowledgments and permission for reused figures. Provide suggested reviewers only if requested and after verifying expertise and independence. Do not invent contact details or exclude researchers simply because their work is competing.


<a id="section-17"></a>

## 17. Reproducibility, data governance and publication ethics

### 17.1 Create separate public and private packages

```text
release/
  README.md
  LICENSE                         # only for material you can license
  CITATION.cff
  environment/                    # versions, lock file, platform details
  configs/                        # original lock and separate follow-up configs
  src/                            # training, fitting, evaluation and export
  notebooks/                      # sanitized versions with run instructions
  manifests/                      # permitted split IDs, hashes, seed registry
  aggregate_results/              # approved CSVs, uncertainty and transitions
  analysis/                       # normalizers, scripts and tests
  figures/                        # figure sources and underlying tables
  docs/                           # deviations, limitations, access routes
  checksums.sha256
private_evidence/
  original_archives/
  raw_images_if_permitted/
  checkpoints_and_embeddings/
  individual_predictions/
  executed_logs_and_receipts/
  institutional_documents/
```

Publish only after rights and privacy review. An openly accessible dataset or Kaggle mirror does not automatically authorize redistribution of its images, annotations, derived embeddings, checkpoints or individual predictions. Confirm each source's current terms and the institution's requirements. For CelebA especially, avoid publishing identifiable images, faces, inferred sensitive attributes per person or recoverable private artifacts by default. Check the [CelebA project page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), [Waterbirds dataset information](https://nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2/) and [SpuCo documentation](https://spuco.readthedocs.io/en/latest/). Follow source-specific access routes, attribution and usage restrictions. A hash can still permit linkage when it identifies a known image.

- [ ] Obtain the applicable institutional determination about secondary human-image data. Record approval, exemption or other status accurately with the supporting reference if required. Do not claim ethics approval, informed consent or exemption without documentation.
- [ ] Review whether examples can be shown. Use aggregate confusion and transition charts if individual images cannot be reproduced.
- [ ] Scan public scripts, notebook outputs, metadata and Git history for credentials, signed links, private run URLs, local paths and restricted data. Publish a clean version or separate release tree when necessary.
- [ ] Respect upstream model and code licenses, retain notices, and describe all third-party pretrained weights and versions.
- [ ] Deposit permissible data and code in a stable versioned repository with an archived identifier where possible. Test access using the intended reader's permissions. Provide anonymous review access if required.
- [ ] Include a synthetic example and expected numerical output so the analysis can be checked without access to restricted image data.
- [ ] Supply instructions for authorized users to rebuild private artifacts from the original sources. State exactly what can be independently reproduced with the public release.

### 17.2 Data availability statement template

> The analysis code, configuration files, permitted aggregate results and figure-generation scripts are available at [versioned link and revision]. The original datasets are distributed by [sources] under their respective access terms. [Specify exactly which artifacts] are excluded from the public deposit because [verified restriction]. Researchers with authorized access can regenerate [artifacts] using [entry point]. [Describe any approved access mechanism or state that no redistribution is available.]

Replace every bracketed field. If publication requires a deposit and some material is restricted, deposit what is allowed and explain each limitation. Never promise access on request unless it can actually be granted.

### 17.3 AI assistance, integrity and authorship

Review the [Elsevier generative AI policy](https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals) and the journal's current declaration wording. This project has used AI assistance for research planning and critique. If AI contributes to manuscript preparation, disclose the tool and purpose under the applicable policy. If code or analyses were generated or materially assisted, document the actual role, versions when known, human review and validation in the appropriate methods or reproducibility section. Do not claim all analyses were independently verified until they were. Human authors remain responsible for all figures, citations and conclusions. Use reproducible scientific plotting for numerical results and comply with restrictions on generated or modified imagery.

- [ ] All named authors reviewed the data and approved the final version. Assign actual CRediT roles.
- [ ] Declare competing interests, funding, sponsor role and other support according to the journal form.
- [ ] Explain overlap with coursework, earlier reports, public code, preprints or conference papers. Cite prior dissemination and state the new contribution. Reuse no third-party figure without permission or a suitable license.
- [ ] Submit to one journal at a time. Keep the portal-generated PDF and receipt. Record any substantive edits made after the final analysis snapshot.

---

<a id="section-18"></a>

## 18. Final self-audit from a clean environment

### 18.1 Acceptance tests for your own release

These are internal quality checks. They are not publisher guarantees. If an essential assertion fails, correct it or remove the dependent claim.

| ID | Run this test | Pass condition | If it fails |
|---|---|---|---|
| E01 | Resolve every source in the results ledger | Accessible immutable file or documented restricted source and regeneration path | Remove unsupported numbers or recover input |
| E02 | Match Study 12 archives and chronology | Original fingerprints or explained equivalent version, repair differences documented | Qualify lock status and reproduce affected rows |
| D01 | Join IDs across partitions | No undisclosed overlap, mapping and counts correct | Rebuild affected data path |
| D02 | Verify label coding and image preprocessing | Official metadata and regenerated samples match | Correct adapter and rerun impacted inference |
| M01 | Recover all seed pairs | Matching parent and training draw hashes with no omitted failures | Report mismatch, repair or exclude unsupported contrast transparently |
| M02 | Check native and all fitted logits | Same decisions under documented numeric convention or explained differences | Correct sign, class order, affine conversion or export |
| M03 | Review C selection, folds and offsets | No scored test labels used to tune a method, correct candidate definitions | Downgrade affected evidence to exploratory and obtain new confirmation if needed |
| M04 | Recompute channel and compute budgets | Actual graph sizes, layer addresses, parameters and MAC definition agree | Correct nominal versus realized axis |
| S01 | Rebuild all WGA and group tables | Within-seed minima, group counts, overall and mean group agree | Inspect grouping and aggregation |
| S02 | Rebuild interaction, decomposition and uncertainty | Per-seed identities hold, exact original replay or documented differences | Check pairing, order, RNG, ties and numerical precision |
| S03 | Recompute classifier policies | Choices use only development, oracle used only retrospectively | Reclassify any test-informed choices |
| S04 | Check inferential claims | Claims match interval, endpoint and practical margin. Secondary analyses labeled. | Remove unsupported superiority or equivalence |
| G01 | Review parent sensitivity and effective rank | Measurement correct and recipe limitations explicit | Narrow the claim or run the controlled comparison |
| G02 | Review SpuCo | Group counts and available labels documented, method controls reported, overlap qualified | Remove clean-transfer claim |
| G03 | Review generalization scope | Number of pruning rules, matched compute and architectures sufficient for exact wording | Name specific method or obtain evidence |
| P01 | Replay FP32 parity, INT8 calibration and latency aggregation | All artifact decisions and settings accounted for | Correct benchmark or remove affected comparison |
| P02 | Rebuild frontiers using exact costs | Every labeled Pareto row survives the stated dominance rule | Replace flags, regenerate figures |
| W01 | Check every table, figure, abstract and conclusion | Each exact number and interpretation matches the same ledger | Regenerate and proofread |
| W02 | Inspect scientific novelty | Direct evidence for each differentiated contribution, closest work cited | Reposition as focused empirical or replication study |
| R01 | Test release from clean checkout | Public subset and documented private regeneration paths work as stated | Repair paths, dependencies, missing inputs |
| R02 | Privacy, permissions and declarations | Approved release content, truthful declarations and no credentials | Withhold restricted material or secure required approval |
| J01 | Portal preview | Journal, article type, quartile record, formatting, authors and all attachments correct | Correct before final submit |

### 18.2 Rehearsal procedure

1. Clone or extract the exact release into a fresh directory on a clean environment. Avoid the original author's absolute paths. Install dependencies from the provided lock file. Record package, hardware, operating-system and runtime versions.
2. Run the synthetic unit tests. Run normalization and the independent core metrics script on authorized real inputs. Rebuild all tables and plots in an empty destination. Never allow missing input to fall back to previously generated tables.
3. Compare the numerical output to the locked ledger. File hashes can differ for timestamped PDFs even when numeric data agree. Compare canonical sorted tables, exact integer counts and documented floating-point precision separately.
4. Using an authorized machine, rerun at least one real seed's saved-model inference from raw inputs through all heads and the exported model. If you cannot, distinguish analysis reproducibility from inference reproduction. Training replication is a third and more expensive standard.
5. Independently hand-calculate one seed's WGA and a group change from its confusion counts. Have a coauthor or a second script read the input in a different order and verify the primary contrast.
6. Read the abstract alone. Can a reader identify which endpoint was unresolved, which result was secondary and which processing boundary was benchmarked? If not, revise it before submission.
7. Evaluate the paper with the SpuCo row removed. If the argument collapses, the strongest claim depends on potentially exposed data and needs its own control. Evaluate it with seed 5 highlighted, never silently deleted.
8. Print or preview the complete paper at journal width. Check clipped axes, minus signs, figure order, independent units, legend visibility, reference numbering, cross-references and empty fields. Open every cited link and check the source actually supports the statement.
9. Archive the final source, compiled manuscript, figures, supplement, data availability statement and revision ID. Verify upload order and portal-generated PDF. Label this immutable snapshot with the actual submission date.

### 18.3 Likely reviewer objections and the evidence that resolves them

| Reviewer objection | Evidence to point to in the manuscript |
|---|---|
| “The interaction includes zero. What was learned?” | Primary forest plot, seed sensitivity, operating-point decomposition, observed utility costs and clear boundary on generalization |
| “You rescued an artificially weak model.” | Strong parent control, matched decay trajectories, rank verification, absolute performance before and after recovery |
| “The refit baseline was badly tuned.” | Reference comparison, inner folds, C trace, convergence, head budget and classifier objective matrix |
| “The apparent multiclass failure is a data artifact.” | 96-row disclosure, 64-row inner fits, weighted and multinomial controls, overlap qualification and independent control where claimed |
| “Group-DRO and ERM see different data.” | Shared draw hashes, correct group-balanced ERM terminology and precise parent versus recovery distinction |
| “The same nominal severity differs by architecture.” | Realized layer widths, MAC reductions, within-family effects and restrained comparisons |
| “You chose the best outcome after seeing test scores.” | First test chronology, original registry, changes log, clear exploratory labels and independently fixed follow-up choice |
| “The threshold is a cheap straw baseline.” | Raw and normalized thresholds, matched tuning, ties, midpoint sensitivity and shared label budget |
| “Fairness improved at substantial public cost.” | Group-specific losses, overall and macro trade-offs, actual annotation definition and no broad social claim |
| “The efficiency evidence is overstated.” | Full artifact parity, raw timing sessions, precision scope, CPU boundary, bytes and exclusions |
| “This is only existing methods on three datasets.” | A controlled new empirical distinction that survives the relevant alternatives, linked to direct decision consequences and a reusable analysis release |

These are anticipated criticisms. Do not quote them as actual reviews. If a response relies on an experiment that has not been completed, narrow the claim before submitting.

---

<a id="section-19"></a>

## 19. Final decisions and revision strategy

### 19.1 Choose the submission outcome from evidence

| Outcome | Action |
|---|---|
| Archive mismatch affects an important score or split | Pause the affected claim. Rebuild from the earliest reliable stage, report the change and preserve the old result. |
| Primary interaction remains uncertain, decomposition and sensitivities are informative | Submit an empirical analysis with uncertainty as a central result, if release and fit checks pass. |
| Parent adjustment removes most of the effect | Reposition around training-induced sensitivity. Keep the originally locked result and its limitations in the main text. |
| Weighted or joint SpuCo control removes the decline | Explain estimator and data-budget sensitivity. Drop the claim that compression inherently causes failure. |
| SpuCo alone drives a strong causal or external claim | Obtain the independent provenance control or make the result explicitly secondary. |
| New adaptation wins development but lacks independent evaluation | Treat it as exploratory. Do not lead with a superiority claim. |
| All new findings reproduce known behavior without an informative boundary | Consider a transparent replication or narrower empirical submission. A longer method list is unlikely to resolve novelty. |

### 19.2 Editorial package checklist

- [ ] Final editable manuscript and compiled PDF with correct article type and title page.
- [ ] Final abstract, keywords and optional or required highlights in the requested format.
- [ ] Separate high-quality figures, complete captions, editable tables and supplement.
- [ ] Cover letter tailored to the chosen journal with a clear contribution and honest limitations.
- [ ] Confirmed authorship, affiliations, ORCIDs where requested, contributions, funding, conflicts, permissions, ethics and AI declaration as applicable.
- [ ] Data and code links tested with reviewer-level permissions. No inaccessible local file links in the paper.
- [ ] References verified against final versions. Preprints labeled correctly.
- [ ] Record of active Scopus coverage, selected metric, subject category and year. Fees and institutional policy confirmed.
- [ ] All primary and follow-up findings labeled accurately, exclusions enumerated, test chronology preserved.
- [ ] Every coauthor has approved the exact uploaded version. The corresponding author has inspected the portal PDF.

### 19.3 After submission

Keep all calculations, raw outputs, environment and code snapshots. For revision, create a response matrix with comment number, issue, evidence, analysis change, manuscript location and remaining limitation. If new experiments are requested, freeze the request and analysis before inspecting results. Give exact page/line references after typesetting. Report unfavorable observations. Explain disagreement with evidence rather than changing claims to satisfy an unsupported interpretation.

---

<a id="section-20"></a>

## 20. Working forms

### 20.1 Study registration and decision record

Copy once for every new experiment. Complete the first block before running and the second afterward.

```text
Study ID and version
Question and competing explanations
Original results already seen
Primary estimand and units
Exact intervention and unchanged variables
Dataset revision, parents, seed set, head budget
Selection split and untouched evidence, if any
Data rights or confidentiality limits
Job list and resource ceiling
Failure handling, retry and exclusion rules
Chosen metrics, uncertainty, hypotheses and multiplicity
Expected outcomes under each explanation
Stopping rule and decision that this study can change
Code commit, configuration hash, timestamp and author

Actual jobs, failures and deviations
Input and output checksums
Effect by seed and interval
Group-specific cost and overall utility
Alternative explanation still compatible with evidence
Result status (reproduction / exploratory / independent confirmation)
Claim retained, narrowed or removed
Figure/table IDs and next decision
```

### 20.2 Live progress tracker

| Work | Priority | Owner | Evidence or path | Status |
|---|---|---|---|---|
| Final 12/13 retrieval and chronology | P0 | | | Open |
| Label, split, threshold and head identity | P0 | | | Open |
| Normalization, paired reanalysis and inference parity | P0 | | | Open |
| Study 16 decomposition and seed analysis | P1 | | | Open |
| Study 14 feature-health audit and parent intervention | P1 | | | Open |
| Study 15 weighted and joint classifiers | P1 | | | Open |
| SpuCo overlap control or explicit scope limitation | Claim-dependent | | | Open |
| Study 17 alternate channel selection or L1-only framing | Claim-dependent | | | Open |
| Counterfactuals, new policy, second device | Optional | | | Decide |
| Study 18 figures, frontier and claims ledger | P0 | | | Open |
| Closest-paper matrix and last-week search | P0 | | | Open |
| Manuscript and supplement | P0 | | | Open |
| Public-safe release and clean regeneration | P0 | | | Open |
| Journal and portal review | P0 | | | Open |

### 20.3 Final one-page decision memo

Complete this with one or two sentences per line. If a line cannot be filled, identify the missing evidence or remove the corresponding claim.

| Question | Final answer |
|---|---|
| What was the original primary hypothesis? | |
| What is its exact estimate, 95% interval and independent training count? | |
| What conclusions remain compatible with that interval? | |
| What did the threshold control add beyond prior DFR work? | |
| What changes under a stronger parent training recipe? | |
| What happens to the SpuCo decline with comparable fitting objectives? | |
| Who benefits and who loses in the group-level transitions? | |
| Which result changes a practitioner’s decision under stated constraints? | |
| What related study is closest and which controlled contrast differs? | |
| Which evidence is exploratory, which was locked and which is independently replicated? | |
| What cannot be inferred about pretraining, architecture or hardware? | |
| Can an authorized reader regenerate the primary result from the cited release? | |
| Which journal, article type, CiteScore year and category were verified? | |
| Which version was approved for submission and by whom? | |

**Final recommendation.** Start with the original archive checks, the threshold decomposition and the rank audit. Then run the smallest matched parent experiment and the cached SpuCo comparisons that can change the interpretation. Make the principal scientific claim as narrow as the evidence requires. A reliable answer about when classifier recovery helps, what it costs and why uncertainty is high would be more useful to reviewers than another untested algorithm or a stronger headline unsupported by the data.

