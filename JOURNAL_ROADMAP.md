# Journal roadmap for structured pruning and classifier recovery

**Primary research question.** Under what conditions does structured channel pruning change the value of last-layer retraining for worst-group accuracy, and can we identify those conditions before deployment?

**Working title.** *When Does Last-Layer Retraining Hurt Group Robustness? A Study of Structured Pruning and Classifier Recovery*

The area-chair review recommends expanding the study before submission. Start by testing whether the result survives a strong Deep Feature Reweighting (DFR) baseline and a dense control given the same recovery budget. Then investigate the mechanism, replicate the key comparison, and evaluate a practical classifier recovery strategy. This is the active experimental roadmap. [Evidence and experimental history](JOURNAL_IMPROVEMENTS_REVIEW.md)

## Evidence we have

| Completed evidence | Consequence for the roadmap |
| --- | --- |
| On Waterbirds, refitting the classifier on the same 40% L1-pruned, Group-DRO-recovered backbone changed mean validation worst-group accuracy (WGA) from 77.78% to 67.82%. The −9.96 percentage-point effect occurred on all three seeds, with a paired validation-example interval of −14.95 to −0.44 pp conditional on those seeds. | Treat this as a reproducible observation for the tested fixed-regularization DFR procedure. Establish the result with independently tuned DFR and separate training-seed uncertainty. |
| The original weakest group improved after the refit, while another group became the weakest in each seed. | Report the direction and size of changes for every group. Test whether the shift comes from the decision threshold, the learned decision direction, or the fitting objective. |
| In Study 01, the dense teacher improved from 75.76% to 81.66% with fixed-C DFR on the same validation protocol. The dense teacher did not receive the extra fine-tuning used by the pruned arm. Historical dense test results also used a different DFR protocol. | Add a dense arm with the same extra recovery training as the pruned arm. The observed contrast motivates the interaction test. Its size cannot be attributed to pruning from the existing comparison. |
| Study 02 matched all 12 repeated controls exactly. ISGP did not outperform minimax Taylor in the primary comparison. Projected distillation gained 0.73 pp over plain Group-DRO recovery with the native classifier, with an interval spanning zero. | Count the repeated controls as reproducibility, keep the ISGP result for the appendix, and retain distillation as a secondary control. |

The verified Kaggle archives cover the three-seed Waterbirds studies. Study 04 measured a −4.89 pp matched interaction with a conditional interval spanning zero. The CelebA development notebook now supports Kaggle's attached CSV dataset after the official image download was throttled. Results remain pending. [Study 01 archive](outputs/journal_study_01.zip) · [Study 02 archive](outputs/journal_study_02.zip) · [Study 04 archive](outputs/journal_study_04.zip) · [Current CelebA notebook](notebooks/journal_03_celeba_classifier_replication_kaggle.ipynb)

## Phase 1 — Matched Waterbirds controls and a stronger DFR baseline

**Development run complete.** The [matched Waterbirds and tuned DFR notebook](notebooks/journal_04_waterbirds_matched_dfr_kaggle.ipynb) completed all 12 arms using the three existing Group-DRO parent seeds. It used ResNet-18 at 0% and 40% L1 structured pruning and cloned the same parent checkpoint into four arms per seed. The measured effect and uncertainty are summarized in the [study notes](JOURNAL_IMPROVEMENTS_REVIEW.md#matched-waterbirds-and-tuned-dfr-study).

| Compression | Additional recovery | Score both |
| --- | --- | --- |
| Dense | ERM | Classifier kept after recovery and tuned DFR |
| Dense | Group-DRO | Classifier kept after recovery and tuned DFR |
| 40% L1 channel pruning | ERM | Classifier kept after recovery and tuned DFR |
| 40% L1 channel pruning | Group-DRO | Classifier kept after recovery and tuned DFR |

Within each recovery regime, pair the dense and pruned arms by parent checkpoint, seed, optimization steps, schedule, sampler, augmentation, and evaluation images. The notebook gives all four arms the same five recovery epochs and group-balanced training draws per seed. Under those draws, the ERM arm minimizes mean cross-entropy and the Group-DRO arm updates group loss weights. Runtime records include parent and schedule hashes and actual optimizer-step counts. The main run scores both classifiers on `val_a`, which was used to select some of the historical parents, so the results are development evidence.

For each recovery regime $r$, measure the refit effect and its difference from the matched dense control.

$$
\Delta(p,r) = \mathrm{WGA}_{\mathrm{refit}}(p,r) - \mathrm{WGA}_{\mathrm{keep}}(p,r)
$$

$$
I(p,r) = \Delta(p,r) - \Delta(0,r)
$$

Use $I(40\%,\mathrm{Group\text{-}DRO})$ with tuned DFR as the **primary Waterbirds comparison**. Estimate it per paired seed. A negative interaction means refitting helps less, or hurts more, at that pruning level than in its equally recovered dense control. Also report the two component refit effects, since a negative interaction alone does not imply that refitting hurts the pruned model. Compare the ERM recovery interaction as a secondary result.

### Head fitting and cached outputs

- Cache penultimate embeddings, labels, group IDs, example IDs, original logits, and the classifier weights and intercept for each frozen backbone. Record the split, preprocessing, checkpoint, and compression budget. Keep restricted per-image artifacts in the private Kaggle workspace and share aggregate outputs.
- Use inner group-stratified folds within the classifier fitting partition to select hyperparameters. Fit scalers and heads using the inner training fold only, select by inner validation WGA, then refit the selected configuration on the designated fitting partition. Use the same fold assignments and subsampling draws across paired arms. Reserve the development scoring partition for comparisons and the final test splits for the frozen evaluation. Report the available examples per group and any fold-size constraints.
- Run the original classifier, the existing single fixed-C DFR for continuity, a tuned and repeated-fit DFR reproduction, balanced L2 logistic regression, last-layer Group-DRO, and intercept-only adjustment. Document the reference DFR solver, regularizer, standardization, subsampling, and aggregation, and label any deviations. If fitted heads use different feature scalers, align coefficients and intercepts before averaging or interpolation. Reference implementation and paper. [DFR code](https://github.com/PolinaKirichenko/deep_feature_reweighting/blob/main/dfr_evaluate_spurious.py) · [DFR paper](https://arxiv.org/abs/2204.02937)
- Start with the standardized-feature regularization sweep `C ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100}`, L1 and L2, and 1, 5, and 20 refits. Follow with targeted raw versus standardized versus L2-normalized features, balanced fitting fractions of 10%, 25%, 50%, and 100%, and balanced subsampling versus inverse-frequency weighting on all fitting examples. Record fitting-subset variation separately from model-seed variation. Run the head fitting and initial diagnostics on cached features in the Kaggle notebook.

### What the first comparison determines

| Finding | Follow-up |
| --- | --- |
| Tuning or larger fitting sets close the gap | Study regularization, feature scaling, and fitting sample efficiency. |
| Repeated fitting closes the gap | Quantify variance across balanced draws and test averaging as a control. |
| Last-layer Group-DRO helps where balanced logistic DFR struggles | Test whether mismatch between fitting loss and worst-group WGA explains the result. |
| Intercept adjustment closes the gap | Prioritize threshold and calibration analysis. |
| Retaining the jointly recovered head beats all strong refits | Compare warm-starting, interpolation, and anchoring on frozen features. |
| Dense and pruned controls behave similarly | Frame the result around recovery and head fitting. Limit claims specific to pruning. |

## Phase 2 — Measure severity and distinguish explanations

- Extend the primary L1 matrix to **0%, 20%, 40%, and 60%** structured pruning under both recovery regimes. Evaluate checkpoints immediately before pruning, after pruning with BatchNorm recalibration, and after full recovery to locate when the head effect changes. Record actual parameters and MACs. Plot the refit effect against retained MACs or pruning severity, with separate curves for the two recovery regimes. Add intermediate levels only if the transition warrants them.
- Include random structured pruning and a Taylor baseline at selected severities. Add a naturally narrow dense ResNet matched as closely as possible to the 40% pruned model on parameters and MACs. Report any difference in initialization or pretraining. Use unstructured pruning and static INT8 at selected comparable operating points as compression-type controls. A group-aware pruning comparison such as a structured FairGRAPE adaptation is optional. Identify adaptations accurately.
- Use **at least five independently trained parent seeds** for central comparisons. Target eight to ten for the primary Waterbirds contrast if the compute budget permits. Pair all arms through the same parents. Repeated DFR draws and exactly reproduced controls do not add independent training seeds.

| Analysis | What it tests |
| --- | --- |
| Group-wise signed margins and paired prediction transitions | Whether the refit improves the original worst group while pushing another group across the boundary. Normalize for score scale and report the lower margin tail. |
| Threshold sweep and intercept-only adjustment | Whether moving the operating point explains the change while preserving the classifier direction. Select settings using fitting data only. |
| Interpolation between original and refitted weights and intercepts | Whether a partial update preserves useful recovery information. Express the heads in shared feature coordinates, account for score scale, and test `α = 0, 0.1, …, 1` with selection confined to development fitting. |
| Tuned probes and feature conditioning | Compare task separability, covariance spectra, effective rank, feature scaling, and regularization sensitivity on matched backbones. Measure how well a probe predicts background conditional on bird class. |
| Warm-start versus fresh fitting and balanced loss versus last-layer Group-DRO | Separate recovery-head co-adaptation from fitting objective and optimization effects. |
| Paired foreground-preserving background swaps | Hold the bird foreground fixed and vary land versus water backgrounds. Measure label flips and margins before pruning, after pruning, and after classifier recovery. Compare that shortcut sensitivity with WGA, which can move differently. |

A strong native linear head demonstrates that the frozen features support its observed accuracy. Distinguish head-fitting failures from changes in what the frozen backbone can support by comparing the strongest controlled heads on dense and pruned backbones. Use the experiments above as the main mechanism evidence. [Current group-transition evidence](JOURNAL_IMPROVEMENTS_REVIEW.md#kaggle-recovery-control-study)

## Phase 3 — Replicate across datasets and architectures

| Dataset or model | Scope |
| --- | --- |
| **Waterbirds with ResNet-18** | Full matched comparison, severity, DFR sensitivity, margins, controlled background swaps, and deployment. |
| **CelebA with ResNet-18** | Use `Blond_Hair` as the target and the dataset's `Male` annotation to define groups. Reproduce the matched dense and pruned controls with tuned DFR, a focused severity comparison, and margin or group-transition diagnostics. Consider a second attribute only if it tests a specific hypothesis. |
| **SpuCo Animals** | Targeted third-dataset replication on a multiclass shortcut benchmark. Verify official groups and split rules, extend classifier and sampling code to the supported class and group counts, and carry forward only the decisive comparisons. [SpuCo](https://arxiv.org/abs/2306.11957) |
| **Second backbone family** | Run a focused replication on the same Waterbirds split after the core comparison. MobileViTv3 is the planned hybrid candidate, subject to a pruning and budget-compatibility check. MobileNetV3 is an available efficient CNN baseline. ResNet-50 can answer a separate depth and capacity question if needed. |

If CelebA Notebook 03 has already run, preserve its output as development evidence. Its dense teacher, L1 recovery, and fixed-C DFR comparisons provide continuity with the first studies. The revised replication needs an equally recovered dense control, tuned heads, and cached embeddings. If Notebook 03 has yet to start, incorporate those additions before spending its full training budget. Prepare **one next Kaggle notebook at a time**. Keep held-out tests out of the development runs.

## Phase 4 — Evaluate recovery choices and finish the paper

1. **Test a practical classifier intervention if the mechanism supports it.** Compare keeping the recovered head, tuned DFR, intercept-only adjustment, simple interpolation, ordinary L2 toward zero, warm-starting, and last-layer Group-DRO. For anchored refitting, penalize deviation from the recovered weights and compare balanced average loss with a group-robust loss. Tune the anchor strength inside the fitting split. An anchoring penalty needs a demonstrated advantage in this setting to become a contribution.
2. **Evaluate a validation-only selection rule.** Compare a proposed rule against always keep, always refit, selection by validation WGA, and selection by validation overall accuracy. If interpolation is a candidate, give the rules the same feasible choices. Freeze the rule before test evaluation. Report retrospectively how far each selection trails the best tested classifier on the same test data.
3. **Lock the statistical plan and run the final test evaluation.** Report WGA and the primary interaction, overall and mean-group accuracy, every group accuracy and count, worst–best gap, group-wise false-positive and false-negative rates where defined, worst-group identity including a predeclared near-tie rule, and paired prediction changes. Show the group effect vector and the largest group deterioration. Report all seed values and their spread. Quantify paired uncertainty across independent seeds separately from grouped resampling of the same images across methods, and recompute the worst group in each resample. Account for fitting-draw variability and multiple secondary comparisons. Disclose that historical Waterbirds test results were already examined. Freeze hypotheses, methods, and analysis before inspecting the new CelebA and third-dataset test results.
4. **Measure a matched deployment frontier.** Compare dense FP32, dense INT8, structured FP32, structured INT8, and a naturally compact model with the relevant classifier choices. Use end-to-end ONNX artifacts and the same CPU hardware, runtime, batch size, threads, and warm-up. Record artifact size, parameter count, MACs, WGA, and median and tail latency. Report which option gives the best trade-off at the measured operating points, including any case where dense INT8 is preferable. Put head-folding details in the appendix.
5. **Write and select the venue based on the resulting evidence.** Organize the manuscript around the matched interaction, the supported explanation, the practical recovery decision, and deployment results. Keep ISGP and projected distillation as secondary or appendix results. Pause new pruning algorithms, broad backbone sweeps, and additional quantization variants while the core comparison is underway. Consider *Neurocomputing* for a mechanism and adaptation contribution, *Image and Vision Computing* for an empirical vision study, or *Knowledge-Based Systems* if the selection method is a central result. Verify the required category, year, and indexing before submission. [Scopus Sources](https://www.scopus.com/sources)

## Submission checks

- [ ] Matched dense and pruned controls establish the interaction or define where it is absent.
- [ ] DFR and competing classifier baselines are tuned independently of scoring and test data.
- [ ] The main finding is tested on Waterbirds, CelebA, and SpuCo Animals, with at least two backbone families represented.
- [ ] Discriminating diagnostics support the proposed explanation and show which groups gain or lose.
- [ ] Independent training seeds, paired uncertainty, and the frozen test protocol are documented.
- [ ] The paper identifies when retaining, replacing, or adapting the classifier is useful and reports the deployment trade-offs.

These are project evidence targets drawn from the review. Use the completed Waterbirds caches for mechanism analysis. The fixed CelebA notebook can provide a cross-dataset development baseline while the stronger replication protocol is prepared.
