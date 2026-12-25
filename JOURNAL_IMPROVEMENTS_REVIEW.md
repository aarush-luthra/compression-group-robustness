# Journal submission improvements for group-robust compression

For the experimental sequence adopted after the area-chair review, see the [active journal roadmap](JOURNAL_ROADMAP.md). This document records the evidence, prior proposals, and completed notebook results.

The strongest research question is why structured channel pruning leaves a larger worst-group accuracy (WGA) gap after recovery than the unstructured pruning and INT8 configurations evaluated on Waterbirds. The existing results establish the gap for ResNet-18 and the recovery methods tested. The proposed pruning criterion, distillation method, representation analysis, and deployment claims need experimental support before they can appear as manuscript contributions. The [original proposal](JOURNAL_IMPROVEMENTS_PROPOSAL.md) preserves all ten sections of the pasted review, including its unverified estimates and claims.

## Findings supported by the project evidence

Values below are means over seeds 0, 1, and 2. WGA is the minimum of the four group accuracies within each seed, averaged across seeds. Phase 3 and packaged ONNX are separate runs. [Phase 3 CSV](results/phase3/results.csv) · [Packaged ONNX CSV](results/phase3/dfr_benchmark.csv)

| Comparison | Verified result | Manuscript update |
| --- | --- | --- |
| Dense ERM and Group-DRO | 46.47% and 73.78% WGA. Frozen-backbone DFR raises these to 86.55% and 87.38%. | Establish the baseline subgroup disparity and recovery under the current protocol. |
| 60% unstructured L1 pruning on ERM | 15.73% WGA without recovery, 33.07% after BatchNorm recalibration, 39.88% after scalar bias adjustment, and 85.19% after DFR. Earlier CSV rows under the same model name give 17.19% zero-shot WGA. | Identify the masked recovery sweep explicitly when citing 15.73%. Document run provenance and report actual surviving parameters when matching channel and weight pruning. |
| 80% unstructured L1 pruning on ERM | 0.00% zero-shot WGA and 74.76% after mask-locked Group-DRO fine-tuning. The 12.54 MB figure is gzip size. The dense-format checkpoint is 44.79 MB. | Report compressed storage separately from runtime memory and latency. The timings do not establish a sparse-kernel speedup. |
| 40% structured channel pruning with recovery | Group-DRO + L1 + `bn` + DFR reaches 67.55%. Group-DRO + `taylor_minimax` + `ft_gdro` + DFR reaches 69.28% in FP32 and 66.76% with balanced static INT8. The latter two are 18.09 and 20.62 percentage points below the 87.38% dense Group-DRO + DFR baseline, using unrounded CSV values. | Describe a residual WGA gap after the tested recovery. Its cause and whether stronger recovery can close it remain empirical questions. The 4.10 MB and 12.00 ms figures describe the INT8 backbone, with DFR scored separately. |
| Zero-shot structured `taylor_minimax` on Group-DRO | At 40% pruning, overall accuracy is 24.27%, WGA is 1.45%, and `g2` accuracy is 94.86%. With matched `ft_gdro` and without DFR, L1 reaches 64.38% and `taylor_minimax` 55.87%. | Report the group trade-off. The data support the failure of this configuration. The explanation involving rare-group gradient noise needs a controlled comparison across calibration draws and group sample sizes. |
| Packaged dense Group-DRO with 20 DFR heads | FP32 to static INT8 changes WGA from 87.36% to 87.23%, size from 44.94 to 11.54 MB, and mean one-thread batch-one latency from 47.74 to 18.29 ms on the recorded Intel host. That is 3.89× smaller and 2.61× faster in this benchmark. | Use this as the end-to-end deployment baseline. The INT8 backbone is packaged with an FP64 DFR ensemble. Avoid extending host measurements to mobile CPUs, MCUs, or accelerators without target data. |
| INT8 calibration composition | Phase 3 Group-DRO + DFR gives 86.99% WGA for random calibration and 86.82% for balanced calibration with 200 images per run. | Describe the close means for this configuration. An equivalence claim needs a predeclared margin, repeated independent calibration draws, and uncertainty for the paired difference. |

### Group-balanced BatchNorm is already reported

Table 5.5 of the local final project report (`output/docx/AI253IA_Group_Robust_Compression_Report_FINAL.docx`) includes a three-seed comparison at 40% structured pruning. Ordinary to balanced BatchNorm raises WGA from **49.97% to 50.99%** for L1 and **28.32% to 43.75%** for `taylor_minimax`. Random pruning moves from 23.10% to 24.23%, while pooled Taylor moves from 55.27% to 50.78%. These results suggest that the benefit depends on the pruning criterion. The supplementary per-seed CSV named in the report was absent from the workspace, so these values were verified against the report table only. The checked-in pruning CLI exposes ordinary `bn`. The first reproducibility task is to recover the supplemental runner and CSV, or reproduce the comparison with equal calibration image counts and recorded indices. [Pruning and recovery code](src/prune.py)

## Proposed changes and how to verify them

| Proposal | Publication experiment |
| --- | --- |
| Invariant-Subspace-Guided Pruning (ISGP) | Compare DFR-head Taylor saliency with and without the shortcut penalty against L1, pooled Taylor, balanced Taylor, and current `taylor_minimax`. Use the same dense checkpoint, recovery schedule, and matched parameter or MAC budgets. A balanced probe can still use shortcuts. Verify its background sensitivity directly. |
| Invariant Representation Distillation (IRD) | Compare no distillation, ordinary logit distillation, and projection-based IRD under the same recovery budget. Define how pruned and dense features share a coordinate system, for example retained-channel indexing or a training-only learned projection. Fit probe directions in the same feature coordinates before orthogonalization. An ERM residual direction is a shortcut proxy that requires validation. |
| Normalization and representation audit | Use controlled comparisons of scalar bias, BN and balanced BN, DFR, and fine-tuning. Use factorial comparisons where possible, since recovery steps can interact. Measure task and background probe performance, per-group CKA or effective rank, and paired background swaps. For foreground attribution, verify original CUB mask availability, alignment, and shared transforms, then account for foreground area. CKA and attribution can support a mechanism when paired with interventions. |
| Compression-Induced Disagreement (CID) | Compare dense-versus-compressed disagreement with SELF, pruning-identified exemplars, and high-loss or low-confidence selection at equal subset sizes. Report minority enrichment, error and class composition, and WGA. A zero-group-annotation claim requires group-free training, split construction, checkpointing, model selection, and calibration. Keep group labels for held-out evaluation and distinguish them from task labels used by supervised heads. |
| Compact ONNX DFR | Compare the existing ensemble, an FP32 version of the same multi-head function, and a single affine or distilled head. Measure per-group prediction changes, WGA, worst-group calibration error, artifact size, and interleaved CPU latency. Use execution-provider profiling and operator/output checks before claiming integer-only inference. |
| Broader validation and deployment | Start with Waterbirds and CelebA, and add MobileNetV3 to the ResNet-18 comparison once the pilot is stable. Include augmented training and retain the original protocol as a sensitivity control. Add UrbanCars for multiple shortcuts or ConvNeXt for architecture transfer if the pilot justifies expansion. A matched BN/GN architecture is a stronger normalization control than comparing unrelated backbones. Compare against a compact student at matched size or latency. Treat sub-8-bit simulation and measured low-bit runtime as separate experiments. |

### DFR folding and deployment claims

Each standardization and logistic logit can be folded into an affine function. For scaler mean `m`, scale `s`, logit weights `w`, and intercept `b`, use `w_fold = w / s` and `b_fold = b − m · w_fold`. This is exact in real arithmetic for each logit. The packaged graph rounds intermediate standardized features through FP32, so compare with a numerical tolerance. The deployed ensemble averages **probabilities after sigmoid**. Averaging folded logits and applying one sigmoid changes the function. Temperature scaling with a positive temperature preserves the binary decision at the default threshold of 0.5, so it can change calibration while leaving WGA unchanged at that threshold. Forward the same input through each complete artifact and compare output probabilities as well as labels. The current benchmark already records mean, p50, and p95 latency, so the improvement is interleaved measurement across variants on the same machine and explicit scope for RSS and preprocessing. [ONNX packager](src/benchmark_dfr.py) · [ONNX Runtime quantization documentation](https://onnxruntime.ai/docs/how-to/quantization.html)

An exploratory check used all 599 `val_a` images for each of the three saved Group-DRO INT8 ONNX models. Evaluating the 20 folded heads on the exported backbone features and retaining probability averaging matched the packaged ensemble within `4.1 × 10⁻⁹` maximum absolute probability error. The single mean-logit head changed 1, 1, and 0 predictions across seeds 0, 1, and 2. WGA moved from 88.41% to 88.84%, 90.99% to 90.56%, and 89.70% to 89.70%, respectively. The near-identical mean WGA masks two opposite 0.43-point shifts, and the largest probability change was 0.1303. This check used validation features and NumPy head evaluation. Test-set parity, calibration, and latency for a new exported artifact still need to be measured.

The exported seed-0 FP32 folded ensemble retained all 599 `val_a` predictions and reduced the complete INT8-backbone artifact from 11.54 to 11.33 MB. Maximum probability drift was `1.13 × 10⁻⁷`. Worst-group calibration error stayed at 11.79%, and median latency measured 14.37 ms for the original and 14.25 ms for the folded ensemble over three blocks of 20 one-thread calls per model. The median alone does not establish a speedup. The single-head export changed one prediction and retained the previously observed 88.84% validation WGA. [Exported-head validation benchmark](results/journal/dfr_folded_validation_seed0.csv)

### Selection and uncertainty

- Describe DFR as two-direction validation fitting and selection. Ten heads fit on `val_b` and select regularization on `val_a`, and ten do the reverse. Reserve independent development data or use a nested split if those same validation examples will be used to calibrate or select a new head. The saved `val_a` contains 599 images and 66 `g2` examples. Keep the original Waterbirds test scores as retrospective evidence, and lock the expanded protocol before scoring held-out test predictions. [DFR code](src/dfr.py) · [Frozen split](results/phase3/val_split.json)
- Report per-seed effects, per-group accuracy and counts, and paired intervals for WGA differences. Keep resampling uncertainty over test examples separate from variation across training seeds. The existing CSV contains bootstrap bounds for many test rows, with 27 of 507 rows missing bounds, and the current bootstrap resamples examples rather than training seeds. Define the primary WGA contrast, the comparison family, and the unit of inference before running the confirmatory study. [Metrics code](src/metrics.py)
- Five paired seeds can support an exploratory effect-size check. The minimum exact two-sided seed-level sign-flip p-value at five pairs is `2/32 = 0.0625`, even with unanimous effects. Remove the proposal's five-seed `p < 0.05` gate for that test. Plan enough seeds for the chosen effect size and multiplicity correction. McNemar on pooled labels answers a paired error-rate question for those predictions and does not directly test the minimum group accuracy across training runs.

## Literature and journal checks

- Group-DRO and DFR support the training and recovery baselines. Earlier work already studies disparate pruning effects and bias in pruned vision models. CVPR 2026's *Bias In, Bias Out?* further narrows the novelty claim. Frame novelty around physical dependency-aware channel removal, the incremental value of the shortcut penalty and projected recovery, and matched deployment measurements. Publication priority and generality still require evidence. [Group-DRO](https://arxiv.org/abs/1911.08731) · [DFR](https://arxiv.org/abs/2204.02937) · [Taylor pruning](https://openaccess.thecvf.com/content_CVPR_2019/papers/Molchanov_Importance_Estimation_for_Neural_Network_Pruning_CVPR_2019_paper.pdf) · [DepGraph](https://arxiv.org/abs/2301.12900) · [Disparate pruning impact](https://arxiv.org/abs/2205.13574) · [Bias in pruned vision models](https://arxiv.org/abs/2304.12622) · [Bias In, Bias Out?](https://openaccess.thecvf.com/content/CVPR2026/papers/De_Moura_Matos_Bias_In_Bias_Out_Finding_Unbiased_Subnetworks_in_Vanilla_Models_CVPR_2026_paper.pdf)
- CID overlaps with disagreement-based last-layer retraining and pruning-identified examples. Cite SELF for group-label-efficient recovery and include recent group-label-free robustness methods as context. The subpopulation-shift benchmark provides protocol context. [SELF](https://arxiv.org/abs/2309.08534) · [Selective Brain Damage](https://research.google/pubs/selective-brain-damage-measuring-the-disparate-impact-of-model-pruning/) · [Alignment-Gated Suppression](https://openreview.net/pdf?id=L2L1hi0FGj) · [Filtering-based WGA](https://ieeexplore.ieee.org/abstract/document/11297968) · [Change is Hard](https://arxiv.org/abs/2302.12254)
- The distillation paper appeared in **TMLR in November 2025**. Its preprint dates to November 2024. Fair-GPTQ was first posted in 2025 and revised in 2026. The LLM calibration, structured pruning and quantization papers, and the vision-language quantization study give adjacent evidence for their own settings. [AGRE-KD publication](https://openreview.net/attachment?id=G2BEBaKd8Y&name=pdf) · [Fair-GPTQ](https://arxiv.org/abs/2509.15206) · [Calibration data study](https://aclanthology.org/2024.acl-long.544/) · [FASP](https://ojs.aaai.org/index.php/AAAI/article/download/30256/32240) · [DRPruning](https://arxiv.org/abs/2411.14055) · [Vision-language quantization](https://arxiv.org/abs/2410.20265)
- **Neurocomputing** and **Pattern Recognition** are 2025 SCImago Q1 in their listed relevant categories. **Pattern Recognition Letters** is Q1 in Computer Vision and Pattern Recognition and Q2 in Artificial Intelligence, Signal Processing, and Software in the same edition. **Computer Vision and Image Understanding** is a relevant vision-scope candidate. TMLR is an open-access venue to consider if the institution accepts it for this submission goal. Use the institution's required index, category, and year, and verify the publication route and fees with the publisher. The proposal's impact factors, blanket fee claims, and reviewer thresholds were not established by this audit. [Neurocomputing SJR](https://www.scimagojr.com/journalsearch.php?q=24807&tip=sid) · [Pattern Recognition SJR](https://www.scimagojr.com/journalsearch.php?q=24823&tip=sid) · [Pattern Recognition Letters SJR](https://www.scimagojr.com/journalsearch.php?clean=0&q=24825&tip=sid) · [CVIU author guide](https://www.sciencedirect.com/journal/computer-vision-and-image-understanding/publish/guide-for-authors) · [TMLR policies](https://www.jmlr.org/tmlr/editorial-policies.html)
- The weights in the proposed ranking formula sum to one, but its displayed scores differ from the formula applied to the supplied inputs. The recalculated order and scores are D1 8.18, D3 8.08, D6 7.46, D2 7.37, D4 7.11, D5 7.03, D7 6.56. These are planning judgments. The weekly timeline lists 52 GPU hours before CPU-only work, while the summary budgets 38–50 quota hours. Account-specific Kaggle quota and acceleration vary, so measure representative runs and record wall time and GPU usage separately. [Kaggle GPU guidance](https://www.kaggle.com/docs/efficient-gpu-usage)

## Earlier submission sequence

1. Update the manuscript claim to **structured channel pruning retained a large recovery gap under the tested protocol**. Correct the deployment table to identify backbone-only and end-to-end measurements. Reconcile Phase 3 and supplementary runs and publish the supporting per-seed outputs.
2. Pilot L1, pooled and minimax Taylor, DFR-head Taylor, and ISGP at 40% channel pruning on Waterbirds. Match budgets and vary the shortcut penalty. Compare IRD with ordinary distillation using the same updates and teacher. Use the already reported balanced BN comparison as a control, and verify its provenance.
3. If the pilot produces consistent gains, extend to a second dataset and backbone and collect direct mechanism and calibration evidence. Report gains against the strongest matched baseline, with per-group results and intervals. Evaluate CID and compact ONNX DFR as distinct hypotheses with their own controls. Treat proposed WGA, latency, and footprint targets as acceptance criteria for experiments.

### Manuscript wording for the current evidence

> On Waterbirds with ResNet-18, the effect of compression on worst-group accuracy depended on the compression method and the recovery procedure. Deep Feature Reweighting recovered 85.19% worst-group accuracy after 60% unstructured pruning of the ERM model, compared with 86.55% for dense ERM with DFR. With 40% structured channel pruning and Group-DRO fine-tuning, the minimax Taylor configuration reached 69.28% with DFR in FP32 and 66.76% with a static INT8 backbone, compared with 87.38% for dense Group-DRO with DFR. These gaps show that the recovery procedures tested were less effective for the evaluated structured pruning configuration. Further experiments are needed to determine whether channel removal suppresses task information or whether different pruning and recovery procedures can close the gap.

Use **INT8 backbone with separately evaluated DFR** for the 4.10 MB, 12.00 ms compound configuration and **packaged ONNX end-to-end** for the 11.54 MB, 18.29 ms INT8 Group-DRO ensemble. For the folded FP32 head, report validation measurements as exploratory deployment evidence until the final artifact has a held-out test evaluation.

## Implementation status

The validation-only pilot now runs the five main pruning arms and all six recovery arms against the same teacher. A one-seed Waterbirds smoke run completed every arm at 40% channel pruning, with 4,011,514 parameters in each pruned model. It used four images per group in each validation half, 16 training calibration images per arm, and eight recovery samples per training arm. Those scores exercise the pipeline and do not estimate the size of a recovery effect. The CelebA and MobileNetV3-Large data, training, and pilot paths are available for replication. [Smoke results](results/journal/waterbirds_seed0_smoke.csv) · [Run instructions](README.md#journal-pilot)

A separate seed-0 run used the full Waterbirds validation halves, with no BatchNorm recalibration or backbone fine-tuning. All five 40% pruned backbones had 4,011,514 parameters and 672,380,035 convolution and linear MACs. With the fixed-C DFR refit, WGA was 47.21% for L1, 50.64% for pooled Taylor, 53.03% for minimax Taylor, 49.36% for probe Taylor, and 50.00% for the shortcut-penalized prototype. Dense DFR reached 83.33%. Minimax Taylor led this individual comparison after DFR, while pooled Taylor led among pruned models with the original head. The shortcut penalty gained 0.64 points over probe Taylor and trailed minimax Taylor by 3.03 points after DFR. The next research comparison is matched fine-tuning and distillation across seeds, with the held-out test reserved for the locked protocol. [Full-validation seed-0 results](results/journal/waterbirds_seed0_zero_shot.csv)

## Three-seed Kaggle recovery study

The archive contains 15 completed jobs, 162 aggregate metric rows, and 48,519 per-image prediction rows. The audit checked the saved file hashes, paired validation indices, and per-group scores reconstructed from predictions. All pruned arms matched at 4,011,514 parameters and 672,380,035 convolution and linear MACs. The notebook logged 51.8 minutes of job time on one Tesla T4, excluding setup and downloads. The teachers were held fixed and recovery used augmented training. [Kaggle results archive](outputs/journal_study_01.zip)

| Validation contrast at 40% channel pruning | Mean WGA difference | Paired 95% validation-example interval |
| --- | ---: | ---: |
| ISGP vs. minimax Taylor after Group-DRO fine-tuning and DFR | −0.55 pp | −6.54 to +4.10 pp |
| ISGP vs. probe-only Taylor after Group-DRO fine-tuning and DFR | −1.34 pp | −5.96 to +4.49 pp |
| Projected vs. logit distillation on ISGP after DFR | +3.34 pp | −1.58 to +8.53 pp |
| ISGP vs. minimax Taylor after projected distillation and DFR | +0.49 pp | −5.97 to +5.57 pp |

The first row was the predefined primary contrast. Its seed-level differences were +2.20, +0.43, and −4.29 points. These intervals resample validation examples while holding the three training seeds fixed. They do not measure uncertainty across new seeds. The shortcut-penalized pruning criterion has no demonstrated advantage under this protocol. The projected-distillation result on ISGP is exploratory.

| Selected configuration | Original classifier WGA | Fixed-C DFR WGA |
| --- | ---: | ---: |
| Dense Group-DRO | 75.76% | 81.66% |
| L1 + Group-DRO fine-tuning | **77.78%** | 67.82% |
| Minimax Taylor + Group-DRO fine-tuning | 67.68% | 67.79% |
| ISGP + Group-DRO fine-tuning | 71.01% | 67.24% |
| ISGP + projected distillation | 72.86% | 70.43% |
| Probe Taylor + projected distillation | 70.20% | **74.22%** |

The strongest pruned mean depends on the classifier evaluated. The fixed-C DFR refit lowered validation WGA for every L1 fine-tuning seed, by 9.96 points on average. Probe Taylor with projected distillation showed the opposite pattern. These are observed development results for this specific DFR refit. They motivate a controlled recovery and classifier comparison. They do not establish that DFR in general harms pruned models.

The first notebook left logit and projected distillation untested for L1 and pooled Taylor. The [follow-up notebook](notebooks/journal_02_waterbirds_recovery_controls_kaggle.ipynb) fills those cells at the same budget, evaluates the original classifier and the fixed-C refit separately, and reruns the Group-DRO-only controls. Its primary contrast compares projected and logit distillation on L1 with the original classifier. The results will guide the next cross-dataset protocol. Waterbirds test evaluation remains reserved for the frozen comparison.

## Kaggle recovery-control study

The second archive contains six completed jobs, 42 metric rows, and 12,579 per-image prediction rows. The audit verified the saved hashes, validation indices, and aggregate metrics from the predictions. All 12 repeated native and fixed-C control scores matched Study 01 exactly, with the same recorded software and input environment. The six jobs took 27.7 minutes on one Tesla T4, excluding setup and downloads. [Study 02 results](outputs/journal_study_02.zip)

| L1 recovery at 40% channel pruning | Native-head validation WGA | Fixed-C DFR validation WGA |
| --- | ---: | ---: |
| Group-DRO fine-tuning | 77.78% | 67.82% |
| Logit distillation | 76.26% | 67.40% |
| Projected distillation | 78.51% | 73.81% |

Projected distillation led the native-head primary comparison by 2.25 points over logit distillation, with seed differences of −2.67, +3.35, and +6.06 and a paired 95% validation-example interval of −5.47 to +7.07 points. The mean gain over Group-DRO fine-tuning was 0.73 points with an interval of −5.10 to +5.18 points. The data do not establish a reliable native-head improvement. Secondary contrasts showed larger gains for projected distillation on L1 with DFR (+6.41 points, interval +2.06 to +10.62) and on pooled Taylor with the native head (+5.53 points, interval +0.96 to +8.56). Those comparisons are exploratory and their intervals condition on the three observed seeds.

The L1 classifier-refit drop repeated at −9.96 points, with the conditional paired interval spanning −14.95 to −0.44 points. Group `g2` was the weakest group in every native-head run. Its mean accuracy rose from 77.78% to 79.80% after refitting, while the other three groups lost accuracy. The lowest group shifted to `g1` in seeds 0 and 1 and `g3` in seed 2. The evidence supports a change in group trade-offs for this specific head refit on these backbones. Which part of the refit causes it remains unresolved.

The [CelebA development notebook](notebooks/journal_03_celeba_classifier_replication_kaggle.ipynb) holds the architecture fixed and compares fixed-C DFR with the native classifier on the same 40% L1-pruned and Group-DRO fine-tuned backbone. Dense Group-DRO provides a reference for the classifier swap, and distillation is secondary. CelebA teachers use a fixed augmented training schedule without validation-based checkpoint selection. All recovery arms use the same number of training draws as the Waterbirds recovery arms. Any results from this notebook are validation evidence. The [active roadmap](JOURNAL_ROADMAP.md#phase-3--replicate-across-datasets-and-architectures) specifies the extra controls for the revised replication.

## Matched Waterbirds and tuned DFR study

Study 04 completed 12 arms. The audit checked 156 WGA rows and all per-seed interactions against 93,444 validation predictions. Within each seed, the dense and 40% L1-pruned models shared the parent, image draw schedule, and 750 recovery updates. DFR tuning used folds inside `val_b` and evaluation used `val_a`. [Study 04 results](outputs/journal_study_04.zip)

| Group-DRO recovery arm | Native WGA | Tuned L1 DFR, 20 refits | Refit effect |
| --- | ---: | ---: | ---: |
| Dense plus matched recovery | 86.44% | 83.86% | −2.58 pp |
| 40% L1-pruned plus matched recovery | 77.78% | 70.30% | −7.48 pp |

The primary pruning–refit interaction averaged **−4.89 pp**. Seed-level values were −9.49, −0.91, and −4.29 pp. The paired 95% interval over validation examples was −11.44 to +4.21 pp, conditional on the three trained seeds. The refit degraded the pruned arm on every seed even with tuning and repeated fits. It also degraded the dense control, and the interval for the difference between arms includes zero. Treat the additional drop associated with pruning as a development estimate. Interpolation stayed near the native head in the pruned Group-DRO arm (77.39% versus 77.78% WGA). Its value as an adaptation method still needs an independent test.

The first CelebA run stopped before training because Google Drive throttled the image download. Notebook 03 now accepts Kaggle's CSV mirror as a mounted input and checks the task labels and split assignments against the official metadata. This is the previously defined development comparison. The matched dense recovery and tuned DFR replication on CelebA remains a separate experimental step. [Kaggle CelebA input](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset)

## CelebA development replication

Study 03 completed all three teacher and recovery runs. The audit checked the teacher hashes, 24 aggregate metric rows, and all six reported seed-level contrasts. The archive contains aggregate results, so the paired intervals could not be reconstructed locally from per-image predictions. [Study 03 results](outputs/journal_study_03.zip)

| CelebA configuration | Native validation WGA | Fixed-C DFR validation WGA |
| --- | ---: | ---: |
| Dense Group-DRO teacher | 82.90% | 84.71% |
| 40% L1 pruning + Group-DRO fine-tuning | 79.29% | 81.05% |
| 40% L1 pruning + logit distillation | 80.22% | 81.26% |
| 40% L1 pruning + projected distillation | 72.55% | 77.97% |

The primary classifier refit improved the pruned Group-DRO arm by **+1.75 pp**, with seed effects of +1.12, +0.84, and +3.30 pp and a conditional validation-example interval of +0.49 to +3.07 pp. The dense teacher improved by +1.82 pp, giving a descriptive difference of −0.06 pp with an interval of −1.18 to +3.11 pp. The dense arm did not receive matched recovery in Study 03. The CelebA validation result differs in direction from the Waterbirds fixed-C result and limits a general claim that refitting hurts after pruning. The different head protocols and dense controls must be aligned before attributing that difference to dataset conditions. Projected distillation lagged logit distillation by 7.67 pp with the native classifier in this secondary comparison.

## Matched dense and pruned comparison on CelebA

Study 05 completed 12 configurations across three seeds. The audit matched the reported teacher, validation split, and dataset metadata hashes to Study 03, verified the shared recovery schedule within each seed and the 750 updates per configuration, and recomputed worst-group accuracy (WGA) from the four group accuracies in all 156 rows. All 72 seed-level and 24 mean contrasts matched the reported values. Heads were fit and tuned within `val_b` and scored on `val_a`. The official test split remains reserved. [Study 05 notebook](notebooks/journal_05_celeba_matched_dfr_kaggle.ipynb) · [Study 05 results](outputs/journal_study_05.zip)

| Group-DRO recovery on CelebA | Native validation WGA | Tuned DFR validation WGA | Change |
| --- | ---: | ---: | ---: |
| Dense | 75.69% | 80.21% | +4.51 pp |
| 40% L1 channel pruning | 79.29% | 80.99% | +1.70 pp |

The primary interaction (pruned change minus dense change) was **−2.81 pp**, with seed values of −2.23, +1.48, and −7.69 pp. Seed 2 contributed the largest difference and its dense native head scored 68.13% on the 91-image worst group. The reported 95% interval (−5.66 to −0.55 pp) reflects resampling validation examples conditional on the three fitted seeds. The aggregate archive omits per-image predictions, so the interval could not be reconstructed locally. More independent seeds are needed to assess how stable the interaction is.

Tuned DFR improved the pruned CelebA model in all three seeds. It lowered the matched Waterbirds pruned arm's WGA by 7.48 pp on average. Both datasets had negative average interactions because the pruned arm gained less on CelebA and lost more on Waterbirds. The teacher schedules differ across datasets, so the observed changes support investigating the starting classifier and group margins before assigning an explanation.

## Waterbirds pruning and recovery factorial

Study 06 completed all 40 configurations across five fresh final-epoch Group-DRO parent seeds. The audit verified 184 file checksums, within-seed parent and training-draw hashes, 750 recovery steps per configuration, all 311,480 paired predictions and reconstructed WGA, and both primary bootstrap intervals. The notebook source hashes also matched. The run scored the development split only. [Study 06 archive](outputs/journal_study_06.zip)

| L1 pruning target | Conv/linear MACs removed | Tuned DFR change after ERM | Tuned DFR change after Group-DRO | Group-DRO interaction vs. dense |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 0% | +19.17 pp | +12.16 pp | Reference |
| 20% | 35.38% | +12.25 pp | +16.50 pp | +4.34 pp |
| 40% | 62.92% | +22.65 pp | +15.42 pp | **+3.25 pp** |
| 60% | 82.78% | +13.95 pp | +18.49 pp | +6.32 pp |

For the primary 40% Group-DRO comparison, dense WGA rose from 58.28% to 70.45% and pruned WGA rose from 54.49% to 69.91%. Seed-level interactions were +7.80, +4.96, −30.48, +23.38, and +10.61 pp. The 95% interval conditional on the fitted models was −0.65 to +9.01 pp. Resampling seeds and validation examples widened it to **−13.49 to +18.57 pp**. The estimate is too uncertain to establish either a pruning-specific benefit or practical equivalence within ±3 pp. The secondary recovery-objective contrast at 40% was −0.22 pp (crossed interval −14.77 to +16.01 pp).

The tuned refit helped the 40%-pruned arm in four of five seeds. In seed 5, WGA fell from 74.24% to 67.81% as the worst group shifted from waterbirds on land to landbirds on water. Landbirds on water lost 27 net correct predictions out of 233 (34 correct-to-incorrect and seven incorrect-to-correct). Intercept-only refitting also lost 6.00 pp on this seed, while interpolation lost 4.29 pp. Across the five pruned models, the mean WGA gains from intercept-only and interpolation were +10.77 and +15.84 pp, respectively. These exploratory comparisons motivate a controlled test of threshold shifts and head-direction changes on matched embeddings.

The earlier Waterbirds pilot found a −7.48 pp pruned refit effect under a historical parent protocol. The new fixed-epoch cohort had lower native WGA and a positive mean pruned refit effect. The two cohorts establish that the observed refit direction changes across tested training conditions. Which parts of the parent training and selection protocol explain the difference remains open. Keep them separate in the paper and carry the full seed variation into the mechanism study.

## Waterbirds threshold and classifier-direction diagnostics

Study 07 completed both development cohorts using all 16 original cached backbones at 0% and 40% pruning under Group-DRO recovery. The audit verified 14 file checksums, feature-cache provenance, 134,176 predictions, group accuracy and transitions, fitting-fold isolation, and all 24 contrasts with both bootstrap intervals. The full-refit results reproduce the Study 04 and Study 06 point estimates. [Study 07 archive](outputs/journal_study_07.zip)

| 40% pruned models | Retained WGA | Threshold-only WGA | Tuned full DFR WGA | Full DFR minus threshold-only |
| --- | ---: | ---: | ---: | ---: |
| Historical parents, three seeds | 77.78% | 76.11% | 70.30% | −5.81 pp (−13.17 to +0.86) |
| Fixed-epoch parents, five seeds | 54.49% | 65.67% | 69.91% | +4.24 pp (−1.76 to +11.03) |

Intervals in the table resample seeds and validation examples together. In the fixed-epoch pruned cohort, threshold-only tuning gained **+11.18 pp** over retaining the head (95% interval +0.78 to +20.40 pp). The extra gain from full DFR remains uncertain. In the historical pruned cohort, the direction control, which changes the decision direction while matching the retained score mean and scale on the fitting split, lost **10.12 pp** on average and lost WGA in all three seeds. Its crossed interval was −18.91 to +0.92 pp. This pattern motivates testing the role of direction while preserving uncertainty across training seeds.

The groups exposed different trade-offs. In the fixed-epoch pruned cohort, threshold tuning gained +10.15 pp for waterbirds on water and lost −6.61 pp for landbirds on water. The full refit gained +9.70 pp for waterbirds on land and lost −1.12 pp for landbirds on water. For the historical pruned models, the full refit lost −11.16 pp for landbirds on water. The development learning curves were non-monotonic. For example, L1 at half the feasible balanced fitting budget scored 73.82% WGA versus 70.30% at the full budget on the historical pruned models. Treat this as sensitivity to the fitting protocol. Last-layer Group-DRO also fell below tuned DFR on the fixed-epoch pruned cohort (54.43% versus 69.91%), motivating a matched objective comparison with optimization checks before drawing a mechanism claim.

## Waterbirds representation probes

Study 08 completed all 16 matched post-recovery backbones across both cohorts. The audit verified 11 checksums, the archived input references, 76,672 predictions, fit/score partitioning, covariance summary calculations, and all 24 paired contrasts with both intervals. [Study 08 archive](outputs/journal_study_08.zip)

| Standardized tuned L2 probe | Historical change after pruning | Fixed-epoch change after pruning |
| --- | ---: | ---: |
| Bird-type worst-group accuracy | −14.68 pp [−26.10, −6.71] | +1.27 pp [−8.11, +10.96] |
| Background balanced accuracy among landbirds | −6.22 pp [−9.37, −3.15] | −1.37 pp [−4.33, +1.37] |
| Background balanced accuracy among waterbirds | −6.00 pp [−12.81, +0.81] | +3.92 pp [−3.19, +11.14] |

Intervals are 95% and resample seeds and scoring examples. Historical bird-type probe WGA declined from 87.70% to 73.02%. Fixed-epoch bird-type probe WGA was 70.35% dense and 71.62% pruned, with a wide interval on the difference. In the historical cohort, both useful bird-type information and background information became less accessible to the tested linear probes. The probe results do not establish a selective reduction in reliance on background.

Standardized covariance effective rank averaged 136.9 dense and 82.2 pruned for the historical cohort, versus approximately 1.4 in both conditions in the fixed-epoch cohort. This large difference in feature spectra is specific to the two trained cohorts. The parent-training and selection protocols differ, and a probe on recovered features cannot isolate when the differences arose. The next comparison will test whether the refit interaction generalizes to a MobileViTv3 backbone with matched recovery, with model and pruning compatibility verified first.

## MobileViTv3-XS Waterbirds pilot

Study 09 passed its T4 compatibility checks and completed all ten configurations from five parents. The 40% target applied to eligible internal expansion channels in seven inverted residual blocks. It reduced parameters from 1.851M to 1.689M (**8.71%**) and counted convolution/linear MACs from 657.25M to 515.31M (**21.60%**). The audit verified 25 file checksums, the frozen development split, the matched 750-update budget and schedule hashes, 77,870 predictions, the group transitions, and both bootstrap intervals for all six contrasts. [Study 09 archive](outputs/journal_study_09.zip)

| Group-DRO recovery | Retained WGA | Intercept-only WGA | Tuned DFR WGA |
| --- | ---: | ---: | ---: |
| Dense | 0.00% | 0.00% | 37.08% |
| 40% of eligible channels removed | 0.00% | 0.00% | 20.08% |

Every retained classifier predicted waterbird for all 599 scoring examples, yielding 22.20% overall accuracy and 0% WGA. Its per-example logit difference varied by at most 4e-9 within any arm. The intercept-only adjustment switched all predictions to landbird. Tuned DFR recovered some discrimination. The pruned-minus-dense refit interaction was −17.01 pp with a 95% seed-and-example interval of −36.98 to +4.74 pp. Both collapsed retained heads and the broad interval limit interpretation. Treat Study 09 as an engineering success and a failed training baseline. Architecture transfer remains unconfirmed.

The diagnosis replay verified all five parents and ten recovered caches and evaluated 9,000 predictions on the same 600 `val_b` images. Every parent already predicted waterbird on every image, so collapse was present before pruning and recovery. Across the five parents the median convolution-kernel norm ratio was approximately 0.02914 relative to initialization. A scalar decay-only calculation using the original 30-epoch learning-rate and momentum schedule gave 0.02907 remaining. That agreement supports excessive transferred weight decay as the leading explanation. It does not establish that a lower value fully repairs training. [Study 09 diagnosis archive](outputs/journal_study_09_diagnosis.zip)

The corrected Study 09 run changes only the parent weight decay from 0.3 to 0.0001 and holds the 30 parent epochs and five recovery epochs fixed. It records group-wise learning curves on `val_b` and stops if a parent or recovered classifier fails the predeclared viability check. [Study 09 notebook](notebooks/journal_09_mobilevitv3_waterbirds_kaggle.ipynb)

### Repaired MobileViTv3 training baseline

All five repaired parents and all ten recovered classifiers passed the prespecified viability checks. The audit verified 35 file checksums, the original pretrained checkpoint and split, the matched 750-update recovery schedules and pruning budgets, 77,870 scoring predictions, all group transitions, and the reported paired effects and intervals. The change from one-class prediction in the original run to viable parents under the matched 30-epoch protocol supports the weight-decay diagnosis. Physical pruning again removed **8.71% of parameters** and **21.60% of counted convolution/linear MACs**. [Repaired Study 09 archive](outputs/journal_study_09_repaired.zip)

| MobileViTv3 Group-DRO recovery | Retained WGA | Tuned DFR WGA | DFR effect |
| --- | ---: | ---: | ---: |
| Dense | 79.39% | 83.94% | +4.54 pp |
| 40% of eligible internal channels pruned | 65.59% | 67.20% | +1.62 pp |

The paired interaction was **−2.92 pp** with a 95% seed-and-image interval of **−12.92 to +10.74 pp**. Tuned DFR helped all five dense models but had mixed effects in the pruned models, including one unchanged seed. The development results establish a functioning second backbone and leave a pruning-specific change in refit effectiveness unresolved. The original failed run remains documented separately.

Mean parent WGA on `val_b` was 80.00% at epochs 5 and 10 and 78.21% at the fixed 30-epoch endpoint. The logged trajectory shows no steady improvement after epoch 10 under this schedule. Use the fixed endpoint for the main comparison.

### MobileViTv3 parent-training duration sensitivity

All five 60-epoch seeds passed the parent and recovery checks. The audit verified 37 checksums, 77,870 predictions, all paired intervals, and the match to the 30-epoch checkpoint initialization, GPU and package versions, split, recovery draws, realized parameter counts, and counted MACs. The 60-epoch cosine schedule was set from epoch one. [Study 09 duration archive](outputs/journal_study_09_duration.zip)

| Recovery configuration | 30-epoch retained WGA | 30-epoch tuned DFR WGA | 60-epoch retained WGA | 60-epoch tuned DFR WGA |
| --- | ---: | ---: | ---: | ---: |
| Dense | 79.39% | 83.94% | 73.33% | 80.91% |
| Pruned | 65.59% | 67.20% | 60.61% | 66.68% |

The mean 60-epoch WGA was lower in all four head-by-pruning cells. The pruning/refit interaction was −2.92 pp at 30 epochs and −1.50 pp at 60 epochs. The paired change was +1.42 pp, with a 95% seed-and-image interval of −13.40 to +12.58 pp. The duration comparison remains imprecise. Keep the planned 30-epoch architecture comparison as primary and report the 60-epoch run as a sensitivity check. The official test split was reserved throughout.

## SpuCo Animals multiclass replication

Study 11 completed all ten matched arms across five ResNet-18 seeds. The audit verified 32 file checksums, the official train and validation group counts, every logged fitting fold and balanced draw, the within-seed parent and recovery schedule records, 31,560 predictions, and all paired intervals. The official test split was reserved. Physical pruning removed **64.11% of parameters** and **62.92% of counted convolution and linear MACs**. [Study 11 archive](outputs/journal_study_11_spuco.zip)

| SpuCo Animals Group-DRO recovery | Retained WGA | Tuned multiclass DFR WGA | DFR effect |
| --- | ---: | ---: | ---: |
| Dense | 72.31% | 74.62% | +2.31 pp |
| 40% L1 channel pruning | 58.46% | 47.69% | −10.77 pp |

The paired pruning/refit interaction was **−13.08 pp** with a 95% seed-and-image interval of **−41.54 to +12.31 pp**. Four seeds had negative interactions and one had zero. The validation score split has 13 examples in each minority group, which limits resolution of WGA in the development run. The intercept-only head scored 60.00% after pruning versus 58.46% for the retained head, an exploratory contrast. SpuCo extends the comparison to four classes and eight groups. Combined with Waterbirds and CelebA, the evidence supports reporting that refit outcomes vary across settings and leaves the pruning-specific effect unresolved.

The next phase is to freeze the held-out evaluation and classifier policy across the completed development comparisons. Carry forward paired dense/pruned results and report uncertainty across seeds and examples. Keep the official tests reserved until the protocol is written.
