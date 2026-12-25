# Journal experiment audit

Updated 24 December 2026. The [implementation plan](JOURNAL_RESEARCH_IMPLEMENTATION_PLAN.md) defines the experimental order. The [study notes](JOURNAL_IMPROVEMENTS_REVIEW.md) report the earlier output checks.

| Repository archive | Verified development evidence | Scope for the next run |
| --- | --- | --- |
| Studies 01–02 | Fixed-C head refits on Waterbirds and 12 exactly repeated controls | Retain the original head protocol as a secondary endpoint |
| Study 03 | Three CelebA seeds and fixed-C refits. Dense teachers had a different recovery budget | Keep this comparison separate from matched recovery |
| Study 04 | Waterbirds 0% and 40% pruning, two recovery objectives, and 12 configurations. The mean tuned DFR interaction was −4.89 pp under Group-DRO | Use the same recovery steps and head protocol for the expanded factorial |
| Study 05 | CelebA matched follow-up. Teacher and split hashes match Study 03. Tuned DFR effects were +4.51 pp dense and +1.70 pp pruned | Reserve the archive number and name the Waterbirds factorial Study 06 |
| Study 06 | Waterbirds factorial. Verified 40 recovery configurations, 184 file checksums, 311,480 paired predictions, and both primary intervals | Diagnose group and seed differences before selecting additional training runs |
| Study 07 | Threshold and direction diagnostics across both original Waterbirds cohorts. Verified 16 cached backbones, 134,176 paired predictions, 14 file checksums, and both intervals for all 24 contrasts | Test label and background probes on matched embeddings while preserving cohort-specific results |
| Study 08 | Verified 16 cached backbones, 11 file checksums, 76,672 probe predictions, both intervals for all 24 contrasts, and the covariance summaries | Preserve cohort-specific interpretation and proceed to architecture compatibility checks |
| Study 09 | Verified physical MobileViTv3-XS channel pruning, ten matched arms, 25 file checksums, 77,870 predictions, and all six contrasts. Every retained head predicted one class. | Diagnose the baseline collapse before drawing cross-architecture conclusions |
| Study 11 | Verified five SpuCo Animals seeds, 32 file checksums, 31,560 predictions, and the multiclass fitting and paired analysis | Freeze the official test protocol |
| Study 12 preflight | Passed for all 36 frozen models. Verified the archived receipt checksum and confirmed that official test scoring had not started | Score the official test splits in receipt-gated test mode |
| Study 12 first test attempt | Three cohorts completed. Verified 26 archive checksums, 706,956 prediction rows, worst-group accuracies, and per-seed effects | Re-run the repaired notebook to complete SpuCo and check repeatability |
| Study 12 final | All 36 models completed. Verified 34 file checksums, both receipt fingerprints, and 826,956 prediction rows. All 24 result files from the first attempt reproduced byte for byte | Use the archived results for the manuscript and measure deployment performance separately |
| Study 13 | All 50 Waterbirds ONNX artifacts completed. Verified 208 archive checksums, 289,700 prediction records, and 75,000 latency observations across 150 isolated timing sessions | Use measured latency, file size, and accuracy. Peak RSS requires a separate measurement if needed |

The user reported about 14 minutes on Tesla T4 for the partial attempt. It stopped at the first pruned SpuCo backbone. Torch-Pruning needs autograd to reconstruct the channel dependencies, and the test code had scoped inference mode over model loading. The repair limits inference mode to the forward passes. The notebook records the old and new source fingerprints and validates the locked receipt against the one changed file before test scoring.

The primary Waterbirds ResNet-18 DFR-by-pruning interaction was +0.99 percentage points (95% crossed seed-and-image bootstrap interval: -11.65 to +10.88). The interval includes zero and extends beyond both sides of the provisional +/-3 pp practical margin. The partial run therefore leaves the direction and practical size of the interaction unresolved. The official test results from the three completed cohorts were inspected before the repair. The repaired run reproduced all 24 result files from the first attempt byte for byte and completed SpuCo. The final manifest recorded 948.64 seconds of notebook execution and 679.41 seconds of official test evaluation on Tesla T4.

| Study 12 cohort | Tuned DFR effect on dense WGA (pp) | Tuned DFR effect on pruned WGA (pp) | Interaction (pp) | Crossed 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| Waterbirds ResNet-18 (primary) | +16.54 | +17.52 | +0.99 | -11.65 to +10.88 |
| CelebA ResNet-18 | +3.52 | +1.11 | -2.41 | -5.90 to +1.71 |
| Waterbirds MobileViTv3-XS | +6.43 | +5.69 | -0.74 | -5.47 to +3.60 |
| SpuCo Animals ResNet-18 | -2.20 | -9.60 | -7.40 | -12.32 to -1.64 |

SpuCo Animals is a secondary evaluation. The interval is descriptive, and the potential ImageNet pretraining overlap with the ImageNet-derived benchmark limits the interpretation.

The Study 12 preflight receipt SHA-256 is `ce5089b508b2de062dab4303e7a41f9ac6fed829ecde8d9ccf5798d473a89290`. It covers 10 Waterbirds ResNet-18 models, six CelebA ResNet-18 models, 10 Waterbirds MobileViTv3-XS models, and 10 SpuCo Animals ResNet-18 models.

Waterbirds Study 04 uses the historical Phase 3 ResNet-18 parents. Phase 3 ran a Group-DRO training grid with validation-WGA selection. Its `val_a` therefore has checkpoint-selection history, and Waterbirds test results were previously reviewed. CelebA Studies 03 and 05 used the CelebA split and three fixed-schedule parents. Study 05's public ZIP contains aggregate outputs, so resampling intervals require the private per-example cache.

Study 06 starts a new Waterbirds cohort with fresh seeds 3–7. Parent runs use ImageNet initialization, group-balanced sampling, augmented training, SGD with cosine decay, 30 fixed epochs, and the trainer defaults of weight decay 0.3 and group loss adjustment 1.0. This schedule is fixed before the sweep. It is a prospective development run and uses the existing `val_a` and `val_b` split for continuity.

The notebook verifies the frozen split, dataset group order, image anchors, package versions, and source hashes. It uses the same five recovery epochs and group-balanced draws within a seed, and logs physical widths and measured MAC counts. Immediate prune scores use inherited BatchNorm statistics. The head fitter reuses Study 04's internally tuned, standardized repeated DFR, plus fixed-C, balanced L2, last-layer Group-DRO, intercept adjustment, and interpolation. The full published DFR comparison, sample-size sensitivity, and objective-specific diagnostics remain follow-up work. The preview intervals resample groups and models with pairings preserved. Five independent seeds give limited power to detect an interaction.

Checkpoints and large embedding caches stay in the private Kaggle output and have recorded file hashes. The portable ZIP includes development rows, paired scores, fitting records, provenance, and validation checks. The verified Study 06 archive SHA-256 is `9f17202eb7af2a51b967581035981424727698bbd446502b59878ab657e7fa11`. The local audit reproduced accuracy and the primary example-only and seed-and-example intervals from paired predictions. It checked recorded model provenance from manifests and does not require the private weights.

The verified Study 07 archive SHA-256 is `6fab38c6b85778920622aabf24ecceb90203e02e739983200e4ec3fae20fcbbc`. The feature hashes recorded by the run match the Study 04 and Study 06 budgets. The archived head predictions and the Study 06 head-fitting hashes also matched. The audit reconstructed WGA and transitions from the exported predictions and checked fit-fold isolation from the logged sample indices. New fits ran on Kaggle.

The verified Study 08 archive SHA-256 is `aabbea1ea70ebcb2e7e25b59133181ae43a98f7e7bfb3a4aa80b0f542d1c643f`. Its input reference is identical to the audited Study 07 reference. The audit verified the conditional background targets, reconstructed probe metrics and both bootstrap intervals, and recovered effective ranks and traces from the exported eigenvalues.

The verified Study 09 archive SHA-256 is `3f95928fa0d67e9d94939de75c4351b773f77b55b422bbbe9ccfc4de8d1a7c67`. The portable ZIP includes validation predictions after recovery, pruning maps and budget records. The private checkpoint and feature files are needed to diagnose the point of collapse.

The verified Study 09 diagnosis archive SHA-256 is `3167ac37c2976ae895ef93e14cd8adcf19f460f389d02d11d96b6f8d36d889c4`. The audit matched all 15 original checkpoint or cache fingerprints and checked 9,000 predictions on the frozen fitting split. It confirmed one-class predictions at every original parent endpoint.

The verified repaired Study 09 archive SHA-256 is `d7f48efb1d6addd646298c90880462b336bbed5f09a11f86a73faa4c9a4bef26`. The audit matched the pretrained state, dataset, split, and per-seed recovery hashes against the original, checked 35 archive file digests and 77,870 predictions, and reproduced the group transitions and paired intervals. All parents and recovered classifiers passed the viability check at the fixed schedules.

The verified Study 09 duration archive SHA-256 is `db7baf92678579eae25f250ff0c74d6ac676c9000bb8760571981b5ee554d37a`. The audit verified 37 file digests, all five 60-epoch seeds, ten matched recovery configurations, 77,870 predictions, and all 60-epoch and duration-comparison intervals. The package versions, GPU, initialization, data and split hashes, and per-seed recovery draws match the repaired 30-epoch reference.

The verified Study 11 archive SHA-256 is `85730482be44bafb458774e65b6386e5ac566c30d7773435a22487af43517d43`. The audit matched the pinned SpuCo source files and the official development set counts. All validation fitting draws and scoring rows respected the frozen split. The local audit reproduced every class decision from exported logits and both intervals for each matched contrast.

## Study 13 deployment results

The final deployment archive is `outputs/journal_study_13_deployment (1).zip`, SHA-256 `4d94e7078fe147c888cfc82fdc7c18eef558d144ec6c33e7e194bff28986fa1d`. The manifest records 7,656.76 seconds on the Kaggle Intel Xeon CPU with ONNX Runtime 1.24.4 CPUExecutionProvider. The adapter loaded from the mounted runtime tree. Verified the binding to the final Study 12 archive, the balanced calibration set of 192 training images, and all four test group counts. Every FP32 export matched its Study 12 class predictions on all 5,794 test images. Recomputed worst-group accuracy and overall accuracy from the stored predictions and the session latency statistics from the raw timing samples.

| Frozen model with tuned DFR | Worst-group accuracy | Median latency (ms) | p95 latency (ms) | Full artifact (MB) |
| --- | ---: | ---: | ---: | ---: |
| Dense ResNet-18 FP32 | 71.18% | 35.37 | 37.55 | 44.70 |
| Dense ResNet-18 static convolution INT8 | 69.35% | 39.82 | 42.49 | 11.30 |
| Pruned ResNet-18 FP32 | 70.28% | 19.19 | 20.81 | 16.04 |
| Pruned ResNet-18 static convolution INT8 | 68.72% | 19.04 | 20.48 | 4.11 |
| Dense MobileViTv3-XS FP32 | 83.07% | 39.05 | 41.48 | 7.61 |

The table averages seed-level results. For latency, each seed contributes the median of its three session estimates. Timings include the backbone and classifier from a preprocessed input tensor, at batch size 1 with one CPU thread. Dense INT8 used less disk space and had higher measured median latency than dense FP32 on this host. The largest reduction in measured median latency came from physical channel pruning. These are measurements on one Kaggle CPU configuration and do not establish speed or latency on other targets.

Every worker reported exactly 6,010,624 KiB for both baseline and peak RSS. Treat these readings as unsuitable for model memory comparisons and omit them from deployment claims. The figures and latency/size frontier use accuracy, measured latency, and artifact bytes independently of RSS.
