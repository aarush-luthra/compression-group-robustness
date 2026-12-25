# Held-out evaluation protocol

The model matrix, head candidates, and development-based selections are recorded in [the evaluation manifest](configs/journal/locked_test_arms.json). This protocol is prepared for implementation. Private checkpoint verification and the evaluation code fingerprint are pending. Official test scoring starts once those checks are complete.

## Fixed model matrix

| Dataset and backbone | Source | Seeds | Role |
| --- | --- | --- | --- |
| Waterbirds, ResNet-18 | Study 06 fixed-epoch factorial | 3–7 | Primary |
| CelebA, ResNet-18 | Study 05 matched recovery | 0–2 | Dataset replication |
| Waterbirds, MobileViTv3-XS | Study 09 repaired 30-epoch run | 3–7 | Architecture replication |
| SpuCo Animals, ResNet-18 | Study 11 matched recovery | 3–7 | Multiclass replication |

For each seed, use its saved dense and 40%-target L1-pruned pair with Group-DRO recovery. MobileViTv3 targets internal expansion channels, so compare within-architecture effects and report realized parameters and counted convolution/linear MACs. Use the same preprocessing and group-label mapping as the source run. The Waterbirds Study 04 historical cohort, the MobileViTv3 failed baseline, and the MobileViTv3 60-epoch models remain development analyses.

The project previously inspected historical Waterbirds test results. The final Waterbirds evaluation uses new fixed-epoch model seeds and a protocol set before scoring those models. Document the earlier exposure in the manuscript. The CelebA and SpuCo development studies used the official training and validation data. Use their official test partitions for this evaluation.

## Classifier policies

Evaluate three saved candidates for every recovered checkpoint: the retained classifier, the tuned 20-draw DFR head, and the intercept-only head. SpuCo uses the saved four-class one-vs-rest DFR head and its multiclass intercept-only head. Use the stored affine coefficients and existing class order. Keep the fitted heads from the original `val_b` data. Freeze the heads and policies before official test scoring.

Compare always retain, always use tuned DFR, highest `val_a` WGA, and highest `val_a` overall accuracy. The last two policies choose among the same three candidates. Within a tolerance of 1e-12 on the selection metric, prefer retained, then intercept-only, then tuned DFR. The manifest contains the per-model choices and underlying development scores.

Report policy accuracy and regret against the best test WGA among the three stored candidates. Use the oracle only to compute regret. Report policy comparisons as secondary. The larger research question concerns the paired tuned-DFR effect itself, independently of the selection policy.

## Outcomes and analysis

The primary endpoint is the Waterbirds ResNet-18 interaction

```text
(WGA_pruned_DFR - WGA_pruned_retained)
- (WGA_dense_DFR - WGA_dense_retained)
```

Compute WGA as the minimum accuracy across predefined groups for each fit and seed. Compute the four-term contrast within seed and average those contrasts across seeds. Report each component, individual seed values, and the effect in percentage points. Evaluate both directions. Use ±3 pp as the provisional practical margin. Report whether the interval excludes zero and where it lies relative to the margin.

Use 10,000 paired group-stratified image bootstrap draws, with the same images shared across heads, pruning arms and seeds. Recompute each worst group in every draw. Report a percentile 95% interval over examples conditional on the fixed models. Also report a crossed percentile interval that resamples paired seed indices independently of group-stratified images. Use seed 20261226 for both analyses, initialize the generator separately for each dataset/backbone comparison, and keep fitted heads fixed. Report the per-seed effects alongside the intervals. Treat multiple replications and policy comparisons as secondary and report their intervals descriptively.

Export group counts and accuracy, overall accuracy, mean-group accuracy, worst-to-best gap, and paired correct-to-incorrect and incorrect-to-correct transitions. Report every exact worst group and groups within one percentage point of the minimum. Report each group's refit effect and the largest deterioration. For binary tasks include false-positive and false-negative rates by background or annotated attribute where both labels are supported. For SpuCo report the four-class confusion matrix and per-class one-vs-rest rates where denominators are defined. Retain all paired predictions with stable image IDs, class and group labels, and model and head identifiers.

## Private inputs and preflight

| Kaggle saved output to keep available | Required content |
| --- | --- |
| Study 05 matched CelebA | Six dense/pruned recovered checkpoints and corresponding head records |
| Study 06 Waterbirds factorial | Ten dense/pruned Group-DRO checkpoint and head pairs |
| Repaired Study 09, 30 epochs | Ten MobileViTv3 checkpoint and head pairs |
| Study 11 SpuCo Animals | Ten checkpoint and head pairs, their completion markers, and parent weights needed to reconstruct the pruned architecture |

The preflight reads development inputs only and verifies each archived fingerprint, group mapping, head class order, and learned logits on a fixed development sample. For SpuCo, verify the private completion record for the checkpoint because checkpoint hashes are absent from its public ZIP. For CelebA, verify the private completion record and reproduce the archived development metrics for the saved head because head hashes are absent from its public ZIP. Save the verified private hashes in the execution manifest. Check that official split metadata identifies the declared partitions while leaving official test image decoding and scoring for the final run.

Before final scoring, bind the verified execution manifest to the exact evaluation source and frozen policy file hashes. Record any missing arm or software failure. Resolve missing or incompatible assets before the official test run. Keep any approved partial result labeled by its missing scope, and separate reproducibility failures from model accuracy.

The deployment comparison follows the locked model evaluation and uses matched export, calibration, hardware, and timing settings. Use the existing [implementation plan](JOURNAL_RESEARCH_IMPLEMENTATION_PLAN.md) for the deployment matrix.
