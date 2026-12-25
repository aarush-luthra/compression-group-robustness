# Follow-Up Protocol — Studies 14C and 19 (Parent Weight-Decay Replication)

**Prepared:** 25 December 2026 (`design_status: follow_up_after_study_12_and_14b`)  
**Follows:** [Q1_SUBMISSION_MANUAL.md](Q1_SUBMISSION_MANUAL.md) §7.4 and §13.5.

## 1. Prior Exposure Disclosure

Official test scores for **Waterbirds** (ResNet-18 `wd=0.3` and MobileViTv3-XS `wd=0.0001`) and **CelebA** (ResNet-18 `wd=0.3`, seeds `0–2`) were already evaluated in **Study 12**, and Waterbirds `wd=0.0001` development scores were already inspected in **Study 14B** (`val_a`, seeds `3–7`). Therefore:

- Both **Study 14C** and **Study 19** are **prospective fresh-seed training-recipe replications** on previously examined benchmark splits — **not** untouched-benchmark evaluations.
- All parent schedules, pruning ratios, recovery budgets, head-fitting rules, seed lists, and primary contrasts below are frozen **before** launching either run.

## 2. Parallel Non-Overlapping Designs

| Property | **Study 14C (Account A)** | **Study 19 (Account B)** |
|---|---|---|
| Dataset / backbone | Waterbirds / ResNet-18 | CelebA (`Blond_Hair × Male`) / ResNet-18 |
| Fresh seed list | **`8, 9, 10, 11, 12`** (disjoint from Study 04/06/12/14B) | **`3, 4, 5`** (disjoint from Study 03/05/12) |
| Paired parent recipes | **`R0 (wd=0.3)` vs `R2 (wd=0.0001)`** | **`R0 (wd=0.3)` vs `R2 (wd=0.0001)`** |
| Parent schedule | 30 epochs, 4,795 balanced draws/epoch, batch 64, SGD lr `1e-3`, momentum `0.9`, cosine, `C=1.0`, `eta=0.01`, final epoch | 10 epochs, 32,768 balanced draws/epoch, batch 64, SGD lr `1e-3`, momentum `0.9`, cosine, `C=1.0`, `eta=0.01`, final epoch |
| Exact within-seed pairing | Shared `initial_state.pt`, `parent_draws.npy`, and `recovery_draws.npy` across `R0` and `R2` | Shared `initial_state.pt`, `parent_draws.npy`, and `recovery_draws.npy` across `R0` and `R2` |
| Pruning | Physical L1 DepGraph, `0%` (dense) and `40%` target | Physical L1 DepGraph, `0%` (dense) and `40%` target |
| Recovery | 5 rounds × 4,795 balanced draws, batch 32, **750 Group-DRO updates**, lr `1e-4`, wd `1e-4` | 5 rounds × 4,795 balanced draws, batch 32, **750 Group-DRO updates**, lr `1e-4`, wd `1e-4` |
| Classifiers | `native`, `intercept_only` (`journal_heads.py` raw `[-4,4]`), `dfr_l1_20` (fit strictly on `val_b`) | `native`, `intercept_only` (`journal_heads.py` raw `[-4,4]`), `dfr_l1_20` (fit strictly on `val_b`) |
| Evaluation partitions | `val_a` (`599`) and locked official `test` (`5,794`) — test scored **only after** all heads are frozen & hashed | `val_a` (`9,933`) and locked official `test` (`19,962`) — test scored **only after** all heads are frozen & hashed |
| Diagnostics | `effective_rank`, `top1_share`, `trace`, `participation_ratio`, layer norms, pre-recovery WGA | `effective_rank`, `top1_share`, `trace`, `participation_ratio`, layer norms, pre-recovery WGA |
| Portable archive privacy | Includes `test_predictions.csv.gz` (`347,640` rows) | **Aggregate-only portable ZIP** (no per-image CelebA predictions/IDs exported; kept private in working dir) |

## 3. Primary Follow-Up Contrasts & Inference

Within each study and split (`val_a`, `test`), compute per-seed WGA (lowest group accuracy within each seed, recipe, arm, and head), then report paired contrasts using **10,000 paired group-stratified image draws** and **crossed paired seed × image draws** (RNG seed `20261227` for 14C, `20261228` for 19):

1. `pruning_cost_with_dfr`: `(WGA_dense_F − WGA_pruned_F)` at `R2` minus `R0`.
2. `pruning_by_dfr_interaction`: `[(WGA_pruned_F − WGA_pruned_N) − (WGA_dense_F − WGA_dense_N)]` at `R2` minus `R0`.
3. Component contrasts: `dense_native`, `pruned_native`, `T − N`, `F − T`, `F − N` (dense & pruned), plus overall and mean-group accuracy changes.

## 4. Inclusion, Failure & Stopping Rules

- Every seed uses its fixed final epoch (`30` on Waterbirds, `10` on CelebA); no checkpoint selection by `val_a` or `test`.
- All attempted seeds and any failures are retained and logged in `receipt.json`.
- Official test images are never decoded or touched until all model checkpoints, feature caches, and `val_b`-fitted head files are finalized and SHA-256 recorded.
- Do not add seeds after inspecting results to chase significance; report exact per-seed values, SD, image-only CI, and crossed CI.
