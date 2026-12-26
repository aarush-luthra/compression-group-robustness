# Revision Follow-Up Protocol — Parent Regularisation Sweep and Revision Experiments (E1–E6)

**Title:** Revision follow-ups on parent regularisation and pruning cost  
**Date frozen:** 25 December 2026  
**Design status:** `revision_follow_up_after_study_12_14b_14c_19`  
**Reference audit:** `Q1_revision_workbook.md` (prepared 25 December 2026)  
**Prior protocols:** `PROTOCOL_LOCK.md` (Study 12) and `PROTOCOL_FOLLOWUP_14C.md` (Studies 14C & 19)

> **Self-hash note:** Compute and record the SHA-256 of this file in an external manifest (`runtime.json` and `receipt.json` inside each Study 20A/20B output archive) rather than inside the file itself, so the hash remains verifiable.

---

## 1. Prior Exposure Disclosure

These runs follow results that have already been inspected, **including official test results**:

- Official **Waterbirds** test was examined historically and in Studies 12 and 14C (`R0: wd=0.3`, `R2: wd=0.0001`).
- Official **CelebA** test was examined in Studies 12 (`wd=0.3`, seeds `0–2`) and 19 (`R0: wd=0.3`, `R2: wd=0.0001`, seeds `3–5`).
- Therefore, Studies **20A (Waterbirds E1)** and **20B (CelebA E1)** are **prospective intermediate-point completions on previously examined benchmark splits** — **not** untouched-benchmark evaluations. All findings must be reported alongside Study 12's null locked primary interaction and labelled clearly as revision follow-ups.

---

## 2. Verification of Existing Training Loss (W1)

Before locking E2, `src/train_gdro.py` (`gdro_step`, lines 48–69) was inspected:

- `C=1.0, eta=0.01` runs **online Group DRO** with exponential weight updates `q = q * exp(eta * gl.detach() * present)`, group-size adjustment `C / sqrt(n_k)`, and a group-balanced `WeightedRandomSampler`.
- Therefore, **E2 (ERM parents using `src/train_erm.py`: shuffled sampling, plain cross-entropy, no group labels)** is required after E1.

---

## 3. E1 Weight-Decay Sweep Grid & Exact Pairing (Studies 20A & 20B)

| Property | **Study 20A (Account A — Waterbirds E1)** | **Study 20B (Account B — CelebA E1)** |
|---|---|---|
| Dataset / backbone | Waterbirds / ResNet-18 (`IMAGENET1K_V1`) | CelebA (`Blond_Hair × Male`) / ResNet-18 (`IMAGENET1K_V1`) |
| Seeds | **`8, 9, 10, 11, 12`** (paired w/ Study 14C) | **`3, 4, 5`** (paired w/ Study 19) |
| Full E1 `wd` grid | `{1e-4, 1e-3, 1e-2, 0.3}` | `{1e-4, 1e-3, 1e-2, 0.3}` |
| Existing endpoints (reused) | `R0 (0.3)` & `R2 (1e-4)` — Study 14C archive `6f366efc12bb…` | `R0 (0.3)` & `R2 (1e-4)` — Study 19 archive `b63ba5f8f939…` |
| **New runs in this notebook** | **`R1a (1e-2)` and `R1b (1e-3)`** (10 parents, 20 recoveries) | **`R1a (1e-2)` and `R1b (1e-3)`** (6 parents, 12 recoveries) |
| Optional grid extension | Add `wd=1e-1` **only** if a large gap appears between `1e-2` and `0.3`, as a separately labelled follow-up | Same |
| Pairing mechanism | Deterministic regeneration verified by SHA-256 against `14C/backbone_budgets.csv` (`initial_state_sha256`, `parent_schedule_sha256`, `recovery_schedule_sha256`) | Deterministic regeneration verified by SHA-256 against `19/backbone_budgets.csv` + Study 05 `val_split.json` SHA (`987bc6a10905…`) |
| Parent schedule | 30 epochs × 4,795 balanced draws, batch 64, SGD lr `1e-3`, momentum `0.9`, cosine, `C=1.0`, `eta=0.01`, final epoch | 10 epochs × 32,768 balanced draws, batch 64, SGD lr `1e-3`, momentum `0.9`, cosine, `C=1.0`, `eta=0.01`, final epoch |
| Pruning | Physical L1 DepGraph (`torch-pruning==1.6.1`), `0%` (dense) and `40%` eligible channels | Physical L1 DepGraph (`torch-pruning==1.6.1`), `0%` (dense) and `40%` eligible channels |
| Recovery | 5 rounds × 4,795 balanced draws, batch 32, **750 Group-DRO updates**, lr `1e-4`, **`wd=1e-4`** | 5 rounds × 4,795 balanced draws, batch 32, **750 Group-DRO updates**, lr `1e-4`, **`wd=1e-4`** |
| Classifiers | `native`, `intercept_only` (`journal_heads.py`, raw `[-4, 4]`), `dfr_l1_20` (fit strictly on `val_b`) | `native`, `intercept_only` (`journal_heads.py`, raw `[-4, 4]`), `dfr_l1_20` (fit strictly on `val_b`) |
| Per-epoch diagnostics | Every epoch `0–30`: conv-weight L2 & retention vs decay-only curve, entropy `effective_rank`, `participation_ratio`, `top1_share`, `trace`, `val_a` WGA/overall/groups/margin SD, `q0–q3` | Every epoch `0–10`: conv-weight L2 & retention vs decay-only curve, entropy `effective_rank`, `participation_ratio`, `top1_share`, `trace`, `val_a` WGA/overall/groups/margin SD, `q0–q3` (fixed 2,000-row seeded `val_a` subsample) |
| Test privacy & freezing | Heads frozen in `phase1_frozen_manifest.json` **before** decoding official `test`; portable ZIP includes `test_predictions.csv.gz` | Heads frozen in `phase1_frozen_manifest.json` **before** decoding official `test`; portable ZIP is **aggregate-only** (no CelebA images or per-image rows/IDs) |
| Bootstrap RNG seed | `20261229` (`B=10,000`) | `20261230` (`B=10,000`) |

---

## 4. Outcomes, Healthy-Parent Rule, and Inference

- **Primary outcome:** Post-DFR pruning cost on official `test`:
  `pruning_cost_with_dfr = WGA(dense, dfr_l1_20) − WGA(40% pruned, dfr_l1_20)` (in pp).
- **Primary contrast:** Change in post-DFR pruning cost across parent weight decay `wd ∈ {1e-4, 1e-3, 1e-2, 0.3}`, evaluated per dataset (specifically comparing the healthy `wd` against `0.3` and assessing monotonicity/slope across the 4-point curve).
- **Multiplicity control:** One primary contrast per dataset (Waterbirds, CelebA); **Holm-Bonferroni correction** across the two datasets.
- **Secondary outcomes:**
  - `DFR gain` (`F − N`), dense and pruned
  - `Threshold gain` (`T − N`), dense and pruned
  - `DFR minus threshold` (`F − T`), dense and pruned
  - `Pruning-by-DFR interaction`: `(F_pruned − N_pruned) − (F_dense − N_dense)`
  - Absolute `dense_native`, `pruned_native`, `dense_dfr`, `pruned_dfr` WGA and overall accuracy
- **Exploratory:** Everything else (per-epoch trajectories, rank/retention correlations, pooled 10-seed Waterbirds `val_a`, SpuCo controls).
- **Healthy-parent selection rule (used to choose `wd` for E2, E3, E4):**
  The `wd ∈ {1e-4, 1e-3, 1e-2, 0.3}` with the **highest mean DENSE PARENT `val_a` WGA** (final epoch, before pruning and recovery), per dataset. **Test results and pruning results are never used to select the healthy `wd`.**
- **Inference:** Report all per-seed values, seed mean, two-sided Student `t` 95% CI across seeds (`t95`), image-only bootstrap 95% CI, and **crossed paired seed × group-stratified image bootstrap 95% CI (`B=10,000`)**.

---

## 5. Rank Definition Disclosure

`parent_diagnostics.csv` and `recovered_rank.csv` record **both** definitions to prevent ambiguity:

- `effective_rank`: entropy-based spectral effective rank `exp(−∑ p_i log p_i)` on standardized features (eigenvalues `> 1e-10 × λ_max`), matching Studies 14A, 14B, 14C, and 19.
- `participation_ratio`: `(∑ λ_i)^2 / ∑ λ_i^2` on the same eigenvalues (matching the generic helper shown in `Q1_revision_workbook.md` §6.2).

---

## 6. Inclusion, Failure, and Stopping Rules

- Every seed uses its fixed final epoch (`30` Waterbirds, `10` CelebA); no checkpoint selection by `val_a` or `test`.
- **Divergence / failure rule:** If any `(seed, recipe)` run fails or diverges (e.g., NaN loss, OOM, corrupted artifact), record the failure in `failure.json` and `receipt.json` and report it honestly. **Do not replace its seed.**
- **Stopping rule:** No extra seeds or grid points are added after inspecting `test`, except as a new, separately labelled study.
- **No silent deviations:** `VERIFY_PAIRING_HASHES = True` enforces exact SHA-256 parity with Study 14C (Waterbirds) and Study 19 (CelebA) for `initial_state.pt`, `parent_draws.npy`, and `recovery_draws.npy`.
