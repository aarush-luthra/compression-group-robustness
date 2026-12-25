# Research handoff — Structured pruning, classifier recovery, and group robustness

**Snapshot:** 25 December 2026 (covers **Phase 1–3** and **Journal Studies 01–19**).  
**Working title:** *Retain, Adjust or Refit? How Parent Training Shapes Classifier Recovery After Structured Channel Pruning Under Spurious Correlations.*  
This document is the complete, reviewer-ready handoff for auditing the project and deciding Q1 journal readiness. Every numerical value below is transcribed directly from the verified ZIP archives in `outputs/` (all 26 archives pass `testzip()` with zero corruption; all Studies 06–19 pass internal `checksums.sha256` with `bad=0, miss=0`).

---

## 1. Research question, headline discovery, and Q1 readiness summary

We asked: **does physical 40% structured channel pruning change the worst-group accuracy (WGA) benefit of replacing a recovered model's last-layer classifier with tuned deep feature reweighting (DFR)?**

Across **26 verified experiment archives**, **3 datasets** (Waterbirds, CelebA, SpuCo Animals v1), **2 backbone families** (ResNet-18, MobileViTv3-XS), **26 independent fresh training runs**, and **both locked and follow-up test evaluations**, every earlier apparent contradiction now resolves into **one unified empirical discovery**:

1. **Parent weight decay governs both feature rank and the apparent cost of pruning:**
   - Under the trainer's heavy default **`wd=0.3`**, penultimate features collapsed to effective rank **`~1.03–1.47`** on **both** Waterbirds ResNet-18 (Studies 14A/14C) and CelebA ResNet-18 (Study 19), while MobileViTv3-XS collapsed outright to **0% WGA** (Study 09). That artificially bottlenecked dense baselines ~**14 pp below healthy WGA** and made 40% L1 pruning look deceptively costless post-DFR (`0.90 pp` Study 12, `0.08 pp` Study 14C `R0`, `0.56 pp` Study 19 `R0`).
   - Under standard **`wd=0.0001`**, effective rank rises to **`~127–129` dense / `~85–86` pruned** on **both** Waterbirds and CelebA, and **all four cohorts** reveal a substantial post-DFR pruning cost: **12.90 pp** (Waterbirds R18 `R2`), **6.30 pp** (CelebA R18 `R2`), **15.95 pp** (Waterbirds MobileViTv3-XS), and **20.32 pp** (SpuCo R18).
2. **Primary locked interaction (Study 12, Waterbirds R18 `wd=0.3`, seeds `3–7`):** Tuned DFR improved WGA by **+16.54 pp dense** and **+17.52 pp pruned**, giving an unresolved interaction of **+0.99 pp** (crossed 95% CI **−11.65 to +10.88 pp**; image-only **−0.97 to +2.50 pp**). Under standard **`wd=0.0001`** on fresh Waterbirds seeds `8–12` (**Study 14C** locked test), the interaction flipped decisively negative to **−8.35 pp [−13.15, −3.52]** (**5/5 seeds negative**; `R2 − R0 = −18.85 pp [−34.16, −5.64]`). Across **10 paired Waterbirds seeds** (`14B + 14C` on `val_a`), `R2 − R0` increased post-DFR pruning cost by **+13.97 pp [t95: +9.50, +18.43]** (**10/10 positive, sign `p = 0.0020`**) and shifted the interaction by **−17.30 pp [t95: −30.85, −3.75]** (**9/10 negative, `p = 0.0215`**).
3. **Cross-cohort consistency at `wd=0.0001`:**
   - **Pruning-by-DFR interaction:** Negative on **Waterbirds R18 `R2` (`−8.35 pp`, 5/5 negative)** and **SpuCo R18 (`−7.40 pp`, 5/5 negative, Study 12)**; small/uncertain on **MobileViTv3-XS (`−0.74 pp`, Study 12)** and **CelebA R18 `R2` (`+3.15 pp [−1.73, +9.06]`, Study 19)**.
   - **Threshold adjustment vs full refit (Study 16 & 14C):** On Waterbirds `wd=0.3` pruned models, `intercept_only` captured **+15.90 pp** of the **+17.52 pp** DFR gain (and reduced the cross-seed aggregation gap from `9.79` to `0.26 pp`). On CelebA `R2` dense models, `intercept_only` reached **90.28% test WGA** (above DFR's `88.70%` and native's `88.15%`). By contrast, on **healthy Waterbirds `R2` dense models**, full DFR added **+9.43 pp [+7.00, +12.00]** beyond threshold adjustment on test (`+10.94 pp` in 14B, `+8.93 pp` in 14C `val_a`).
4. **SpuCo negative transfer survives unbiased head controls (Study 15 v4):** After catching and fixing a float32 convergence-filtering bug and `λ=0.1` upper-grid truncation present in Study 15 v3 (`D` jumped **+39.64 pp** dense / **+21.54 pp** pruned; `F` jumped **+16.92 / +17.75 pp**), **all six tuned refit ensembles** (`A0, B, C, D, E, F`) clustered at `73.56–76.00%` dense and **`49.23–52.43%` pruned** — still **6.0–9.2 pp below pruned `native` (`58.46%`)** and **7.6–10.8 pp below `intercept_only` (`60.00%`)**. Only 20-fit averaging (`A0 − A1 = +8.46 / +9.23 pp`) mattered substantially. Pretraining overlap with ImageNet remains disclosed.
5. **Channel ranking matters at matched widths (Study 17):** On Waterbirds R18 (`R0`, `val_a`, exact L1 widths `4,011,514` params / `672,380,035` MACs), **standard pooled Taylor** (`taylor_std`, uniform training-only `n=224`, no group labels) closely tracked L1 (`66.90%` vs `69.91%` DFR WGA; `I(taylor_std) − I(l1) = −1.95 pp [−13.21, +10.23]`), whereas **3-mask Random pruning** (`random_mean`) was far worse (**`57.95%` DFR WGA, `−11.95 pp [−19.11, −6.51]` vs L1**, 5/5 negative!) yet showed the largest refit gain (`+24.39 pp`, `I(random_mean) = +12.22 pp [+0.11, +23.68]`).
6. **Measured CPU deployment (Study 13):** On a single Kaggle Intel Xeon @ 2.00 GHz (ORT `1.24.4`, batch 1, 1 thread, normalized tensor boundary), pruned FP32 ResNet-18 with DFR ran at **19.19 ms p50 / 16.04 MB** vs dense FP32 **35.37 ms / 44.70 MB** (`−45.7%` latency; Study 12 `R0` WGA `70.28%` vs `71.18%`). Dense INT8 was **slower** (`39.82 ms`) than dense FP32. Pruned INT8 with DFR was smallest (`4.11 MB / 19.04 ms / 68.72%`). Dense MobileViTv3-XS with DFR achieved the highest measured WGA (**83.07%**, `7.61 MB / 39.05 ms`). Peak RSS was constant (`6,010,624 KiB`) across all 150 workers and is excluded.

**Current status:** **All experimental work (Phases 1–3 + Studies 01–19) is complete and verified.** Zero additional required GPU runs remain under [Q1_SUBMISSION_MANUAL.md](Q1_SUBMISSION_MANUAL.md). Remaining work is local/CPU: **Study 18** (final reproducible tables, vector Figs. 1–6, Supplement S1–S10, `claims.csv` ledger), literature refresh (§12.2–§12.3), manuscript drafting (§15), public/private release split (§17), and Scopus Q1 portal verification (§16, §19).

[Roadmap](JOURNAL_ROADMAP.md) · [Audit](AUDIT.md) · [Study 12 lock](PROTOCOL_LOCK.md) · [Studies 14C & 19 lock](PROTOCOL_FOLLOWUP_14C.md) · [Q1 manual](Q1_SUBMISSION_MANUAL.md) · [Historical review](JOURNAL_IMPROVEMENTS_REVIEW.md)

---

## 2. Unified cross-cohort scoreboard (all four cohorts side-by-side)

All WGA values are percentages; differences/intervals are percentage points (**pp**). Crossed 95% CIs resample paired seeds and group-stratified images jointly (`B=10,000`).

| Cohort & Study | Split | Parent `wd` | Seeds (`n`) | Std. rank D / P | Dense N / T / F WGA | Pruned N / T / F WGA | Pruning cost w/ DFR (D−P) | Interaction `I` [crossed 95% CI] |
|---|---|---:|---:|---|---|---|---|---|
| Waterbirds R18 (**12**) | `test` | `0.3` | `3–7` (`5`) | `1.41 / 1.44` *(14A)* | 54.65 / 66.11 / 71.18 | 52.76 / 68.66 / 70.28 | +0.90 | +0.99 [−11.65, +10.88] |
| Waterbirds R18 (**14C R0**) | `test` | `0.3` | `8–12` (`5`) | `1.44 / 1.47` | 58.71 / 66.97 / 69.33 | 48.13 / 66.86 / 69.25 | +0.08 | +10.50 [−1.27, +23.67] |
| **Waterbirds R18 (14C R2)** | `test` | **`0.0001`** | `8–12` (`5`) | **`128.76 / 84.73`** | 73.96 / 74.21 / **83.65** | 69.41 / 69.28 / **70.75** | **+12.90** | **−8.35 [−13.15, −3.52]** |
| CelebA R18 (**12**) | `test` | `0.3` | `0–2` (`3`) | — | 72.22 / 77.96 / 75.74 | 75.00 / 75.00 / 76.11 | −0.37 | −2.41 [−5.90, +1.71] |
| CelebA R18 (**19 R0**) | `test` | `0.3` | `3–5` (`3`) | `1.03 / 1.04` | 75.22 / 74.07 / 74.63 | 73.43 / 70.37 / 74.07 | +0.56 | +1.23 [−4.17, +6.42] |
| **CelebA R18 (19 R2)** | `test` | **`0.0001`** | `3–5` (`3`) | **`126.64 / 86.49`** | 88.15 / **90.28** / **88.70** | 78.70 / 81.44 / **82.41** | **+6.30** | +3.15 [−1.73, +9.06] |
| **Waterbirds MobileViTv3-XS (12)** | `test` | **`0.0001`** | `3–7` (`5`) | — | 76.64 / 80.99 / **83.07** | 61.43 / 66.04 / **67.12** | **+15.95** | −0.74 [−5.47, +3.60] |
| **SpuCo Animals R18 (12)** | `test` | **`0.0001`** | `3–7` (`5`) | — | 76.88 / 72.96 / **74.68** | 63.96 / 59.68 / **54.36** | **+20.32** | **−7.40 [−12.32, −1.64]** |

---

## 3. Datasets, models, and protocol details

| Dataset | Task & group encoding | Train / Val (`val_b` fit, `val_a` score) / Test | Official test group counts | Provenance & disclosures |
|---|---|---|---|---|
| **Waterbirds** | Landbird (`0`) vs Waterbird (`1`); group = `2y + place` (`L/L, L/W, W/L, W/W`) | `4,795` / `1,199` (`600` fit, `599` score `[233, 233, 66, 67]`) / `5,794` | `2,255 / 2,255 / 642 / 642` | Pinned `grodino/waterbirds` mirror revision `e9856c710d0da2e4029d116cdd9d5fce7cc2bc80`. Historical Waterbirds test was previously viewed; Studies 12 and 14C evaluate frozen models/fresh seeds on the same benchmark split. |
| **CelebA** | `Blond_Hair` (`0/1`) × `Male` (`0/1`) | `162,770` / `19,867` (`9,934` fit, `9,933` score `[4267, 4138, 1437, 91]`) / `19,962` | `9,767 / 7,535 / 2,480 / 180` | `jessicali9530/celeba-dataset` v2 verified against `PROTOCOL_SHA256 = dbfe208e11d6...`. Portable ZIPs (Studies 05, 19) are aggregate-only for privacy. Benchmark attribute only — not a broad fairness guarantee. |
| **SpuCo Animals v1** | 4 classes (landbird, waterbird, small dog, big dog) × 2 backgrounds (`8` groups, `class = group // 2`) | `42,000` / `2,100` (`1,048` fit `[250×4, 12×4]`, `1,052` score `[250×4, 13×4]`) / `4,000` | `500` in each of 8 groups | Official UCLA release. Potential overlap with ImageNet pretraining disclosed (SpuCo paper §6). Validation minority groups have only 12 fit / 13 score unique images each. |

- **Architectures & realized compression (40% eligible-channel target):**
  - **ResNet-18** (`IMAGENET1K_V1`, `f37072fd`): Dense `11,177,538` params / `1,813,562,368` conv+linear MACs → 40% L1 pruned (`conv1/layer1=38, layer2=76, layer3=153, layer4=307`): `4,011,514` params (`−64.11%`) / `672,380,035` MACs (**`−62.92%`**). *(Study 13 folded 1-logit ONNX head: `11,177,025` / `4,011,206` params.)*
  - **MobileViTv3-XS** (authors' ImageNet checkpoint, pinned `timm` fork): Prunes expansion channels in 7 inverted residual blocks: `1.851M → 1.689M` params (`−8.71%`) / `657.25M → 515.31M` counted conv+linear MACs (**`−21.60%`**). Compare within-architecture, not as equal compute removal to ResNet-18.
- **Parent training schedules:**
  - *Waterbirds ResNet-18:* 30 epochs × 4,795 balanced draws, batch 64, SGD lr `1e-3`, momentum `0.9`, cosine, `C=1.0`, `eta=0.01`, final epoch (except historical Phase 3 / Studies 01–04, which used `val_a`-WGA checkpoint selection). `R0: wd=0.3`; `R2: wd=0.0001`.
  - *CelebA ResNet-18:* 10 epochs × 32,768 balanced draws, batch 64, SGD lr `1e-3`, momentum `0.9`, cosine, `C=1.0`, `eta=0.01`, final epoch. Study 03/05/12 used **`wd=0.3`**; Study 19 paired **`R0: wd=0.3`** vs **`R2: wd=0.0001`**.
  - *MobileViTv3-XS:* 30 epochs (60 in duration check), `wd=0.3` (failed, 0% WGA) → **`wd=0.0001`** (repaired, Study 09 & 12).
  - *SpuCo ResNet-18:* 30 epochs × 4,795 balanced draws, **`wd=0.0001`** (Studies 11 & 12).
- **Matched post-pruning recovery:** 5 rounds × 4,795 group-balanced draws, batch 32 = **750 updates**, SGD lr `1e-4`, momentum `0.9`, `wd=1e-4`, inherited BN at pruning updated only by recovery batches. *Terminology:* the ERM arm shares this inverse-frequency group-balanced sampler (**group-balanced ERM**).
- **Important implementation discrepancy (documented & audited):**
  - [src/journal_heads.py](src/journal_heads.py) (used by **Studies 04, 05, 06, 12, 14B, 14C, 17, 19**): `intercept_only` searches 81 **raw** offsets `linspace(-4, 4, 81)` with **first-maximum** ascending tie-break; `C_GRID` also uses first-maximum (favors smallest `C`).
  - [src/journal_mechanisms.py](src/journal_mechanisms.py) (used by **Study 07**): `threshold_only` searches **score-SD-scaled** offsets with tie-break `(wga, mean_group, -abs(offset), -offset)`. Never pool Study 07's `+11.18 pp` directly with `journal_heads.py`'s `intercept_only` numbers without noting this distinction.
  - Local [src/journal_matched.py](src/journal_matched.py) and [src/train_gdro.py](src/train_gdro.py) generalize hardcoded `4` groups to `len(counts)` / `q.numel()` (for SpuCo); Study 14B/14C/17 embed the exact Study 06 SHA-256 snapshot.

---

## 4. Complete project timeline and notebook inventory (Phase 1 → Study 19)

| Stage | Notebook / File | Summary & archive | Status |
|---|---|---|---|
| **Phase 1–2** | [phase1_kaggle.ipynb](notebooks/phase1_kaggle.ipynb), [phase2_kaggle.ipynb](notebooks/phase2_kaggle.ipynb) | Waterbirds ERM (`0–2`), dynamic INT8, unstructured & structured 20–80% pruning. `results/results.csv`. | Historical baseline |
| **Phase 3** | [phase3_kaggle.ipynb](notebooks/phase3_kaggle.ipynb), [phase3_unstructured_sweep.ipynb](notebooks/phase3_unstructured_sweep.ipynb) | ERM/Group-DRO, random/L1/Taylor, mask-locked recovery, BN/bias controls, DFR, static ONNX INT8. `results/phase3/`. | Historical baseline |
| **01** | [journal_01_waterbirds_recovery_kaggle.ipynb](notebooks/journal_01_waterbirds_recovery_kaggle.ipynb) | 3 historical R18 parents, 5 pruning criteria, matched recovery, fixed-C DFR. `journal_study_01.zip`. | Complete |
| **02** | [journal_02_waterbirds_recovery_controls_kaggle.ipynb](notebooks/journal_02_waterbirds_recovery_controls_kaggle.ipynb) | Missing L1 & pooled-Taylor KD controls; 12 exact repeated controls verified. `journal_study_02.zip`. | Complete |
| **03** | [journal_03_celeba_classifier_replication_kaggle.ipynb](notebooks/journal_03_celeba_classifier_replication_kaggle.ipynb) | 3 CelebA R18 teachers (`wd=0.3`, seeds `0–2`), fixed-C DFR. `journal_study_03.zip`. | Complete |
| **04** | [journal_04_waterbirds_matched_dfr_kaggle.ipynb](notebooks/journal_04_waterbirds_matched_dfr_kaggle.ipynb) | Matched 0%/40% recovery + tuned DFR on 3 historical Waterbirds parents. `journal_study_04.zip`. | Complete |
| **05** | [journal_05_celeba_matched_dfr_kaggle.ipynb](notebooks/journal_05_celeba_matched_dfr_kaggle.ipynb) | Matched 0%/40% recovery + tuned DFR on Study 03 CelebA teachers. `journal_study_05.zip`. | Complete |
| **06** | [journal_06_waterbirds_factorial_kaggle.ipynb](notebooks/journal_06_waterbirds_factorial_kaggle.ipynb) | 5 fresh Waterbirds R18 parents (`wd=0.3`, `3–7`), 0/20/40/60% × ERM/GDRO. `journal_study_06.zip`. | Complete |
| **07** | [journal_07_waterbirds_mechanisms_kaggle.ipynb](notebooks/journal_07_waterbirds_mechanisms_kaggle.ipynb) | Threshold (SD-scaled), direction control, fit-budget curves on 04+06 caches. `journal_study_07.zip`. | Complete |
| **08** | [journal_08_waterbirds_representation_probes_kaggle.ipynb](notebooks/journal_08_waterbirds_representation_probes_kaggle.ipynb) | Label & conditional background probes, covariance spectra & rank on 04+06. `journal_study_08.zip`. | Complete |
| **09** | [journal_09_mobilevitv3_waterbirds_kaggle.ipynb](notebooks/journal_09_mobilevitv3_waterbirds_kaggle.ipynb) | MobileViTv3-XS: orig (`wd=0.3` fail), diagnosis, repaired (`wd=0.0001`, 30 ep), duration (60 ep). 4 ZIPs. | Complete |
| **10** | [journal_10_mobilevitv3_training_repair_kaggle.ipynb](notebooks/journal_10_mobilevitv3_training_repair_kaggle.ipynb) | Draft superseded by Study 09 repaired/duration runs. No archive. | Superseded |
| **11** | [journal_11_spuco_animals_kaggle.ipynb](notebooks/journal_11_spuco_animals_kaggle.ipynb) | SpuCo Animals 4-class R18 (`wd=0.0001`, seeds `3–7`), dev `val_a`. `journal_study_11_spuco.zip`. | Complete |
| **12** | [journal_12_locked_heldout_evaluation_kaggle.ipynb](notebooks/journal_12_locked_heldout_evaluation_kaggle.ipynb) | Locked official test, 36 frozen models, `826,956` rows. Preflight, partial & final (24/24 byte parity). | Complete & audited |
| **13** | [journal_13_deployment_kaggle.ipynb](notebooks/journal_13_deployment_kaggle.ipynb) | 50 ONNX artifacts (Waterbirds R18 FP32/INT8 + dense MobileViTv3 FP32), `75,000` timings. | Complete (excl. RSS) |
| **14A** | [journal_14a_waterbirds_rank_audit_kaggle.ipynb](notebooks/journal_14a_waterbirds_rank_audit_kaggle.ipynb) | Feature-health, cutoff sensitivity (`1e-12..1e-6`), subset/class-centered rank, 1-PC ridge probes. | Complete & audited |
| **14B** | [journal_14b_waterbirds_parent_sensitivity_kaggle.ipynb](notebooks/journal_14b_waterbirds_parent_sensitivity_kaggle.ipynb) | Waterbirds `R0 (0.3)` vs `R2 (0.0001)`, seeds `3–7`, dev `val_a`, exact Study 06 pairing. | Complete & audited |
| **14C** | [journal_14c_fresh_r0_r2_replication_kaggle.ipynb](notebooks/journal_14c_fresh_r0_r2_replication_kaggle.ipynb) | **Fresh seeds `8–12`**, paired `R0` vs `R2`, locked `val_a` + `test` (`347,640` rows). `PROTOCOL_FOLLOWUP_14C.md`. | Complete & audited |
| **15** | [journal_15_spuco_classifier_controls_kaggle.ipynb](notebooks/journal_15_spuco_classifier_controls_kaggle.ipynb) | SpuCo `A, A0, A1, B–F` controls. **v3** had float32 convergence bias; **v4** fixed w/ full float64 retry & `λ≤10.0`. | **v4 complete & audited** |
| **16** | [journal_16_classifier_effect_decomposition_kaggle.ipynb](notebooks/journal_16_classifier_effect_decomposition_kaggle.ipynb) | Retrospective decomposition of Study 12 (`T−N`, `F−T`, agg gap, LOO seed-5, policies by arm). | Complete & audited |
| **17** | [journal_17_pruning_rule_replication_kaggle.ipynb](notebooks/journal_17_pruning_rule_replication_kaggle.ipynb) | Waterbirds `R0` (`3–7`), matched L1 widths: `dense`, `l1`, `3×random`, `taylor_std` (no group labels). | Complete & audited |
| **19** | [journal_19_celeba_parent_decay_kaggle.ipynb](notebooks/journal_19_celeba_parent_decay_kaggle.ipynb) | **Fresh CelebA seeds `3–5`**, paired `R0 (0.3)` vs `R2 (0.0001)`, rank audit, locked `val_a` + `test` (agg-only ZIP). | Complete & audited |

---

## 5. Detailed verified results by phase

### 5.1 Historical Phases 1–3 and Journal Studies 01–09, 11 (verified prior snapshot)

- **Historical Waterbirds Phases 1–2 (`results/results.csv`, 3 seeds `0–2`):** ERM `79.79%` overall / `48.39%` WGA (note: Phase 3 CSV records seed 2 ERM as `40.65%` vs `46.42%`, giving mean `46.47%`; keep provenances separate); `int8_dynamic` `48.44%`; `unstructured_p20/40/60/80` `47.98 / 41.48 / 17.19 / 0.00%`; `structured_p20/40/60/80` `0.10 / 0.00 / 0.00 / 0.00%`. Historical Group-DRO dense test `73.78%` → DFR `87.38%`; 40% structured minimax-Taylor GDRO+DFR `69.28%` FP32 / `66.76%` INT8; packaged dense ensemble `87.36% → 87.23%`, `44.94 → 11.54 MB`, `47.74 → 18.29 ms` mean CPU latency (separate protocol from Study 13).
- **Study 01:** ISGP vs minimax-Taylor (GDRO + fixed-C DFR) `−0.55 pp [−6.54, +4.10]`; projected vs logit KD on ISGP `+3.34 pp [−1.58, +8.53]`; L1 GDRO fixed-C DFR dropped `77.78% → 67.82%` (`−9.96 pp`).
- **Study 02:** 12/12 repeated controls exact; projected vs logit KD on L1 `+2.25 pp [−5.47, +7.07]` native / `+6.41 pp [+2.06, +10.62]` fixed-C DFR; vs plain GDRO `+0.73 pp [−5.10, +5.18]` native.
- **Study 03 (CelebA, non-matched teacher):** Dense `82.90% → 84.71%`, pruned L1 GDRO `79.29% → 81.05%` (`+1.75 pp [+0.49, +3.07]`).
- **Study 04 (historical Waterbirds, matched):** Dense GDRO `86.44% → 83.86%`, pruned `77.78% → 70.30%`; interaction `−4.89 pp [−11.44, +4.21]` (image-only).
- **Study 05 (CelebA `0–2`, `wd=0.3`, matched dev):** Dense GDRO `75.69% → 80.21%` (`+4.51 pp`), pruned `79.29% → 80.99%` (`+1.70 pp`); interaction `−2.81 pp [−5.66, −0.55]` (per-seed `−2.23, +1.48, −7.69`).
- **Study 06 (fresh Waterbirds `3–7`, `wd=0.3`, 40 configs, `311,480` preds):** At 40% GDRO, dense `58.28% → 70.45%`, pruned `54.49% → 69.91%`; interaction `+3.25 pp` (crossed `[−13.49, +18.57]`, image-only `[−0.65, +9.01]`). Severity axis (GDRO interaction vs dense): 20% (`−35.38%` MACs) `+4.34 pp`, 40% (`−62.92%` MACs) `+3.25 pp`, 60% (`−82.78%` MACs) `+6.32 pp`.
- **Study 07 (Waterbirds mechanisms, 16 backbones, `134,176` preds):** Historical pruned retained/SD-scaled threshold/DFR `77.78 / 76.11 / 70.30%` (direction control lost `10.12 pp`). Fresh pruned `54.49 / 65.67 / 69.91%` (threshold `+11.18 pp [+0.78, +20.40]`; DFR−threshold `+4.24 pp [−1.76, +11.03]`).
- **Study 08 (Waterbirds probes, 16 backbones, `76,672` preds):** Standardized L2 task-probe WGA `87.70% → 73.02%` historical (`−14.68 pp [−26.10, −6.71]`) vs `70.35% → 71.62%` fresh (`+1.27 pp [−8.11, +10.96]`). Std. effective rank `136.9 → 82.2` historical vs `~1.4` fresh.
- **Study 09 (MobileViTv3-XS, 5 seeds `3–7`):** `wd=0.3` collapsed (`0%` native WGA; median conv norm retention `0.02914` vs decay-only `0.02907`). Repaired `wd=0.0001` (30 ep): dense `79.39% → 83.94%`, pruned `65.59% → 67.20%`, interaction `−2.92 pp [−12.92, +10.74]`. Duration 60 ep: dense `73.33% → 80.91%`, pruned `60.61% → 66.68%`, interaction `−1.50 pp` (`+1.42 pp` vs 30 ep).
- **Study 11 (SpuCo dev `val_a`, `wd=0.0001`, `3–7`):** Dense `72.31% → 74.62%` (`+2.31 pp`), pruned `58.46% → 47.69%` (`−10.77 pp`), intercept pruned `60.00%`, interaction `−13.08 pp [−41.54, +12.31]`.

---

### 5.2 Study 12 — Locked official test evaluation (re-verified from raw rows)

All **24/24** overlapping files between `partial` and `final` are **byte-for-byte identical** (only `checksums.sha256`, `manifest.json`, `preflight_receipt.json` differ due to the documented autograd-scoping fix in `src/journal_final.py`). Independent check of all **826,956 raw rows** passes zero NaNs, unique IDs, `y == g // 2`, exact group counts, and reproduces every metric:

| Cohort | Dense N/T/F WGA | Pruned N/T/F WGA | DFR Overall (D / P) | F−N (D / P) | Interaction `I` [image / crossed 95%] | Per-seed `I` (pp) |
|---|---|---|---|---|---|---|
| Waterbirds R18 (`5`) | 54.65 / 66.11 / 71.18 | 52.76 / 68.66 / 70.28 | 80.02 / 76.74 | +16.54 / +17.52 | +0.99 [−0.97, +2.50] / [−11.65, +10.88] | +4.20, +10.68, −21.62, +14.33, −2.65 |
| CelebA R18 (`3`) | 72.22 / 77.96 / 75.74 | 75.00 / 75.00 / 76.11 | 85.81 / 86.45 | +3.52 / +1.11 | −2.41 [−4.42, +0.19] / [−5.90, +1.71] | +0.56, −3.33, −4.44 |
| MobileViTv3-XS (`5`) | 76.64 / 80.99 / 83.07 | 61.43 / 66.04 / 67.12 | 88.66 / 69.32 | +6.43 / +5.69 | −0.74 [−4.63, +2.65] / [−5.47, +3.60] | +3.38, −3.26, −1.75, −0.31, −1.77 |
| SpuCo R18 (`5`) | 76.88 / 72.96 / 74.68 | 63.96 / 59.68 / 54.36 | 83.97 / 64.63 | −2.20 / −9.60 | −7.40 [−10.60, −3.20] / [−12.32, −1.64] | −3.80, −13.80, −2.60, −10.80, −6.00 |

---

### 5.3 Study 13 — CPU ONNX deployment (verified, raw-bytes Pareto audited)

50 ONNX artifacts (Waterbirds Study 12 seeds `3–7`), ORT `1.24.4` CPUExecutionProvider, Intel Xeon @ 2.00 GHz, 1 pinned thread, batch 1, 50 warm-ups + 500 timed × 3 sessions (`75,000` timings; `289,700` preds; FP32 matches Study 12 on 100% of 5,794 test images). Static Conv QDQ S8S8 used 192 training-only calibration images (48/group); `head_dtype` is `float32` for `native` and **`float64`** for `tuned_dfr`. Raw bytes confirm every Pareto flag in `frontier.csv` (e.g., MobileViTv3 native `7,611,807 B` < DFR `7,614,375 B`; ResNet-40 INT8 native `4,105,534.8 B` < DFR `4,106,770.8 B`).

| Model (all `tuned_dfr`) | WGA (%) | p50 (ms) | p95 (ms) | Artifact (MB / raw B) | Pareto (bytes / p50) |
|---|---:|---:|---:|---|---|
| MobileViTv3-XS dense FP32 | **83.07** | 39.05 | 41.48 | 7.61 (`7,614,375`) | **Yes / Yes** |
| ResNet-18 dense FP32 | 71.18 | 35.37 | 37.55 | 44.70 (`44,700,906`) | No / **Yes** |
| ResNet-18 pruned 40% FP32 | 70.28 | 19.19 | 20.81 | 16.04 (`16,044,505`) | No / **Yes** |
| ResNet-18 dense Conv INT8 | 69.35 | 39.82 | 42.49 | 11.30 (`11,303,054`) | No / No |
| ResNet-18 pruned 40% Conv INT8 | 68.72 | **19.04** | **20.48** | **4.11** (`4,106,771`) | **Yes / Yes** |

*(Constant `6,010,624 KiB` RSS across all 150 workers — excluded from memory claims.)*

---

### 5.4 Study 14A — Waterbirds feature-health & effective-rank audit

Rules out measurement/axis bugs completely: `finite_fraction=1.0`, `duplicate_row_fraction=0.0`, `near_zero_sd_share=0.0`, exact `512` (dense) / `307` (pruned) channels, cutoff-invariant across `1e-12, 1e-10, 1e-8, 1e-6`. Standardized full `val_b` effective rank: **historical `136.914` / `82.217`** (`top1=0.077 / 0.105`) vs **fresh `wd=0.3` `1.413` / `1.440`** (`top1=0.892 / 0.884`, `median_sd=0.0338 / 0.0355` vs historical `0.6733 / 0.6046`). Low rank persists in `balanced` (`1.346 / 1.373`), `class_centered` (`1.515 / 1.487`), and per-group subsets (`1.26–1.43`). Ridge probes (`val_a`, label WGA): fresh `all_pcs` `43.03% / 37.27%` vs `one_pc` `36.06% / 30.00%` (overall `83.84% / 83.24%` dense); historical `68.69% / 46.22%` vs `60.10% / 5.47%`.

---

### 5.5 Study 14B — Waterbirds parent weight-decay sensitivity (`val_a`, seeds `3–7`)

Reuses exact Study 06 `R0 (wd=0.3)` (`0.0` max error vs Study 06 raw predictions) paired with new `R2 (wd=0.0001)` using identical recovery draws (`750` updates) and exact Study 06 embedded sources. Conv/downsample weight L2 retention at epoch 30/0 for `R2`: `0.9989` (range `0.9989–0.9989`). Standardized `val_b` effective rank for `R2`: **`128.77` dense / `83.96` pruned** (`trace=512.85 / 307.51`, `ddof=0` SD scaling). *(Note: `removed_mac_fraction` is `NaN` for R2 rows in 14B's CSV; exact value is `0.629249`.)*

| Outcome (`val_a`, seeds `3–7`) | R0 (`wd=0.3`) | R2 (`wd=0.0001`) | R2 − R0 (pp) | Image 95% CI | Crossed 95% CI |
|---|---:|---:|---:|---|---|
| `dense_native` | 58.28% | 73.33% | **+15.05** | [+6.32, +23.34] | **[+3.23, +26.86]** |
| `pruned_native` | 54.49% | 68.79% | **+14.30** | [+4.52, +24.03] | **[+0.38, +28.38]** |
| `dense_threshold_gain` (T−N) | +5.53 pp | +0.53 pp | −5.00 | [−13.31, +2.76] | [−18.11, +7.45] |
| `pruned_threshold_gain` (T−N) | +10.77 pp | +2.11 pp | −8.66 | [−18.99, +1.06] | [−21.73, +4.56] |
| `dense_dfr_gain` (F−N) | +12.16 pp | +11.47 pp | −0.69 | [−9.01, +9.57] | [−12.66, +12.60] |
| `pruned_dfr_gain` (F−N) | +15.42 pp | **+2.58 pp** | **−12.84** | [−22.34, −4.60] | [−27.86, +2.14] |
| `dense_dfr_minus_threshold` (F−T) | +6.63 pp | **+10.94 pp** | +4.31 | [−0.88, +11.43] | [−2.75, +13.60] |
| `pruned_dfr_minus_threshold` (F−T) | +4.65 pp | **+0.46 pp** | −4.18 | [−10.24, +0.63] | [−15.30, +4.94] |
| **`pruning_cost_with_dfr`** | 0.54 pp | **13.44 pp** | **+12.90** | [+7.29, +21.45] | **[+5.24, +24.12]** |
| **`pruning_by_dfr_interaction`** | +3.25 pp | **−8.90 pp** | **−12.15** | [−24.69, −1.85] | [−33.57, +9.96] |

Mean overall accuracy (14B `val_a`): R0 dense/pruned `80.73 / 76.96%` native, `78.80 / 76.69%` DFR; R2 dense/pruned `89.22 / 84.11%` native, `87.38 / 76.86%` DFR.

---

### 5.6 Study 14C — Waterbirds fresh-seed replication (`8–12`, locked `val_a` + `test`)

100% self-contained fresh seeds `8–12` following [PROTOCOL_FOLLOWUP_14C.md](PROTOCOL_FOLLOWUP_14C.md), sharing exact `initial_state.pt`, `parent_draws.npy`, and `recovery_draws.npy` between `R0` and `R2` within every seed (`removed_mac_fraction = 0.629249`). `phase1_frozen_manifest.json` (`sha256=494eaba79e68...`) froze all heads before official test scoring (`347,640` raw rows, `max|raw_wga - csv_wga| = 0.00e+00`, BN invariance asserted). Epoch-30 parent `val_a` diagnostics: `R0` WGA `69.1%` / rank `1.396` / `margin_sd=0.675` vs `R2` WGA `77.4%` / rank **`128.388`** / `margin_sd=6.586`. Pre-recovery `val_a` WGA: `R0` `69.12% → 2.11%`; `R2` `77.38% → 5.45%`. Recovered `val_b` rank: `R0` `1.436 / 1.474` vs `R2` **`128.764 / 84.725`**.

| Outcome (locked **`test`**, `8–12`) | R0 [crossed 95%] | R2 [crossed 95%] | R2 − R0 (pp) | Crossed 95% CI |
|---|---|---|---|---|
| `dense_native` | 58.71% [51.44, 65.77] | 73.96% [70.59, 77.17] | **+15.25** | **[+7.24, +23.20]** |
| `pruned_native` | 48.13% [37.73, 60.17] | 69.41% [64.64, 73.35] | **+21.28** | **[+7.26, +33.90]** |
| `dense_dfr` | 69.33% [65.67, 73.37] | **83.65%** [82.31, 84.79] | **+14.31** | **[+10.23, +17.99]** |
| `pruned_dfr` | 69.25% [64.67, 72.92] | 70.75% [67.30, 73.05] | +1.50 | [−4.32, +7.08] |
| `pruned_threshold_gain` (T−N) | +18.73 [+7.10, +30.15] | −0.13 [−2.21, +3.02] | **−18.87** | **[−30.93, −5.75]** |
| `pruned_dfr_gain` (F−N) | +21.12 [+10.01, +29.44] | +1.34 [−3.21, +6.13] | **−19.78** | **[−29.92, −8.69]** |
| `dense_dfr_minus_threshold` (F−T) | +2.36 [−1.42, +7.14] | **+9.43** [+7.00, +12.00] | **+7.07** | **[+1.02, +12.52]** |
| **`pruning_cost_with_dfr`** | 0.08 pp [−4.92, +7.23] | **12.90 pp** [10.29, 16.20] | **+12.82** | **[+4.96, +19.59]** |
| **`pruning_by_dfr_interaction`** | +10.50 [−1.27, +23.67] | **−8.35** **[−13.15, −3.52]** | **−18.85** | **[−34.16, −5.64]** |

Per-seed `test` `R2` interactions (`8–12`): **`−7.07, −10.18, −1.03, −12.08, −11.39 pp`** (`5/5` negative, SD `4.52`, *t*95 `[−13.96, −2.73]`). Mean `test` overall accuracy: `R0` `78.68 / 79.52%` native, `79.41 / 78.44%` DFR; `R2` `87.37 / 80.82%` native, `86.13 / 72.97%` DFR.

**Pooled 10-seed Waterbirds `val_a` (`14B` `3–7` + `14C` `8–12`, `R2 − R0`):** `dense_native` `+16.63 pp [t95: +11.34, +21.93]` (`10/10` pos, `p=0.0020`); `pruned_native` `+19.97 pp [+9.77, +30.18]` (`p=0.0215`); `pruned_dfr_gain` `−20.05 pp [−31.49, −8.62]` (`p=0.0215`); **`pruning_cost_with_dfr` `+13.97 pp [+9.50, +18.43]` (`10/10` pos, `p=0.0020`)**; **`pruning_by_dfr_interaction` `−17.30 pp [−30.85, −3.75]` (`9/10` neg, `p=0.0215`)**; `dense_dfr_minus_threshold` `+5.47 pp [+1.25, +9.68]` (`p=0.0391`).

---

### 5.7 Study 15 v4 — Unbiased SpuCo Animals classifier controls (`val_a`, seeds `3–7`)

**Audit bug caught & fixed:** In v3, float32 APG (`STEPS=4000`, `TOL=5e-5`) dropped unconverged `lambda` points and only triggered float64 retry when *zero* candidates survived — silently forcing `D` to pick `λ=0.0001` (collapsing WGA to `35.38%` dense / `27.69%` pruned!) and clipping `C`/`F` at `λ=0.1`. **v4** retries **all 374 unconverged `(fold, lambda)` rows** in CUDA float64 (L-BFGS `tol_grad=1e-7` for L2; up to `48,000` APG steps for L1, `max retried residual = 4.962e-05`), enforces **`full_grid = 5/5` (`11/11` lambdas)**, and extends `GRID` to `10.0`. Keep v3 archived solely as an audit record.

| Control (`val_a`, `5` seeds) | Dense WGA v3 → **v4** | Dense Overall v4 | Pruned WGA v3 → **v4** | Pruned Overall v4 | Pruned vs `native` [crossed 95% CI] |
|---|---:|---:|---:|---:|---|
| `native` | 72.31% | 91.18% | 58.46% | 70.40% | Reference |
| `intercept_only` | 69.23% | 90.86% | **60.00%** | 70.59% | +1.54 [−3.76, +9.23] |
| `A` (hist. L1 OvR, 20 bal.) | 74.62% | 83.65% | 47.69% | 65.11% | −10.77 [−30.77, +6.11] |
| `A0` (L1 OvR, 20 bal.) | 74.59 → **73.56%** | 83.29% | 49.23 → **49.23%** | 66.56% | −9.23 [−27.56, +7.69] |
| `A1` (L1 OvR, 1 draw) | 64.60 → **65.10%** | 78.76% | 40.00 → **40.00%** | 61.14% | −18.46 [−38.46, +3.08] |
| `B` (L2 OvR, 20 bal.) | 75.12 → **74.62%** | 84.77% | 49.10 → **49.23%** | 67.97% | −9.23 [−25.95, +6.15] |
| `C` (L1 OvR, full weighted) | 74.79 → **74.79%** | 83.97% | 52.43 → **52.43%** | 65.34% | −6.03 [−23.78, +6.15] |
| **`D` (L2 OvR, full weighted)** | 35.38 → **75.02%** *(+39.64)* | 86.92% | 27.69 → **49.23%** *(+21.54)* | **70.36%** | −9.23 [−24.44, +7.56] |
| `E` (L2 joint, 20 bal.) | 73.82 → **76.00%** | 84.94% | 49.18 → **50.77%** | 68.94% | −7.69 [−23.08, +5.53] |
| **`F` (L2 joint, full weighted)** | 56.92 → **73.85%** *(+16.92)* | 87.03% | 33.85 → **51.60%** *(+17.75)* | **69.77%** | −6.86 [−21.54, +7.69] |

**Takeaway:** All six tuned refit ensembles (`A0, B, C, D, E, F`) behave nearly identically (`73.56–76.00%` dense, **`49.23–52.43%` pruned** — still 6–9 pp below native). Weighted full-data L2 (`D, F`) cuts the overall-accuracy penalty on pruned models (`−0.04 / −0.63 pp` vs `−3.84 / −5.29 pp` for `A0 / A`). Upper boundary `λ=10.0` counts (disclose in supplement): `C` `0/10`; `B` `2D/1P`; `D` `0D/2P`; `E` `1D/2P`; `F` `2D/3P`; lower boundary `λ=0.0001`: `A1` `2D/1P`, `A0` `0D/1P`.

---

### 5.8 Study 16 — Retrospective decomposition of Study 12 (verified `≤ 9.33e−15`)

- **Additive decomposition (`T−N` / `F−T` / `I_T−N` / `I_F−T`, pp):**
  - Waterbirds R18: dense `+11.46 / +5.07`, pruned `+15.90 / +1.62`; interactions `+4.44 [−8.97, +14.15]` / `−3.45 [−10.82, +1.33]`.
  - CelebA R18: dense `+5.74 / −2.22`, pruned `0.00 / +1.11`; interactions `−5.74` / `+3.33`.
  - MobileViTv3-XS: dense `+4.35 / +2.08`, pruned `+4.61 / +1.08`; interactions `+0.25` / `−1.00`.
  - SpuCo R18: dense `−3.92 / +1.72`, pruned `−4.28 / −5.32`; interactions `−0.36` / **`−7.04`**.
- **Aggregation gap (`min(seed-mean groups) − mean(seed WGA)`):** On Waterbirds R18 pruned, `9.79 pp` native → `0.26 pp` `intercept_only` → `0.59 pp` `tuned_dfr`.
- **Leave-one-seed-out (Waterbirds R18 primary `I_F−N`):** omitting seeds `3, 4, 5, 6, 7` gives `+0.19, −1.44, +6.64, −2.35, +1.90 pp` (seed 5 retained).
- **Per-arm `development_wga` policy test WGA / regret (pp):** Waterbirds R18 `D: 69.47% / 1.71`, `P: 69.16% / 3.04`; CelebA `D: 77.22% / 1.85`, `P: 76.11% / 0.56`; MobileViTv3 `D: 83.07% / 0.00`, `P: 65.07% / 2.15`; SpuCo `D: 76.24% / 0.64`, `P: 62.72% / 1.24` (vs `always_keep` `0.00` regret on SpuCo!).

---

### 5.9 Study 17 — Matched-width pruning-rule replication (Waterbirds `R0`, `val_a`, `3–7`)

Reuses verified Study 06 parents, `dense`, `l1` (byte-for-byte prediction parity, `53,910` rows), and `schedule_sha256` (`750` updates). Smoke test verified exact L1 layer widths (`4,011,514` params, `672,380,035` MACs) and distinct signatures across all 5 rules. `taylor_std` used 224 uniformly sampled training-only images **without group labels**. `random_mean` averages 3 nested masks within parent seed before `n=5` inference.

| Rule (40% matched widths) | Pre-rec. WGA | Native | Intercept | Tuned DFR | DFR Overall | F−N (pp) | `I(rule)` [crossed 95% CI] |
|---|---:|---:|---:|---:|---:|---:|---|
| `dense` (0%, reused) | 67.88% | 58.28% | 63.82% | 70.45% | 78.80% | +12.16 | Reference |
| `l1` (reused) | 1.82% | 54.49% | 65.26% | 69.91% | 76.69% | +15.42 | +3.25 [−13.84, +18.65] |
| `taylor_std` | 5.68% | 53.43% | 64.38% | 66.90% | 77.06% | +13.46 | +1.30 [−7.77, +10.92] |
| `random_mean` (3 masks) | 0.56% *(0.17/1.52/0.00)* | 33.57% | 51.34% | **57.95%** | 64.62% | **+24.39** | **+12.22 [+0.11, +23.68]** |

Direct paired contrasts vs `l1`: `I(taylor_std) − I(l1) = −1.95 pp [−13.21, +10.23]`, `taylor_std − l1 (F) = −3.01 pp [−8.02, +2.62]`; `I(random_mean) − I(l1) = +8.97 pp [image: +1.58, +14.36; crossed: −4.70, +21.43]`, **`random_mean − l1 (F) = −11.95 pp [−19.11, −6.51]`** (`5/5` negative). Individual random masks converged tightly from `41.70 / 37.37 / 21.63%` native to `58.09 / 58.02 / 57.75%` DFR.

---

### 5.10 Study 19 — CelebA fresh-seed parent weight-decay replication (`3–5`, locked `val_a` + `test`)

100% self-contained fresh CelebA seeds `3–5` (disjoint from Study 03/05/12 seeds `0–2`), exact `PROTOCOL_SHA256` and Study 05 `val_split.json` SHA (`987bc6a10905...`), exact within-seed pairing across `initial_state.pt`, `parent_draws.npy` (`10×32,768`), and `recovery_draws.npy` (`5×4,795`, `750` updates). **Privacy-safe aggregate-only ZIP** (zero images or per-image rows; confusion reconstruction across `[9767, 7535, 2480, 180]` has `max err = 0.00e+00`). Standardized `val_b` rank (2,000-row subsample): `R0` **`1.031 / 1.038`** (`top1=0.995 / 0.994`!) vs `R2` **`126.644 / 86.491`** (`top1=0.105 / 0.113`). Pre-recovery `val_a` WGA: `R0` `84.47% → 83.74%`; `R2` `89.91% → 2.03%`.

| Outcome (locked **`test`**, `3–5`) | R0 [crossed 95%] | R2 [crossed 95%] | R2 − R0 (pp) | Crossed 95% CI |
|---|---|---|---|---|
| `dense_native` | 75.22% [67.96, 80.56] | 88.15% [83.52, 91.83] | **+12.93** | **[+6.74, +20.00]** |
| `pruned_native` | 73.43% [62.59, 81.31] | 78.70% [72.96, 83.89] | +5.27 | [−4.63, +16.85] |
| `dense_dfr` | 74.63% [67.96, 81.11] | **88.70%** [84.07, 90.54] | **+14.07** | **[+7.59, +20.00]** |
| `pruned_dfr` | 74.07% [67.22, 80.56] | **82.41%** [77.22, 86.58] | **+8.33** | **[+2.41, +14.07]** |
| `dense_intercept` (`T`) | 74.07% | **90.28%** | — | *(beats DFR & native!)* |
| **`pruning_cost_with_dfr`** | 0.56 pp [−2.41, +3.33] | **6.30 pp** [1.26, 10.73] | **+5.74** | **[+0.19, +10.73]** |
| `pruning_by_dfr_interaction` | +1.23 [−4.17, +6.42] | +3.15 [−1.73, +9.06] | +1.92 | [−6.67, +10.88] |

Per-seed `test` `R2 − R0` pruning cost (`3–5`): **`+5.56, +4.44, +7.22 pp`** (`3/3` positive, SD `1.40`, *t*95 `[+2.27, +9.21]`). Mean `test` overall accuracy: `R0` `84.60 / 85.29%` native, `86.77 / 87.61%` DFR; `R2` `93.02 / 88.79%` native, `91.26 / 87.44%` DFR.

---

## 6. Complete local archive fingerprints (`outputs/`, all `testzip() == None`)

| Archive | Members | SHA-256 |
|---|---:|---|
| [journal_study_01.zip](outputs/journal_study_01.zip) | 65 | `f118e1ba573e22a9daff10c9cc3ba4a72948e6165a89bf43239a8190d174bfdb` |
| [journal_study_02.zip](outputs/journal_study_02.zip) | 31 | `6b6134f1eb549c82addc0c994224e7b525f63210394a37ceb805604f0bb0cf6a` |
| [journal_study_03.zip](outputs/journal_study_03.zip) | 5 | `3830dd58b66d2f7f079f5cad46835d7cc9bacf1f0b89fb5eecea2cfd4f9e1057` |
| [journal_study_04.zip](outputs/journal_study_04.zip) | 10 | `244d17e688f191113d871f237778059da9cc7949efef0d5fce705c53568318f9` |
| [journal_study_05.zip](outputs/journal_study_05.zip) | 8 | `c46950781a355f7016a062d056e3a121487749c437ed0c7d6b7cbb8e66e52f93` |
| [journal_study_06.zip](outputs/journal_study_06.zip) | 185 | `9f17202eb7af2a51b967581035981424727698bbd446502b59878ab657e7fa11` |
| [journal_study_07.zip](outputs/journal_study_07.zip) | 15 | `6fab38c6b85778920622aabf24ecceb90203e02e739983200e4ec3fae20fcbbc` |
| [journal_study_08.zip](outputs/journal_study_08.zip) | 12 | `aabbea1ea70ebcb2e7e25b59133181ae43a98f7e7bfb3a4aa80b0f542d1c643f` |
| [journal_study_09.zip](outputs/journal_study_09.zip) | 26 | `3f95928fa0d67e9d94939de75c4351b773f77b55b422bbbe9ccfc4de8d1a7c67` |
| [journal_study_09_diagnosis.zip](outputs/journal_study_09_diagnosis.zip) | 6 | `3167ac37c2976ae895ef93e14cd8adcf19f460f389d02d11d96b6f8d36d889c4` |
| [journal_study_09_duration.zip](outputs/journal_study_09_duration.zip) | 38 | `db7baf92678579eae25f250ff0c74d6ac676c9000bb8760571981b5ee554d37a` |
| [journal_study_09_repaired.zip](outputs/journal_study_09_repaired.zip) | 36 | `d7f48efb1d6addd646298c90880462b336bbed5f09a11f86a73faa4c9a4bef26` |
| [journal_study_11_spuco.zip](outputs/journal_study_11_spuco.zip) | 33 | `85730482be44bafb458774e65b6386e5ac566c30d7773435a22487af43517d43` |
| [journal_study_12_final.zip](outputs/journal_study_12_final.zip) | 35 | `e98da75de43e64d9c50ffb08c53b1080612d09ca2293b3dd4780b73dd9f1a131` |
| [journal_study_12_final_partial.zip](outputs/journal_study_12_final_partial.zip) | 27 | `14a27c16712aed9d1a3ce30d40bd116d3bd25d132c0663e299caf4d2b953aea5` |
| [journal_study_12_preflight.zip](outputs/journal_study_12_preflight.zip) | 3 | `9bef676ca4793554b6ec418cc47650ee8eefa1345edba84f9d4446dfabe19745` |
| [journal_study_13_deployment (1).zip](<outputs/journal_study_13_deployment (1).zip>) | 209 | `4d94e7078fe147c888cfc82fdc7c18eef558d144ec6c33e7e194bff28986fa1d` |
| [journal_study_14a_waterbirds_rank_audit.zip](outputs/journal_study_14a_waterbirds_rank_audit.zip) | 7 | `9e8b12960cf91e99c49ddb15247e7937dd1fbbe0d5d53676cd995d12b1b28215` |
| [journal_study_14b_waterbirds_parent_sensitivity.zip](outputs/journal_study_14b_waterbirds_parent_sensitivity.zip) | 12 | `3e2b005ccaa86ccdfdf069eb6e9e61d07d4d793ad3317fc7958ee90594cbf462` |
| [journal_study_14c_fresh_r0_r2_replication.zip](outputs/journal_study_14c_fresh_r0_r2_replication.zip) | 14 | `6f366efc12bbc95d95e51012763580db0db9092dd35875f3d09b525101336a63` |
| [journal_study_15_spuco_classifier_controls.zip](outputs/journal_study_15_spuco_classifier_controls.zip) | 9 | `16a4ff172cbc435c92b69981c59e8d0a969124367252856d29dbd9f09b49991b` *(v3 — superseded)* |
| [journal_study_15_spuco_classifier_controls_v4.zip](outputs/journal_study_15_spuco_classifier_controls_v4.zip) | 9 | `9360a0ea8163a1c65b1d116128a23c5be1aa97d3f70cb38dbbbd11cf07462a83` *(**v4 — authoritative**)* |
| [journal_study_16_classifier_decomposition.zip](outputs/journal_study_16_classifier_decomposition.zip) | 15 | `e7f7826d39029fc1e39e3af98613847b54764b99f993b324ab71e9a0809ea504` |
| [journal_study_17_pruning_rule_replication.zip](outputs/journal_study_17_pruning_rule_replication.zip) | 11 | `2e957adf1a07168aa4f8ede5b50e902e9fb81869509e592dcf763c82dfae2dbe` |
| [journal_study_19_celeba_parent_decay.zip](outputs/journal_study_19_celeba_parent_decay.zip) | 12 | `b63ba5f8f9395dc73a63390deecd13bd9ea898065eb8ec62112bc3884573e859` |
| [study13_mobilevitv3_runtime.zip](outputs/study13_mobilevitv3_runtime.zip) | 1 | `a1a79161c546a5caa2e64da75046f6526b03c49bf890543001515733f5e4ec52` |

---

## 7. Known limitations & reviewer checklist (Q1 readiness assessment)

1. **Prior exposure:** Official Waterbirds test was examined historically and in Study 12; CelebA test was examined in Study 12. Studies 14C and 19 are prospective fresh-seed training-recipe replications (`PROTOCOL_FOLLOWUP_14C.md`), not untouched-benchmark evaluations.
2. **SpuCo scope:** ImageNet pretraining overlap remains unassessed (§8.5); validation minority groups contain only 12 fit / 13 score unique images; a few L2 fits hit the upper `λ=10.0` boundary in Study 15 v4. Keep SpuCo framed transparently as a secondary multiclass replication.
3. **Architecture & deployment scope:** MobileViTv3-XS pruned only `21.60%` counted conv/linear MACs vs `62.92%` for ResNet-18. Study 13 covers Waterbirds R18 (FP32/INT8) and **dense** MobileViTv3-XS FP32 only on one Xeon CPU host; peak RSS is unusable and omitted.
4. **Pruning-rule scope:** Study 17 covers Waterbirds `R0` (`val_a`, `wd=0.3`); L1 vs Taylor/Random has not been re-run on `R2` (`wd=0.0001`), CelebA, or SpuCo.
5. **Repo hygiene / remaining P0 items:**
   - Remove two leftover `.crdownload` files in `outputs/`.
   - Re-run `pytest` cleanly on a higher-RAM host (hit Windows paging-file `MemoryError` locally).
   - **Study 18 (next P0):** Programmatically regenerate all final vector figures (Figs. 1–6), Tables 1–3, Supplement S1–S10, and the hash-linked `claims.csv` ledger directly from the verified ZIPs above.
   - **Literature & submission (§12, §15–§19):** Refresh closest-paper comparison table (Izmailov et al. 2022, Kirichenko et al. 2023, Park et al. 2023, Le et al. 2025, Hill et al. 2026), draft manuscript & supplement, verify active **Scopus Q1** category/year (*Image and Vision Computing* ISSN `0262-8856` or *Neurocomputing* ISSN `0925-2312`), separate public-safe vs private release trees, and run clean-directory regeneration.
