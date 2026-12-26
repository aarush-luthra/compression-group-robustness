# Q1 revision workbook

**Project:** structured pruning, classifier recovery and group robustness
**Prepared:** 25 December 2026
**Basis:** `PROJECT_RESEARCH_HANDOFF.md` only. The ZIPs, code, notebooks and protocol files were not inspected, so no raw result is independently verified.

Tick the boxes as you go.

## Contents

1. Verdict
2. Issue register
3. Order of work
4. Analysis plan (fill in before any run)
5. Experiments E1 to E6
6. Code helpers
7. Claims: what to say and what not to say
8. Related work
9. Manuscript blueprint
10. Figures, tables, supplement and claims ledger
11. Release and repository hygiene
12. Journal and submission checklist
13. Questions reviewers are likely to ask

---

## 1. Verdict

Not ready to submit as framed. The experimental discipline is strong enough for a Q1 journal. The headline claim is not, because it rests on a `wd=0.3` baseline that removed most of the pretrained weight norm.

**Keep doing:** paired seeds and draw schedules, frozen heads before test scoring, joint seed and image intervals, disclosed bugs, reporting the null primary result, intercept-only and random-pruning controls.

No one can promise acceptance. The plan below removes the objections I can see.

---

## 2. Issue register

Priority: **P0** blocks submission, **P1** is likely to be raised in review, **P2** is polish.

| ID | P | Problem | Fix | Where |
|---|---|---|---|---|
| I1 | P0 | `wd=0.3` erases the ImageNet initialisation | Weight-decay sweep, reframe | E1, section 7 |
| I2 | P0 | Primary locked result is null; the headline was found afterwards | Report in order; label follow-ups | Section 4, 9 |
| I3 | P0 | "One unified discovery" exceeds the evidence | Narrow the claims | Section 7 |
| I4 | P0 | No manuscript, final figures or literature comparison | Write them | Sections 8 to 10 |
| I5 | P1 | Studies 06, 07, 08 (fresh runs), 13 and 17 use collapsed parents | Rerun what you keep in the main paper | E5 |
| I6 | P1 | 14B, pooled 10-seed values and Study 15 are scored on `val_a`, the selection split | Lead with test; mark the rest as development | E6 |
| I7 | P1 | No ERM-parent arm, if `C=1.0, eta=0.01` mean Group DRO | Check code; add ERM parents | E2 |
| I8 | P1 | ResNet-18 only for the main contrast | Add ResNet-50 on Waterbirds | E3 |
| I9 | P1 | CelebA has 3 seeds | Go to 5 | E4 |
| I10 | P1 | SpuCo has 12 fit and 13 score images per minority group | Fit-size curve, or move to supplement | E6 |
| I11 | P2 | "26 independent fresh training runs" does not obviously match the inventory | Run ledger | Section 10 |
| I12 | P2 | +8.93 pp (14C `val_a`) has no supporting table | Add it or remove it | Section 10 |
| I13 | P2 | Seed 2 ERM note in section 5.1 of the handoff is unclear | Resolve provenance or drop | Section 11 |
| I14 | P2 | Many contrasts, no multiplicity plan | Name primary outcomes | Section 4 |

### Why I1 matters most

Weight left after weight decay alone, computed for SGD with lr `1e-3`, momentum `0.9`, cosine schedule, ignoring data gradients:

| Parent `wd` | Waterbirds (2,250 steps) | CelebA (5,120 steps) |
|---|---|---|
| `0.3` | about 3% | about 0.04% |
| `1e-2` | about 89% | about 77% |
| `1e-3` | about 99% | about 97% |
| `1e-4` | about 99.9% | about 99.7% |

Your measured `wd=1e-4` retention (0.9989) agrees with this. So does your MobileViT diagnosis (0.02914 observed, 0.02907 decay-only). The DFR paper used `wd=1e-3` at lr `1e-3` for Waterbirds ResNet-50.

---

## 3. Order of work

- [ ] **W1.** Check what `C` and `eta` do in the training code (decides E2).
- [ ] **W2.** Fill in and hash the analysis plan (section 4).
- [ ] **W3.** Run E1, the weight-decay sweep.
- [ ] **W4.** Decide which claims survive (section 7). Stop and rethink if the curve contradicts your story.
- [ ] **W5.** Run E2, E3, E4.
- [ ] **W6.** Run E5 and E6.
- [ ] **W7.** Build figures, tables and ledger.
- [ ] **W8.** Draft, then release and submit.

You can write the introduction, related work and methods while runs are going.

### Run count

| Experiment | New parent trainings |
|---|---|
| E1 sweep (`1e-3`, `1e-2`) | 10 Waterbirds + 6 CelebA = 16 |
| E2 ERM parents | 5 Waterbirds + 3 CelebA = 8 |
| E3 ResNet-50 | 5 |
| E4 CelebA seeds 6 and 7 | 4 (two `wd` values) or 8 (four values) |
| E5 pruning rules | 0 parents, 20 recovery runs |
| E6 evaluation clean-up | 0 |

Each parent also needs a dense and a 40% pruned recovery. Budget GPU hours from your own training logs.

**If compute is limited:** E1, then E2 on Waterbirds only, then the writing. State the missing ResNet-50 as a limitation and expect a reviewer to ask.

---

## 4. Analysis plan (copy into `PROTOCOL_REVISION.md`)

```text
Title: Revision follow-ups on parent regularisation and pruning cost
Date frozen:                SHA-256 of this file:

Disclosure: these runs follow results already seen, including test results.

Primary outcome:
  post-DFR pruning cost = dense WGA - 40% pruned WGA, official test.
Primary contrast:
  change in that cost across parent weight decay, per dataset.
Secondary outcomes:
  DFR gain (F - N), threshold gain (T - N), F - T, interaction.
Exploratory: everything else.

Grid:      Waterbirds wd in {1e-4, 1e-3, 1e-2, 0.3}, seeds 8-12
           CelebA     wd in {1e-4, 1e-3, 1e-2, 0.3}, seeds 3-7
Healthy parent rule:
  the wd with the highest mean DENSE PARENT val_a WGA, per dataset.
  Test results and pruning results are never used to choose it.
Inference:
  per-seed values, mean, t95, and crossed seed x image bootstrap (B=10,000).
Multiplicity:
  one primary contrast per dataset; Holm correction across the two.
Divergence / failure rule:
  report the run as failed; do not replace its seed.
Stopping rule:
  no extra seeds or grid points after looking at test, except as
  a new, separately labelled study.
```

---

## 5. Experiments

### E1. Weight-decay sweep (P0)

**Question:** does the post-DFR pruning cost change gradually with parent weight decay, or only at the destructive value?

**Steps**
- [ ] Add `1e-3` and `1e-2`. Keep existing `1e-4` and `0.3`. Add `1e-1` only if there is a large gap in the curve.
- [ ] Use Waterbirds seeds 8 to 12 and CelebA seeds 3 to 5.
- [ ] Reuse each seed's `initial_state.pt`, `parent_draws.npy` and `recovery_draws.npy`.
- [ ] Change only parent weight decay. Recovery stays at `wd=1e-4`, 750 updates.
- [ ] Log per epoch: conv-weight retention, effective rank, `val_a` WGA (code in section 6).
- [ ] Also record pre-recovery WGA for dense and pruned models.
- [ ] Freeze heads, write the manifest, then score test.

**Outputs:** one row per (dataset, `wd`, seed, arm). Figure: retention, rank, WGA and pruning cost against `wd` on a log axis.

**How to read the result**

| Pattern | Claim |
|---|---|
| Cost rises smoothly from `0.3` to `1e-4` | Parent regularisation moderates the measured pruning cost |
| Flat from `1e-4` to `1e-2`, different only at `0.3` | Cautionary finding: check parent health before judging pruning |
| Datasets disagree | Effect is dataset-dependent; drop any unified claim |

The second pattern is still publishable as one section, but the lead claim should then be the cost on healthy parents.

### E2. ERM parents (P1)

- [ ] Confirm the parent loss in code.
- [ ] If parents are Group DRO: train ERM parents with shuffled sampling, plain cross-entropy, no group labels.
- [ ] Use the healthy `wd` from E1.
- [ ] 5 Waterbirds and 3 CelebA seeds; prune, recover, apply DFR as before.

**Why:** DFR is normally motivated as a fix for ERM classifiers. This shows whether your conclusions depend on robust parent training.

### E3. ResNet-50 on Waterbirds (P1)

- [ ] ImageNet weights, 5 seeds, healthy `wd`.
- [ ] Define the eligible bottleneck channels for the 40% rule **before** training, including how residual shortcuts are handled.
- [ ] Verify forward shapes and count parameters and MACs.
- [ ] Compare dense DFR with the published 92.9% and explain schedule or augmentation differences.

**Note:** compression will not equal ResNet-18's. Compare dense with pruned within each architecture.

### E4. CelebA to five seeds (P1)

- [ ] Add seeds 6 and 7.
- [ ] Report all five per-seed values.
- [ ] State that the smallest validation group has 91 images and the smallest test group 180.

### E5. Pruning rules on healthy parents (P1)

- [ ] Reuse the Waterbirds `wd=1e-4` parents from Study 14C.
- [ ] Add `taylor_std` and three random masks at L1-matched widths (20 recovery runs).
- [ ] Score on test, settings fixed on validation.
- [ ] Average random masks within a seed before inference, as in Study 17.
- [ ] Re-export the Study 13 accuracy column from healthy parents. Latency and size need less rework.

### E6. Evaluation and SpuCo clean-up (P1)

- [ ] Every main-table number: heads fitted on `val_b`, chosen on `val_a`, reported on test.
- [ ] Any `val_a` number is labelled "development".
- [ ] Move pooled 10-seed values to the supplement, marked exploratory (they mix 14B and 14C).
- [ ] SpuCo: refit with 3, 6 and 12 images per minority group; plot test WGA. A steep rise means the head is short of data.
- [ ] Only if SpuCo stays in the main paper: hold out group-labelled training images and retrain parents, to go beyond 12.
- [ ] Do not describe SpuCo `val_a` differences as established; one image is 7.7 pp.

---

## 6. Code helpers

These are generic examples, not your project's code. Check each against existing outputs before use.

### 6.1 Retention, predicted and measured

```python
import math

def decay_only_retention(lr, wd, steps, momentum=0.9):
    """Weight fraction left if only weight decay acts (cosine lr, SGD momentum)."""
    w, v = 1.0, 0.0
    for t in range(steps):
        lr_t = lr * 0.5 * (1 + math.cos(math.pi * t / steps))
        v = momentum * v + wd * w
        w -= lr_t * v
    return w

def conv_norm(model):
    """L2 norm of all 4-D (convolution) weights."""
    return sum(p.detach().pow(2).sum().item()
               for p in model.parameters() if p.ndim == 4) ** 0.5
```

Record `start = conv_norm(model)` right after loading ImageNet weights, then log `conv_norm(model) / start` each epoch.

### 6.2 Effective rank

Use your Study 14A function. The version below is the participation ratio; it may differ from your definition. Confirm it reproduces a known value (for example 128.76) before using it.

```python
import numpy as np

def effective_rank(features):
    """Participation ratio of standardised features, shape (images, channels)."""
    x = features - features.mean(0)
    sd = x.std(0)
    x = x / np.where(sd > 1e-12, sd, 1.0)
    s2 = np.linalg.svd(x, compute_uv=False) ** 2
    return float(s2.sum() ** 2 / (s2 ** 2).sum())
```

### 6.3 Per-seed interval and crossed bootstrap

```python
import numpy as np
from scipy import stats

def t_interval(values, level=0.95):
    v = np.asarray(values, float)
    half = stats.t.ppf((1 + level) / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - half, v.mean() + half

def crossed_bootstrap_cost(dense_ok, pruned_ok, groups, B=10_000, seed=0):
    """
    dense_ok, pruned_ok: bool arrays (seeds, images), True if prediction correct,
                         same seed order and image order in both.
    groups:              int array (images,), group id of each image.
    Returns point estimate and 95% interval of dense WGA - pruned WGA, in pp.
    """
    rng = np.random.default_rng(seed)
    ids = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    # per-group accuracy tables, shape (seeds, images in group)
    D = [dense_ok[:, i].astype(float) for i in ids]
    P = [pruned_ok[:, i].astype(float) for i in ids]

    def cost(acc_d, acc_p):
        # acc_*: (seeds, groups) -> worst group per seed, then mean over seeds
        return 100 * (acc_d.min(1).mean() - acc_p.min(1).mean())

    point = cost(np.stack([d.mean(1) for d in D], 1),
                 np.stack([p.mean(1) for p in P], 1))
    n_seeds = dense_ok.shape[0]
    draws = np.empty(B)
    for b in range(B):
        s = rng.integers(n_seeds, size=n_seeds)
        ad, ap = [], []
        for d, p in zip(D, P):
            n = d.shape[1]
            w = rng.multinomial(n, np.full(n, 1 / n)) / n  # image resample
            ad.append(d[s] @ w)
            ap.append(p[s] @ w)
        draws[b] = cost(np.stack(ad, 1), np.stack(ap, 1))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, lo, hi
```

---

## 7. Claims

### Wording

| Avoid | Use |
|---|---|
| One unified discovery resolves every contradiction | Parent training changed our conclusions on two datasets with ResNet-18 |
| Heavy default `wd=0.3` | Over-regularised setting that removed most pretrained weight norm |
| All four cohorts show cost because of healthy weight decay | All four show a cost at `wd=1e-4`; only two have a contrast |
| The interaction flipped decisively | The interaction was negative on Waterbirds, not on CelebA |
| SpuCo negative transfer survives controls | On development data the refits stayed below `native`, with intervals including zero; test showed a loss with a data-limited head |
| Channel ranking matters | L1 and Taylor were close; random was worse, on the parents tested |

### Candidate claims, lead first

1. On healthy parents, 40% channel pruning leaves a worst-group gap that head refitting does not close. (Current support: 12.90 pp Waterbirds, 6.30 pp CelebA.)
2. Parent regularisation changes the measured cost of pruning. (Needs E1.)
3. What refitting adds beyond a threshold shift depends on dataset and parent, so try the cheap adjustment first.

### Candidate titles

- How Parent Training Changes the Measured Group-Robustness Cost of Channel Pruning
- Retain, Adjust or Refit? Classifier Recovery After Channel Pruning Under Spurious Correlations

---

## 8. Related work

| Work | What it shows | State your difference |
|---|---|---|
| [Kirichenko et al., DFR](https://arxiv.org/pdf/2204.02937) | Last-layer refitting recovers worst-group accuracy | Behaviour after channel pruning |
| [Izmailov et al. 2022](https://arxiv.org/abs/2210.11369) | Design choices affect feature quality; strong regularisation is not necessary | Effect on apparent pruning cost |
| [Tran et al. 2022](https://arxiv.org/pdf/2205.13574) | Pruning can worsen group disparities | Separate feature loss from classifier bias |
| [Compressed language models, EMNLP 2023](https://aclanthology.org/2023.emnlp-main.983/) | Subgroup effects depend on the compression method | Vision, with head refitting |
| [PruSC](https://arxiv.org/html/2407.14974v2) | Pruning can reduce spurious reliance | Pruning here is for efficiency |
| [SELF](https://arxiv.org/abs/2309.08534) | Last-layer retraining with far fewer annotations | Possible extra baseline |
| [Compressed CLIP pruning preprint, 2026](https://arxiv.org/pdf/2609.39704) | Token pruning and worst-group accuracy | Read before claiming novelty |

- [ ] Confirm full references for "Park et al. 2023" and "Hill et al. 2026"; I did not identify them.
- [ ] Do a systematic search (terms: pruning, compression, worst-group, subgroup, spurious, last-layer retraining) and record dates and queries. My search was short.

---

## 9. Manuscript blueprint

**Abstract (fill in):** Compression is judged by average accuracy, but [gap]. We study 40% channel pruning with [recovery and refitting protocol] on [datasets, backbones]. On healthy parents, [main number and interval]. Head refitting [result]. Parent regularisation [E1 result]. We recommend [practical check].

| Section | Content | Source |
|---|---|---|
| 1 Introduction | Problem, three questions, contributions | New |
| 2 Related work | Section 8 | New |
| 3 Methods | Data, groups, splits, parents, pruning, recovery, heads, inference | Handoff section 3 |
| 4 Q1: Does parent regularisation change pruning cost? | Sweep and rank | E1, Studies 14, 19 |
| 5 Q2: Can refitting close the gap? | Healthy parents | Studies 12, 14C, 19; E2, E3 |
| 6 Q3: When is a threshold shift enough? | Decomposition | Studies 16, 14C |
| 7 Robustness and deployment | Pruning rules, latency, size | E5, Study 13 |
| 8 Limitations | See below | |
| 9 Conclusion | Practical checklist | New |

**Methods must state:** parent loss and sampler; why `wd` values were chosen; that "ERM" recovery uses group-balanced sampling; the raw-offset threshold search (never pool Study 07's scaled version); which split selects what; which analyses were planned in advance.

**Report Study 12 first** in section 5: its locked primary interaction was unresolved. Then introduce the follow-ups.

**Limitations to state:** previously viewed test sets; few seeds; small minority validation groups; group labels needed for DFR; SpuCo and ImageNet overlap; one CPU for latency; MobileViT removes far fewer MACs; CelebA's gender attribute is a benchmark label, not a fairness guarantee.

---

## 10. Figures, tables, supplement, ledger

| Item | Content |
|---|---|
| Figure 1 | Pipeline: parent, prune, recover, keep / adjust / refit |
| Figure 2 | Retention, rank and WGA against parent `wd` |
| Figure 3 | Pruning cost against `wd`, per seed points and intervals |
| Figure 4 | Native, threshold and DFR, dense and pruned, per dataset |
| Figure 5 | Per-group accuracy, so the worst group is visible |
| Figure 6 | WGA against latency and size |
| Table 1 | Datasets, groups, split sizes, compression |
| Table 2 | Main test results with overall accuracy beside WGA |
| Table 3 | Paired contrasts with intervals |

**Supplement:** historical phases, Studies 01 to 05, MobileViT repair history, Study 15 controls and the v3 bug, rank cutoff checks, pooled development analyses, boundary hits for `lambda`.

**`claims.csv` columns:**

```text
claim_id,manuscript_location,claim_text,value,interval,study,split,seeds,
source_zip,source_file,source_sha256,planned_or_exploratory,checked_by_script
```

**`run_ledger.csv` columns:**

```text
run_id,study,dataset,backbone,seed,parent_loss,sampler,parent_wd,epochs,
checkpoint_rule,status,reused_by,checkpoint_sha256
```

---

## 11. Release and repository hygiene

- [ ] Remove the two `.crdownload` files in `outputs/`.
- [ ] Run `pytest` on a machine with more memory.
- [ ] Fix `removed_mac_fraction = NaN` in the 14B CSV through a script, keeping the original archive.
- [ ] Keep Study 15 v3 as an audit record only.
- [ ] Resolve the seed 2 ERM provenance.
- [ ] Separate public and private trees; no CelebA images or per-image rows in public.
- [ ] Pin library versions; give one command per figure and table.
- [ ] State dataset and pretrained-weight licences.
- [ ] Regenerate everything from a clean directory.

---

## 12. Journal and submission

| Journal | SJR quartile, 2025 | Fit |
|---|---|---|
| [Neurocomputing](https://www.scimagojr.com/journalsearch.php?q=24807&tip=sid&clean=0) | Q1 in all three listed categories | Suggested first: empirical learning study |
| [Image and Vision Computing](https://www.scimagojr.com/journalsearch.php?q=25549&amp=&tip=sid&amp=&clean=0) | Q1 in all three listed categories | Expects image methodology or application |

- [ ] If your institution counts CiteScore quartiles, check Scopus Sources too.
- [ ] Read the current guide for authors for length, highlights, data availability, author contributions, competing interests and generative AI disclosure.
- [ ] Get one outside reader to attack section 4 and 5 before submission.

---

## 13. Likely reviewer questions

| Question | Your answer needs |
|---|---|
| Why would anyone train with `wd=0.3`? | Honest origin of the value, plus E1 |
| Is rank collapse not an obvious result of that decay? | Agree; show what it does to pruning conclusions |
| Was the headline planned? | No; the primary was null, follow-ups are labelled |
| Do results hold without group-robust parent training? | E2 |
| Do they hold on ResNet-50? | E3 |
| Three or five seeds is few | Per-seed values, two intervals, modest wording |
| DFR needs group labels | State it; consider SELF |
| Is pruning cost just under-training in recovery? | Vary recovery length on one dataset if asked; consider doing it early |
