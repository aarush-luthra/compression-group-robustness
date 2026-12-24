"""Matched development probes for class and background information in Waterbirds."""

import json
import warnings
from itertools import product

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .journal_heads import C_GRID
from .journal_mechanisms import find_artifacts, validate_cache


TASKS = {"bird_type": (0, 1, 2, 3), "background_landbird": (0, 1), "background_waterbird": (2, 3)}
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20261225


def targets(task, labels, groups):
    return labels if task == "bird_type" else groups % 2


def reduce_accuracy(task, group_accuracies):
    return np.min(group_accuracies, axis=0) if task == "bird_type" else np.mean(group_accuracies, axis=0)


def group_accuracies(task, logits, truth, groups):
    correct = (logits > 0) == truth
    return np.array([correct[groups == g].mean() for g in TASKS[task]])


def fit(x, y, groups, standardize, strength):
    # Keep all eligible labeled rows. Normalize inverse group-frequency weights to mean one.
    _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = len(groups) / (len(counts) * counts[idx])
    scaler = StandardScaler().fit(x) if standardize else None
    fitted_x = scaler.transform(x) if scaler is not None else x
    model = LogisticRegression(C=strength, solver="lbfgs", max_iter=4000, tol=1e-7)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(fitted_x, y, sample_weight=weights)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, scaler, converged


def score(model, scaler, x):
    return model.decision_function(scaler.transform(x) if scaler is not None else x)


def probe(cache, task, standardize):
    groups_used = TASKS[task]
    partitions = []
    for part in ("val_b", "val_a"):
        g = cache[f"{part}_g"]
        chosen = np.isin(g, groups_used)
        y = targets(task, cache[f"{part}_y"], g)
        data = tuple(v[chosen] for v in (cache[f"{part}_x"], y, g, cache[f"{part}_id"]))
        if set(data[2]) != set(groups_used) or set(data[1]) != {0, 1}:
            raise ValueError(f"Incomplete group coverage for {task} in {part}")
        partitions.append(data)
    (x, y, g, ids), (xs, ys, gs, score_ids) = partitions
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=123).split(x, g))
    table, outcomes = [], {}
    for strength in C_GRID:
        acc = []
        for fold, (train, check) in enumerate(folds):
            model, scaler, ok = fit(x[train], y[train], g[train], standardize, strength)
            group_scores = group_accuracies(task, score(model, scaler, x[check]), y[check], g[check])
            acc.append(group_scores)
            table.append(dict(C=strength, fold=fold, primary_metric=float(reduce_accuracy(task, group_scores)),
                              mean_group=float(group_scores.mean()), converged=ok,
                              iterations=int(model.n_iter_.max())))
        candidates = table[-len(folds):]
        if all(r["converged"] for r in candidates):
            acc = np.stack(acc, axis=1)
            outcomes[strength] = (float(reduce_accuracy(task, acc).mean()), float(acc.mean()), -strength)
    fixed = 1.0
    if fixed not in outcomes:
        raise RuntimeError(f"Fixed-C probe did not converge in all folds for {task}")
    tuned = max(outcomes, key=outcomes.get)
    for row in table:
        row["selected_tuned"] = row["C"] == tuned
    for strength in sorted({fixed, tuned}):
        model, scaler, ok = fit(x, y, g, standardize, strength)
        if not ok:
            raise RuntimeError(f"Final probe did not converge for {task}, C={strength}")
        fitted = score(model, scaler, xs)
        ga = group_accuracies(task, fitted, ys, gs)
        groups_table = [dict(group=group, accuracy=float(acc), n=int((gs == group).sum()))
                        for group, acc in zip(groups_used, ga)]
        for setting in ("fixed", "tuned"):
            if strength != (fixed if setting == "fixed" else tuned):
                continue
            metric = dict(C=strength, primary_metric=float(reduce_accuracy(task, ga)),
                          balanced_accuracy=float(np.mean([
                              np.mean((fitted[ys == cls] > 0) == cls) for cls in (0, 1)
                          ])), auc=float(roc_auc_score(ys, fitted)), iterations=int(model.n_iter_.max()),
                          n_fit=len(x), n_score=len(xs))
            prediction = pd.DataFrame(dict(sample_id=score_ids, target=ys, group=gs, logit=fitted,
                                           correct=(fitted > 0) == ys))
            yield setting, metric, groups_table, prediction, table, ids, folds


def spectrum(features):
    x = np.asarray(features, dtype=np.float64)
    x = x - x.mean(axis=0)
    eig = np.linalg.svd(x, full_matrices=False, compute_uv=False)**2 / (len(x)-1)
    if eig[0] <= 0:
        return dict(trace=0.0, effective_rank=0.0, numerical_rank=0, condition_positive=None), eig
    positive = eig[eig > eig[0]*1e-10]
    mass = positive / positive.sum()
    return dict(trace=float(eig.sum()), effective_rank=float(np.exp(-np.sum(mass*np.log(mass)))),
                numerical_rank=len(positive), condition_positive=float(positive[0]/positive[-1])), eig


def summarize_pairs(predictions, groups, scoring_ids):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    full_pools = [scoring_ids[groups == g] for g in range(4)]
    draws = [rng.integers(len(ids), size=(BOOTSTRAPS, len(ids))) for ids in full_pools]
    summary, individual = [], []
    for cohort, data in predictions.groupby("cohort"):
        seeds = sorted(data.seed.unique())
        draw_seeds = rng.integers(len(seeds), size=(len(seeds), BOOTSTRAPS))
        for fields, frame in data.groupby(["task", "scaling", "setting"]):
            task, scaling, setting = fields
            means, bootstrap = {}, {}
            for level, arms in frame.groupby("pruning_pct"):
                matrix = arms.pivot(index="seed", columns="sample_id", values="correct").loc[seeds]
                means[level], bootstrap[level] = reduce_accuracy(task, np.stack([
                    matrix.loc[:, full_pools[g]].to_numpy(dtype=bool).mean(axis=1) for g in TASKS[task]
                ])), reduce_accuracy(task, np.stack([
                    matrix.loc[:, full_pools[g]].to_numpy(dtype=bool)[:, draws[g]].mean(axis=-1) for g in TASKS[task]
                ]))
            effect = 100*(means[40]-means[0])
            boot = 100*(bootstrap[40]-bootstrap[0])
            lo, hi = np.quantile(boot[draw_seeds, np.arange(BOOTSTRAPS)].mean(axis=0), [.025, .975])
            ex_lo, ex_hi = np.quantile(boot.mean(axis=0), [.025, .975])
            common = dict(cohort=cohort, task=task, scaling=scaling, setting=setting)
            summary.append(dict(**common, primary=scaling=="standardized" and setting=="tuned",
                                seeds=len(seeds), dense_pct=100*means[0].mean(), pruned_pct=100*means[40].mean(),
                                pruned_minus_dense_pp=effect.mean(), crossed_low_pp=lo, crossed_high_pp=hi,
                                examples_low_pp=ex_lo, examples_high_pp=ex_hi))
            individual.extend(dict(**common, seed=seed, pruned_minus_dense_pp=change)
                              for seed, change in zip(seeds,effect))
    return pd.DataFrame(summary), pd.DataFrame(individual)


def run_probes(reference, input_root, out):
    inputs = find_artifacts(input_root, reference)
    out.mkdir(parents=True, exist_ok=True)
    metrics, by_group, predictions, tuning, spectra, eigenvalues, split_records = [], [], [], [], [], [], {}
    fit_identity = None
    with threadpool_limits(limits=1):
        for arm in reference["arms"]:
            key = {k: arm[k] for k in ("cohort", "seed", "pruning_pct")}
            path, _ = inputs[arm["seed"], arm["pruning_pct"]]
            with np.load(path, allow_pickle=False) as cache:
                validate_cache(cache, reference, arm["seed"])
                for partition in ("val_a", "val_b"):
                    np.testing.assert_array_equal(cache[f"{partition}_y"], cache[f"{partition}_g"] // 2)
                identity = np.column_stack((cache["val_b_id"], cache["val_b_y"], cache["val_b_g"]))
                if fit_identity is None:
                    fit_identity = identity
                else:
                    np.testing.assert_array_equal(identity, fit_identity)
                x = cache["val_b_x"]
                for standardized in (False, True):
                    scale = "standardized" if standardized else "raw"
                    stats, eig = spectrum(StandardScaler().fit_transform(x) if standardized else x)
                    spectra.append(dict(**key, scaling=scale, features=x.shape[1], fit_rows=len(x), **stats))
                    eigenvalues.extend(dict(**key, scaling=scale, index=i+1, value=v) for i,v in enumerate(eig))
                    for task in TASKS:
                        for setting, metric, rows, pred, trials, ids, folds in probe(cache, task, standardized):
                            common = dict(**key, task=task, scaling=scale, setting=setting)
                            metrics.append(dict(**common, **metric))
                            by_group.extend(dict(**common, **r) for r in rows)
                            predictions.append(pred.assign(**common))
                            if setting=="tuned":
                                tuning.extend(dict(**key, task=task, scaling=scale, **r) for r in trials)
                                split_records[task] = [
                                    dict(fold=i, fit_ids=ids[tr].tolist(), check_ids=ids[ch].tolist())
                                    for i,(tr,ch) in enumerate(folds)
                                ]
            print("Analyzed", key, flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    summary, paired = summarize_pairs(pred, np.asarray(reference["score_groups"]), np.asarray(reference["split"]["val_a"]))
    tables = dict(probe_metrics=metrics, group_accuracy=by_group, tuning=tuning, covariance=spectra,
                  covariance_spectrum=eigenvalues, paired_predictions=pred, paired_contrasts=summary, per_seed_contrasts=paired)
    for name, data in tables.items():
        pd.DataFrame(data).to_csv(out / f"{name}.csv", index=False)
    (out / "fit_folds.json").write_text(json.dumps(split_records, indent=2), encoding="utf-8")
    print(summary[summary.primary].to_string(index=False))
