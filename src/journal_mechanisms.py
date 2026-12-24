"""Study 07 validation diagnostics on the frozen Waterbirds feature caches."""

import hashlib
import json
import math
from itertools import product

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from .journal_heads import AffineHead, C_GRID, logistic_ensemble, subsample_rows


ARCHIVED = ("native", "dfr_l1_20", "dfr_l2_20", "last_layer_gdro", "intercept_only", "interpolation")
FRACTIONS = (0.25, 0.50, 1.00)
OFFSETS = np.linspace(-4, 4, 81)
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20261224


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def accuracy(score, y, groups):
    correct = (score > 0) == y
    by_group = [float(correct[groups == group].mean()) for group in range(4)]
    return min(by_group), float(np.mean(by_group))


def scale(scores):
    return max(float(np.std(scores)), 1e-12)


def fit_threshold(native, data, folds):
    x, y, g = data
    scores = native(x).astype(float)
    candidates = []
    for offset in OFFSETS:
        fold_scores = [accuracy(scores[check] + offset * scale(scores[train]), y[check], g[check])
                       for train, check in folds]
        wga, mean_group = np.mean(fold_scores, axis=0)
        candidates.append((offset, wga, mean_group))
    offset, _, _ = max(candidates, key=lambda item: (item[1], item[2], -abs(item[0]), -item[0]))
    return AffineHead(native.weight, native.bias + float(offset * scale(scores))), candidates, offset


def balanced_learning_curve(data, folds, seed):
    """Use nested balanced samples and identical draws across pruning levels."""
    subsets, all_ids = [], []
    for fold, (train, check) in enumerate(folds):
        draws = np.asarray(subsample_rows(data[2][train], seed * 100 + fold, 20))
        subsets.append(draws)
        all_ids.append(dict(train=train.tolist(), check=check.tolist(),
                            balanced_draws=train[draws].tolist()))
    final_draws = np.asarray(subsample_rows(data[2], seed * 100 + 99, 20))
    heads, trials = {}, []
    for penalty, fraction in product(("l1", "l2"), FRACTIONS):
        trial_scores = []
        name = f"balanced_{penalty}_{int(100*fraction)}"
        for strength in C_GRID:
            for fold, (train, check) in enumerate(folds):
                sampled = subsets[fold]
                n = max(1, math.floor(sampled.shape[1] / 4 * fraction))
                fitted = logistic_ensemble(tuple(part[train] for part in data), penalty, strength,
                                           sampled[:, :4*n], [20])[20]
                wga, mean = accuracy(fitted(data[0][check]), data[1][check], data[2][check])
                trials.append(dict(head=name, C=strength, fold=fold, fit_per_group=n, wga=wga, mean_group=mean))
            wga, mean = np.mean([(t["wga"], t["mean_group"]) for t in trials[-len(folds):]], axis=0)
            trial_scores.append((strength, wga, mean))
        strength, _, _ = max(trial_scores, key=lambda item: (item[1], item[2], -item[0]))
        for trial in trials[-len(C_GRID)*len(folds):]:
            trial["selected"] = trial["C"] == strength
        n = max(1, math.floor(final_draws.shape[1] / 4 * fraction))
        heads[name] = logistic_ensemble(data, penalty, strength, final_draws[:, :4*n], [20])[20]
    return heads, trials, dict(inner_folds=all_ids, balanced_final_draws=final_draws.tolist())


def find_artifacts(input_root, reference):
    """Resolve only byte-identical caches and (when available) head-fitting records."""
    expected = {(arm["seed"], arm["pruning_pct"]): arm for arm in reference["arms"]}
    matches = {}
    for path in sorted(input_root.rglob("features.npz")):
        parts = path.parent.name.split("_")
        if len(parts) != 3 or parts[2] != "gdro" or not parts[0].startswith("seed"):
            continue
        if not parts[0][4:].isdecimal() or not parts[1].isdecimal():
            continue
        key = int(parts[0][4:]), int(parts[1])
        if key not in expected or key in matches or sha256(path) != expected[key]["features_sha256"]:
            continue
        head_path = path.with_name("head_fitting.json")
        if not head_path.is_file():
            continue
        head_sha = expected[key].get("head_fitting_sha256")
        if head_sha is not None and sha256(head_path) != head_sha:
            continue
        matches[key] = path, head_path
    missing = sorted(expected.keys() - matches.keys())
    if missing:
        raise FileNotFoundError(
            f"Missing verified cache/head records for (seed, pruning level) {missing}. "
            "Attach the private saved Kaggle outputs of Studies 04 and 06 using Add Input."
        )
    return matches


def validate_cache(cache, ref, seed):
    if int(cache["seed"]) != seed:
        raise ValueError("Unexpected seed in the saved cache")
    for split in ("val_a", "val_b"):
        x, y, g, ids = (cache[f"{split}_{k}"] for k in ("x", "y", "g", "id"))
        np.testing.assert_array_equal(ids, ref["split"][split])
        if split == "val_a":
            np.testing.assert_array_equal(y, ref["score_labels"])
            np.testing.assert_array_equal(g, ref["score_groups"])
        if x.ndim != 2 or x.shape[0] != len(ids) or set(g) != {0, 1, 2, 3} or not np.isfinite(x).all():
            raise ValueError(f"Malformed or missing features in {split}")


def analyze_arm(cache, fitting, arm, reference):
    validate_cache(cache, reference, arm["seed"])
    x, y, groups = (cache[f"val_a_{key}"] for key in ("x", "y", "g"))
    data = tuple(cache[f"val_b_{key}"] for key in ("x", "y", "g"))
    native = AffineHead(cache["native_weight"], float(cache["native_bias"]))
    heads = {"native": native}
    for name in ARCHIVED[1:]:
        stored = fitting["heads_raw_coordinates"][name]
        dtype = native.weight.dtype if name == "intercept_only" else None
        heads[name] = AffineHead(np.asarray(stored["weight"], dtype=dtype), float(stored["bias"]))
    archived_scores = {name: head(x) for name, head in heads.items()}
    for name, scores in archived_scores.items():
        encoded = np.asarray(scores > 0, dtype=np.uint8).tobytes()
        if hashlib.sha256(encoded).hexdigest() != arm["predictions_sha256"][name]:
            raise ValueError(f"Saved classifier {name} disagrees with archived predictions: {arm['seed']}/{arm['pruning_pct']}")
    np.testing.assert_allclose(archived_scores["native"], cache["val_a_native_margin"], atol=1e-6, rtol=1e-6)

    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=123).split(data[0], data[2]))
    threshold, threshold_trials, offset = fit_threshold(native, data, folds)
    full = heads["dfr_l1_20"]
    native_fit, full_fit = native(data[0]), full(data[0])
    gain = scale(native_fit) / scale(full_fit)
    # Change direction while preserving the retained head's score mean and SD on val_b.
    direction = AffineHead(gain * full.weight,
                           float(gain * (full.bias - full_fit.mean()) + native_fit.mean()))
    learning_heads, learning_trials, fit_ids = balanced_learning_curve(data, folds, arm["seed"])
    heads.update(threshold_only=threshold, direction_control=direction, **learning_heads)
    fit_ids.update(val_b_ids=cache["val_b_id"].tolist(), chosen_threshold_scale=float(offset))
    fit_ids["analyzed_heads"] = {name: {"weight": head.weight.tolist(), "bias": head.bias}
                                 for name, head in heads.items()}
    predictions, metrics, geometry = [], [], []
    native_correct = (archived_scores["native"] > 0) == y
    native_norm = float(np.linalg.norm(native.weight))
    if native_norm <= 1e-12:
        raise ValueError("Zero retained weight norm")
    for name, head in heads.items():
        scores = archived_scores[name] if name in archived_scores else head(x)
        pred = scores > 0
        correct = pred == y
        weight_norm = float(np.linalg.norm(head.weight))
        signed = (2*y.astype(float)-1)*scores
        geometric = signed / weight_norm if weight_norm > 1e-12 else np.full(len(scores), np.nan)
        cosine = (float(np.clip(native.weight @ head.weight / (native_norm*weight_norm), -1, 1))
                  if weight_norm > 1e-12 else None)
        geometry.append(dict(head=name, weight_norm=weight_norm, cosine=cosine,
                             angle_deg=math.degrees(math.acos(cosine)) if cosine is not None else None,
                             intercept=head.bias, intercept_change=head.bias-native.bias))
        accuracies = [float(correct[groups == g].mean()) for g in range(4)]
        wga = min(accuracies)
        for group, value in enumerate(accuracies):
            mask = groups == group
            before = float(native_correct[mask].mean())
            quantiles = np.quantile(geometric[mask], [.10, .25, .50])
            metrics.append(dict(head=name, group=group, n=int(mask.sum()), accuracy=value,
                                accuracy_delta_pp=100*(value-before), wga=wga, overall=float(correct.mean()),
                                mean_group=float(np.mean(accuracies)), worst_best_gap=max(accuracies)-wga,
                                exact_worst_group=value == wga, within_one_pp_of_worst=value <= wga+0.01,
                                wrong_to_right=int(np.sum(mask & ~native_correct & correct)),
                                right_to_wrong=int(np.sum(mask & native_correct & ~correct)),
                                margin_p10=quantiles[0], margin_p25=quantiles[1], margin_p50=quantiles[2],
                                negative_margin=float((signed[mask]<0).mean()),
                                group_log_loss=float(np.logaddexp(0, -signed[mask]).mean())))
        predictions.append(pd.DataFrame(dict(head=name, sample_id=cache["val_a_id"], label=y, group=groups,
                                             correct=correct, predicted=pred.astype(int),
                                             raw_score=scores, geometric_margin=geometric)))
    thresholds = [dict(offset=o, inner_wga=w, inner_mean_group=m, selected=o==offset)
                  for o,w,m in threshold_trials]
    return pd.concat(predictions), metrics, geometry, thresholds, learning_trials, fit_ids


def paired_contrasts(predictions):
    """Bootstrap paired scoring rows within group and independently trained seeds within cohort."""
    groups = predictions[["sample_id", "group"]].drop_duplicates().sort_values("sample_id")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    pools = [np.flatnonzero(groups["group"].to_numpy() == g) for g in range(4)]
    sampled = [rng.choice(idx, size=(BOOTSTRAPS, len(idx)), replace=True) for idx in pools]
    comparisons = (
        ("threshold_vs_native", "threshold_only", "native"),
        ("full_vs_native", "dfr_l1_20", "native"),
        ("full_vs_threshold", "dfr_l1_20", "threshold_only"),
        ("direction_vs_native", "direction_control", "native"),
    )
    per_seed, summary = [], []
    for cohort, data in predictions.groupby("cohort"):
        seeds = sorted(data["seed"].unique())
        draws = rng.integers(len(seeds), size=(len(seeds), BOOTSTRAPS))
        point, simulated = {}, {}
        used_heads = {name for _, a, b in comparisons for name in (a, b)}
        for (level, head), frame in data[data["head"].isin(used_heads)].groupby(["pruning_pct", "head"]):
            matrix = frame.pivot(index="seed", columns="sample_id", values="correct").loc[seeds, groups["sample_id"]].to_numpy(dtype=bool)
            point[level, head] = np.minimum.reduce([matrix[:, pool].mean(axis=1) for pool in pools])
            simulated[level, head] = np.minimum.reduce([matrix[:, pool].mean(axis=-1) for pool in sampled])
        for label, a, b in comparisons:
            def effect(values, level):
                return values[level, a] - values[level, b]

            for scope in ("dense", "pruned", "pruned_minus_dense"):
                if scope == "pruned_minus_dense":
                    obs = effect(point, 40) - effect(point, 0)
                    boot = effect(simulated, 40) - effect(simulated, 0)
                else:
                    level = 0 if scope == "dense" else 40
                    obs, boot = effect(point, level), effect(simulated, level)
                record = dict(cohort=cohort, comparison=label, scope=scope)
                per_seed.extend(dict(**record, seed=seed, change_pp=100*value) for seed, value in zip(seeds, obs))
                lo, hi = np.quantile(100*boot.mean(axis=0), [.025, .975])
                clo, chi = np.quantile(100*boot[draws, np.arange(BOOTSTRAPS)].mean(axis=0), [.025, .975])
                summary.append(dict(**record, seeds=len(seeds), mean_pp=100*obs.mean(),
                                    example_low_pp=lo, example_high_pp=hi,
                                    crossed_low_pp=clo, crossed_high_pp=chi))
    return pd.DataFrame(per_seed), pd.DataFrame(summary)


def plot_margins(predictions, destination):
    import matplotlib.pyplot as plt

    selected = predictions[(predictions["pruning_pct"] == 40)
                           & predictions["head"].isin(("native", "threshold_only", "dfr_l1_20"))]
    for cohort, cohort_rows in selected.groupby("cohort"):
        fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharey=True, layout="constrained")
        for group, axis in enumerate(axes.flat):
            for head, frame in cohort_rows[cohort_rows["group"] == group].groupby("head"):
                margins = np.sort(frame["geometric_margin"].dropna())
                axis.step(margins, np.arange(1, len(margins)+1)/len(margins), label=head, where="post")
            axis.axvline(0, color="gray", linestyle="--")
            axis.set(title=("Landbird on land", "Landbird on water", "Waterbird on land",
                            "Waterbird on water")[group], xlabel="Signed margin / weight norm", ylabel="Cumulative share")
        axes.flat[0].legend()
        fig.savefig(destination / f"{cohort}_pruned_margin_cdf.png", dpi=150)
        plt.close(fig)


def run_study(reference, input_root, out):
    matches = find_artifacts(input_root, reference)
    out.mkdir(parents=True, exist_ok=True)
    predictions, metrics, geometry, thresholds, learning, records, inputs = [], [], [], [], [], [], []
    with threadpool_limits(limits=1):
        for arm in reference["arms"]:
            keys = {k: arm[k] for k in ("cohort", "seed", "pruning_pct")}
            paths = matches[arm["seed"], arm["pruning_pct"]]
            with np.load(paths[0], allow_pickle=False) as cache:
                frame, *reports, fit_ids = analyze_arm(cache, json.loads(paths[1].read_text(encoding="utf-8")),
                                                      arm, reference)
            predictions.append(frame.assign(**keys))
            for target, rows in zip((metrics, geometry, thresholds, learning), reports):
                target.extend(dict(**keys, **row) for row in rows)
            records.append(dict(**keys, **fit_ids))
            inputs.append(dict(**keys, features_sha256=arm["features_sha256"], head_fitting_sha256=sha256(paths[1])))
            print("Verified and analyzed", keys, flush=True)
    predictions = pd.concat(predictions, ignore_index=True)
    if predictions.duplicated(["cohort", "seed", "pruning_pct", "head", "sample_id"]).any():
        raise ValueError("Duplicate scored rows")
    individual, summary = paired_contrasts(predictions)
    group_metrics = pd.DataFrame(metrics)
    heads = group_metrics.groupby(["cohort", "seed", "pruning_pct", "head"], as_index=False).agg(
        wga=("wga", "first"), overall=("overall", "first"), mean_group=("mean_group", "first"),
        worst_best_gap=("worst_best_gap", "first"), lowest_group_delta_pp=("accuracy_delta_pp", "min"),
    )
    for name, frame in dict(paired_predictions=predictions, group_diagnostics=group_metrics, head_metrics=heads,
                            head_geometry=pd.DataFrame(geometry), threshold_trials=pd.DataFrame(thresholds),
                            learning_curve_trials=pd.DataFrame(learning), per_seed_contrasts=individual,
                            paired_contrasts=summary).items():
        frame.to_csv(out / f"{name}.csv", index=False)
    for filename, obj in (("fit_records", records), ("verified_inputs", inputs)):
        (out / f"{filename}.json").write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    plot_margins(predictions, out)
    pruned = summary[summary["scope"] == "pruned"]
    print(pruned.to_string(index=False))
