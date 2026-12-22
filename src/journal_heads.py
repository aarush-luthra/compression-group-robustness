"""Fit development classifiers on cached features without using scoring images."""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .journal_pilot import balanced_indices, fit_affine_probe
from .metrics import summarize
from .train_gdro import gdro_step


C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
REFIT_COUNTS = (1, 5, 20)
GDRO_GRID = ((0.01, 1e-4), (0.01, 1e-2), (0.05, 1e-4), (0.05, 1e-2))
ALPHAS = np.linspace(0, 1, 11)


@dataclass(frozen=True)
class AffineHead:
    weight: np.ndarray
    bias: float

    def __call__(self, features):
        return features @ self.weight + self.bias

    def interpolate(self, other, alpha):
        return AffineHead((1 - alpha) * self.weight + alpha * other.weight,
                          (1 - alpha) * self.bias + alpha * other.bias)


def head_score(head, data):
    features, labels, groups = data
    return summarize((head(features) > 0).astype(int), labels, groups)["wga"]


def subsample_rows(groups, seed, count):
    rng = np.random.default_rng(seed)
    n = np.bincount(groups, minlength=4).min()
    return [balanced_indices(groups, n, int(draw)) for draw in rng.integers(0, 2**32, size=count)]


def logistic_ensemble(data, penalty, strength, subsets, counts):
    """Standardize in the fitting fold and average coefficients in raw coordinates."""
    features, labels, _ = data
    scaler = StandardScaler().fit(features)
    features_scaled = scaler.transform(features)
    weights, biases = [], []
    for i, idx in enumerate(subsets[:max(counts)]):
        model = LogisticRegression(C=strength, penalty=penalty, solver="liblinear",
                                   max_iter=2000, random_state=i)
        model.fit(features_scaled[idx], labels[idx])
        weight = model.coef_[0] / scaler.scale_
        weights.append(weight)
        biases.append(model.intercept_[0] - weight @ scaler.mean_)
    return {n: AffineHead(np.mean(weights[:n], axis=0), float(np.mean(biases[:n]))) for n in counts}


def group_dro_head(data, learning_rate, weight_decay):
    features, labels, groups = data
    scaler = StandardScaler().fit(features)
    x = torch.from_numpy(scaler.transform(features)).float()
    y, g = torch.from_numpy(labels).long(), torch.from_numpy(groups).long()
    head = torch.nn.Linear(x.shape[1], 2)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    opt = torch.optim.SGD(head.parameters(), lr=learning_rate, weight_decay=weight_decay)
    q = torch.full((4,), 0.25)
    for _ in range(160):
        q = gdro_step(head, x, y, g, q, 0.05, 0.0, None, opt)
    weight = (head.weight[1] - head.weight[0]).detach().numpy() / scaler.scale_
    bias = (head.bias[1] - head.bias[0]).item() - weight @ scaler.mean_
    return AffineHead(weight, float(bias))


def fit_heads(data, native, seed):
    """Return frozen candidates, inner-fold scores, and deterministic split metadata."""
    features, labels, groups = data
    split = StratifiedKFold(n_splits=3, shuffle=True, random_state=123)
    folds = [(train, check) for train, check in split.split(features, groups)]
    settings = [(penalty, strength, n) for penalty in ("l1", "l2")
                for strength in C_GRID for n in REFIT_COUNTS]
    scores = {key: [] for key in settings}
    gdro_scores = {key: [] for key in GDRO_GRID}
    inner_models, inner_checks = [], []
    for fold, (train, check) in enumerate(folds):
        training = tuple(array[train] for array in data)
        checking = tuple(array[check] for array in data)
        draws = subsample_rows(groups[train], seed * 100 + fold, max(REFIT_COUNTS))
        models = {}
        for penalty in ("l1", "l2"):
            for strength in C_GRID:
                ensemble = logistic_ensemble(training, penalty, strength, draws, REFIT_COUNTS)
                for n, head in ensemble.items():
                    key = penalty, strength, n
                    scores[key].append(head_score(head, checking))
                    if penalty == "l1" and n == 20:
                        models[key] = head
        inner_models.append(models)
        inner_checks.append(checking)
        for key in GDRO_GRID:
            gdro_scores[key].append(head_score(group_dro_head(training, *key), checking))

    subsample = balanced_indices(groups, len(groups), seed)
    weight, bias = fit_affine_probe(features[subsample], labels[subsample])
    heads = {"native": native, "dfr_fixed_c": AffineHead(weight.numpy(), bias)}
    tuning = []
    chosen = {}
    final_draws = subsample_rows(groups, seed * 100 + 99, max(REFIT_COUNTS))
    for penalty in ("l1", "l2"):
        for n in REFIT_COUNTS:
            best = max(((penalty, strength, n) for strength in C_GRID),
                       key=lambda key: np.mean(scores[key]))
            name = f"dfr_{penalty}_{n}"
            chosen[name] = best
            heads[name] = logistic_ensemble(data, best[0], best[1], final_draws, [n])[n]
    # Keep the 20-refit regularization fixed in this sensitivity comparison.
    primary_key = chosen["dfr_l1_20"]
    for n, head in logistic_ensemble(data, "l1", primary_key[1], final_draws, [1, 5]).items():
        heads[f"dfr_l1_{n}_common_c"] = head
    for key, fold_scores in scores.items():
        penalty, strength, n = key
        tuning.append(dict(family="dfr", penalty=penalty, C=strength, refits=n,
                           inner_wga=float(np.mean(fold_scores)), selected=key in chosen.values()))

    gdro_best = max(GDRO_GRID, key=lambda key: np.mean(gdro_scores[key]))
    heads["last_layer_gdro"] = group_dro_head(data, *gdro_best)
    for key, fold_scores in gdro_scores.items():
        tuning.append(dict(family="last_layer_gdro", learning_rate=key[0], weight_decay=key[1],
                           inner_wga=float(np.mean(fold_scores)), selected=key == gdro_best))

    # Both settings use fitting data only. Interpolation scores each fold with
    # a head fit on that fold's training rows, with both heads in raw units.
    offsets = np.linspace(-4, 4, 81)
    best_offset = max(offsets, key=lambda offset: np.mean([
        head_score(AffineHead(native.weight, native.bias + offset), check) for check in inner_checks]))
    heads["intercept_only"] = AffineHead(native.weight, native.bias + float(best_offset))
    # Match the heads' score scale on each fitting fold before interpolation.
    def scale_match(head, x):
        ratio = max(float(np.std(native(x))), 1e-12) / max(float(np.std(head(x))), 1e-12)
        return AffineHead(head.weight * ratio, head.bias * ratio)

    scaled = [scale_match(models[primary_key], features[train])
              for models, (train, _) in zip(inner_models, folds)]
    best_alpha = max(ALPHAS, key=lambda alpha: np.mean([
        head_score(native.interpolate(head, alpha), check) for head, check in zip(scaled, inner_checks)]))
    heads["interpolation"] = native.interpolate(scale_match(heads["dfr_l1_20"], features), best_alpha)
    meta = {
        "tuning": tuning, "intercept_offset": float(best_offset), "interpolation_alpha": float(best_alpha),
        "inner_folds": [{"fit": train.tolist(), "check": check.tolist()} for train, check in folds],
        "balanced_final_draws": final_draws, "fixed_c_draw": subsample,
    }
    return heads, meta
