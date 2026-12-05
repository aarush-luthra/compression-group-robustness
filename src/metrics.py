"""Pure-numpy group metrics (no torch dependency, easy to unit test)."""
import numpy as np

N_GROUPS = 4
# group = 2*y + place ; y: 0 landbird, 1 waterbird ; place: 0 land, 1 water
GROUP_NAMES = ["land_on_land", "land_on_water", "water_on_land", "water_on_water"]


def make_group(y, place):
    return 2 * np.asarray(y) + np.asarray(place)


def group_accuracies(preds, labels, groups, n_groups=N_GROUPS):
    """Per-group accuracy (each group averaged on its own, NOT pooled)."""
    preds, labels, groups = map(np.asarray, (preds, labels, groups))
    correct = preds == labels
    accs = np.full(n_groups, np.nan)
    for g in range(n_groups):
        m = groups == g
        if m.any():
            accs[g] = correct[m].mean()
    return accs


def summarize(preds, labels, groups):
    """Overall accuracy, 4 group accuracies, worst-group accuracy."""
    accs = group_accuracies(preds, labels, groups)
    out = {"overall": float((np.asarray(preds) == np.asarray(labels)).mean())}
    for g, a in enumerate(accs):
        out[f"g{g}"] = float(a)
    out["wga"] = float(np.nanmin(accs))
    return out


def boot_wga(preds, labels, groups, n=1000, seed=0):
    """Bootstrap 95% confidence interval [low, high] on worst-group accuracy."""
    preds, labels, groups = map(np.asarray, (preds, labels, groups))
    rng = np.random.default_rng(seed)
    m = len(labels)
    out = []
    for _ in range(n):
        idx = rng.integers(0, m, m)
        out.append(float(np.nanmin(group_accuracies(preds[idx], labels[idx], groups[idx]))))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def best_bias(logits, labels, groups, low=-4.0, high=4.0, steps=81):
    """Find scalar logit bias `b` on class 1 maximizing worst-group accuracy."""
    logits, labels, groups = map(np.asarray, (logits, labels, groups))
    diffs = logits[:, 0] - logits[:, 1]
    lo = min(float(low), float(np.min(diffs)) - 0.5)
    hi = max(float(high), float(np.max(diffs)) + 0.5)
    n_steps = max(int(steps), min(2001, int(np.ceil((hi - lo) * 20)) + 1))

    best_key = (-1.0, -1.0)
    best_bs = []
    for b in np.linspace(lo, hi, n_steps):
        preds = (logits[:, 1] + b > logits[:, 0]).astype(int)
        wga = float(np.nanmin(group_accuracies(preds, labels, groups)))
        overall = float((preds == labels).mean())
        key = (round(wga, 12), round(overall, 12))
        if key > best_key:
            best_key = key
            best_bs = [float(b)]
        elif key == best_key:
            best_bs.append(float(b))
    return float(np.median(best_bs))
