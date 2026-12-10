"""Step 6: Deep Feature Reweighting (DFR) on compressed backbones.

Extracts 512-d backbone features once, fits StandardScaler + LogisticRegression
on a group-balanced subset of `val_b`, selects regularization C on `val_a`,
and evaluates on `test`. Averages over 10 subsampling seeds (plus optional
val_a/val_b swap). Size and latency are unchanged from the base backbone.

Usage:
    python -m src.dfr --data_root /path/to/waterbirds --method erm --comp none
    python -m src.dfr --data_root /path/to/waterbirds --method erm --comp unstructured --sparsity 0.6
    python -m src.dfr --data_root /path/to/waterbirds --method erm --comp int8_balanced
"""
import argparse
import copy
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import Waterbirds, get_loaders
from .evaluate import get_device, latency_ms, log_row, model_size_mb, predict_logits
from .metrics import group_accuracies
from .prune import apply_unstructured_pruning, build_resnet18_fp32, load_structured_ckpt


def extract_backbone_features(model, loaders, device):
    """Replace fc with Identity and return dict of (features, labels, groups)."""
    backbone = copy.deepcopy(model).to(device).eval()
    backbone.fc = nn.Identity()
    return {
        split: predict_logits(backbone, loaders[split], device)
        for split in ("val_a", "val_b", "test")
    }


def _fit_dfr_head(feat_train, y_train, g_train, feat_sel, y_sel, g_sel, seed):
    n = int(min(np.bincount(g_train, minlength=4)))
    rng = np.random.default_rng(seed)
    idx = np.concatenate([
        rng.choice(np.where(g_train == k)[0], n, replace=False)
        for k in range(4)
    ])
    sc = StandardScaler().fit(feat_train[idx])
    X_tr, y_tr = sc.transform(feat_train[idx]), y_train[idx]
    X_sel = sc.transform(feat_sel)
    best = (-1.0, None, None)
    for C in [0.01, 0.03, 0.1, 0.3, 1.0]:
        clf = LogisticRegression(C=C, max_iter=2000).fit(X_tr, y_tr)
        p_sel = clf.predict(X_sel)
        wga = float(np.nanmin(group_accuracies(p_sel, y_sel, g_sel)))
        if wga > best[0]:
            best = (wga, C, clf)
    return (*best, sc)


def fit_dfr_once(feat_train, y_train, g_train, feat_sel, y_sel, g_sel,
                 feat_test, seed=0):
    """Return validation WGA, selected C, and test probabilities for one head."""
    wga, C, clf, sc = _fit_dfr_head(
        feat_train, y_train, g_train, feat_sel, y_sel, g_sel, seed,
    )
    return wga, C, clf.predict_proba(sc.transform(feat_test))


def fit_dfr_heads(val_a, val_b, n_sub_seeds=10, swap=True):
    """Fit the DFR ensemble using the two validation halves."""
    folds = [(val_b, val_a), (val_a, val_b)] if swap else [(val_b, val_a)]
    heads, sel_wgas = [], []
    for seed in range(n_sub_seeds):
        for train, select in folds:
            wga, _, clf, sc = _fit_dfr_head(*train, *select, seed)
            sel_wgas.append(wga)
            heads.append((sc, clf))
    return float(np.mean(sel_wgas)), heads


def dfr_probabilities(heads, features):
    """Average binary class probabilities over the fitted DFR heads."""
    return np.mean([clf.predict_proba(sc.transform(features)) for sc, clf in heads], axis=0)


def run_dfr_eval(feats, n_sub_seeds=10, swap=True):
    """Average DFR test probabilities over 10 subsampling seeds (and optional val swap)."""
    fte, yte, gte = feats["test"]
    sel_wga, heads = fit_dfr_heads(feats["val_a"], feats["val_b"], n_sub_seeds, swap)
    preds_te = dfr_probabilities(heads, fte).argmax(axis=1)
    return sel_wga, preds_te, yte, gte


def _load_backbone_for_comp(ckpt_dir, method, comp, sparsity, seed, structured_name, dev):
    if comp in ("structured", "structured_int8_random", "structured_int8_balanced"):
        if not structured_name:
            raise ValueError(f"--structured_name is required for --comp {comp}")
        ckpt = os.path.join(ckpt_dir, "structured", f"{structured_name}_seed{seed}.pt")
        if not os.path.exists(ckpt):
            return None, None
        m = load_structured_ckpt(ckpt, device=dev)
        return m, structured_name
    ckpt = os.path.join(ckpt_dir, f"{method}_seed{seed}.pt")
    if not os.path.exists(ckpt):
        return None, None
    return build_resnet18_fp32(ckpt, device=dev), None


def run_dfr_cli(data_root, ckpt_dir="checkpoints", method="erm", comp="none",
                sparsity=0.0, seeds=(0, 1, 2), n_sub_seeds=10, swap=True,
                results_csv="results/results.csv", batch_size=64, num_workers=2,
                structured_name=None, n_calib=200,
                val_split_path="results/val_split.json"):
    """Run DFR evaluation across seeds for uncompressed, pruned, or INT8 backbones."""
    dev = get_device()
    loaders = get_loaders(
        data_root, batch_size, num_workers, seed=0, val_split_path=val_split_path,
    )

    for seed in seeds:
        model_fp32, base_label = _load_backbone_for_comp(
            ckpt_dir, method, comp, sparsity, seed, structured_name, dev,
        )
        if model_fp32 is None:
            print(f"[skip] checkpoint missing for {method} seed {seed}")
            continue

        if comp in ("int8_random", "int8_balanced", "structured_int8_random", "structured_int8_balanced"):
            from .quantize_ort import extract_ort_backbone_features, sample_calib_images
            train_ds = Waterbirds(data_root, "train")
            calib_mode = "random" if comp.endswith("random") else "balanced"
            calib_X = sample_calib_images(train_ds, mode=calib_mode, n_total=n_calib, seed=seed)
            feats, size_mb, lat = extract_ort_backbone_features(model_fp32, loaders, calib_X)
            name = (f"{base_label}_int8_{calib_mode}_dfr"
                    if comp.startswith("structured_") else f"{method}_{comp}_dfr")
        else:
            m = (apply_unstructured_pruning(model_fp32, sparsity, method="l1")
                 if comp == "unstructured" else model_fp32)
            m.to(dev).eval()
            size_mb = model_size_mb(m)
            cpu_m = m if dev == "cpu" else m.cpu()
            lat = latency_ms(cpu_m, "cpu")
            if dev != "cpu":
                m.to(dev)
            feats = extract_backbone_features(m, loaders, dev)
            if comp == "structured":
                name = f"{base_label}_dfr"
            else:
                suffix = f"_p{int(sparsity * 100)}" if comp == "unstructured" else ""
                name = f"{method}_{comp}{suffix}_dfr"

        sel_wga, preds_te, y_te, g_te = run_dfr_eval(
            feats, n_sub_seeds=n_sub_seeds, swap=swap,
        )
        row = log_row(preds_te, y_te, g_te, name=name, seed=seed, split="test",
                      csv_path=results_csv, size_mb=size_mb, latency=lat,
                      method=method, compression=comp, sparsity=sparsity,
                      recovery="dfr", compute_ci=True)
        print(f"[{name} seed {seed}] val_sel_wga={sel_wga:.4f} "
              f"TEST overall={row['overall']:.4f} wga={row['wga']:.4f} "
              f"CI=[{row['wga_ci_low']:.4f}, {row['wga_ci_high']:.4f}]")


def main():
    ap = argparse.ArgumentParser(description="Step 6: DFR on compressed backbones")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--method", choices=["erm", "gdro"], default="erm")
    ap.add_argument("--comp",
                    choices=["none", "unstructured", "structured",
                             "int8_random", "int8_balanced",
                             "structured_int8_random", "structured_int8_balanced"],
                    default="none")
    ap.add_argument("--sparsity", type=float, default=0.0)
    ap.add_argument("--structured_name", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n_sub_seeds", type=int, default=10)
    ap.add_argument("--n_calib", type=int, default=200)
    ap.add_argument("--no_swap", action="store_true")
    ap.add_argument("--results_csv", default="results/results.csv")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--val_split_path", default="results/val_split.json")
    a = ap.parse_args()

    run_dfr_cli(
        data_root=a.data_root, ckpt_dir=a.ckpt_dir, method=a.method, comp=a.comp,
        sparsity=a.sparsity, seeds=a.seeds, n_sub_seeds=a.n_sub_seeds,
        swap=not a.no_swap, results_csv=a.results_csv, batch_size=a.batch_size,
        num_workers=a.num_workers, structured_name=a.structured_name, n_calib=a.n_calib,
        val_split_path=a.val_split_path,
    )


if __name__ == "__main__":
    main()
