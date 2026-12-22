"""Stratified 50/50 split of the Waterbirds validation set into val_a and val_b.

val_a is used for checkpoint/hyperparameter selection and reporting;
val_b is reserved exclusively for DFR (Deep Feature Reweighting) training.
A swap run can fit DFR on val_a and select on val_b to reduce split noise.

Usage:
    python -m src.splits --data_root /path/to/waterbirds --out results/val_split.json
"""
import argparse
import json
import os

import numpy as np
from sklearn.model_selection import train_test_split


def split_val(groups, seed=123):
    """Return sorted (val_a_indices, val_b_indices) stratified by group."""
    groups = np.asarray(groups)
    idx = np.arange(len(groups))
    a, b = train_test_split(idx, test_size=0.5, stratify=groups, random_state=seed)
    return sorted(map(int, a)), sorted(map(int, b))


def save_val_split(groups, path="results/val_split.json", seed=123):
    """Compute and persist the frozen val_a / val_b split to JSON."""
    a, b = split_val(groups, seed=seed)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "seed": seed,
        "n_val": int(len(groups)),
        "val_a": a,
        "val_b": b,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return a, b


def load_val_split(path="results/val_split.json"):
    """Load frozen (val_a, val_b) index lists from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["val_a"], data["val_b"]


def get_or_create_val_split(groups, path="results/val_split.json", seed=123, strict=False):
    """Load existing val_split.json if present and matching length, else create it."""
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("n_val") == len(groups):
            a, b = data["val_a"], data["val_b"]
            if a and b and sorted(a + b) == list(range(len(groups))):
                return a, b
            raise ValueError(f"Validation split does not partition the dataset: {path}")
    if strict:
        raise ValueError(f"Frozen validation split is missing or has the wrong dataset size: {path}")
    return save_val_split(groups, path=path, seed=seed)


def main():
    from .data import Waterbirds

    ap = argparse.ArgumentParser(description="Create frozen stratified val_a/val_b split")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="results/val_split.json")
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()

    val_ds = Waterbirds(a.data_root, "val")
    va, vb = save_val_split(val_ds.group, path=a.out, seed=a.seed)
    print(f"Saved val split to {a.out}: val_a={len(va)}, val_b={len(vb)}")


if __name__ == "__main__":
    main()
