"""Phase 1 / 3: ERM baseline. ImageNet-pretrained ResNet-18, cross-entropy,
checkpoint selected by validation worst-group accuracy (`val_a` by default for
parity with Group-DRO and DFR). Test is touched once, at the very end.

Usage:
    python -m src.train_erm --data_root /path/to/waterbirds --seed 0
    python -m src.train_erm --data_root /path/to/waterbirds --seeds 0 1 2 --eval_only
"""
import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torchvision

from .data import get_loaders, group_counts
from .evaluate import evaluate_and_log, predict
from .metrics import summarize


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def build_resnet18(pretrained=True):
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.resnet18(weights=w)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


def _default_device():
    return ("cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu")


def train_one(data_root, seed=0, epochs=30, lr=1e-3, wd=1e-4, batch_size=64,
              num_workers=2, out_dir="checkpoints", val_split="val_a",
              val_split_path="results/val_split.json", pretrained=True):
    """Train one ERM ResNet-18 seed, selecting best checkpoint by `val_split` WGA."""
    set_seed(seed)
    dev = _default_device()
    print("device:", dev)
    loaders = get_loaders(
        data_root, batch_size, num_workers, seed, val_split_path=val_split_path,
    )
    print("train group counts:", group_counts(loaders["train"].dataset))

    model = build_resnet18(pretrained=pretrained).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss()

    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, f"erm_seed{seed}.pt")
    best = -1.0
    for ep in range(epochs):
        model.train()
        for x, y, _ in loaders["train"]:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        sched.step()
        v = summarize(*predict(model, loaders[val_split], dev))
        print(f"ep {ep:02d} {val_split} overall={v['overall']:.4f} wga={v['wga']:.4f}")
        if v["wga"] > best:  # select on worst-group, NOT average accuracy
            best = v["wga"]
            torch.save({k: val.cpu().clone() for k, val in model.state_dict().items()}, ckpt)
    return best, ckpt


def evaluate_erm_ckpt(data_root, ckpt_path, seed, results_csv, batch_size=64,
                      num_workers=2, val_split="val_a",
                      val_split_path="results/val_split.json"):
    """Evaluate an ERM checkpoint on `val_split` and `test` via the shared harness."""
    dev = _default_device()
    loaders = get_loaders(
        data_root, batch_size, num_workers, seed=seed, val_split_path=val_split_path,
    )
    model = build_resnet18(pretrained=False).to(dev)
    model.load_state_dict(torch.load(ckpt_path, map_location=dev, weights_only=True))
    evaluate_and_log(model, loaders[val_split], "erm", seed, val_split, results_csv,
                     device=dev, lat_device="cpu", method="erm",
                     compression="none", sparsity=0.0, recovery="none")
    row = evaluate_and_log(model, loaders["test"], "erm", seed, "test", results_csv,
                           device=dev, lat_device="cpu", method="erm",
                           compression="none", sparsity=0.0, recovery="none")
    print(f"ERM seed {seed} TEST: overall={row['overall']:.4f} wga={row['wga']:.4f} "
          f"CI=[{row['wga_ci_low']:.4f}, {row['wga_ci_high']:.4f}]")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir", default="checkpoints")
    ap.add_argument("--results_csv", default="results/results.csv")
    ap.add_argument("--val_split", choices=["val_a", "val"], default="val_a")
    ap.add_argument("--eval_only", action="store_true")
    a = ap.parse_args()

    seeds = a.seeds if a.seeds is not None else [a.seed]
    for s in seeds:
        ckpt = os.path.join(a.out_dir, f"erm_seed{s}.pt")
        if not a.eval_only:
            _, ckpt = train_one(
                a.data_root, seed=s, epochs=a.epochs, lr=a.lr, wd=a.wd,
                batch_size=a.batch_size, num_workers=a.num_workers,
                out_dir=a.out_dir, val_split=a.val_split,
            )
        evaluate_erm_ckpt(
            a.data_root, ckpt, seed=s, results_csv=a.results_csv,
            batch_size=a.batch_size, num_workers=a.num_workers, val_split=a.val_split,
        )


if __name__ == "__main__":
    main()
