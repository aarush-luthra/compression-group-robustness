"""Step 2: Group-DRO teacher trainer (Sagawa et al., 2020) on Waterbirds.

Uses a group-balanced WeightedRandomSampler + online Group-DRO loss with
group-size adjustment C / sqrt(n_k). Supports either a single (wd, C) run or
the 6-config hyperparameter grid (wd in {0.1, 0.3, 1.0} x C in {0, 1}) on seed 0.

Usage:
    # Run 6-config grid on seed 0, then train seeds 1 and 2 with the winner
    python -m src.train_gdro --data_root /path/to/waterbirds --grid

    # Or run a specific config on one seed
    python -m src.train_gdro --data_root /path/to/waterbirds --seed 0 --wd 0.3 --C 1.0
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from .data import Waterbirds, get_loaders
from .evaluate import evaluate_and_log, predict
from .metrics import summarize
from .splits import get_or_create_val_split
from .train_erm import build_resnet18, set_seed


def build_balanced_train_loader(root, batch_size=64, num_workers=2, seed=0, train_ds=None):
    """Build a group-balanced train DataLoader using WeightedRandomSampler.
    Pass `train_ds` to reuse an existing (e.g. RAM-cached) training dataset."""
    if train_ds is None:
        train_ds = Waterbirds(root, "train")
    counts = np.bincount(train_ds.group, minlength=4)
    weights = 1.0 / counts[train_ds.group]
    g = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True, generator=g)
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, counts


def gdro_step(model, x, y, g, q, eta, C, counts, opt):
    """Perform one Group-DRO optimization step and return updated group weights q."""
    losses = F.cross_entropy(model(x), y, reduction="none")
    gl = torch.zeros(4, device=x.device)
    present = torch.zeros(4, dtype=torch.bool, device=x.device)
    for k in range(4):
        m = g == k
        if m.any():
            adj = (C / (counts[k] ** 0.5)) if C > 0 else 0.0
            gl[k] = losses[m].mean() + adj
            present[k] = True
    q = q * torch.exp(eta * gl.detach() * present)
    q = q / q.sum()
    loss = (q * gl).sum()
    opt.zero_grad()
    loss.backward()
    opt.step()
    return q


def train_one(data_root, seed, wd, C, epochs=30, lr=1e-3, eta=0.01,
              batch_size=64, num_workers=2, out_dir="checkpoints",
              val_split_path="results/val_split.json", save_ckpt=True):
    """Train one Group-DRO ResNet-18 run, returning (best_val_a_wga, ckpt_path)."""
    set_seed(seed)
    dev = ("cuda" if torch.cuda.is_available()
           else "mps" if torch.backends.mps.is_available() else "cpu")

    train_loader, counts = build_balanced_train_loader(
        data_root, batch_size=batch_size, num_workers=num_workers, seed=seed
    )
    val_ds = Waterbirds(data_root, "val")
    va_idx, _ = get_or_create_val_split(val_ds.group, path=val_split_path)
    val_a_loader = DataLoader(Subset(val_ds, va_idx), batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=torch.cuda.is_available())

    model = build_resnet18(pretrained=True).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    q = torch.ones(4, device=dev) / 4.0

    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, f"gdro_seed{seed}.pt")
    best_wga = -1.0
    best_state = None

    for ep in range(epochs):
        model.train()
        for x, y, g in train_loader:
            x, y, g = x.to(dev), y.to(dev), g.to(dev)
            q = gdro_step(model, x, y, g, q, eta, C, counts, opt)
        sched.step()
        v = summarize(*predict(model, val_a_loader, dev))
        print(f"  [wd={wd} C={C}] ep {ep:02d} val_a overall={v['overall']:.4f} wga={v['wga']:.4f}")
        if v["wga"] > best_wga:
            best_wga = v["wga"]
            best_state = {k: val.cpu().clone() for k, val in model.state_dict().items()}
            if save_ckpt:
                torch.save(best_state, ckpt)

    return best_wga, ckpt, best_state


def evaluate_gdro_ckpt(data_root, ckpt_path, seed, results_csv, batch_size=64, num_workers=2):
    """Evaluate a saved Group-DRO checkpoint on val_a and test."""
    dev = ("cuda" if torch.cuda.is_available()
           else "mps" if torch.backends.mps.is_available() else "cpu")
    loaders = get_loaders(data_root, batch_size, num_workers, seed=seed)
    model = build_resnet18(pretrained=False).to(dev)
    model.load_state_dict(torch.load(ckpt_path, map_location=dev, weights_only=True))
    evaluate_and_log(model, loaders["val_a"], "gdro", seed, "val_a", results_csv,
                     device=dev, lat_device="cpu", method="gdro",
                     compression="none", sparsity=0.0, recovery="none")
    row = evaluate_and_log(model, loaders["test"], "gdro", seed, "test", results_csv,
                           device=dev, lat_device="cpu", method="gdro",
                           compression="none", sparsity=0.0, recovery="none")
    print(f"GDRO seed {seed} TEST: overall={row['overall']:.4f} wga={row['wga']:.4f} "
          f"CI=[{row['wga_ci_low']:.4f}, {row['wga_ci_high']:.4f}]")
    return row


def main():
    ap = argparse.ArgumentParser(description="Step 2: Group-DRO teacher training")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.3)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--eta", type=float, default=0.01)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir", default="checkpoints")
    ap.add_argument("--results_csv", default="results/results.csv")
    ap.add_argument("--grid", action="store_true",
                    help="Run 6-config grid on seed 0, pick best by val_a WGA, then run seeds 1 & 2")
    a = ap.parse_args()

    if a.grid:
        best_wga, best_cfg, best_state = -1.0, None, None
        for wd in [0.1, 0.3, 1.0]:
            for C in [0.0, 1.0]:
                print(f"\n=== Grid search seed 0: wd={wd}, C={C} ===")
                wga, ckpt0, state = train_one(
                    a.data_root, seed=0, wd=wd, C=C, epochs=a.epochs, lr=a.lr,
                    eta=a.eta, batch_size=a.batch_size, num_workers=a.num_workers,
                    out_dir=a.out_dir, save_ckpt=False,
                )
                if wga > best_wga:
                    best_wga, best_cfg, best_state = wga, (wd, C), state
        os.makedirs(a.out_dir, exist_ok=True)
        ckpt0 = os.path.join(a.out_dir, "gdro_seed0.pt")
        torch.save(best_state, ckpt0)
        print(f"\nBest grid config on seed 0: wd={best_cfg[0]}, C={best_cfg[1]} (val_a WGA={best_wga:.4f})")
        evaluate_gdro_ckpt(a.data_root, ckpt0, seed=0, results_csv=a.results_csv,
                           batch_size=a.batch_size, num_workers=a.num_workers)
        for s in [1, 2]:
            print(f"\n=== Training GDRO seed {s} with wd={best_cfg[0]}, C={best_cfg[1]} ===")
            _, ckpt, _ = train_one(
                a.data_root, seed=s, wd=best_cfg[0], C=best_cfg[1],
                epochs=a.epochs, lr=a.lr, eta=a.eta,
                batch_size=a.batch_size, num_workers=a.num_workers,
                out_dir=a.out_dir, save_ckpt=True,
            )
            evaluate_gdro_ckpt(a.data_root, ckpt, seed=s, results_csv=a.results_csv,
                               batch_size=a.batch_size, num_workers=a.num_workers)
    else:
        seeds = a.seeds if a.seeds is not None else [a.seed]
        for s in seeds:
            _, ckpt, _ = train_one(
                a.data_root, seed=s, wd=a.wd, C=a.C, epochs=a.epochs, lr=a.lr,
                eta=a.eta, batch_size=a.batch_size, num_workers=a.num_workers,
                out_dir=a.out_dir, save_ckpt=True,
            )
            evaluate_gdro_ckpt(a.data_root, ckpt, seed=s, results_csv=a.results_csv,
                               batch_size=a.batch_size, num_workers=a.num_workers)


if __name__ == "__main__":
    main()
