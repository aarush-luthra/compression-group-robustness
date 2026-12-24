"""Group-DRO teacher trainer (Sagawa et al., 2020) on Waterbirds or CelebA.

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
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data import DATASETS, Waterbirds, get_loaders
from .evaluate import evaluate_and_log, predict
from .metrics import summarize
from .train_erm import ARCHITECTURES, build_model, run_directories, set_seed


def build_balanced_train_loader(root, batch_size=64, num_workers=2, seed=0, train_ds=None,
                                samples_per_epoch=None):
    """Build a group-balanced train DataLoader using WeightedRandomSampler.
    Pass `train_ds` to reuse an existing (e.g. RAM-cached) training dataset."""
    if train_ds is None:
        train_ds = Waterbirds(root, "train")
    counts = np.bincount(train_ds.group, minlength=4)
    weights = 1.0 / counts[train_ds.group]
    g = torch.Generator().manual_seed(seed)
    sample_count = len(weights) if samples_per_epoch is None else samples_per_epoch
    sampler = WeightedRandomSampler(weights, sample_count, replacement=True, generator=g)
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, counts


def gdro_step(model, x, y, g, q, eta, C, counts, opt, auxiliary_loss=None):
    """Perform one Group-DRO optimization step and return updated group weights q."""
    logits = model(x)
    losses = F.cross_entropy(logits, y, reduction="none")
    groups = q.numel()
    gl = torch.zeros(groups, device=x.device)
    present = torch.zeros(groups, dtype=torch.bool, device=x.device)
    for k in range(groups):
        m = g == k
        if m.any():
            adj = (C / (counts[k] ** 0.5)) if C > 0 else 0.0
            gl[k] = losses[m].mean() + adj
            present[k] = True
    q = q * torch.exp(eta * gl.detach() * present)
    q = q / q.sum()
    loss = (q * gl).sum()
    if auxiliary_loss is not None:
        loss = loss + auxiliary_loss(logits)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return q


def train_one(data_root, seed, wd, C, epochs=30, lr=1e-3, eta=0.01,
              batch_size=64, num_workers=2, out_dir="checkpoints",
              val_split_path=None, save_ckpt=True, dataset="waterbirds", augment=False,
              architecture="resnet18", samples_per_epoch=None, fixed_epochs=False):
    """Train one Group-DRO run, returning validation WGA, checkpoint path, and state."""
    set_seed(seed)
    dev = ("cuda" if torch.cuda.is_available()
           else "mps" if torch.backends.mps.is_available() else "cpu")

    loaders = get_loaders(data_root, batch_size, num_workers, seed,
                          val_split_path=val_split_path, dataset=dataset, augment=augment)
    train_loader, counts = build_balanced_train_loader(
        data_root, batch_size=batch_size, num_workers=num_workers, seed=seed,
        train_ds=loaders["train"].dataset, samples_per_epoch=samples_per_epoch,
    )
    val_a_loader = loaders["val_a"]

    model = build_model(architecture, pretrained=True).to(dev)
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
        if fixed_epochs:
            print(f"  [wd={wd} C={C}] completed epoch {ep + 1}/{epochs}", flush=True)
            continue
        v = summarize(*predict(model, val_a_loader, dev))
        print(f"  [wd={wd} C={C}] ep {ep:02d} val_a overall={v['overall']:.4f} wga={v['wga']:.4f}")
        if v["wga"] > best_wga:
            best_wga = v["wga"]
            best_state = {k: val.cpu().clone() for k, val in model.state_dict().items()}
            if save_ckpt:
                torch.save(best_state, ckpt)

    if fixed_epochs:
        best_wga = None
        best_state = {k: val.cpu().clone() for k, val in model.state_dict().items()}
        if save_ckpt:
            torch.save(best_state, ckpt)

    return best_wga, ckpt, best_state


def evaluate_gdro_ckpt(data_root, ckpt_path, seed, results_csv, batch_size=64, num_workers=2,
                       val_split_path=None, dataset="waterbirds", architecture="resnet18"):
    """Evaluate a saved Group-DRO checkpoint on val_a and test."""
    dev = ("cuda" if torch.cuda.is_available()
           else "mps" if torch.backends.mps.is_available() else "cpu")
    loaders = get_loaders(data_root, batch_size, num_workers, seed=seed,
                          val_split_path=val_split_path, dataset=dataset)
    model = build_model(architecture, pretrained=False).to(dev)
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
    ap.add_argument("--dataset", choices=DATASETS, default="waterbirds")
    ap.add_argument("--architecture", choices=ARCHITECTURES, default="resnet18")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--val_split_path")
    ap.add_argument("--train_only", action="store_true", help="leave test evaluation for a locked protocol")
    ap.add_argument("--fixed_epochs", action="store_true", help="save the final epoch without validation selection")
    ap.add_argument("--samples_per_epoch", type=int, help="fixed number of group-balanced draws per epoch")
    ap.add_argument("--require_cuda", action="store_true")
    ap.add_argument("--cpu_threads", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.3)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--eta", type=float, default=0.01)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir")
    ap.add_argument("--results_csv")
    ap.add_argument("--grid", action="store_true",
                    help="Run 6-config grid on seed 0, pick best by val_a WGA, then run seeds 1 & 2")
    a = ap.parse_args()
    if a.epochs < 1 or (a.samples_per_epoch is not None and a.samples_per_epoch < 1):
        ap.error("epochs and samples per epoch must be positive")
    if a.fixed_epochs and a.grid:
        ap.error("--fixed_epochs cannot be combined with a validation grid")
    if a.require_cuda and not torch.cuda.is_available():
        ap.error("CUDA GPU required")
    if a.cpu_threads is not None:
        if a.cpu_threads < 1:
            ap.error("CPU threads must be positive")
        torch.set_num_threads(a.cpu_threads)
    if a.require_cuda:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    out_dir, results_csv = run_directories(a.dataset, a.architecture, a.out_dir, a.results_csv)
    opts = dict(epochs=a.epochs, lr=a.lr, eta=a.eta, batch_size=a.batch_size,
                num_workers=a.num_workers, out_dir=out_dir, dataset=a.dataset,
                augment=a.augment, val_split_path=a.val_split_path, architecture=a.architecture,
                samples_per_epoch=a.samples_per_epoch, fixed_epochs=a.fixed_epochs)

    def evaluate_if_requested(path, seed):
        if not a.train_only:
            evaluate_gdro_ckpt(a.data_root, path, seed, results_csv, a.batch_size, a.num_workers,
                               val_split_path=a.val_split_path, dataset=a.dataset, architecture=a.architecture)

    wd, C = a.wd, a.C
    seeds = a.seeds if a.seeds is not None else [a.seed]
    if a.grid:
        best_wga = -1.0
        for candidate_wd in (0.1, 0.3, 1.0):
            for candidate_C in (0.0, 1.0):
                print(f"Grid seed 0: wd={candidate_wd}, C={candidate_C}")
                wga, ckpt, state = train_one(a.data_root, 0, candidate_wd, candidate_C,
                                             save_ckpt=False, **opts)
                if wga > best_wga:
                    best_wga, best_state = wga, state
                    wd, C = candidate_wd, candidate_C
        torch.save(best_state, ckpt)
        print(f"Best grid config: wd={wd}, C={C}, val_a WGA={best_wga:.4f}")
        evaluate_if_requested(ckpt, 0)
        seeds = [1, 2]

    for seed in seeds:
        _, ckpt, _ = train_one(a.data_root, seed, wd, C, **opts)
        evaluate_if_requested(ckpt, seed)


if __name__ == "__main__":
    main()
