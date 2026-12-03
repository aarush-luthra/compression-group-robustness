"""Phase 2B & Steps 3-4: Unstructured + Structured Pruning & Recovery.

Supports both ERM and Group-DRO backbones (`--method erm|gdro`):
  1. Unstructured pruning (magnitude `l1` or `random` control) at p20..p80.
  2. Structured channel pruning (`torch_pruning.pruner.MagnitudePruner`) at
     p20/p40/p60 with recovery options:
       - `none`:    one-shot (no recovery)
       - `bn`:      BatchNorm running-stat recalibration (no labels)
       - `ft_ce`:   5-epoch fine-tuning with plain CrossEntropy
       - `ft_gb`:   5-epoch fine-tuning with group-balanced sampler + CE
       - `ft_gdro`: 5-epoch fine-tuning with group-balanced sampler + GDRO loss

Usage:
    python -m src.prune --data_root /path/to/waterbirds --method gdro --mode unstructured
    python -m src.prune --data_root /path/to/waterbirds --method erm --mode structured --recovery bn ft_ce ft_gb ft_gdro
"""
import argparse
import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as torch_prune
import torchvision

from .data import get_loaders
from .evaluate import evaluate_and_log, predict
from .metrics import summarize
from .train_gdro import build_balanced_train_loader, gdro_step


def build_resnet18_fp32(ckpt_path: str, device: str = "cpu"):
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    m.load_state_dict(state)
    m.to(device).eval()
    return m


def apply_unstructured_pruning(model: nn.Module, sparsity: float,
                               method: str = "l1") -> nn.Module:
    """Remove weights globally across all Conv2d + Linear layers."""
    model = copy.deepcopy(model)
    params = [(m, "weight") for m in model.modules()
              if isinstance(m, (nn.Conv2d, nn.Linear))]
    pruner = (torch_prune.L1Unstructured if method == "l1"
              else torch_prune.RandomUnstructured)
    torch_prune.global_unstructured(params, pruning_method=pruner, amount=sparsity)
    for m, name in params:
        torch_prune.remove(m, name)
    return model


def apply_structured_pruning(model: nn.Module, sparsity: float,
                             example_input: torch.Tensor) -> nn.Module:
    """Remove the least-important output channels from Conv2d layers using
    `torch_pruning.pruner.MagnitudePruner` (L1 norm, one-shot).
    """
    try:
        import torch_pruning as tp
    except ImportError:
        print("  [warn] torch_pruning not installed – skipping structured pruning.")
        return None

    m = copy.deepcopy(model).cpu().eval()
    ex = example_input.cpu()

    imp = tp.importance.MagnitudeImportance(p=1)
    pruner = tp.pruner.MagnitudePruner(
        m,
        example_inputs=ex,
        importance=imp,
        pruning_ratio=sparsity,
        ignored_layers=[m.fc],
        iterative_steps=1,
    )
    pruner.step()
    n_params = sum(p.numel() for p in m.parameters())
    with torch.no_grad():
        out_shape = tuple(m(ex).shape)
    print(f"    [sanity] params={n_params:,}  out_shape={out_shape}")
    return m.eval()


def bn_recal(model: nn.Module, loader, device: str):
    """Recalibrate BatchNorm running mean/var using cumulative moving average."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    model.to(device).train()
    with torch.no_grad():
        for x, *_ in loader:
            model(x.to(device))
    model.eval()
    return model


def finetune_pruned(model: nn.Module, data_root: str, loaders: dict,
                    objective: str, device: str, epochs: int = 5,
                    lr: float = 1e-4, eta: float = 0.01, C: float = 1.0,
                    seed: int = 0):
    """Fine-tune a structured-pruned model for `epochs` selecting by val_a WGA."""
    model = copy.deepcopy(model).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    if objective in ("ft_gb", "ft_gdro"):
        train_loader, counts = build_balanced_train_loader(
            data_root, batch_size=loaders["train"].batch_size,
            num_workers=loaders["train"].num_workers, seed=seed,
        )
        q = torch.ones(4, device=device) / 4.0
    else:
        train_loader, counts, q = loaders["train"], None, None

    best_wga, best_state = -1.0, copy.deepcopy(model.state_dict())
    for ep in range(epochs):
        model.train()
        for x, y, g in train_loader:
            x, y, g = x.to(device), y.to(device), g.to(device)
            if objective == "ft_gdro":
                q = gdro_step(model, x, y, g, q, eta, C, counts, opt)
            else:
                opt.zero_grad()
                loss_fn(model(x), y).backward()
                opt.step()
        v = summarize(*predict(model, loaders["val_a"], device))
        print(f"      [{objective}] ep {ep:02d} val_a overall={v['overall']:.4f} wga={v['wga']:.4f}")
        if v["wga"] > best_wga:
            best_wga = v["wga"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model.eval()


SPARSITIES = [0.2, 0.4, 0.6, 0.8]
STRUCT_SPARSITIES = [0.2, 0.4, 0.6]


def _log_val_and_test(model, loaders, name, method, comp, sp, rec, seed, csv_path, dev):
    preds_va, _, _ = predict(model, loaders["val_a"], dev)
    hist = np.bincount(preds_va, minlength=2).tolist()
    print(f"    [sanity] val_a class histogram={hist}")
    evaluate_and_log(model, loaders["val_a"], name, seed, "val_a", csv_path,
                     device=dev, lat_device="cpu", method=method,
                     compression=comp, sparsity=sp, recovery=rec)
    row = evaluate_and_log(model, loaders["test"], name, seed, "test", csv_path,
                           device=dev, lat_device="cpu", method=method,
                           compression=comp, sparsity=sp, recovery=rec)
    print(f"    TEST overall={row['overall']:.4f} wga={row['wga']:.4f} size={row['size_mb']:.2f}MB")


def main():
    ap = argparse.ArgumentParser(description="Pruning sweep & recovery")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--method", choices=["erm", "gdro"], default="erm")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sparsities", type=float, nargs="+", default=None)
    ap.add_argument("--mode", choices=["unstructured", "structured", "both"], default="both")
    ap.add_argument("--recovery", nargs="+",
                    default=["none", "bn", "ft_ce", "ft_gb", "ft_gdro"],
                    choices=["none", "bn", "ft_ce", "ft_gb", "ft_gdro"])
    ap.add_argument("--ft_epochs", type=int, default=5)
    ap.add_argument("--ft_lr", type=float, default=1e-4)
    ap.add_argument("--results_csv", default="results/results.csv")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    loaders = get_loaders(a.data_root, a.batch_size, a.num_workers, seed=0)
    example_input = torch.randn(1, 3, 224, 224)

    for seed in a.seeds:
        ckpt = os.path.join(a.ckpt_dir, f"{a.method}_seed{seed}.pt")
        if not os.path.exists(ckpt):
            print(f"[skip] {ckpt} not found")
            continue

        model_fp32 = build_resnet18_fp32(ckpt, device=dev)

        if a.mode in ("unstructured", "both"):
            sps = a.sparsities or SPARSITIES
            print(f"\n===== {a.method} seed {seed} – Unstructured pruning =====")
            for sp in sps:
                name = f"{a.method}_unstructured_p{int(sp * 100)}"
                pruned = apply_unstructured_pruning(model_fp32, sp, method="l1").to(dev).eval()
                _log_val_and_test(pruned, loaders, name, a.method,
                                  "unstructured", sp, "none", seed, a.results_csv, dev)

        if a.mode in ("structured", "both"):
            sps = a.sparsities or STRUCT_SPARSITIES
            print(f"\n===== {a.method} seed {seed} – Structured pruning =====")
            model_cpu = model_fp32.cpu()
            for sp in sps:
                base = apply_structured_pruning(model_cpu, sp, example_input)
                if base is None:
                    continue
                for rec in a.recovery:
                    name = f"{a.method}_structured_p{int(sp * 100)}_{rec}"
                    print(f"  sparsity={sp:.0%}  recovery={rec}  ({name})")
                    if rec == "none":
                        m = base.to(dev)
                    elif rec == "bn":
                        m = bn_recal(copy.deepcopy(base), loaders["train"], dev)
                    else:
                        m = finetune_pruned(base, a.data_root, loaders, rec, dev,
                                            epochs=a.ft_epochs, lr=a.ft_lr, seed=seed)
                    _log_val_and_test(m, loaders, name, a.method,
                                      "structured", sp, rec, seed, a.results_csv, dev)


if __name__ == "__main__":
    main()
