"""Phase 2B & Steps 3-4: Unstructured + Structured Pruning & Recovery.

Supports both ERM and Group-DRO backbones (`--method erm|gdro`):
  1. Unstructured pruning (magnitude `l1` or `random` control) at p20..p80,
     optionally with the same recovery options as structured pruning
     (`--unstructured_recovery`; masks stay fixed while fine-tuning).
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
    python -m src.prune --data_root /path/to/waterbirds --method erm --mode unstructured --unstructured_recovery none bn ft_ce ft_gb ft_gdro --cache
"""
import argparse
import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as torch_prune
import torchvision

from .data import get_loaders
from .evaluate import evaluate_and_log, get_device, predict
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
                               method: str = "l1", keep_masks: bool = False) -> nn.Module:
    """Remove weights globally across all Conv2d + Linear layers.

    keep_masks=True leaves torch.nn.utils.prune hooks attached so the model can be
    fine-tuned with pruned weights held at zero; call `make_permanent` afterwards."""
    model = copy.deepcopy(model)
    params = [(m, "weight") for m in model.modules()
              if isinstance(m, (nn.Conv2d, nn.Linear))]
    pruner = (torch_prune.L1Unstructured if method == "l1"
              else torch_prune.RandomUnstructured)
    torch_prune.global_unstructured(params, pruning_method=pruner, amount=sparsity)
    if keep_masks:
        return refresh_masked_weights(model)
    for m, name in params:
        torch_prune.remove(m, name)
    return model


def refresh_masked_weights(model: nn.Module) -> nn.Module:
    """Make a masked model deep-copyable. A pruned module's `weight` is computed
    (weight_orig * weight_mask) and deepcopy refuses non-leaf tensors; replace it
    with a detached copy (the pruning hook recomputes it on every forward)."""
    with torch.no_grad():
        for m in model.modules():
            if hasattr(m, "weight_mask"):
                m.weight = (m.weight_orig * m.weight_mask).detach()
    return model


def make_permanent(model: nn.Module) -> nn.Module:
    """Bake pruning masks into the weights and drop the hooks (no-op if none)."""
    for m in model.modules():
        if hasattr(m, "weight_mask"):
            torch_prune.remove(m, "weight")
    return model


def save_structured_ckpt(model: nn.Module, path: str):
    """Persist a structured-pruned model (architecture + weights) to disk."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(copy.deepcopy(model).cpu().eval(), path)


def load_structured_ckpt(path: str, device: str = "cpu") -> nn.Module:
    """Load a structured-pruned model saved by `save_structured_ckpt`."""
    m = torch.load(path, map_location=device, weights_only=False)
    return m.to(device).eval()


def _accumulate_grads(m: nn.Module, train_ds, idxs, device: str):
    """Accumulate mean CE gradients over `idxs` in eval mode."""
    m.zero_grad(set_to_none=True)
    n_k = len(idxs)
    for start in range(0, n_k, 32):
        batch_idx = idxs[start:start + 32]
        items = [train_ds[int(i)] for i in batch_idx]
        x = torch.stack([it[0] for it in items], dim=0).to(device)
        y = torch.tensor([it[1] for it in items], dtype=torch.long, device=device)
        loss = F.cross_entropy(m(x), y, reduction="sum") / n_k
        loss.backward()
    return {
        name: p.grad.detach().cpu().clone()
        for name, p in m.named_parameters()
        if p.grad is not None
    }


def compute_group_taylor_grads(model: nn.Module, train_ds, device: str = "cpu",
                               max_per_group: int = 64, seed: int = 0):
    """Compute per-group first-order CE loss gradients on a balanced subset of `train_ds`."""
    m = copy.deepcopy(model).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(True)

    rng = np.random.default_rng(seed)
    groups = np.asarray(train_ds.group)
    counts = np.bincount(groups, minlength=4).astype(np.float64)
    grads_by_group = {}

    for k in range(4):
        g_idx = np.where(groups == k)[0]
        if len(g_idx) == 0:
            continue
        if len(g_idx) > max_per_group:
            g_idx = rng.choice(g_idx, size=max_per_group, replace=False)
        grads_by_group[k] = _accumulate_grads(m, train_ds, g_idx, device)
    return grads_by_group, counts


def compute_pooled_taylor_grads(model: nn.Module, train_ds, device: str = "cpu",
                                max_samples: int = 256, seed: int = 0):
    """Compute pooled ERM first-order CE loss gradients (Molchanov et al., CVPR 2019)."""
    m = copy.deepcopy(model).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(True)

    rng = np.random.default_rng(seed)
    n_tot = min(len(train_ds), max_samples)
    idxs = rng.choice(len(train_ds), size=n_tot, replace=False)
    return {0: _accumulate_grads(m, train_ds, idxs, device)}


class GroupAwareTaylorImportance:
    """Group-aware first-order Taylor channel importance (`taylor_erm|taylor_bal|taylor_minimax`)."""

    def __init__(self, model: nn.Module, grads_by_group: dict,
                 mode: str = "taylor_bal", group_counts=None):
        import torch_pruning as tp

        if mode not in ("taylor_erm", "taylor_bal", "taylor_minimax"):
            raise ValueError(f"Unknown Taylor importance mode: {mode}")
        self.named_params = list(model.named_parameters())
        self.grads_by_group = grads_by_group
        self.mode = mode
        self.group_counts = group_counts
        self._base = tp.importance.GroupTaylorImportance(normalizer=None)

    @torch.no_grad()
    def __call__(self, group):
        active_keys = sorted(self.grads_by_group.keys())
        per_group_scores = []
        active_counts = []

        for k in active_keys:
            g_map = self.grads_by_group[k]
            for name, p in self.named_params:
                p.grad = g_map.get(name)
            s = self._base(group)
            if s is None:
                return None
            mean = s.mean()
            if mean > 0:
                s = s / mean
            per_group_scores.append(s)
            active_counts.append(self.group_counts[k] if self.group_counts is not None else 1.0)

        for _, p in self.named_params:
            p.grad = None

        stacked = torch.stack(per_group_scores, dim=0)
        if self.mode == "taylor_bal":
            return stacked.mean(dim=0)
        if self.mode == "taylor_minimax":
            return stacked.max(dim=0).values
        weights = torch.tensor(active_counts, dtype=stacked.dtype, device=stacked.device)
        weights = weights / weights.sum()
        return (stacked * weights[:, None]).sum(dim=0)


def apply_structured_pruning(model: nn.Module, sparsity: float,
                             example_input: torch.Tensor,
                             criterion: str = "l1",
                             train_ds=None, device: str = "cpu",
                             max_per_group: int = 64, seed: int = 0) -> nn.Module:
    """Remove the least-important output channels using L1 or group-aware Taylor importance."""
    try:
        import torch_pruning as tp
    except ImportError:
        print("  [warn] torch_pruning not installed – skipping structured pruning.")
        return None

    m = copy.deepcopy(model).cpu().eval()
    ex = example_input.cpu()

    if criterion == "l1":
        imp = tp.importance.MagnitudeImportance(p=1)
    elif criterion == "random":
        imp = tp.importance.RandomImportance()
    elif criterion == "taylor_pooled":
        if train_ds is None:
            raise ValueError("train_ds is required for criterion=taylor_pooled")
        grads_by_group = compute_pooled_taylor_grads(
            model, train_ds, device=device, max_samples=max_per_group * 4, seed=seed,
        )
        imp = GroupAwareTaylorImportance(m, grads_by_group, mode="taylor_bal")
    else:
        if train_ds is None:
            raise ValueError(f"train_ds is required for criterion={criterion}")
        grads_by_group, counts = compute_group_taylor_grads(
            model, train_ds, device=device, max_per_group=max_per_group, seed=seed,
        )
        imp = GroupAwareTaylorImportance(m, grads_by_group, mode=criterion, group_counts=counts)

    pruner = tp.pruner.MagnitudePruner(
        m,
        example_inputs=ex,
        importance=imp,
        pruning_ratio=sparsity,
        ignored_layers=[m.fc],
        iterative_steps=1,
    )
    pruner.step()
    m.zero_grad(set_to_none=True)
    n_params = sum(p.numel() for p in m.parameters())
    with torch.no_grad():
        out_shape = tuple(m(ex).shape)
    print(f"    [sanity] ({criterion}) params={n_params:,}  out_shape={out_shape}")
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
    model = copy.deepcopy(refresh_masked_weights(model)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    if objective in ("ft_gb", "ft_gdro"):
        train_loader, counts = build_balanced_train_loader(
            data_root, batch_size=loaders["train"].batch_size,
            num_workers=loaders["train"].num_workers, seed=seed,
            train_ds=loaders["train"].dataset,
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


def recover(base, rec, loaders, data_root, dev, epochs, lr, seed):
    """Apply one recovery option to a pruned model (base is left untouched)."""
    if rec == "none":
        return copy.deepcopy(refresh_masked_weights(base)).to(dev).eval()
    if rec == "bn":
        return bn_recal(copy.deepcopy(refresh_masked_weights(base)), loaders["train"], dev)
    if rec == "bn_gb":
        bal_loader, _ = build_balanced_train_loader(
            data_root, batch_size=loaders["train"].batch_size,
            num_workers=loaders["train"].num_workers, seed=seed,
            train_ds=loaders["train"].dataset,
        )
        return bn_recal(copy.deepcopy(refresh_masked_weights(base)), bal_loader, dev)
    return finetune_pruned(base, data_root, loaders, rec, dev, epochs=epochs, lr=lr, seed=seed)


def already_logged(csv_path):
    """(model, seed) pairs that already have a test row, for `--resume`."""
    if not os.path.exists(csv_path):
        return set()
    import pandas as pd
    df = pd.read_csv(csv_path, usecols=["model", "seed", "split"])
    return set(map(tuple, df[df.split == "test"][["model", "seed"]].values.tolist()))


def _log_val_and_test(model, loaders, name, method, comp, sp, rec, seed, csv_path, dev):
    preds_va, _, _ = predict(model, loaders["val_a"], dev)
    hist = np.bincount(preds_va, minlength=2).tolist()
    print(f"    [sanity] val_a class histogram={hist}")
    evaluate_and_log(model, loaders["val_a"], name, seed, "val_a", csv_path,
                     device=dev, lat_device="cpu", measure_latency=False,
                     method=method, compression=comp, sparsity=sp, recovery=rec)
    row = evaluate_and_log(model, loaders["test"], name, seed, "test", csv_path,
                           device=dev, lat_device="cpu", measure_latency=True,
                           method=method, compression=comp, sparsity=sp, recovery=rec)
    print(f"    TEST overall={row['overall']:.4f} wga={row['wga']:.4f} size={row['size_mb']:.2f}MB")


def run_prune(data_root, ckpt_dir="checkpoints", method="erm", seeds=(0, 1, 2),
              sparsities=None, mode="both", criteria=("l1",),
              recovery=("none", "bn", "ft_ce", "ft_gb", "ft_gdro"),
              unstructured_recovery=("none",), ft_epochs=5, ft_lr=1e-4,
              results_csv="results/results.csv", batch_size=64, num_workers=2,
              val_split_path="results/val_split.json", cache=False, resume=False):
    """Run unstructured and/or structured pruning sweep with recovery."""
    dev = get_device()
    print("device:", dev)
    loaders = get_loaders(data_root, batch_size, num_workers, seed=0,
                          val_split_path=val_split_path, cache=cache)
    example_input = torch.randn(1, 3, 224, 224)
    done = already_logged(results_csv) if resume else set()

    for seed in seeds:
        ckpt = os.path.join(ckpt_dir, f"{method}_seed{seed}.pt")
        if not os.path.exists(ckpt):
            print(f"[skip] {ckpt} not found")
            continue

        model_fp32 = build_resnet18_fp32(ckpt, device=dev)

        if mode in ("unstructured", "both"):
            sps = sparsities or SPARSITIES
            print(f"\n===== {method} seed {seed} – Unstructured pruning =====")
            for sp in sps:
                names = {rec: f"{method}_unstructured_p{int(sp * 100)}"
                         + ("" if rec == "none" else f"_{rec}") for rec in unstructured_recovery}
                todo = [r for r in unstructured_recovery if (names[r], seed) not in done]
                if not todo:
                    print(f"  [resume] sparsity={sp:.0%} done")
                    continue
                base = apply_unstructured_pruning(model_fp32, sp, method="l1", keep_masks=True)
                for rec in todo:
                    name = names[rec]
                    print(f"  sparsity={sp:.0%}  recovery={rec}  ({name})")
                    m = recover(base, rec, loaders, data_root, dev, ft_epochs, ft_lr, seed)
                    _log_val_and_test(make_permanent(m), loaders, name, method,
                                      "unstructured", sp, rec, seed, results_csv, dev)

        if mode in ("structured", "both"):
            sps = sparsities or STRUCT_SPARSITIES
            print(f"\n===== {method} seed {seed} – Structured pruning =====")
            model_cpu = model_fp32.cpu()
            for crit in criteria:
                comp = "structured" if crit == "l1" else f"structured_{crit}"
                infix = "" if crit == "l1" else f"_{crit}"
                for sp in sps:
                    todo = [r for r in recovery
                            if (f"{method}_structured{infix}_p{int(sp * 100)}_{r}", seed) not in done]
                    if not todo:
                        print(f"  [resume] {crit} sparsity={sp:.0%} done")
                        continue
                    base = apply_structured_pruning(
                        model_cpu, sp, example_input, criterion=crit,
                        train_ds=loaders["train"].dataset, device=dev, seed=seed,
                    )
                    if base is None:
                        continue
                    for rec in todo:
                        name = f"{method}_structured{infix}_p{int(sp * 100)}_{rec}"
                        print(f"  criterion={crit}  sparsity={sp:.0%}  recovery={rec}  ({name})")
                        m = recover(base, rec, loaders, data_root, dev,
                                    ft_epochs, ft_lr, seed)
                        ckpt_out = os.path.join(ckpt_dir, "structured", f"{name}_seed{seed}.pt")
                        save_structured_ckpt(m, ckpt_out)
                        _log_val_and_test(m, loaders, name, method,
                                          comp, sp, rec, seed, results_csv, dev)


def main():
    ap = argparse.ArgumentParser(description="Pruning sweep & recovery")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--method", choices=["erm", "gdro"], default="erm")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sparsities", type=float, nargs="+", default=None)
    ap.add_argument("--mode", choices=["unstructured", "structured", "both"], default="both")
    ap.add_argument("--criteria", nargs="+", default=["l1"],
                    choices=["l1", "random", "taylor_pooled", "taylor_erm", "taylor_bal", "taylor_minimax"])
    ap.add_argument("--recovery", nargs="+",
                    default=["none", "bn", "ft_ce", "ft_gb", "ft_gdro"],
                    choices=["none", "bn", "bn_gb", "ft_ce", "ft_gb", "ft_gdro"])
    ap.add_argument("--unstructured_recovery", nargs="+", default=["none"],
                    choices=["none", "bn", "bn_gb", "ft_ce", "ft_gb", "ft_gdro"],
                    help="recovery after unstructured pruning; `none` keeps the original names")
    ap.add_argument("--ft_epochs", type=int, default=5)
    ap.add_argument("--ft_lr", type=float, default=1e-4)
    ap.add_argument("--results_csv", default="results/results.csv")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--val_split_path", default="results/val_split.json")
    ap.add_argument("--cache", action="store_true", help="hold decoded images in RAM (~1.8 GB)")
    ap.add_argument("--resume", action="store_true",
                    help="skip (model, seed) pairs that already have a test row in results_csv")
    a = ap.parse_args()

    run_prune(
        data_root=a.data_root, ckpt_dir=a.ckpt_dir, method=a.method,
        seeds=a.seeds, sparsities=a.sparsities, mode=a.mode,
        criteria=a.criteria, recovery=a.recovery,
        unstructured_recovery=a.unstructured_recovery, ft_epochs=a.ft_epochs,
        ft_lr=a.ft_lr, results_csv=a.results_csv, batch_size=a.batch_size,
        num_workers=a.num_workers, val_split_path=a.val_split_path,
        cache=a.cache, resume=a.resume,
    )


if __name__ == "__main__":
    main()
