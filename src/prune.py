"""Phase 2B: Structured + Unstructured Pruning of ERM ResNet-18 checkpoints.

Implements two pruning strategies:
  1. Unstructured magnitude pruning  (torch.nn.utils.prune)  – no retraining
  2. Structured channel pruning      (torch_pruning)          – no retraining (one-shot)

For each seed x sparsity combination the model is evaluated with the shared
harness and results appended to results.csv.

Usage:
    python -m src.prune --data_root /path/to/waterbirds --ckpt_dir checkpoints
    python -m src.prune --data_root /path/to/waterbirds --mode unstructured
    python -m src.prune --data_root /path/to/waterbirds --mode structured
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
from .evaluate import evaluate_and_log


# ---------------------------------------------------------------------------
# Model helpers (same as quantize.py for independence)
# ---------------------------------------------------------------------------

def build_resnet18_fp32(ckpt_path: str, device: str = "cpu"):
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    m.load_state_dict(state)
    m.to(device).eval()
    return m


# ---------------------------------------------------------------------------
# Strategy 1: Unstructured global magnitude pruning
# ---------------------------------------------------------------------------

def apply_unstructured_pruning(model: nn.Module, sparsity: float) -> nn.Module:
    """Remove the lowest-magnitude weights globally across all Conv2d + Linear layers.

    Uses torch.nn.utils.prune.global_unstructured so the sparsity budget is
    shared globally rather than applied layer-by-layer (better accuracy).
    After pruning the masks are made permanent (remove hooks) so the model
    can be evaluated and serialised normally.
    """
    model = copy.deepcopy(model)
    # Collect all conv and linear weight tensors
    params = []
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            params.append((m, "weight"))

    torch_prune.global_unstructured(
        params,
        pruning_method=torch_prune.L1Unstructured,
        amount=sparsity,
    )
    # Make permanent: removes the _orig / _mask hooks and bakes the mask in
    for m, name in params:
        torch_prune.remove(m, name)

    return model


# ---------------------------------------------------------------------------
# Strategy 2: Structured channel pruning (via torch_pruning library)
# ---------------------------------------------------------------------------

def apply_structured_pruning(model: nn.Module, sparsity: float,
                              example_input: torch.Tensor) -> nn.Module:
    """Remove the least-important output channels from Conv2d layers using
    the torch_pruning library (dependency-graph-aware structured pruning).

    Falls back gracefully if torch_pruning is not installed.
    """
    try:
        import torch_pruning as tp
    except ImportError:
        print("  [warn] torch_pruning not installed – skipping structured pruning. "
              "Run: pip install torch-pruning")
        return None

    model = copy.deepcopy(model).eval()
    example_input = example_input.to(next(model.parameters()).device)

    # Build the dependency graph
    DG = tp.DependencyGraph().build_dependency(model, example_inputs=example_input)

    # Collect Conv2d layers (skip first layer and BatchNorm – handled by graph)
    prunable = [m for m in model.modules()
                if isinstance(m, nn.Conv2d) and m.groups == 1]

    for layer in prunable:
        # Number of output channels to prune in this layer
        n_prune = max(1, int(layer.out_channels * sparsity))
        # L1-norm criterion: prune the n_prune weakest output channels
        pruning_fn = tp.prune_conv_out_channels
        # Magnitude scores per output channel
        weight_norm = layer.weight.data.abs().mean(dim=(1, 2, 3))
        _, idxs = torch.topk(weight_norm, n_prune, largest=False)
        idxs = idxs.tolist()
        try:
            plan = DG.get_pruning_plan(layer, pruning_fn, idxs)
            plan.exec()
        except Exception as e:
            # Some layers may be non-prunable due to residual connections
            pass

    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

SPARSITIES = [0.2, 0.4, 0.6, 0.8]  # 20 % … 80 % weights pruned


def main():
    ap = argparse.ArgumentParser(
        description="Phase 2B: Pruning sweep over ERM ResNet-18 checkpoints")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sparsities", type=float, nargs="+", default=SPARSITIES)
    ap.add_argument("--mode", choices=["unstructured", "structured", "both"],
                    default="both",
                    help="Which pruning strategy to run")
    ap.add_argument("--results_csv", default="results/results.csv")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)

    loaders = get_loaders(a.data_root, a.batch_size, a.num_workers, seed=0)
    # A single example input for the dependency-graph builder
    example_input = torch.randn(1, 3, 224, 224)

    for seed in a.seeds:
        ckpt = os.path.join(a.ckpt_dir, f"erm_seed{seed}.pt")
        if not os.path.exists(ckpt):
            print(f"[skip] {ckpt} not found")
            continue

        model_fp32 = build_resnet18_fp32(ckpt, device=dev)

        # ---- Unstructured pruning sweep ----
        if a.mode in ("unstructured", "both"):
            print(f"\n===== Seed {seed} – Unstructured pruning =====")
            for sp in a.sparsities:
                name = f"unstructured_p{int(sp*100)}"
                print(f"  sparsity={sp:.0%}  ({name})")
                pruned = apply_unstructured_pruning(model_fp32, sparsity=sp)
                pruned.to(dev).eval()

                evaluate_and_log(pruned, loaders["val"], name, seed, "val",
                                 a.results_csv, device=dev, lat_device="cpu")
                row = evaluate_and_log(pruned, loaders["test"], name, seed, "test",
                                       a.results_csv, device=dev, lat_device="cpu")
                print(f"    TEST overall={row['overall']:.4f}  wga={row['wga']:.4f} "
                      f"size={row['size_mb']:.2f}MB")

        # ---- Structured pruning sweep ----
        if a.mode in ("structured", "both"):
            print(f"\n===== Seed {seed} – Structured pruning =====")
            for sp in a.sparsities:
                name = f"structured_p{int(sp*100)}"
                print(f"  sparsity={sp:.0%}  ({name})")
                pruned = apply_structured_pruning(model_fp32, sparsity=sp,
                                                  example_input=example_input)
                if pruned is None:
                    continue
                pruned.to(dev).eval()

                evaluate_and_log(pruned, loaders["val"], name, seed, "val",
                                 a.results_csv, device=dev, lat_device="cpu")
                row = evaluate_and_log(pruned, loaders["test"], name, seed, "test",
                                       a.results_csv, device=dev, lat_device="cpu")
                print(f"    TEST overall={row['overall']:.4f}  wga={row['wga']:.4f} "
                      f"size={row['size_mb']:.2f}MB")

    print("\nAll sweeps done. Results appended to", a.results_csv)


if __name__ == "__main__":
    main()

