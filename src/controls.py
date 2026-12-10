"""Step 1: Controls that make the Phase 2 magnitude-pruning claim defensible.

1.1 Random unstructured pruning (`RandomUnstructured`) at the same sparsities
    (20/40/60/80%). Tests whether WGA collapse is specific to magnitude pruning
    or merely a capacity effect.
1.2 Logit-bias shift (`best_bias` tuned on val_a, evaluated on test) for
    baseline, unstructured_p60, and unstructured_p80. Tests whether minority-group
    features survive pruning and only the decision boundary shifted.

Usage:
    python -m src.controls --data_root /path/to/waterbirds --ckpt_dir checkpoints
    python -m src.controls --data_root /path/to/waterbirds --method gdro
"""
import argparse
import os

import torch

from .data import get_loaders
from .evaluate import evaluate_and_log, get_device, latency_ms, log_row, model_size_mb, predict_logits
from .metrics import best_bias
from .prune import apply_unstructured_pruning, build_resnet18_fp32

SPARSITIES = [0.2, 0.4, 0.6, 0.8]
BIAS_SPARSITIES = [0.0, 0.6, 0.8]


def eval_logit_bias(model, loaders, base_name, method, comp, sp, seed, csv_path, dev):
    """Tune scalar logit bias on val_a and log val_a + test with recovery='logit_bias'."""
    logits_va, y_va, g_va = predict_logits(model, loaders["val_a"], dev)
    b = best_bias(logits_va, y_va, g_va)
    preds_va = (logits_va[:, 1] + b > logits_va[:, 0]).astype(int)

    logits_te, y_te, g_te = predict_logits(model, loaders["test"], dev)
    preds_te = (logits_te[:, 1] + b > logits_te[:, 0]).astype(int)

    size_mb = model_size_mb(model)
    cpu_model = model if dev == "cpu" else model.cpu()
    lat = latency_ms(cpu_model, "cpu")
    if dev != "cpu":
        model.to(dev)

    name = f"{base_name}_bias"
    log_row(preds_va, y_va, g_va, name=name, seed=seed, split="val_a",
            csv_path=csv_path, size_mb=size_mb, latency=lat,
            method=method, compression=comp, sparsity=sp,
            recovery="logit_bias", compute_ci=False)
    row = log_row(preds_te, y_te, g_te, name=name, seed=seed, split="test",
                  csv_path=csv_path, size_mb=size_mb, latency=lat,
                  method=method, compression=comp, sparsity=sp,
                  recovery="logit_bias", compute_ci=True)
    return b, row


def main():
    ap = argparse.ArgumentParser(description="Step 1: Random pruning & logit-bias controls")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--method", choices=["erm", "gdro"], default="erm")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sparsities", type=float, nargs="+", default=SPARSITIES)
    ap.add_argument("--results_csv", default="results/results.csv")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--val_split_path", default="results/val_split.json")
    a = ap.parse_args()

    dev = get_device()
    loaders = get_loaders(
        a.data_root, a.batch_size, a.num_workers, seed=0, val_split_path=a.val_split_path,
    )

    for seed in a.seeds:
        ckpt = os.path.join(a.ckpt_dir, f"{a.method}_seed{seed}.pt")
        if not os.path.exists(ckpt):
            print(f"[skip] {ckpt} not found")
            continue

        model_fp32 = build_resnet18_fp32(ckpt, device=dev)

        # 1.1 Random unstructured pruning sweep
        print(f"\n===== {a.method} seed {seed}: Random pruning =====")
        for sp in a.sparsities:
            name = f"{a.method}_rand_p{int(sp * 100)}"
            pruned = apply_unstructured_pruning(model_fp32, sp, method="random").to(dev).eval()
            evaluate_and_log(pruned, loaders["val_a"], name, seed, "val_a",
                             a.results_csv, device=dev, lat_device="cpu",
                             method=a.method, compression="random_unstructured",
                             sparsity=sp, recovery="none")
            row = evaluate_and_log(pruned, loaders["test"], name, seed, "test",
                                   a.results_csv, device=dev, lat_device="cpu",
                                   method=a.method, compression="random_unstructured",
                                   sparsity=sp, recovery="none")
            print(f"  sp={sp:.0%}  TEST overall={row['overall']:.4f}  wga={row['wga']:.4f}")

        # 1.2 Logit-bias shift on baseline, p60, p80
        print(f"\n===== {a.method} seed {seed}: Logit-bias control =====")
        for sp in BIAS_SPARSITIES:
            if sp == 0.0:
                m = model_fp32
                base_name, comp = a.method, "none"
            else:
                m = apply_unstructured_pruning(model_fp32, sp, method="l1").to(dev).eval()
                base_name, comp = f"{a.method}_unstructured_p{int(sp * 100)}", "unstructured"
            b, row = eval_logit_bias(m, loaders, base_name, a.method, comp,
                                     sp, seed, a.results_csv, dev)
            print(f"  {base_name} (b={b:+.2f})  TEST overall={row['overall']:.4f}  wga={row['wga']:.4f}")


if __name__ == "__main__":
    main()
