"""Phase 2A: INT8 Dynamic Quantization of ERM ResNet-18 checkpoints.

Applies PyTorch dynamic INT8 quantization (`torch.quantization.quantize_dynamic`)
across Linear and Conv2d layers. No calibration pass or retraining required.
Evaluation is on val and test via the shared harness (CPU only).

Usage:
    python -m src.quantize --data_root /path/to/waterbirds --ckpt_dir checkpoints
                           --results_csv results/results.csv
"""
import argparse
import copy
import os

import torch
import torch.nn as nn
import torchvision

from .data import get_loaders
from .evaluate import evaluate_and_log


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def build_resnet18_fp32(ckpt_path: str, device: str = "cpu"):
    """Load an ERM ResNet-18 checkpoint into a plain FP32 model."""
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    m.load_state_dict(state)
    m.to(device).eval()
    return m


def quantize_dynamic_int8(model_fp32):
    """Apply INT8 dynamic quantization (CPU only, no calibration needed)."""
    model = copy.deepcopy(model_fp32).cpu()
    model_q = torch.quantization.quantize_dynamic(
        model,
        qconfig_spec={nn.Linear, nn.Conv2d},
        dtype=torch.qint8,
    )
    return model_q.eval()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Phase 2A: INT8 dynamic quantization of ERM checkpoints")
    ap.add_argument("--data_root", required=True,
                    help="Path to Waterbirds dataset root (contains metadata.csv)")
    ap.add_argument("--ckpt_dir", default="checkpoints",
                    help="Directory with erm_seed{0,1,2}.pt files")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--results_csv", default="results/results.csv")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    a = ap.parse_args()

    loaders = get_loaders(a.data_root, a.batch_size, a.num_workers, seed=0)

    for seed in a.seeds:
        ckpt = os.path.join(a.ckpt_dir, f"erm_seed{seed}.pt")
        if not os.path.exists(ckpt):
            print(f"[skip] {ckpt} not found")
            continue

        print(f"\n===== Quantizing seed {seed} =====")
        model_fp32 = build_resnet18_fp32(ckpt, device="cpu")
        model_int8 = quantize_dynamic_int8(model_fp32)

        print(f"  Evaluating seed {seed} val ...")
        evaluate_and_log(model_int8, loaders["val"], "int8_dynamic", seed, "val",
                         a.results_csv, device="cpu", lat_device="cpu")

        print(f"  Evaluating seed {seed} test ...")
        row = evaluate_and_log(model_int8, loaders["test"], "int8_dynamic", seed, "test",
                               a.results_csv, device="cpu", lat_device="cpu")
        print(f"  TEST: overall={row['overall']:.4f}  wga={row['wga']:.4f} "
              f"size={row['size_mb']:.2f}MB  latency={row['latency_ms']:.1f}ms")

    print("\nAll seeds done. Results appended to", a.results_csv)


if __name__ == "__main__":
    main()

