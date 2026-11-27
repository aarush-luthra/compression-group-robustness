"""Phase 2A: Post-Training Quantization (INT8) of ERM ResNet-18 checkpoints.

Applies PyTorch static INT8 quantization (fbgemm on Linux/x86, qnnpack on ARM/Mobile).
Calibration is done on the validation split (no test data touched).
Evaluation is on val and test via the shared harness.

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


def quantize_static(model_fp32, calib_loader, backend: str = "fbgemm"):
    """Return a calibrated INT8 static-quantized model (CPU only).

    Steps:
      1. Wrap the FP32 model in QuantWrapper (adds Quant/DeQuant stubs).
      2. Set qconfig and prepare for calibration.
      3. Run one pass over the calibration loader to collect activation stats.
      4. Convert to INT8.
    """
    model = copy.deepcopy(model_fp32).cpu().eval()

    # Choose backend: fbgemm for x86, qnnpack for ARM
    if backend not in torch.backends.quantized.supported_engines:
        backend = "qnnpack"
    torch.backends.quantized.engine = backend

    model.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    model_prepared = torch.ao.quantization.prepare(model, inplace=False)

    # Calibration: one pass over val set (no gradients needed)
    model_prepared.eval()
    with torch.no_grad():
        for x, _, _ in calib_loader:
            model_prepared(x.cpu())

    model_int8 = torch.ao.quantization.convert(model_prepared, inplace=False)
    return model_int8


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Phase 2A: INT8 post-training quantization of ERM checkpoints")
    ap.add_argument("--data_root", required=True,
                    help="Path to Waterbirds dataset root (contains metadata.csv)")
    ap.add_argument("--ckpt_dir", default="checkpoints",
                    help="Directory with erm_seed{0,1,2}.pt files")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--results_csv", default="results/results.csv")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--backend", default="fbgemm",
                    choices=["fbgemm", "qnnpack"],
                    help="Quantization backend: fbgemm (x86) or qnnpack (ARM)")
    a = ap.parse_args()

    loaders = get_loaders(a.data_root, a.batch_size, a.num_workers, seed=0)

    for seed in a.seeds:
        ckpt = os.path.join(a.ckpt_dir, f"erm_seed{seed}.pt")
        if not os.path.exists(ckpt):
            print(f"[skip] {ckpt} not found")
            continue

        print(f"\n===== Quantizing seed {seed} =====")
        model_fp32 = build_resnet18_fp32(ckpt, device="cpu")

        # Calibrate and convert
        model_int8 = quantize_static(model_fp32, loaders["val"], backend=a.backend)
        model_int8.eval()

        # Evaluate on val (for checkpoint selection sanity) and test (final)
        print(f"  Evaluating seed {seed} val ...")
        evaluate_and_log(model_int8, loaders["val"], "int8_ptq", seed, "val",
                         a.results_csv, device="cpu", lat_device="cpu")

        print(f"  Evaluating seed {seed} test ...")
        row = evaluate_and_log(model_int8, loaders["test"], "int8_ptq", seed, "test",
                               a.results_csv, device="cpu", lat_device="cpu")
        print(f"  TEST: overall={row['overall']:.4f}  wga={row['wga']:.4f} "
              f"size={row['size_mb']:.2f}MB  latency={row['latency_ms']:.1f}ms")

    print("\nAll seeds done. Results appended to", a.results_csv)


if __name__ == "__main__":
    main()

