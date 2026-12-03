"""Step 5: Real INT8 quantization via ONNX Runtime (`per_channel=True`).

Quantizes all Conv2d and Linear layers to INT8 (~11 MB, real CPU speedup)
and compares two calibration distributions:
  - `random`:   200 random training images
  - `balanced`: 50 images per group (200 total)

Also provides `quantize_backbone_ort` for Step 6 DFR (exporting with
`fc = nn.Identity()` so 512-d INT8 features can be extracted in FP32/numpy).

Usage:
    python -m src.quantize_ort --data_root /path/to/waterbirds --method erm
    python -m src.quantize_ort --data_root /path/to/waterbirds --method gdro
"""
import argparse
import copy
import os
import tempfile

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static

from .data import Waterbirds, get_loaders
from .evaluate import latency_ms_ort, log_row, predict_ort, predict_ort_logits
from .prune import build_resnet18_fp32


class Reader(CalibrationDataReader):
    """Calibration data reader yielding single-image NCHW numpy batches."""

    def __init__(self, X):
        self.it = iter([{"x": x[None].numpy()} for x in X])

    def get_next(self):
        return next(self.it, None)


def sample_calib_images(train_ds, mode="random", n_total=200, seed=0):
    """Sample calibration tensor batch (N, 3, 224, 224) from training set."""
    rng = np.random.default_rng(seed)
    if mode == "random":
        idxs = rng.choice(len(train_ds), size=n_total, replace=False)
    elif mode == "balanced":
        per_g = n_total // 4
        idxs = np.concatenate([
            rng.choice(np.where(train_ds.group == k)[0], size=per_g, replace=False)
            for k in range(4)
        ])
    else:
        raise ValueError(f"Unknown calib mode: {mode}")
    return torch.stack([train_ds[int(i)][0] for i in idxs], dim=0)


def export_and_quantize_ort(model_fp32, calib_X, out_int8_path, out_fp32_path=None):
    """Export PyTorch FP32 model to ONNX and run static per-channel INT8 quantization."""
    os.makedirs(os.path.dirname(out_int8_path) or ".", exist_ok=True)
    fp32_path = out_fp32_path or (out_int8_path + ".fp32.onnx")
    dummy = torch.randn(1, 3, 224, 224)
    m = copy.deepcopy(model_fp32).cpu().eval()
    try:
        torch.onnx.export(
            m, dummy, fp32_path,
            input_names=["x"], output_names=["logits"],
            opset_version=17, dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            m, dummy, fp32_path,
            input_names=["x"], output_names=["logits"],
            opset_version=17,
        )
    quantize_static(
        fp32_path,
        out_int8_path,
        Reader(calib_X),
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        per_channel=True,
    )
    if out_fp32_path is None and os.path.exists(fp32_path):
        os.remove(fp32_path)
    return out_int8_path


def make_ort_session(onnx_path, threads=1):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])


def extract_ort_backbone_features(model_fp32, loaders, calib_X):
    """Quantize backbone (fc=Identity) to INT8 ONNX and extract 512-d features."""
    backbone = copy.deepcopy(model_fp32).cpu().eval()
    backbone.fc = nn.Identity()
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = os.path.join(tmp, "backbone_int8.onnx")
        export_and_quantize_ort(backbone, calib_X, onnx_path)
        size_mb = os.path.getsize(onnx_path) / 1e6
        sess = make_ort_session(onnx_path, threads=1)
        lat = latency_ms_ort(sess, batch_size=1)
        feats = {
            split: predict_ort_logits(sess, loaders[split])
            for split in ("val_a", "val_b", "test")
        }
    return feats, size_mb, lat


def main():
    ap = argparse.ArgumentParser(description="Step 5: ONNX Runtime INT8 quantization")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--method", choices=["erm", "gdro"], default="erm")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--calib_modes", nargs="+", default=["random", "balanced"],
                    choices=["random", "balanced"])
    ap.add_argument("--out_dir", default="checkpoints/ort")
    ap.add_argument("--results_csv", default="results/results.csv")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    a = ap.parse_args()

    loaders = get_loaders(a.data_root, a.batch_size, a.num_workers, seed=0)
    train_ds = Waterbirds(a.data_root, "train")

    for calib in a.calib_modes:
        calib_X = sample_calib_images(train_ds, mode=calib, n_total=200, seed=0)
        for seed in a.seeds:
            ckpt = os.path.join(a.ckpt_dir, f"{a.method}_seed{seed}.pt")
            if not os.path.exists(ckpt):
                print(f"[skip] {ckpt} not found")
                continue

            model_fp32 = build_resnet18_fp32(ckpt, device="cpu")
            onnx_path = os.path.join(a.out_dir, f"{a.method}_seed{seed}_int8_{calib}.onnx")
            export_and_quantize_ort(model_fp32, calib_X, onnx_path)

            size_mb = os.path.getsize(onnx_path) / 1e6
            sess = make_ort_session(onnx_path, threads=1)
            lat = latency_ms_ort(sess, batch_size=1)
            name = f"{a.method}_int8_{calib}"

            preds_va, y_va, g_va = predict_ort(sess, loaders["val_a"])
            log_row(preds_va, y_va, g_va, name=name, seed=seed, split="val_a",
                    csv_path=a.results_csv, size_mb=size_mb, latency=lat,
                    method=a.method, compression=f"int8_{calib}", sparsity=0.0,
                    recovery="none", compute_ci=False)

            preds_te, y_te, g_te = predict_ort(sess, loaders["test"])
            row = log_row(preds_te, y_te, g_te, name=name, seed=seed, split="test",
                          csv_path=a.results_csv, size_mb=size_mb, latency=lat,
                          method=a.method, compression=f"int8_{calib}", sparsity=0.0,
                          recovery="none", compute_ci=True)
            print(f"[{name} seed {seed}] TEST overall={row['overall']:.4f} "
                  f"wga={row['wga']:.4f} size={size_mb:.2f}MB lat={lat:.1f}ms")


if __name__ == "__main__":
    main()
