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
from onnxruntime.quantization.shape_inference import quant_pre_process

from .data import Waterbirds, get_loaders
from .evaluate import latency_ms_ort, log_row, predict_ort_logits
from .metrics import best_bias
from .prune import build_resnet18_fp32, load_structured_ckpt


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
    prep_path = out_int8_path + ".prep.onnx"
    dummy = torch.randn(1, 3, 224, 224)
    m = copy.deepcopy(model_fp32).cpu().eval()
    dyn_axes = {"x": {0: "batch"}, "logits": {0: "batch"}}
    try:
        torch.onnx.export(
            m, dummy, fp32_path,
            input_names=["x"], output_names=["logits"],
            dynamic_axes=dyn_axes, opset_version=17, dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            m, dummy, fp32_path,
            input_names=["x"], output_names=["logits"],
            dynamic_axes=dyn_axes, opset_version=17,
        )
    quant_pre_process(fp32_path, prep_path)
    quantize_static(
        prep_path,
        out_int8_path,
        Reader(calib_X),
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        per_channel=True,
    )
    for tmp_path in ([fp32_path] if out_fp32_path is None else []) + [prep_path]:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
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


def run_quantize_ort(data_root, ckpt_dir="checkpoints", method="erm",
                     seeds=(0, 1, 2), calib_modes=("random", "balanced"),
                     out_dir="checkpoints/ort", results_csv="results/results.csv",
                     batch_size=64, num_workers=2, structured_name=None,
                     sparsity=0.0, recovery="none", n_calib=200,
                     log_bias_control=False,
                     val_split_path="results/val_split.json"):
    """Run static ORT INT8 quantization across seeds and calibration modes."""
    loaders = get_loaders(
        data_root, batch_size, num_workers, seed=0, val_split_path=val_split_path,
    )
    train_ds = Waterbirds(data_root, "train")

    for calib in calib_modes:
        for seed in seeds:
            if structured_name:
                ckpt = os.path.join(ckpt_dir, "structured", f"{structured_name}_seed{seed}.pt")
                if not os.path.exists(ckpt):
                    print(f"[skip] {ckpt} not found")
                    continue
                model_fp32 = load_structured_ckpt(ckpt, device="cpu")
                name = f"{structured_name}_int8_{calib}"
                comp = f"structured_int8_{calib}"
                rec = recovery
            else:
                ckpt = os.path.join(ckpt_dir, f"{method}_seed{seed}.pt")
                if not os.path.exists(ckpt):
                    print(f"[skip] {ckpt} not found")
                    continue
                model_fp32 = build_resnet18_fp32(ckpt, device="cpu")
                name = f"{method}_int8_{calib}"
                comp = f"int8_{calib}"
                rec = "none"

            calib_X = sample_calib_images(train_ds, mode=calib, n_total=n_calib, seed=seed)
            onnx_path = os.path.join(out_dir, f"{name}_seed{seed}.onnx")
            export_and_quantize_ort(model_fp32, calib_X, onnx_path)

            size_mb = os.path.getsize(onnx_path) / 1e6
            sess = make_ort_session(onnx_path, threads=1)
            lat = latency_ms_ort(sess, batch_size=1)

            logits_va, y_va, g_va = predict_ort_logits(sess, loaders["val_a"])
            log_row(logits_va.argmax(1), y_va, g_va, name=name, seed=seed, split="val_a",
                    csv_path=results_csv, size_mb=size_mb, latency=lat,
                    method=method, compression=comp, sparsity=sparsity,
                    recovery=rec, compute_ci=False)

            logits_te, y_te, g_te = predict_ort_logits(sess, loaders["test"])
            row = log_row(logits_te.argmax(1), y_te, g_te, name=name, seed=seed, split="test",
                          csv_path=results_csv, size_mb=size_mb, latency=lat,
                          method=method, compression=comp, sparsity=sparsity,
                          recovery=rec, compute_ci=True)
            print(f"[{name} seed {seed}] TEST overall={row['overall']:.4f} "
                  f"wga={row['wga']:.4f} size={size_mb:.2f}MB lat={lat:.1f}ms")

            if log_bias_control:
                b = best_bias(logits_va, y_va, g_va)
                bias_rec = "logit_bias" if rec == "none" else f"{rec}+logit_bias"
                log_row((logits_va[:, 1] + b > logits_va[:, 0]).astype(int), y_va, g_va,
                        name=f"{name}_bias", seed=seed, split="val_a",
                        csv_path=results_csv, size_mb=size_mb, latency=lat,
                        method=method, compression=comp, sparsity=sparsity,
                        recovery=bias_rec, compute_ci=False)
                brow = log_row((logits_te[:, 1] + b > logits_te[:, 0]).astype(int), y_te, g_te,
                               name=f"{name}_bias", seed=seed, split="test",
                               csv_path=results_csv, size_mb=size_mb, latency=lat,
                               method=method, compression=comp, sparsity=sparsity,
                               recovery=bias_rec, compute_ci=True)
                print(f"[{name}_bias (b={b:+.2f}) seed {seed}] TEST overall={brow['overall']:.4f} wga={brow['wga']:.4f}")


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
    ap.add_argument("--structured_name", default=None,
                    help="Optional structured checkpoint base name (under ckpt_dir/structured/)")
    ap.add_argument("--sparsity", type=float, default=0.0)
    ap.add_argument("--recovery", default="none")
    ap.add_argument("--n_calib", type=int, default=200)
    ap.add_argument("--log_bias_control", action="store_true")
    ap.add_argument("--val_split_path", default="results/val_split.json")
    a = ap.parse_args()

    run_quantize_ort(
        data_root=a.data_root, ckpt_dir=a.ckpt_dir, method=a.method,
        seeds=a.seeds, calib_modes=a.calib_modes, out_dir=a.out_dir,
        results_csv=a.results_csv, batch_size=a.batch_size,
        num_workers=a.num_workers, structured_name=a.structured_name,
        sparsity=a.sparsity, recovery=a.recovery, n_calib=a.n_calib,
        log_bias_control=a.log_bias_control, val_split_path=a.val_split_path,
    )


if __name__ == "__main__":
    main()
