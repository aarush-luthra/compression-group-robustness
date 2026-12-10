"""Shared evaluation harness. Every phase (ERM, GDRO, pruned, quantized, DFR, distilled)
must go through `evaluate_and_log` so comparisons use one code path."""
import gzip
import io
import os
import time

import numpy as np
import pandas as pd
import torch

from .metrics import boot_wga, summarize

CSV_COLUMNS = [
    "model", "method", "compression", "sparsity", "recovery",
    "seed", "split", "overall", "g0", "g1", "g2", "g3",
    "wga", "wga_ci_low", "wga_ci_high", "size_mb", "latency_ms",
    # Torch models only (NaN for ORT rows). size_gz_mb: gzip of the serialized
    # state_dict, so zeroed weights show a saving. nonzero_params: non-zero
    # conv+linear weights. frac_removed: 1 - nonzero_params / dense ResNet-18.
    "size_gz_mb", "nonzero_params", "frac_removed",
]

DENSE_WEIGHTS = 11_167_936  # conv + linear weights of the 2-class ResNet-18


def get_device(prefer_gpu: bool = True) -> str:
    """Return the best available PyTorch device ('cuda', 'mps', or 'cpu')."""
    if not prefer_gpu:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def predict_logits(model, loader, device):
    """Return (logits_np, labels_np, groups_np) for a PyTorch model."""
    model.eval()
    L, Y, G = [], [], []
    for x, y, g in loader:
        L.append(model(x.to(device)).cpu())
        Y.append(y)
        G.append(g)
    return (torch.cat(L).numpy(), torch.cat(Y).numpy(), torch.cat(G).numpy())


@torch.no_grad()
def predict(model, loader, device):
    """Return (preds_np, labels_np, groups_np) for a PyTorch model."""
    logits, labels, groups = predict_logits(model, loader, device)
    return logits.argmax(axis=1), labels, groups


def predict_ort_logits(sess, loader):
    """Return (logits_np, labels_np, groups_np) for an ONNX Runtime session."""
    input_name = sess.get_inputs()[0].name
    L, Y, G = [], [], []
    for x, y, g in loader:
        out = sess.run(None, {input_name: x.numpy()})[0]
        L.append(out)
        Y.append(y.numpy())
        G.append(g.numpy())
    return (np.concatenate(L, axis=0), np.concatenate(Y), np.concatenate(G))


def predict_ort(sess, loader):
    """Return (preds_np, labels_np, groups_np) for an ONNX Runtime session."""
    logits, labels, groups = predict_ort_logits(sess, loader)
    return logits.argmax(axis=1), labels, groups


def model_size_mb(model):
    """Serialized state_dict size in MB (works for pruned and quantized models)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


def model_size_gz_mb(model):
    """Gzipped serialized state_dict size in MB. Dense storage hides zeroed
    weights from `model_size_mb`; gzip shows what unstructured sparsity saves."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(gzip.compress(buf.getvalue(), compresslevel=6)) / 1e6


def count_weights(model):
    """(total, nonzero) weights over conv + linear layers, float or quantized.
    A module still carrying pruning hooks exposes its masked weight."""
    total = nonzero = 0
    for m in model.modules():
        name = type(m).__name__
        if not (isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)) or "Conv" in name or "Linear" in name):
            continue
        w = getattr(m, "weight", None)
        if callable(w):  # quantized modules expose weight() as a method
            w = w()
        if not isinstance(w, torch.Tensor):
            continue  # fused float containers; their inner conv is counted
        if w.is_quantized:
            w = w.int_repr()
        total += w.numel()
        nonzero += int((w != 0).sum())
    return total, nonzero


@torch.no_grad()
def latency_ms(model, device="cpu", batch_size=1, warmup=10, iters=50, threads=1):
    """Mean per-batch latency. Use the SAME device/threads for every model.
    INT8 (fbgemm/qnnpack/ORT) only runs on CPU, so CPU is the fair default."""
    def _sync():
        dev_str = str(device)
        if dev_str.startswith("cuda"):
            torch.cuda.synchronize()
        elif dev_str.startswith("mps") and hasattr(torch, "mps"):
            torch.mps.synchronize()

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        model.eval()
        x = torch.randn(batch_size, 3, 224, 224, device=device)
        for _ in range(warmup):
            model(x)
        _sync()
        t = []
        for _ in range(iters):
            s = time.perf_counter()
            model(x)
            _sync()
            t.append((time.perf_counter() - s) * 1e3)
        return float(np.mean(t))
    finally:
        torch.set_num_threads(prev_threads)


def latency_ms_ort(sess, batch_size=1, warmup=10, iters=50):
    """Mean per-batch CPU latency (ms) for an ONNX Runtime InferenceSession."""
    input_name = sess.get_inputs()[0].name
    x = np.random.randn(batch_size, 3, 224, 224).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {input_name: x})
    t = []
    for _ in range(iters):
        s = time.perf_counter()
        sess.run(None, {input_name: x})
        t.append((time.perf_counter() - s) * 1e3)
    return float(np.mean(t))


def log_row(preds, labels, groups, name, seed, split, csv_path,
            size_mb, latency, method="erm", compression="none",
            sparsity=0.0, recovery="none", compute_ci=False,
            size_gz_mb=float("nan"), nonzero_params=float("nan")):
    """Summarize predictions and append one standardized row to csv_path."""
    row = {
        "model": name,
        "method": method,
        "compression": compression,
        "sparsity": float(sparsity),
        "recovery": recovery,
        "seed": seed,
        "split": split,
        **summarize(preds, labels, groups),
    }
    if compute_ci:
        lo, hi = boot_wga(preds, labels, groups)
    else:
        lo, hi = float("nan"), float("nan")
    row["wga_ci_low"] = lo
    row["wga_ci_high"] = hi
    row["size_mb"] = float(size_mb)
    row["latency_ms"] = float(latency)
    row["size_gz_mb"] = float(size_gz_mb)
    row["nonzero_params"] = nonzero_params
    row["frac_removed"] = 1.0 - nonzero_params / DENSE_WEIGHTS

    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    new_df = pd.DataFrame([row], columns=CSV_COLUMNS)
    if os.path.exists(csv_path):
        existing = pd.read_csv(csv_path)
        df = pd.concat([existing, new_df], ignore_index=True)
        df = df.drop_duplicates(subset=["model", "seed", "split"], keep="last")
    else:
        df = new_df
    df.reindex(columns=CSV_COLUMNS).to_csv(csv_path, index=False)
    return row


def evaluate_and_log(model, loader, name, seed, split, csv_path,
                     device="cpu", lat_device="cpu", measure_latency=True,
                     method="erm", compression="none", sparsity=0.0,
                     recovery="none", compute_ci=None):
    """Evaluate `model` on `loader` and append one row to csv_path.
    NOTE: only call with split='test' for final evaluation."""
    if compute_ci is None:
        compute_ci = (split == "test")
    preds, labels, groups = predict(model, loader, device)
    size_mb = model_size_mb(model)
    size_gz = model_size_gz_mb(model)
    _, nonzero = count_weights(model)
    if measure_latency:
        cpu_model = model if lat_device == "cpu" and device == "cpu" else None
        if cpu_model is None and lat_device == "cpu":
            import copy
            cpu_model = copy.deepcopy(model).cpu()
        lat = latency_ms(cpu_model or model, lat_device)
    else:
        lat = float("nan")
    return log_row(
        preds, labels, groups, name=name, seed=seed, split=split,
        csv_path=csv_path, size_mb=size_mb, latency=lat,
        method=method, compression=compression, sparsity=sparsity,
        recovery=recovery, compute_ci=compute_ci,
        size_gz_mb=size_gz, nonzero_params=nonzero,
    )
