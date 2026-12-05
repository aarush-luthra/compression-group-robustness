"""Shared evaluation harness. Every phase (ERM, GDRO, pruned, quantized, DFR, distilled)
must go through `evaluate_and_log` so comparisons use one code path."""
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
]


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
            sparsity=0.0, recovery="none", compute_ci=False):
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
    )
