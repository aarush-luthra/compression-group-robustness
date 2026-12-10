import os

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import CSV_COLUMNS, model_size_mb, predict_ort_logits
from src.prune import apply_structured_pruning, save_structured_ckpt
from src.quantize_ort import (
    export_and_quantize_ort,
    extract_ort_backbone_features,
    make_ort_session,
    run_quantize_ort,
    sample_calib_images,
)


def _tiny_resnet18():
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m.eval()


def _dummy_loader(n=11, batch_size=4):
    x = torch.randn(n, 3, 224, 224)
    y = torch.arange(n) % 2
    g = torch.arange(n) % 4
    return DataLoader(TensorDataset(x, y, g), batch_size=batch_size)


class _ToyDataset:
    def __init__(self, groups):
        self.group = np.asarray(groups)
        self.x = torch.arange(len(groups), dtype=torch.float32)[:, None, None, None].expand(-1, 3, 224, 224)

    def __len__(self):
        return len(self.group)

    def __getitem__(self, i):
        return self.x[i], int(self.group[i] // 2), int(self.group[i])


def test_export_and_quantize_ort_supports_variable_batch_sizes(tmp_path):
    m = _tiny_resnet18()
    calib_X = torch.randn(4, 3, 224, 224)
    out_path = tmp_path / "model_int8.onnx"

    export_and_quantize_ort(m, calib_X, str(out_path))
    assert os.path.getsize(out_path) / 1e6 < model_size_mb(m) * 0.4

    sess = make_ort_session(str(out_path), threads=1)
    logits, labels, groups = predict_ort_logits(sess, _dummy_loader(n=11, batch_size=4))
    assert logits.shape == (11, 2)
    assert labels.shape == (11,)
    assert groups.shape == (11,)
    assert np.isfinite(logits).all()


def test_extract_ort_backbone_features_supports_variable_batch_sizes():
    m = _tiny_resnet18()
    calib_X = torch.randn(4, 3, 224, 224)
    loaders = {
        "val_a": _dummy_loader(n=9, batch_size=4),
        "val_b": _dummy_loader(n=7, batch_size=4),
        "test": _dummy_loader(n=5, batch_size=4),
    }

    feats, size_mb, lat = extract_ort_backbone_features(m, loaders, calib_X)
    assert size_mb < model_size_mb(m) * 0.4
    assert lat > 0
    assert feats["val_a"][0].shape == (9, 512)
    assert feats["val_b"][0].shape == (7, 512)
    assert feats["test"][0].shape == (5, 512)
    assert np.isfinite(feats["test"][0]).all()


def test_sample_calib_images_balanced_selects_equal_counts_per_group():
    # Heavily imbalanced toy dataset: [50, 10, 6, 34]
    groups = [0] * 50 + [1] * 10 + [2] * 6 + [3] * 34
    ds = _ToyDataset(groups)

    calib_X = sample_calib_images(ds, mode="balanced", n_total=20, seed=0)
    assert calib_X.shape == (20, 3, 224, 224)
    picked_indices = calib_X[:, 0, 0, 0].to(torch.long).numpy()
    picked_groups = ds.group[picked_indices]
    assert list(np.bincount(picked_groups, minlength=4)) == [5, 5, 5, 5]


def test_run_quantize_ort_supports_structured_pruned_checkpoint(tmp_path):
    import pandas as pd
    from PIL import Image

    data_root = tmp_path / "wb"
    for split_id, counts in {0: [6, 6, 6, 6], 1: [2, 2, 2, 2], 2: [2, 2, 2, 2]}.items():
        rows = getattr(test_run_quantize_ort_supports_structured_pruned_checkpoint, "_rows", [])
        for g, n in enumerate(counts):
            for i in range(n):
                rel = f"s{split_id}/g{g}_{i}.png"
                p = data_root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 8), color=(g * 40, 80, 120)).save(p)
                rows.append({"img_filename": rel, "y": g // 2, "place": g % 2, "split": split_id})
        test_run_quantize_ort_supports_structured_pruned_checkpoint._rows = rows
    pd.DataFrame(test_run_quantize_ort_supports_structured_pruned_checkpoint._rows).to_csv(
        data_root / "metadata.csv", index=False
    )

    m = _tiny_resnet18()
    pruned = apply_structured_pruning(m, 0.4, torch.randn(1, 3, 224, 224))
    ckpt_dir = tmp_path / "checkpoints"
    save_structured_ckpt(pruned, str(ckpt_dir / "structured" / "gdro_structured_p40_bn_seed0.pt"))
    csv_path = tmp_path / "results.csv"

    run_quantize_ort(
        data_root=str(data_root), ckpt_dir=str(ckpt_dir), method="gdro",
        seeds=[0], calib_modes=["balanced"], out_dir=str(tmp_path / "ort"),
        results_csv=str(csv_path), batch_size=4, num_workers=0,
        structured_name="gdro_structured_p40_bn", sparsity=0.4, recovery="bn",
        n_calib=16, val_split_path=str(tmp_path / "val_split.json"),
    )

    df = pd.read_csv(csv_path)
    assert list(df.columns) == CSV_COLUMNS
    assert set(df["split"]) == {"val_a", "test"}
    assert all(df["model"] == "gdro_structured_p40_bn_int8_balanced")
    assert all(df["compression"] == "structured_int8_balanced")
    assert all(df["recovery"] == "bn")
    assert df["size_mb"].iloc[0] < model_size_mb(pruned) * 0.45


def test_run_quantize_ort_logs_post_int8_logit_bias_control(tmp_path):
    import pandas as pd
    from PIL import Image

    data_root = tmp_path / "wb"
    rows = []
    for split_id, counts in {0: [6, 6, 6, 6], 1: [2, 2, 2, 2], 2: [2, 2, 2, 2]}.items():
        for g, n in enumerate(counts):
            for i in range(n):
                rel = f"s{split_id}/g{g}_{i}.png"
                p = data_root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 8), color=(g * 40, 80, 120)).save(p)
                rows.append({"img_filename": rel, "y": g // 2, "place": g % 2, "split": split_id})
    pd.DataFrame(rows).to_csv(data_root / "metadata.csv", index=False)

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    torch.save(_tiny_resnet18().state_dict(), ckpt_dir / "erm_seed0.pt")
    csv_path = tmp_path / "results.csv"

    run_quantize_ort(
        data_root=str(data_root), ckpt_dir=str(ckpt_dir), method="erm",
        seeds=[0], calib_modes=["balanced"], out_dir=str(tmp_path / "ort"),
        results_csv=str(csv_path), batch_size=4, num_workers=0,
        n_calib=16, log_bias_control=True,
        val_split_path=str(tmp_path / "val_split.json"),
    )

    df = pd.read_csv(csv_path)
    test_models = set(df[df["split"] == "test"]["model"])
    assert {"erm_int8_balanced", "erm_int8_balanced_bias"} == test_models
    bias_row = df[(df["split"] == "test") & (df["model"] == "erm_int8_balanced_bias")].iloc[0]
    assert bias_row["recovery"] == "logit_bias"


def test_quantize_ort_cli_accepts_val_split_path(tmp_path, monkeypatch):
    import sys
    import pandas as pd
    from PIL import Image
    from src.quantize_ort import main

    data_root = tmp_path / "wb"
    rows = []
    for split_id, counts in {0: [6, 6, 6, 6], 1: [2, 2, 2, 2], 2: [2, 2, 2, 2]}.items():
        for g, n in enumerate(counts):
            for i in range(n):
                rel = f"s{split_id}/g{g}_{i}.png"
                p = data_root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 8), color=(g * 40, 80, 120)).save(p)
                rows.append({"img_filename": rel, "y": g // 2, "place": g % 2, "split": split_id})
    pd.DataFrame(rows).to_csv(data_root / "metadata.csv", index=False)

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    torch.save(_tiny_resnet18().state_dict(), ckpt_dir / "erm_seed0.pt")
    val_split = tmp_path / "custom_split.json"
    csv_path = tmp_path / "results.csv"

    monkeypatch.setattr(sys, "argv", [
        "src.quantize_ort", "--data_root", str(data_root), "--ckpt_dir", str(ckpt_dir),
        "--seeds", "0", "--calib_modes", "balanced", "--n_calib", "8",
        "--out_dir", str(tmp_path / "ort"), "--results_csv", str(csv_path),
        "--num_workers", "0", "--val_split_path", str(val_split),
    ])
    main()
    assert val_split.exists()
    assert csv_path.exists()
