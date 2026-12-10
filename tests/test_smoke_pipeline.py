import os
import subprocess
import sys

import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image

from src.evaluate import CSV_COLUMNS

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _build_synthetic_waterbirds(root):
    counts_by_split = {
        0: [50, 50, 50, 50],  # >= 200 total and >= 50/group for ORT calibration
        1: [4, 4, 4, 4],
        2: [4, 4, 4, 4],
    }
    rows = []
    for split_id, counts in counts_by_split.items():
        for g, n in enumerate(counts):
            for i in range(n):
                rel = f"s{split_id}/g{g}_{i}.png"
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 8), color=(g * 50, 90, 140)).save(p)
                rows.append({
                    "img_filename": rel,
                    "y": g // 2,
                    "place": g % 2,
                    "split": split_id,
                })
    pd.DataFrame(rows).to_csv(root / "metadata.csv", index=False)


def _save_dummy_ckpt(path):
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), path)


def test_phase3_cli_smoke_pipeline(tmp_path):
    data_root = tmp_path / "waterbirds"
    ckpt_dir = tmp_path / "checkpoints"
    results_csv = tmp_path / "results" / "results.csv"
    _build_synthetic_waterbirds(data_root)
    _save_dummy_ckpt(ckpt_dir / "erm_seed0.pt")
    _save_dummy_ckpt(ckpt_dir / "gdro_seed0.pt")

    env = {**os.environ, "PYTHONPATH": REPO_ROOT}

    def run_mod(mod, *args):
        subprocess.run(
            [sys.executable, "-m", mod, *args],
            cwd=tmp_path,
            env=env,
            check=True,
        )

    run_mod("src.splits", "--data_root", str(data_root), "--out", str(tmp_path / "results" / "val_split.json"))
    run_mod(
        "src.train_erm", "--data_root", str(data_root), "--out_dir", str(ckpt_dir),
        "--seeds", "0", "--eval_only", "--val_split", "val_a",
        "--batch_size", "8", "--num_workers", "0", "--results_csv", str(results_csv),
    )
    run_mod(
        "src.controls", "--data_root", str(data_root), "--ckpt_dir", str(ckpt_dir),
        "--method", "erm", "--seeds", "0", "--sparsities", "0.5",
        "--batch_size", "8", "--num_workers", "0", "--results_csv", str(results_csv),
    )
    run_mod(
        "src.prune", "--data_root", str(data_root), "--ckpt_dir", str(ckpt_dir),
        "--method", "gdro", "--mode", "structured", "--criteria", "l1", "taylor_minimax",
        "--sparsities", "0.4", "--recovery", "none", "bn", "bn_gb", "ft_gdro", "--ft_epochs", "1",
        "--seeds", "0", "--batch_size", "8", "--num_workers", "0",
        "--results_csv", str(results_csv),
    )
    run_mod(
        "src.quantize_ort", "--data_root", str(data_root), "--ckpt_dir", str(ckpt_dir),
        "--method", "erm", "--seeds", "0", "--calib_modes", "balanced", "--log_bias_control",
        "--out_dir", str(tmp_path / "ort"),
        "--batch_size", "8", "--num_workers", "0", "--results_csv", str(results_csv),
    )
    run_mod(
        "src.quantize_ort", "--data_root", str(data_root), "--ckpt_dir", str(ckpt_dir),
        "--method", "gdro", "--seeds", "0", "--calib_modes", "balanced",
        "--structured_name", "gdro_structured_taylor_minimax_p40_bn",
        "--sparsity", "0.4", "--recovery", "bn", "--out_dir", str(tmp_path / "ort"),
        "--batch_size", "8", "--num_workers", "0", "--results_csv", str(results_csv),
    )
    run_mod(
        "src.dfr", "--data_root", str(data_root), "--ckpt_dir", str(ckpt_dir),
        "--method", "erm", "--comp", "int8_balanced",
        "--seeds", "0", "--n_sub_seeds", "2", "--no_swap",
        "--batch_size", "8", "--num_workers", "0", "--results_csv", str(results_csv),
    )
    run_mod(
        "src.dfr", "--data_root", str(data_root), "--ckpt_dir", str(ckpt_dir),
        "--method", "gdro", "--comp", "structured_int8_balanced", "--sparsity", "0.4",
        "--structured_name", "gdro_structured_taylor_minimax_p40_bn",
        "--seeds", "0", "--n_sub_seeds", "2", "--no_swap",
        "--batch_size", "8", "--num_workers", "0", "--results_csv", str(results_csv),
    )

    df = pd.read_csv(results_csv)
    assert list(df.columns) == CSV_COLUMNS
    test_models = set(df[df["split"] == "test"]["model"])
    assert {
        "erm",
        "erm_rand_p50",
        "erm_bias",
        "gdro_structured_p40_none",
        "gdro_structured_p40_bn",
        "gdro_structured_p40_bn_gb",
        "gdro_structured_p40_ft_gdro",
        "gdro_structured_taylor_minimax_p40_bn",
        "gdro_structured_taylor_minimax_p40_bn_int8_balanced",
        "gdro_structured_taylor_minimax_p40_bn_int8_balanced_dfr",
        "erm_int8_balanced",
        "erm_int8_balanced_bias",
        "erm_int8_balanced_dfr",
    }.issubset(test_models)
    test_rows = df[df["split"] == "test"]
    assert not test_rows[["overall", "wga", "wga_ci_low", "wga_ci_high", "size_mb", "latency_ms"]].isna().any().any()
