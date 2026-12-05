import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import CSV_COLUMNS, evaluate_and_log, latency_ms, log_row


def test_latency_ms_restores_torch_num_threads():
    orig = torch.get_num_threads()
    target = 2 if orig != 2 else 4
    torch.set_num_threads(target)
    try:
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 224 * 224, 2))
        lat = latency_ms(model, device="cpu", batch_size=1, warmup=1, iters=2, threads=1)
        assert lat > 0
        assert torch.get_num_threads() == target
    finally:
        torch.set_num_threads(orig)


def test_log_row_deduplicates_model_seed_split_and_computes_ci(tmp_path):
    csv_path = tmp_path / "results.csv"
    preds = [0, 0, 1, 1] * 10
    labels = [0, 0, 1, 1] * 10
    groups = [0, 1, 2, 3] * 10

    log_row(preds, labels, groups, name="m1", seed=0, split="test",
            csv_path=str(csv_path), size_mb=10.0, latency=5.0,
            method="erm", compression="none", sparsity=0.0, recovery="none",
            compute_ci=True)
    # Second write for the same (model, seed, split) should replace the stale row
    log_row(preds, labels, groups, name="m1", seed=0, split="test",
            csv_path=str(csv_path), size_mb=12.0, latency=4.0,
            method="erm", compression="none", sparsity=0.0, recovery="none",
            compute_ci=True)

    df = pd.read_csv(csv_path)
    assert list(df.columns) == CSV_COLUMNS
    assert len(df) == 1
    assert df.loc[0, "size_mb"] == 12.0
    assert df.loc[0, "wga_ci_low"] <= df.loc[0, "wga"] <= df.loc[0, "wga_ci_high"]


def test_evaluate_and_log_works_on_cpu_loader(tmp_path):
    csv_path = tmp_path / "results.csv"
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 224 * 224, 2))
    x = torch.randn(8, 3, 224, 224)
    y = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1])
    g = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    loader = DataLoader(TensorDataset(x, y, g), batch_size=4)

    row = evaluate_and_log(model, loader, "tiny", seed=0, split="test",
                           csv_path=str(csv_path), device="cpu", lat_device="cpu")
    assert row["model"] == "tiny"
    assert row["size_mb"] > 0
    assert row["latency_ms"] > 0
