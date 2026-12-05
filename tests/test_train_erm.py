import os

import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image

from src.evaluate import CSV_COLUMNS
from src.train_erm import evaluate_erm_ckpt, train_one


def _make_mini_waterbirds(root):
    counts = {0: [6, 4, 4, 6], 1: [4, 4, 4, 4], 2: [4, 4, 4, 4]}
    rows = []
    for split_id, grp_counts in counts.items():
        for g, n in enumerate(grp_counts):
            for i in range(n):
                rel = f"s{split_id}/g{g}_{i}.png"
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 8), color=(g * 40, 80, 120)).save(p)
                rows.append({
                    "img_filename": rel,
                    "y": g // 2,
                    "place": g % 2,
                    "split": split_id,
                })
    pd.DataFrame(rows).to_csv(os.path.join(root, "metadata.csv"), index=False)


def test_evaluate_erm_ckpt_logs_val_a_and_test_with_ci(tmp_path):
    data_root = tmp_path / "wb"
    _make_mini_waterbirds(data_root)
    ckpt = tmp_path / "erm_seed0.pt"
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    torch.save(m.state_dict(), ckpt)

    csv_path = tmp_path / "results.csv"
    row = evaluate_erm_ckpt(
        str(data_root), str(ckpt), seed=0, results_csv=str(csv_path),
        batch_size=8, num_workers=0, val_split_path=str(tmp_path / "val_split.json"),
    )

    df = pd.read_csv(csv_path)
    assert list(df.columns) == CSV_COLUMNS
    assert list(df["split"]) == ["val_a", "test"]
    assert all(df["method"] == "erm")
    assert row["split"] == "test"
    assert row["wga_ci_low"] <= row["wga"] <= row["wga_ci_high"]


def test_train_one_creates_val_split_and_saves_checkpoint(tmp_path):
    data_root = tmp_path / "wb"
    _make_mini_waterbirds(data_root)
    val_split_path = tmp_path / "val_split.json"
    out_dir = tmp_path / "ckpts"

    best_wga, ckpt = train_one(
        str(data_root), seed=0, epochs=1, batch_size=8, num_workers=0,
        out_dir=str(out_dir), val_split_path=str(val_split_path), pretrained=False,
    )
    assert os.path.isfile(ckpt)
    assert os.path.isfile(val_split_path)
    assert 0.0 <= best_wga <= 1.0
