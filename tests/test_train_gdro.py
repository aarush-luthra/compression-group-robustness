import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from src.train_gdro import build_balanced_train_loader, gdro_step


def _make_skewed_train_dataset(root, counts):
    rows = []
    for g, n in enumerate(counts):
        for i in range(n):
            rel = f"train/g{g}_{i}.png"
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), color=(g * 40, 80, 120)).save(p)
            rows.append({
                "img_filename": rel,
                "y": g // 2,
                "place": g % 2,
                "split": 0,
            })
    pd.DataFrame(rows).to_csv(os.path.join(root, "metadata.csv"), index=False)


def test_gdro_step_maintains_simplex_and_ignores_absent_groups():
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 2))
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    q = torch.ones(4) / 4.0
    counts = np.array([100, 10, 5, 50])

    x = torch.randn(4, 3, 4, 4)
    y = torch.tensor([0, 0, 1, 1])
    g = torch.tensor([0, 0, 2, 2])  # groups 1 and 3 are absent

    q_next = gdro_step(model, x, y, g, q, eta=0.1, C=1.0, counts=counts, opt=opt)
    assert torch.all(q_next >= 0)
    assert torch.isclose(q_next.sum(), torch.tensor(1.0))
    # Absent groups receive zero exponential growth, so their ratio stays unchanged
    assert torch.isclose(q_next[1], q_next[3])


def test_build_balanced_train_loader_balances_imbalanced_groups(tmp_path):
    _make_skewed_train_dataset(tmp_path, [40, 4, 4, 20])
    loader, counts = build_balanced_train_loader(str(tmp_path), batch_size=68, num_workers=0, seed=0)
    assert list(counts) == [40, 4, 4, 20]

    seen = np.zeros(4, dtype=int)
    for _ in range(5):
        for _, _, g in loader:
            seen += np.bincount(g.numpy(), minlength=4)
    freqs = seen / seen.sum()
    assert np.all(freqs > 0.15)
