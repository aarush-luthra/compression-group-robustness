import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.controls import eval_logit_bias


class _ShiftedSignalModel(nn.Module):
    """Maps mean pixel intensity to class 1, offset by a large negative bias."""

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(1, 2)
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor([[-1.0], [1.0]]))
            self.head.bias.copy_(torch.tensor([6.0, 0.0]))

    def forward(self, x):
        score = x.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
        return self.head(score)


def test_eval_logit_bias_recovers_shifted_predictions_and_logs(tmp_path):
    def _loader():
        x0 = torch.full((10, 3, 224, 224), -1.0)
        x1 = torch.full((10, 3, 224, 224), 1.0)
        x = torch.cat([x0, x1], dim=0)
        y = torch.tensor([0] * 10 + [1] * 10)
        g = torch.tensor([0] * 5 + [1] * 5 + [2] * 5 + [3] * 5)
        return DataLoader(TensorDataset(x, y, g), batch_size=5)

    loaders = {"val_a": _loader(), "test": _loader()}
    csv_path = tmp_path / "results.csv"

    b, row = eval_logit_bias(
        _ShiftedSignalModel(), loaders, "erm", "erm", "none", 0.0, 0, str(csv_path), "cpu"
    )
    assert b > 4.0
    assert row["wga"] == 1.0
    assert row["model"] == "erm_bias"
    assert row["recovery"] == "logit_bias"

    df = pd.read_csv(csv_path)
    assert set(df["split"]) == {"val_a", "test"}
