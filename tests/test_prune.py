import os

import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.data import get_loaders
from src.evaluate import model_size_mb
from src.prune import (
    apply_structured_pruning,
    apply_unstructured_pruning,
    bn_recal,
    finetune_pruned,
    load_structured_ckpt,
    make_permanent,
    recover,
    save_structured_ckpt,
)


def _tiny_resnet18():
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m.eval()


def _make_mini_waterbirds(root, counts_by_split):
    rows = []
    for split_id, counts in counts_by_split.items():
        for g, n in enumerate(counts):
            for i in range(n):
                rel = f"s{split_id}/g{g}_{i}.png"
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (16, 16), color=(g * 50, 100, 150)).save(p)
                rows.append({
                    "img_filename": rel,
                    "y": g // 2,
                    "place": g % 2,
                    "split": split_id,
                })
    pd.DataFrame(rows).to_csv(os.path.join(root, "metadata.csv"), index=False)


def test_apply_unstructured_pruning_hits_target_sparsity_and_removes_masks():
    m = _tiny_resnet18()
    orig_w = m.conv1.weight.detach().clone()

    pruned = apply_unstructured_pruning(m, 0.5, method="l1")
    assert torch.equal(m.conv1.weight, orig_w)

    zeros, total = 0, 0
    for mod in pruned.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            assert not hasattr(mod, "weight_mask")
            assert not hasattr(mod, "weight_orig")
            zeros += int((mod.weight == 0).sum())
            total += mod.weight.numel()
    assert abs((zeros / total) - 0.5) < 0.02


def test_apply_structured_pruning_shrinks_model_and_preserves_output_shape():
    m = _tiny_resnet18()
    pruned = apply_structured_pruning(m, 0.5, torch.randn(1, 3, 224, 224))
    assert pruned is not None
    assert model_size_mb(pruned) < model_size_mb(m) * 0.4
    assert pruned.fc.out_features == 2
    out = pruned(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 2)


def test_bn_recal_updates_running_stats_without_changing_weights():
    m = _tiny_resnet18()
    orig_conv = m.conv1.weight.detach().clone()
    orig_fc = m.fc.weight.detach().clone()
    orig_mean = m.bn1.running_mean.detach().clone()

    x = torch.randn(8, 3, 224, 224) + 3.0
    y = torch.zeros(8, dtype=torch.long)
    g = torch.zeros(8, dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y, g), batch_size=4)

    out = bn_recal(m, loader, device="cpu")
    assert not out.training
    assert torch.equal(out.conv1.weight, orig_conv)
    assert torch.equal(out.fc.weight, orig_fc)
    assert not torch.allclose(out.bn1.running_mean, orig_mean)


def test_finetune_pruned_supports_ce_gb_and_gdro(tmp_path):
    _make_mini_waterbirds(
        tmp_path,
        {0: [4, 2, 2, 4], 1: [2, 2, 2, 2], 2: [2, 2, 2, 2]},
    )
    loaders = get_loaders(
        str(tmp_path), batch_size=4, num_workers=0, seed=0,
        val_split_path=str(tmp_path / "val_split.json"),
    )
    pruned = apply_structured_pruning(_tiny_resnet18(), 0.4, torch.randn(1, 3, 224, 224))
    for obj in ("ft_ce", "ft_gb", "ft_gdro"):
        ft = finetune_pruned(pruned, str(tmp_path), loaders, obj, "cpu", epochs=1, seed=0)
        assert not ft.training
        assert ft(torch.randn(2, 3, 224, 224)).shape == (2, 2)


class _ToyGroupChannelNet(nn.Module):
    """3-channel Conv1x1 model where ch 0 & 2 serve majority g0 and ch 1 serves rare g2."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, bias=False)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(3, 2, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[0, 0, 0, 0] = 2.0  # strong g0 channel
            self.conv.weight[1, 1, 0, 0] = 1.0  # sole g2 channel
            self.conv.weight[2, 2, 0, 0] = 1.2  # weaker g0 channel
            self.fc.weight.copy_(torch.tensor([
                [2.0, -1.0, 1.2],
                [-2.0, 1.0, -1.2],
            ]))

    def forward(self, x):
        h = self.pool(self.conv(x)).flatten(1)
        return self.fc(h)


class _ToyGroupTensorDataset:
    def __init__(self, x, y, groups):
        self.x = x
        self.y = y
        self.group = groups

    def __len__(self):
        return len(self.group)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i]), int(self.group[i])


def test_minimax_and_balanced_taylor_preserve_minority_channel_over_taylor_erm():
    import numpy as np

    # 98 majority g0 examples (channels 0 and 2 active, predicts y=0 cleanly -> low-ish loss)
    # 2 rare g2 examples (only channel 1 active, wrong prediction -> large loss gradient on ch 1,
    # yet only 2% prior weight in taylor_erm)
    n0, n2 = 98, 2
    x0 = torch.tensor([1.0, 0.0, 1.0]).view(1, 3, 1, 1).expand(n0, 3, 4, 4).clone()
    x2 = torch.tensor([0.0, 0.5, 0.0]).view(1, 3, 1, 1).expand(n2, 3, 4, 4).clone()
    x = torch.cat([x0, x2], dim=0)
    y = torch.cat([torch.zeros(n0, dtype=torch.long), torch.ones(n2, dtype=torch.long)])
    g = np.array([0] * n0 + [2] * n2)
    ds = _ToyGroupTensorDataset(x, y, g)

    ex = torch.randn(1, 3, 4, 4)
    p_erm = apply_structured_pruning(
        _ToyGroupChannelNet(), 1 / 3, ex, criterion="taylor_erm", train_ds=ds, device="cpu",
    )
    p_minimax = apply_structured_pruning(
        _ToyGroupChannelNet(), 1 / 3, ex, criterion="taylor_minimax", train_ds=ds, device="cpu",
    )
    p_bal = apply_structured_pruning(
        _ToyGroupChannelNet(), 1 / 3, ex, criterion="taylor_bal", train_ds=ds, device="cpu",
    )

    with torch.no_grad():
        # Under taylor_erm (98% g0 prior), rare g2 channel 1 is pruned -> g2 prediction collapses to class 0
        pred_erm_g2 = p_erm(x2[:1]).argmax(dim=1).item()
        pred_minimax_g2 = p_minimax(x2[:1]).argmax(dim=1).item()
        pred_bal_g2 = p_bal(x2[:1]).argmax(dim=1).item()

    assert pred_erm_g2 == 0
    assert pred_minimax_g2 == 1
    assert pred_bal_g2 == 1


def test_taylor_pruning_works_on_resnet18_and_saves_reloads_ckpt(tmp_path):
    _make_mini_waterbirds(
        tmp_path,
        {0: [6, 4, 4, 6], 1: [2, 2, 2, 2], 2: [2, 2, 2, 2]},
    )
    loaders = get_loaders(
        str(tmp_path), batch_size=8, num_workers=0, seed=0,
        val_split_path=str(tmp_path / "val_split.json"),
    )
    m = _tiny_resnet18()
    pruned = apply_structured_pruning(
        m, 0.4, torch.randn(1, 3, 224, 224),
        criterion="taylor_minimax", train_ds=loaders["train"].dataset, device="cpu",
    )
    assert model_size_mb(pruned) < model_size_mb(m) * 0.5

    ckpt_path = tmp_path / "structured" / "erm_structured_taylor_minimax_p40_none_seed0.pt"
    save_structured_ckpt(pruned, str(ckpt_path))
    reloaded = load_structured_ckpt(str(ckpt_path), device="cpu")
    x = torch.randn(2, 3, 224, 224)
    assert torch.allclose(pruned(x), reloaded(x))


def _zero_masks(model):
    return {n: (mod.weight == 0).clone() for n, mod in model.named_modules()
            if isinstance(mod, (nn.Conv2d, nn.Linear))}


def test_unstructured_recovery_keeps_pruned_weights_at_zero(tmp_path):
    _make_mini_waterbirds(
        tmp_path,
        {0: [4, 2, 2, 4], 1: [2, 2, 2, 2], 2: [2, 2, 2, 2]},
    )
    loaders = get_loaders(
        str(tmp_path), batch_size=4, num_workers=0, seed=0,
        val_split_path=str(tmp_path / "val_split.json"),
    )
    base = apply_unstructured_pruning(_tiny_resnet18(), 0.6, method="l1", keep_masks=True)
    pruned_before = _zero_masks(base)
    for rec in ("none", "bn", "ft_ce", "ft_gb", "ft_gdro"):
        m = make_permanent(recover(base, rec, loaders, str(tmp_path), "cpu", 1, 1e-2, 0))
        assert not any(hasattr(mod, "weight_mask") for mod in m.modules())
        after = _zero_masks(m)
        for name, was_zero in pruned_before.items():
            assert after[name][was_zero].all(), f"{rec}: {name} revived pruned weights"
    # base is untouched and still prunable after every recovery
    assert hasattr(base.layer1[0].conv1, "weight_mask")
    assert _zero_masks(base).keys() == pruned_before.keys()


def test_cached_loader_matches_uncached(tmp_path):
    _make_mini_waterbirds(
        tmp_path,
        {0: [3, 2, 2, 3], 1: [2, 2, 2, 2], 2: [2, 2, 2, 2]},
    )
    kw = dict(batch_size=4, num_workers=0, seed=0,
              val_split_path=str(tmp_path / "val_split.json"))
    a = get_loaders(str(tmp_path), cache=False, **kw)
    b = get_loaders(str(tmp_path), cache=True, **kw)
    for split in ("val_a", "test"):
        for (xa, ya, ga), (xb, yb, gb) in zip(a[split], b[split]):
            assert torch.allclose(xa, xb, atol=1e-6)
            assert torch.equal(ya, yb) and torch.equal(ga, gb)


def test_apply_structured_pruning_supports_random_and_taylor_pooled(tmp_path):
    _make_mini_waterbirds(
        tmp_path,
        {0: [6, 4, 4, 6], 1: [2, 2, 2, 2], 2: [2, 2, 2, 2]},
    )
    loaders = get_loaders(
        str(tmp_path), batch_size=8, num_workers=0, seed=0,
        val_split_path=str(tmp_path / "val_split.json"),
    )
    m = _tiny_resnet18()
    for crit in ("random", "taylor_pooled"):
        pruned = apply_structured_pruning(
            m, 0.4, torch.randn(1, 3, 224, 224),
            criterion=crit, train_ds=loaders["train"].dataset, device="cpu", seed=0,
        )
        assert model_size_mb(pruned) < model_size_mb(m) * 0.5
        assert pruned(torch.randn(2, 3, 224, 224)).shape == (2, 2)


def test_run_prune_cli_supports_bn_gb_and_random_structured(tmp_path):
    from src.prune import run_prune

    data_root = tmp_path / "wb"
    _make_mini_waterbirds(
        data_root,
        {0: [6, 4, 4, 6], 1: [2, 2, 2, 2], 2: [2, 2, 2, 2]},
    )
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    torch.save(_tiny_resnet18().state_dict(), ckpt_dir / "erm_seed0.pt")
    csv_path = tmp_path / "results.csv"

    run_prune(
        data_root=str(data_root), ckpt_dir=str(ckpt_dir), method="erm",
        seeds=[0], sparsities=[0.4], mode="structured",
        criteria=["random", "taylor_pooled"], recovery=["bn_gb"],
        results_csv=str(csv_path), batch_size=8, num_workers=0,
        val_split_path=str(tmp_path / "val_split.json"),
    )
    df = pd.read_csv(csv_path)
    models = set(df[df["split"] == "test"]["model"])
    assert {"erm_structured_random_p40_bn_gb", "erm_structured_taylor_pooled_p40_bn_gb"} == models
