import numpy as np
import pytest
import torch
from PIL import Image

from src.data import get_loaders
from src.journal_pilot import feature_model, taylor_factory
from src.prune import apply_structured_pruning
from src.splits import get_or_create_val_split
from src.train_erm import build_model, classifier_layer


def test_celeba_official_layout_and_group_mapping(tmp_path):
    root = tmp_path / "celeba"
    images = root / "img_align_celeba"
    images.mkdir(parents=True)
    rows, partitions = [], []
    for split in range(3):
        for group in range(4):
            for i in range(2):
                name = f"{split}{group}{i}.jpg"
                Image.new("RGB", (12, 10)).save(images / name)
                rows.append(f"{name} {2 * (group % 2) - 1} {2 * (group // 2) - 1}")
                partitions.append(f"{name} {split}")
    (root / "list_attr_celeba.txt").write_text(
        f"{len(rows)}\nMale Blond_Hair\n" + "\n".join(reversed(rows)), encoding="utf-8",
    )
    (root / "list_eval_partition.txt").write_text("\n".join(partitions), encoding="utf-8")
    split_file = tmp_path / "val.json"
    loaders = get_loaders(tmp_path, num_workers=0, val_split_path=split_file,
                          dataset="celeba", augment=True)
    assert [len(loaders[name].dataset) for name in ("train", "val", "test")] == [8, 8, 8]
    for name in ("val_a", "val_b"):
        x, y, g = next(iter(loaders[name]))
        assert tuple(x.shape) == (4, 3, 224, 224)
        assert g.tolist() == [0, 1, 2, 3]
        assert y.tolist() == [0, 0, 1, 1]
    assert type(loaders["train"].dataset.transform.transforms[0]).__name__ == "RandomResizedCrop"
    assert type(loaders["val"].dataset.transform.transforms[0]).__name__ == "Resize"


def test_strict_validation_split_rejects_wrong_dataset_size(tmp_path):
    path = tmp_path / "frozen.json"
    get_or_create_val_split(np.repeat(np.arange(4), 4), path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="wrong dataset size"):
        get_or_create_val_split(np.repeat(np.arange(4), 6), path, strict=True)
    assert path.read_bytes() == original


def test_mobilenet_probe_gradient_pruning_keeps_binary_output():
    dense = build_model("mobilenet_v3_large", pretrained=False).eval()
    sample = torch.randn(1, 3, 64, 64)
    backbone = feature_model(dense, "cpu")
    backbone(sample).square().mean().backward()
    grads = {name: p.grad for name, p in backbone.named_parameters() if p.grad is not None}
    pruned = apply_structured_pruning(dense, 0.4, sample, importance_factory=taylor_factory(grads))
    with torch.no_grad():
        features = feature_model(pruned, "cpu")(sample)
        torch.testing.assert_close(classifier_layer(pruned)(features), pruned(sample))
    assert classifier_layer(pruned).out_features == 2
    assert sum(p.numel() for p in pruned.parameters()) < sum(p.numel() for p in dense.parameters())
