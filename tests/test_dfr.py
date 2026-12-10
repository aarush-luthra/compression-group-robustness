import numpy as np
import onnx
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from onnx import TensorProto, helper

from src.benchmark_dfr import package_dfr
from src.dfr import dfr_probabilities, fit_dfr_heads, fit_dfr_once, run_dfr_cli, run_dfr_eval
from src.metrics import summarize
from src.prune import apply_structured_pruning, save_structured_ckpt
from src.quantize_ort import make_ort_session


def _synthetic_spurious_split(counts, seed=0):
    rng = np.random.default_rng(seed)
    feats, ys, gs = [], [], []
    for g, n in enumerate(counts):
        y = g // 2
        place = g % 2
        # Feature 0 is spurious (tracks `place` with huge scale 10.0)
        # Feature 1 is invariant (tracks `y` with small scale 0.2)
        f = rng.normal(0.0, 0.02, size=(n, 6))
        f[:, 0] += (1.0 if place == 1 else -1.0) * 10.0
        f[:, 1] += (1.0 if y == 1 else -1.0) * 0.2
        feats.append(f)
        ys.append(np.full(n, y, dtype=int))
        gs.append(np.full(n, g, dtype=int))
    return np.vstack(feats), np.concatenate(ys), np.concatenate(gs)


def test_fit_dfr_once_recovers_invariant_feature_under_group_imbalance():
    fb, yb, gb = _synthetic_spurious_split([60, 15, 15, 60], seed=1)
    fa, ya, ga = _synthetic_spurious_split([60, 15, 15, 60], seed=2)
    fte, yte, gte = _synthetic_spurious_split([20, 20, 20, 20], seed=3)

    sel_wga, best_c, probs = fit_dfr_once(fb, yb, gb, fa, ya, ga, fte, seed=0)
    assert best_c is not None
    assert sel_wga >= 0.95
    preds = probs.argmax(axis=1)
    assert summarize(preds, yte, gte)["wga"] == 1.0


def test_run_dfr_eval_averages_across_subsamples_and_swap():
    feats = {
        "val_a": _synthetic_spurious_split([30, 6, 6, 30], seed=10),
        "val_b": _synthetic_spurious_split([30, 6, 6, 30], seed=11),
        "test": _synthetic_spurious_split([20, 20, 20, 20], seed=12),
    }
    sel_wga, preds_te, y_te, g_te = run_dfr_eval(feats, n_sub_seeds=4, swap=True)
    assert sel_wga == 1.0
    assert summarize(preds_te, y_te, g_te)["wga"] == 1.0


def test_packaged_dfr_matches_sklearn_probabilities(tmp_path):
    xa, ya, ga = _synthetic_spurious_split([30, 6, 6, 30], seed=10)
    xb, yb, gb = _synthetic_spurious_split([30, 6, 6, 30], seed=11)
    val_a, val_b = (xa.astype(np.float32), ya, ga), (xb.astype(np.float32), yb, gb)
    _, heads = fit_dfr_heads(val_a, val_b, n_sub_seeds=2)
    features = val_a[0]
    backbone = tmp_path / "backbone.onnx"
    artifact = tmp_path / "dfr.onnx"
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["features"])],
        "test_features",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 6])],
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 6])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.save(model, backbone)

    package_dfr(backbone, heads, artifact)
    session = make_ort_session(str(artifact))
    expected = dfr_probabilities(heads, features)
    for batch in (features[:1], features):
        probs = session.run(None, {"x": batch})[0]
        np.testing.assert_allclose(probs, expected[:len(batch)], atol=1e-6)
        np.testing.assert_array_equal(probs.argmax(1), expected[:len(batch)].argmax(1))


def test_run_dfr_cli_supports_structured_and_structured_int8(tmp_path):
    data_root = tmp_path / "wb"
    rows = []
    for split_id, counts in {0: [8, 8, 8, 8], 1: [4, 4, 4, 4], 2: [2, 2, 2, 2]}.items():
        for g, n in enumerate(counts):
            for i in range(n):
                rel = f"s{split_id}/g{g}_{i}.png"
                p = data_root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 8), color=(g * 40, 80, 120)).save(p)
                rows.append({"img_filename": rel, "y": g // 2, "place": g % 2, "split": split_id})
    pd.DataFrame(rows).to_csv(data_root / "metadata.csv", index=False)

    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    pruned = apply_structured_pruning(m, 0.4, torch.randn(1, 3, 224, 224))
    ckpt_dir = tmp_path / "checkpoints"
    save_structured_ckpt(pruned, str(ckpt_dir / "structured" / "erm_structured_p40_bn_seed0.pt"))

    csv_path = tmp_path / "results.csv"
    val_split = str(tmp_path / "val_split.json")

    run_dfr_cli(
        data_root=str(data_root), ckpt_dir=str(ckpt_dir), method="erm",
        comp="structured", sparsity=0.4, seeds=[0], n_sub_seeds=2, swap=False,
        results_csv=str(csv_path), batch_size=4, num_workers=0,
        structured_name="erm_structured_p40_bn", val_split_path=val_split,
    )
    run_dfr_cli(
        data_root=str(data_root), ckpt_dir=str(ckpt_dir), method="erm",
        comp="structured_int8_balanced", sparsity=0.4, seeds=[0], n_sub_seeds=2, swap=False,
        results_csv=str(csv_path), batch_size=4, num_workers=0,
        structured_name="erm_structured_p40_bn", n_calib=16, val_split_path=val_split,
    )

    df = pd.read_csv(csv_path)
    assert list(df["model"]) == [
        "erm_structured_p40_bn_dfr",
        "erm_structured_p40_bn_int8_balanced_dfr",
    ]
    assert list(df["compression"]) == ["structured", "structured_int8_balanced"]
    assert all(df["recovery"] == "dfr")
    assert df.loc[1, "size_mb"] < df.loc[0, "size_mb"] * 0.45


def test_dfr_cli_accepts_val_split_path(tmp_path, monkeypatch):
    import sys
    from PIL import Image
    from src.dfr import main

    data_root = tmp_path / "wb"
    rows = []
    for split_id, counts in {0: [4, 4, 4, 4], 1: [4, 4, 4, 4], 2: [2, 2, 2, 2]}.items():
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
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    torch.save(m.state_dict(), ckpt_dir / "erm_seed0.pt")
    val_split = tmp_path / "custom_dfr_split.json"
    csv_path = tmp_path / "results.csv"

    monkeypatch.setattr(sys, "argv", [
        "src.dfr", "--data_root", str(data_root), "--ckpt_dir", str(ckpt_dir),
        "--seeds", "0", "--comp", "none", "--n_sub_seeds", "1", "--no_swap",
        "--num_workers", "0", "--results_csv", str(csv_path),
        "--val_split_path", str(val_split),
    ])
    main()
    assert val_split.exists()
    assert csv_path.exists()
