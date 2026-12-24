"""Locate the Study 09 collapse using its saved parent checkpoints and feature caches."""

import json

import numpy as np
import pandas as pd
import torch

from .data import get_loaders
from .journal_matched import file_hash, write_json
from .journal_mobilevit import MobileWaterbirds
from .metrics import summarize
from .train_erm import set_seed


def find_artifacts(input_root, reference):
    """Match saved inputs by content, independent of their Kaggle mount paths."""
    paths = list(input_root.rglob("parent_seed*.pt"))
    caches = list(input_root.rglob("features.npz"))
    matched = {}
    for key, arm in reference.items():
        seed = int(key)
        candidates = {"parent": [p for p in paths if p.name == f"parent_seed{seed}.pt"]}
        for level in (0, 40):
            candidates[f"recovered_{level}"] = [
                p for p in caches if p.parent.name == f"seed{seed}_{level:02d}_gdro"
            ]
        wanted = {"parent": arm["parent"], "recovered_0": arm["features"]["0"],
                  "recovered_40": arm["features"]["40"]}
        for stage, files in candidates.items():
            match = next((p for p in sorted(files) if file_hash(p) == wanted[stage]), None)
            if match is not None:
                matched[seed, stage] = match
    return matched


@torch.inference_mode()
def score_parent(model, loader):
    model.cuda().eval()
    features, y, groups, margins = [], [], [], []
    for images, labels, group in loader:
        x = model.backbone(images.cuda(non_blocking=True))
        logits = model.fc(x)
        features.append(x.cpu().numpy())
        margins.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
        y.append(labels.numpy())
        groups.append(group.numpy())
    return tuple(np.concatenate(parts) for parts in (features, y, groups, margins))


def describe(features, labels, groups, margins, weight, bias):
    features = np.asarray(features, dtype=np.float64)
    margins = np.asarray(margins, dtype=np.float64)
    if features.ndim != 2 or len(features) != len(labels) or set(groups) != {0, 1, 2, 3}:
        raise ValueError("The saved features lack the expected scoring rows or groups.")
    if not np.isfinite(features).all() or not np.isfinite(margins).all():
        raise ValueError("The saved features or margins contain nonfinite values.")
    affine = features @ weight.astype(np.float64) + bias
    centered = features - features.mean(axis=0)
    channel_std = np.sqrt(np.mean(centered**2, axis=0))
    prediction = (margins > 0).astype(int)
    result = summarize(prediction, labels, groups)
    result.update(
        predicted_landbirds=int(np.sum(prediction == 0)), predicted_waterbirds=int(np.sum(prediction == 1)),
        classifier_state="one_class" if len(np.unique(prediction)) == 1 else "two_classes",
        margin_std=float(margins.std()), margin_span=float(np.ptp(margins)),
        raw_weighted_feature_span_float64=float(np.ptp(features @ weight.astype(np.float64))),
        affine_margin_difference_max=float(np.max(np.abs(margins - affine))),
        feature_channel_std_median=float(np.median(channel_std)),
        feature_channel_std_max=float(np.max(channel_std)),
        feature_channel_std_rms=float(np.sqrt(np.mean(channel_std**2))),
        feature_channels_with_std_at_most_1e_8=int(np.sum(channel_std <= 1e-8)),
        feature_channels=features.shape[1],
        head_weight_norm=float(np.linalg.norm(weight.astype(np.float64))),
        head_bias_margin=float(bias),
    )
    return result, prediction, affine


def parameter_trace(parent, baseline):
    rows = []
    for name, observed in parent.state_dict().items():
        if not observed.is_floating_point() or not name.startswith("backbone."):
            continue
        original = baseline[name].detach().double()
        current = observed.detach().double().cpu()
        delta = current - original
        initial_norm = float(torch.linalg.vector_norm(original))
        final_norm = float(torch.linalg.vector_norm(current))
        rows.append(dict(tensor=name, elements=current.numel(), initial_norm=initial_norm,
                         final_norm=final_norm, delta_norm=float(torch.linalg.vector_norm(delta)),
                         norm_ratio=final_norm/initial_norm if initial_norm else None))
    return rows


def run_diagnosis(data_root, split_path, converted, input_root, reference, report):
    report.mkdir(parents=True, exist_ok=True)
    paths = find_artifacts(input_root, reference)
    missing = [{"seed": int(seed), "stage": stage}
               for seed in reference for stage in ("parent", "recovered_0", "recovered_40")
               if (int(seed), stage) not in paths]
    if not paths:
        write_json(report / "manifest.json", dict(status="missing_inputs", stages_missing=missing))
        return

    loaders = get_loaders(data_root, batch_size=32, num_workers=2, val_split_path=split_path, strict_split=True)
    loader = loaders["val_b"]
    ids = np.asarray(loader.dataset.indices)
    dataset = loader.dataset.dataset
    expected_y, expected_groups = dataset.y[ids], dataset.group[ids]
    state = torch.load(converted, map_location="cpu", weights_only=True)
    set_seed(3)
    baseline = MobileWaterbirds(state).state_dict()
    summaries, predictions, traces = [], [], []
    for (seed, stage), path in sorted(paths.items()):
        if stage == "parent":
            model = MobileWaterbirds(state)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            trace = parameter_trace(model, baseline)
            traces.extend(dict(seed=seed, **row) for row in trace)
            weight = (model.fc.weight[1]-model.fc.weight[0]).detach().cpu().numpy()
            bias = (model.fc.bias[1]-model.fc.bias[0]).item()
            x, y, g, margins = score_parent(model, loader)
            del model
        else:
            with np.load(path, allow_pickle=False) as cache:
                np.testing.assert_array_equal(cache["val_b_id"], ids)
                if int(cache["seed"]) != seed:
                    raise ValueError(f"Cache seed disagrees with provenance: {path}")
                x, y, g, margins, weight = [cache[k] for k in
                    ("val_b_x", "val_b_y", "val_b_g", "val_b_native_margin", "native_weight")]
                bias = float(cache["native_bias"])
        np.testing.assert_array_equal(y, expected_y)
        np.testing.assert_array_equal(g, expected_groups)
        row, pred, affine = describe(x, y, g, margins, weight, bias)
        summaries.append(dict(seed=seed, stage=stage, input_sha256=file_hash(path), **row))
        predictions.append(pd.DataFrame(dict(seed=seed, stage=stage, sample_id=ids, label=y, group=g,
                                             margin=margins, affine_margin_float64=affine, prediction=pred)))
        print(f"Seed {seed} {stage}: WGA {row['wga']:.2%}, "
              f"waterbird predictions {row['predicted_waterbirds']}/{len(y)}, "
              f"feature RMS spread {row['feature_channel_std_rms']:.3g}", flush=True)

    diagnostics = pd.DataFrame(summaries)
    findings = []
    for seed, rows in diagnostics.groupby("seed"):
        stages = rows.set_index("stage")["classifier_state"].to_dict()
        if stages.get("parent") == "one_class":
            onset = "present_before_recovery"
        elif stages.get("parent") == "two_classes" and "one_class" in [stages.get("recovered_0"), stages.get("recovered_40")]:
            onset = "observed_after_recovery"
        else:
            onset = "unresolved_or_not_observed"
        findings.append(dict(seed=int(seed), stage_conclusion=onset, observed_stages=stages))
    diagnostics.to_csv(report / "stage_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(report / "stage_predictions.csv", index=False)
    if traces:
        pd.DataFrame(traces).to_csv(report / "parent_parameter_norms.csv", index=False)
    write_json(report / "manifest.json", dict(status="complete" if not missing else "partial",
               evaluation_split="val_b", official_test_evaluated=False, findings=findings, stages_missing=missing))
