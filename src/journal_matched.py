"""Kaggle development study of the structured pruning and head-refit interaction."""

import argparse
import copy
import csv
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from .data import get_loaders, get_train_transform
from .evaluate import predict_logits
from .journal_heads import AffineHead, C_GRID, GDRO_GRID, REFIT_COUNTS, fit_heads
from .journal_pilot import feature_model, inference_budget
from .metrics import summarize
from .prune import apply_structured_pruning, build_resnet18_fp32, save_structured_ckpt
from .train_erm import set_seed
from .train_gdro import gdro_step


RECOVERIES = ("erm", "gdro")
LEVELS = (0, 40)
PRIMARY_HEAD = "dfr_l1_20"
HEADS = ("native", "dfr_fixed_c", *(f"dfr_{p}_{n}" for p in ("l1", "l2") for n in REFIT_COUNTS),
         "dfr_l1_1_common_c", "dfr_l1_5_common_c",
         "last_layer_gdro", "intercept_only", "interpolation")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def recover(model, train, draws, objective, seed, args):
    """Use identical image draws and augmentation RNG in all matched arms."""
    set_seed(seed)
    counts = np.bincount(train.group, minlength=4)
    model = copy.deepcopy(model).cuda().train()
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    aug_generator = torch.Generator().manual_seed(seed)
    q = torch.full((len(counts),), 1 / len(counts), device="cuda")
    updates = 0
    for epoch, epoch_draws in enumerate(draws, 1):
        loader = DataLoader(train, batch_size=args.batch_size, sampler=epoch_draws.tolist(),
                            num_workers=args.num_workers, pin_memory=True, generator=aug_generator)
        for x, y, g in loader:
            x, y, g = (batch.cuda(non_blocking=True) for batch in (x, y, g))
            if objective == "gdro":
                q = gdro_step(model, x, y, g, q, 0.01, 1.0, counts, opt)
            else:
                opt.zero_grad()
                F.cross_entropy(model(x), y).backward()
                opt.step()
            updates += 1
        print(f"    {objective} recovery epoch {epoch}/{len(draws)}, {updates} updates", flush=True)
    return model.cpu().eval(), updates


def cache_backbone(model, loaders):
    weight = (model.fc.weight[1] - model.fc.weight[0]).detach().numpy().copy()
    bias = (model.fc.bias[1] - model.fc.bias[0]).item()
    backbone = feature_model(model, "cuda")
    cache = {"native_weight": weight, "native_bias": np.array(bias)}
    for part in ("val_a", "val_b"):
        loader = loaders[part]
        features, labels, groups = predict_logits(backbone, loader, "cuda")
        cache.update({f"{part}_x": features, f"{part}_y": labels, f"{part}_g": groups,
                      f"{part}_id": np.asarray(loader.dataset.indices),
                      f"{part}_native_margin": features @ weight + bias})
    return cache


def audit_pruning_stage(model, loader, seed, level, work):
    """Score the inherited classifier before any recovery updates."""
    x, _, _ = next(iter(loader))
    with torch.inference_mode():
        probe = x[:4].cuda()
        backbone = feature_model(model, "cuda")
        actual = model.cuda()(probe).cpu()
        reconstructed = model.fc(backbone(probe)).cpu()
        torch.testing.assert_close(actual, reconstructed, rtol=1e-4, atol=1e-5)
    logits, labels, groups = predict_logits(model, loader, "cuda")
    model.cpu()
    params, macs = inference_budget(model)
    layers = {
        name: {"in": layer.in_channels, "out": layer.out_channels}
        for name, layer in model.named_modules() if isinstance(layer, torch.nn.Conv2d)
    }
    layers["fc"] = {"in": model.fc.in_features, "out": model.fc.out_features}
    write_json(work / f"seed{seed}_{level:02d}_before_recovery.json", dict(
        seed=seed, pruning_pct=level, stage="parent" if level == 0 else "immediate_prune",
        parameters=params, conv_linear_macs=macs, widths=layers,
        **summarize(logits.argmax(axis=1), labels, groups),
    ))


def score_heads(cache):
    training = tuple(cache[f"val_b_{key}"] for key in ("x", "y", "g"))
    native = AffineHead(cache["native_weight"], cache["native_bias"].item())
    with threadpool_limits(limits=1):
        heads, meta = fit_heads(training, native, int(cache["seed"]))
    x, y, g = (cache[f"val_a_{key}"] for key in ("x", "y", "g"))
    rows, predictions, diagnostics = [], [], []
    native_pred = (cache["val_a_native_margin"] > 0).astype(int)
    for name, head in heads.items():
        margin = head(x)
        pred = (margin > 0).astype(int)
        result = summarize(pred, y, g)
        row = dict(head=name, **result)
        row["mean_group_accuracy"] = float(np.mean([row[f"g{k}"] for k in range(4)]))
        row["worst_groups"] = "|".join(str(k) for k in range(4) if row[f"g{k}"] == row["wga"])
        row["worst_best_gap"] = max(row[f"g{k}"] for k in range(4)) - row["wga"]
        norm = max(float(np.linalg.norm(head.weight)), 1e-12)
        meta.setdefault("heads_raw_coordinates", {})[name] = dict(weight=head.weight.tolist(), bias=head.bias)
        signed_margin = (2 * y - 1) * margin / norm
        for k in range(4):
            mask = g == k
            row[f"n{k}"] = int(mask.sum())
            diagnostics.append(dict(
                head=name, group=k, n=int(mask.sum()), accuracy=row[f"g{k}"],
                delta_vs_native=float(np.mean(pred[mask] == y[mask]) - np.mean(native_pred[mask] == y[mask])),
                wrong_to_right=int(np.sum(mask & (native_pred != y) & (pred == y))),
                right_to_wrong=int(np.sum(mask & (native_pred == y) & (pred != y))),
                signed_margin_p10=float(np.percentile(signed_margin[mask], 10)),
                signed_margin_p25=float(np.percentile(signed_margin[mask], 25)),
                signed_margin_p50=float(np.median(signed_margin[mask])),
            ))
        rows.append(row)
        predictions.extend(dict(head=name, val_index=i, label=a, group=b, predicted=c, raw_margin=d)
                           for i, a, b, c, d in zip(cache["val_a_id"], y, g, pred, margin))
    return rows, predictions, diagnostics, meta


def run_arm(args, seed, parent, base, train, loaders, draws, level, objective, work):
    directory = work / f"seed{seed}_{level:02d}_{objective}"
    directory.mkdir(exist_ok=True)
    cache_path = directory / "features.npz"
    if not (directory / "backbone_complete.json").exists():
        started = time.perf_counter()
        model, updates = recover(base, train, draws, objective, seed, args)
        params, macs = inference_budget(model)
        cache = cache_backbone(model, loaders)
        cache["seed"] = np.array(seed)
        np.savez_compressed(cache_path, **cache)
        save_structured_ckpt(model, str(directory / "recovered.pt"))
        write_json(directory / "backbone_complete.json", dict(
            seed=seed, pruning_pct=level, recovery=objective, updates=updates,
            train_samples=int(draws.size), parameters=params, conv_linear_macs=macs,
            parent_sha256=parent, schedule_sha256=hashlib.sha256(draws.tobytes()).hexdigest(),
            features_sha256=file_hash(cache_path), checkpoint_sha256=file_hash(directory / "recovered.pt"),
            backbone_seconds=time.perf_counter() - started,
        ))
        del model
    budget = json.loads((directory / "backbone_complete.json").read_text())
    if (budget["features_sha256"] != file_hash(cache_path)
            or budget["checkpoint_sha256"] != file_hash(directory / "recovered.pt")):
        raise ValueError(f"Cached backbone files have changed: {directory}")
    if not (directory / "complete.json").exists():
        with np.load(cache_path, allow_pickle=False) as archive:
            rows, predictions, diagnostics, meta = score_heads(archive)
        identifiers = dict(seed=seed, pruning_pct=level, recovery=objective)
        files = {"metrics.csv": rows, "predictions.csv": predictions, "group_transitions.csv": diagnostics}
        for filename, contents in files.items():
            write_csv(directory / filename, [{**identifiers, **row} for row in contents])
        write_json(directory / "head_fitting.json", meta)
        write_json(directory / "complete.json",
                   {name: file_hash(directory / name) for name in (*files, "head_fitting.json")})
    print(f"Completed {directory.name}", flush=True)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("This study requires a Kaggle CUDA GPU")
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    work = args.out_dir
    work.mkdir(parents=True, exist_ok=True)
    metadata = ("metadata.csv",) if args.dataset == "waterbirds" else (
        "list_attr_celeba.txt", "list_eval_partition.txt",
    )
    manifest = {
        "dataset": args.dataset, "architecture": "resnet18", "parent_objective": "gdro",
        "pruning": "DepGraph L1 channel magnitude", "levels_pct": list(args.levels),
        "recovery_objectives": list(RECOVERIES), "training_sampler": "shared group-balanced replacement draws",
        "seed_universe": list(args.all_seeds), "epochs": args.epochs, "batch_size": args.batch_size,
        "recovery_samples": args.recovery_samples,
        "lr": args.lr, "weight_decay": 1e-4, "momentum": 0.9, "augmentation": True,
        "num_workers": args.num_workers, "cpu_threads": args.cpu_threads, "gdro_eta": 0.01,
        "gdro_group_adjustment": 1.0, "fit_split": "val_b", "score_split": "val_a",
        "primary_head": PRIMARY_HEAD, "C_grid": list(C_GRID), "refit_counts": list(REFIT_COUNTS),
        "layer_gdro_grid": [list(pair) for pair in GDRO_GRID], "inner_folds": 3, "fold_seed": 123,
        "parent_sha256": {str(s): file_hash(args.ckpt_dir / f"gdro_seed{s}.pt") for s in args.all_seeds},
        "val_split_sha256": file_hash(args.val_split_path),
        "data_metadata_sha256": {name: file_hash(args.data_root / name) for name in metadata},
        "runtime_sha256": file_hash(args.runtime_manifest),
    }
    if args.audit_pruning_stages:
        manifest["pruning_stage_audit"] = True
    path = work / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Existing caches have a different manifest. Use a fresh output directory.")
    write_json(path, manifest)
    loaders = get_loaders(args.data_root, args.batch_size, args.num_workers,
                          val_split_path=args.val_split_path, strict_split=True, dataset=args.dataset)
    train = loaders["train"].dataset
    train.transform = get_train_transform(True)
    counts = np.bincount(train.group, minlength=4)
    weights = torch.as_tensor(1.0 / counts[train.group])
    samples_per_epoch = args.recovery_samples or len(train)
    for seed in args.seeds:
        arms = [(level, objective, work / f"seed{seed}_{level:02d}_{objective}")
                for level, objective in itertools.product(args.levels, RECOVERIES)]
        if all((directory / "complete.json").is_file() for _, _, directory in arms):
            continue
        generator = torch.Generator().manual_seed(seed)
        draws = torch.multinomial(weights, args.epochs * samples_per_epoch, replacement=True,
                                  generator=generator).numpy().reshape(args.epochs, samples_per_epoch)
        np.save(work / f"seed{seed}_training_draws.npy", draws)
        dense = build_resnet18_fp32(args.ckpt_dir / f"gdro_seed{seed}.pt")
        for level in args.levels:
            pending = [(objective, directory) for arm_level, objective, directory in arms
                       if arm_level == level and not (directory / "complete.json").is_file()]
            if not pending:
                continue
            base = dense if level == 0 else apply_structured_pruning(dense, level / 100, torch.zeros(1, 3, 224, 224))
            if args.audit_pruning_stages:
                audit_pruning_stage(base, loaders["val_a"], seed, level, work)
            for objective, _ in pending:
                run_arm(args, seed, manifest["parent_sha256"][str(seed)], base,
                        train, loaders, draws, level, objective, work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data_root", "ckpt_dir", "out_dir", "val_split_path", "runtime_manifest"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--dataset", choices=("waterbirds", "celeba"), default="waterbirds")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--all_seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--recovery_samples", type=int, default=0, help="training draws per epoch, or 0 for full length")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--cpu_threads", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--levels", type=int, nargs="+", default=LEVELS)
    parser.add_argument("--audit_pruning_stages", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.cpu_threads) < 1 or args.lr <= 0 or min(args.num_workers, args.recovery_samples) < 0:
        parser.error("use positive epochs, batch size, CPU threads and learning rate, and nonnegative worker and draw counts")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.all_seeds)) != len(args.all_seeds) or not set(args.seeds) <= set(args.all_seeds):
        parser.error("use distinct seeds drawn from the declared seed universe")
    if sorted(set(args.levels)) != list(args.levels) or args.levels[0] != 0 or args.levels[-1] >= 100:
        parser.error("pruning levels must be unique, increasing percentages starting at zero and below 100")
    run(args)


if __name__ == "__main__":
    main()
