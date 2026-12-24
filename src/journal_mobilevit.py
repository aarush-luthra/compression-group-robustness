"""Matched MobileViTv3-XS Waterbirds development pilot."""

import copy
import hashlib
import itertools
import json
import math
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import timm
import torch
import torch_pruning as tp
from timm.models.byobnet import BottleneckBlock
from torch import nn

from .data import get_loaders, get_train_transform
from .journal_matched import file_hash, run_arm, write_json
from .journal_pilot import inference_budget
from .train_erm import set_seed
from .train_gdro import build_balanced_train_loader, gdro_step


SEEDS = (3, 4, 5, 6, 7)
LEVELS = (0, 40)
HEADS = ("native", "dfr_l1_20", "intercept_only")
RECOVERY = SimpleNamespace(epochs=5, batch_size=32, num_workers=2, lr=1e-4)
TEACHER = dict(epochs=30, batch_size=64, num_workers=2, lr=1e-3, weight_decay=0.3)
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20261225


class MobileWaterbirds(nn.Module):
    def __init__(self, imagenet_state):
        super().__init__()
        self.backbone = timm.create_model("mobilevitv3_xs.cvnets_in1k", pretrained=False)
        self.backbone.load_state_dict(imagenet_state, strict=True)
        self.fc = nn.Linear(self.backbone.num_features, 2)
        self.backbone.reset_classifier(0)

    def forward(self, images):
        return self.fc(self.backbone(images))


def prune_bottlenecks(dense, amount, example=None):
    """Prune one internal channel group per MobileNet-style inverted residual."""
    pruned = copy.deepcopy(dense).cpu().eval()
    manifest, hooks = {}, []
    try:
        for name, block in pruned.named_modules():
            if not isinstance(block, BottleneckBlock):
                continue
            expand, depth, project = (block.conv1_1x1, block.conv2_kxk, block.conv3_1x1)
            width = expand.conv.out_channels
            if (expand.conv.groups != 1 or depth.conv.in_channels != width
                    or depth.conv.groups != width or depth.conv.out_channels != width
                    or project.conv.in_channels != width or project.conv.groups != 1
                    or not isinstance(expand.bn, nn.BatchNorm2d) or not isinstance(depth.bn, nn.BatchNorm2d)
                    or not isinstance(block.attn, nn.Identity) or not isinstance(block.conv2b_kxk, nn.Identity)):
                raise ValueError(f"Unexpected channel dependencies in {name}")
            removed_n = math.floor(width * amount)
            ranking = expand.conv.weight.detach().abs().flatten(1).sum(1)
            removed = sorted(torch.argsort(ranking, stable=True)[:removed_n].tolist())
            if removed:
                tp.prune_conv_out_channels(expand.conv, removed)
                tp.prune_batchnorm_out_channels(expand.bn, removed)
                tp.prune_depthwise_conv_out_channels(depth.conv, removed)
                tp.prune_batchnorm_out_channels(depth.bn, removed)
                tp.prune_conv_in_channels(project.conv, removed)
            manifest[name] = dict(before=width, after=width-removed_n, removed=removed)
        if len(manifest) != 7 or not any(r["removed"] for r in manifest.values()):
            raise ValueError(f"Expected seven prunable XS inverted residuals, found {len(manifest)}")
        if example is not None:
            masked = copy.deepcopy(dense).eval()
            for name, record in manifest.items():
                def mask_removed(_module, inputs, removed=record["removed"]):
                    x = inputs[0].clone()
                    x[:, removed] = 0
                    return (x,)
                target = masked.get_submodule(name).conv3_1x1.conv
                hooks.append(target.register_forward_pre_hook(mask_removed))
            with torch.inference_mode():
                torch.testing.assert_close(pruned(example), masked(example), atol=2e-5, rtol=2e-4)
    finally:
        for hook in hooks:
            hook.remove()
    return pruned, manifest


def preflight(state, train):
    set_seed(SEEDS[0])
    dense = MobileWaterbirds(state).eval()
    representatives = [int(np.flatnonzero(train.group == group)[0]) for group in range(4)]
    x, y, g = zip(*(train[i] for i in representatives))
    images = torch.stack(x)
    compact, manifest = prune_bottlenecks(dense, 0.4, images)
    p0, m0 = inference_budget(dense)
    p1, m1 = inference_budget(compact)
    if not (p1 < p0 and m1 < m0):
        raise ValueError("Physical deletion must reduce both parameter and conv/linear MAC counts")
    gpu_peaks = {}
    for model, stage, batch_size in ((dense, "parent", TEACHER["batch_size"]),
                                     (compact, "pruned_recovery", RECOVERY.batch_size)):
        model.cuda().eval()
        with torch.inference_mode():
            device_batch = images.cuda()
            logits = model(device_batch)
            if logits.shape != (4, 2) or not torch.isfinite(logits).all():
                raise ValueError("MobileViTv3 forward produced invalid logits")
            features = model.backbone(device_batch)
            torch.testing.assert_close(model.fc(features), logits)
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=RECOVERY.lr)
        q = torch.full((4,), 0.25, device="cuda")
        repeat = batch_size // len(images)
        torch.cuda.reset_peak_memory_stats()
        gdro_step(model, device_batch.repeat(repeat, 1, 1, 1),
                  torch.tensor(y, device="cuda").repeat(repeat), torch.tensor(g, device="cuda").repeat(repeat),
                  q, 0.01, 1.0, np.bincount(train.group, minlength=4), opt)
        grad = model.fc.weight.grad
        if grad is None or not torch.isfinite(grad).all() or not grad.abs().any():
            raise ValueError("MobileViTv3 backward produced invalid classifier gradients")
        gpu_peaks[stage] = dict(batch_size=batch_size, peak_allocated_bytes=torch.cuda.max_memory_allocated())
        model.cpu()
    return dict(status="passed", dense_parameters=p0, pruned_parameters=p1, dense_conv_linear_macs=m0,
                pruned_conv_linear_macs=m1, removed_mac_fraction=1-m1/m0, pruned_blocks=manifest,
                gpu_batch_checks=gpu_peaks)


def train_parent(model, train, data_root, seed, path):
    set_seed(seed)
    loader, counts = build_balanced_train_loader(data_root, batch_size=TEACHER["batch_size"],
                                                num_workers=TEACHER["num_workers"], seed=seed, train_ds=train)
    model.cuda().train()
    opt = torch.optim.SGD(model.parameters(), lr=TEACHER["lr"], weight_decay=TEACHER["weight_decay"], momentum=0.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TEACHER["epochs"])
    q = torch.full((4,), 0.25, device="cuda")
    for epoch in range(1, TEACHER["epochs"]+1):
        for batch in loader:
            x, y, g = (a.cuda(non_blocking=True) for a in batch)
            q = gdro_step(model, x, y, g, q, 0.01, 1.0, counts, opt)
        scheduler.step()
        if not torch.isfinite(q).all():
            raise RuntimeError(f"Seed {seed}: nonfinite group weights at parent epoch {epoch}")
        print(f"Seed {seed}: parent epoch {epoch}/{TEACHER['epochs']}", flush=True)
    pending = path.with_suffix(".tmp")
    torch.save(model.cpu().eval().state_dict(), pending)
    pending.replace(path)


def run_models(data_root, split_path, state_path, work, seeds):
    loaders = get_loaders(data_root, RECOVERY.batch_size, RECOVERY.num_workers, val_split_path=split_path, strict_split=True)
    train = loaders["train"].dataset
    train.transform = get_train_transform(True)
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    check = preflight(state, train)
    write_json(work / "preflight.json", check)
    print(json.dumps({k:v for k,v in check.items() if k!="pruned_blocks"}), flush=True)
    n_train = len(train)
    if n_train != 4795:
        raise ValueError(f"Unexpected Waterbirds training count: {n_train}")
    weights = torch.as_tensor(1 / np.bincount(train.group, minlength=4)[train.group])
    for seed in seeds:
        set_seed(seed)
        model = MobileWaterbirds(state)
        parent = work / f"parent_seed{seed}.pt"
        if parent.exists():
            model.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True), strict=True)
            model.eval()
        else:
            train_parent(model, train, data_root, seed, parent)
        pruned, structure = prune_bottlenecks(model, .4)
        write_json(work / f"pruning_seed{seed}.json", structure)
        generator = torch.Generator().manual_seed(seed)
        draws = torch.multinomial(weights, RECOVERY.epochs*n_train, replacement=True,
                                  generator=generator).numpy().reshape(RECOVERY.epochs,n_train)
        np.save(work / f"seed{seed}_training_draws.npy", draws)
        for level, base in zip(LEVELS, (model, pruned)):
            run_arm(RECOVERY, seed, file_hash(parent), base, train, loaders, draws, level, "gdro", work)


def contrasts(predictions, seeds, ids, groups):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    pools = [np.flatnonzero(groups == g) for g in range(4)]
    draws = [rng.choice(pool, size=(BOOTSTRAPS,len(pool)), replace=True) for pool in pools]
    seed_draws = rng.integers(len(seeds), size=(len(seeds),BOOTSTRAPS))
    points, examples = {}, {}
    for (level, head), frame in predictions.groupby(["pruning_pct","head"]):
        if head not in HEADS:
            continue
        matrix = frame.pivot(index="seed",columns="val_index",values="correct").loc[seeds,ids].to_numpy(dtype=bool)
        points[level,head] = np.minimum.reduce([matrix[:,p].mean(axis=1) for p in pools])
        examples[level,head] = np.minimum.reduce([matrix[:,p].mean(axis=-1) for p in draws])
    individual, summary = [], []
    for head in HEADS[1:]:
        for scope in ("dense","pruned","pruned_minus_dense"):
            def effect(v):
                a = v[0,head] - v[0,"native"]
                b = v[40,head] - v[40,"native"]
                return {"dense":a,"pruned":b,"pruned_minus_dense":b-a}[scope]
            obs = 100*effect(points)
            boot = 100*effect(examples)
            lo, hi = np.quantile(boot.mean(axis=0), [.025,.975])
            crossed = (np.quantile(boot[seed_draws,np.arange(BOOTSTRAPS)].mean(axis=0), [.025,.975])
                       if len(seeds) > 1 else (None,None))
            common = dict(head=head,scope=scope,primary=head=="dfr_l1_20" and scope=="pruned_minus_dense")
            individual.extend(dict(**common,seed=s,effect_pp=v) for s,v in zip(seeds,obs))
            summary.append(dict(**common,n_seeds=len(seeds),mean_pp=obs.mean(),example_low_pp=lo,example_high_pp=hi,
                                crossed_low_pp=crossed[0],crossed_high_pp=crossed[1]))
    return pd.DataFrame(summary), pd.DataFrame(individual)


def export(work, split, metadata, report_dir):
    predictions, metrics, budgets, transitions, seeds = [], [], [], [], []
    report_dir.mkdir(exist_ok=True)
    val = pd.read_csv(metadata).query("split == 1").reset_index(drop=True)
    ids = sorted(split["val_a"])
    truth = val.loc[ids,"y"].to_numpy()
    groups = 2*truth + val.loc[ids,"place"].to_numpy()
    for seed in SEEDS:
        arms = [work / f"seed{seed}_{l:02d}_gdro" for l in LEVELS]
        if not all((p / "complete.json").is_file() for p in arms):
            continue
        seeds.append(seed)
        draw_array = np.load(work / f"seed{seed}_training_draws.npy", allow_pickle=False)
        schedule = hashlib.sha256(draw_array.tobytes()).hexdigest()
        if draw_array.shape != (5,4795):
            raise ValueError(f"Unexpected recovery draws for seed {seed}")
        pair = []
        for level, arm in zip(LEVELS,arms):
            b = json.loads((arm / "backbone_complete.json").read_text())
            if (b["seed"],b["pruning_pct"],b["recovery"]) != (seed,level,"gdro"):
                raise ValueError(f"Arm identity mismatch at {arm}")
            if (b["parent_sha256"] != file_hash(work / f"parent_seed{seed}.pt")
                    or b["schedule_sha256"] != schedule or b["updates"] != 750 or b["train_samples"] != 23975):
                raise ValueError(f"Recovery budget or parent mismatch at {arm}")
            if file_hash(arm / "features.npz") != b["features_sha256"] or file_hash(arm / "recovered.pt") != b["checkpoint_sha256"]:
                raise ValueError(f"Cached arm provenance changed at {arm}")
            for name, digest in json.loads((arm / "complete.json").read_text()).items():
                if file_hash(arm / name) != digest:
                    raise ValueError(f"Head output changed at {arm / name}")
            pair.append(b)
            predictions.append(pd.read_csv(arm / "predictions.csv"))
            metrics.append(pd.read_csv(arm / "metrics.csv"))
            transitions.append(pd.read_csv(arm / "group_transitions.csv"))
            shutil.copyfile(arm / "head_fitting.json", report_dir / f"{arm.name}_head_fitting.json")
        if any(pair[0][k] <= pair[1][k] for k in ("parameters","conv_linear_macs")):
            raise ValueError(f"Noncompact pruned model for seed {seed}")
        budgets.extend(pair)
        shutil.copyfile(work / f"pruning_seed{seed}.json", report_dir / f"pruning_seed{seed}.json")
    if not seeds:
        raise ValueError("No matched seed completed")
    preds = pd.concat(predictions, ignore_index=True)
    met = pd.concat(metrics, ignore_index=True)
    keys = ["seed","pruning_pct","head"]
    expected = set(itertools.product(seeds,LEVELS,met["head"].unique()))
    if met.duplicated(keys).any() or expected != set(met[keys].itertuples(index=False,name=None)):
        raise ValueError("Missing or duplicate metric arms")
    if not np.isfinite(preds.raw_margin).all() or preds.duplicated(keys+["val_index"]).any():
        raise ValueError("Invalid prediction rows")
    for _, frame in preds.sort_values("val_index").groupby(keys):
        np.testing.assert_array_equal(frame.val_index, ids)
        np.testing.assert_array_equal(frame.label, truth)
        np.testing.assert_array_equal(frame.group, groups)
    preds["correct"] = preds.predicted == preds.label
    check = preds.groupby(keys+["group"]).correct.mean().unstack().sort_index()
    np.testing.assert_allclose(check, met.set_index(keys).sort_index()[["g0","g1","g2","g3"]])
    np.testing.assert_allclose(check.min(axis=1), met.set_index(keys).sort_index().wga)
    summary, paired = contrasts(preds,seeds,ids,groups)
    for name, frame in dict(validation_metrics=met, validation_predictions=preds,
                            group_transitions=pd.concat(transitions,ignore_index=True),
                            backbone_budgets=pd.DataFrame(budgets), paired_contrasts=summary,
                            per_seed_contrasts=paired).items():
        frame.to_csv(report_dir / f"{name}.csv",index=False)
    print(summary.to_string(index=False))
    return seeds
