"""Validation-only pilot for structured pruning and recovery."""

import argparse
import copy
import csv
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from .data import DATASETS, get_loaders, get_train_transform
from .evaluate import predict_logits
from .metrics import summarize
from .prune import apply_structured_pruning, bn_recal, get_device
from .train_erm import ARCHITECTURES, build_model, classifier_layer, set_seed
from .train_gdro import gdro_step


def balanced_indices(groups, per_group, seed):
    rng = np.random.default_rng(seed)
    pools = [np.flatnonzero(groups == k) for k in range(4)]
    n = min(per_group, *(len(pool) for pool in pools))
    if not n:
        raise ValueError("All four groups must have examples for balanced sampling")
    return np.column_stack([rng.choice(pool, n, replace=False) for pool in pools]).ravel().tolist()


def fit_affine_probe(features, labels):
    scaler = StandardScaler().fit(features)
    classifier = LogisticRegression(C=0.1, max_iter=1000).fit(scaler.transform(features), labels)
    weight = classifier.coef_[0] / scaler.scale_
    bias = float(classifier.intercept_[0] - scaler.mean_ @ weight)
    return torch.from_numpy(weight).float(), bias


def feature_model(model, device):
    backbone = copy.deepcopy(model).to(device).eval()
    if hasattr(backbone, "fc"):
        backbone.fc = nn.Identity()
    else:
        backbone.classifier[-1] = nn.Identity()
    return backbone


def fit_probes(features, labels, groups, seed):
    indices = balanced_indices(groups, len(groups), seed)
    task, bias = fit_affine_probe(features[indices], labels[indices])
    background, _ = fit_affine_probe(features[indices], groups[indices] % 2)
    direction = F.normalize(task, dim=0)
    shortcut = F.normalize(background - torch.dot(background, direction) * direction, dim=0)
    return task, bias, shortcut


def saliency_gradients(teacher, loader, loss, device):
    """Gradient of the sample-mean objective evaluated at the dense parameters."""
    teacher.zero_grad(set_to_none=True)
    for x, y, _ in loader:
        features = teacher(x.to(device))
        (loss(features, y.to(device)).sum() / len(loader.dataset)).backward()
    saved = {name: p.grad.detach().cpu().clone() for name, p in teacher.named_parameters()
             if p.grad is not None}
    teacher.zero_grad(set_to_none=True)
    return saved


def taylor_factory(task_gradients, shortcut_gradients=None, penalty=0.0):
    import torch_pruning as tp

    def factory(model):
        parameters = tuple(model.named_parameters())
        # DepGraph scores the classifier's input dependencies. The calibration
        # objectives use the frozen probes, so the task classifier contributes zero.
        classifier_weight = classifier_layer(model).weight
        classifier_gradient = torch.zeros_like(classifier_weight)
        base = tp.importance.GroupTaylorImportance(normalizer=None)

        def scores(group, gradients):
            try:
                for name, parameter in parameters:
                    parameter.grad = gradients.get(name)
                classifier_weight.grad = classifier_gradient
                score = base(group)
                return None if score is None else score / score.mean().clamp_min(1e-12)
            finally:
                for _, parameter in parameters:
                    parameter.grad = None

        def importance(group):
            task = scores(group, task_gradients)
            if task is None or not penalty:
                return task
            shortcut = scores(group, shortcut_gradients)
            return task if shortcut is None else task - penalty * shortcut

        return importance

    return factory


def recover_gdro(base, teacher, train_ds, recovery, task, bias, args, seed, device):
    set_seed(seed)
    model = copy.deepcopy(base).to(device).train()
    counts = np.bincount(train_ds.group, minlength=4)
    samples = args.recovery_samples or len(train_ds)
    sampler = WeightedRandomSampler(1.0 / counts[train_ds.group], samples, replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    loader = DataLoader(train_ds, sampler=sampler, batch_size=args.batch_size,
                        num_workers=args.num_workers)
    projection = None
    features = []
    hook = None
    parameters = list(model.parameters())
    if recovery == "ird":
        head = classifier_layer(model)
        projection = nn.Linear(head.in_features, 1).to(device)
        parameters.extend(projection.parameters())
        hook = head.register_forward_pre_hook(lambda _, inputs: features.append(inputs[0]))
    opt = torch.optim.SGD(parameters, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    q = torch.full((4,), 0.25, device=device)
    try:
        for _ in range(args.epochs):
            for x, y, g in loader:
                x, y, g = x.to(device), y.to(device), g.to(device)
                auxiliary = None
                if recovery != "ft_gdro":
                    with torch.no_grad():
                        target = teacher(x) @ task + bias

                    def auxiliary(logits):
                        if projection is not None:
                            return args.distill_weight * F.mse_loss(projection(features.pop()).flatten(), target)
                        margin = logits[:, 1] - logits[:, 0]
                        return args.distill_weight * 4.0 * F.binary_cross_entropy_with_logits(
                            margin / 2.0, (target / 2.0).sigmoid())

                q = gdro_step(model, x, y, g, q, 0.01, 1.0, counts, opt, auxiliary_loss=auxiliary)
    finally:
        if hook is not None:
            hook.remove()
    return model.eval()


@torch.no_grad()
def inference_budget(model):
    """Parameters and convolution/linear multiply-accumulates for a 224px input."""
    macs = 0

    def count(module, _, output):
        nonlocal macs
        macs += output.numel() * module.weight[0].numel()

    hooks = [layer.register_forward_hook(count) for layer in model.modules()
             if isinstance(layer, (nn.Conv2d, nn.Linear))]
    try:
        model.eval()(torch.zeros(1, 3, 224, 224))
    finally:
        for hook in hooks:
            hook.remove()
    return sum(p.numel() for p in model.parameters()), macs


def run_seed(args, seed, device, write_row, write_predictions=None):
    set_seed(seed)
    loaders = get_loaders(args.data_root, args.batch_size, args.num_workers, seed,
                          val_split_path=args.val_split_path, dataset=args.dataset, strict_split=True)
    train = loaders["train"].dataset
    eval_a, eval_b = loaders["val_a"], loaders["val_b"]
    validation_indices = np.asarray(eval_a.dataset.indices)
    if args.validation_per_group:
        def reduced_val(loader):
            subset = loader.dataset
            groups = subset.dataset.group[subset.indices]
            idx = balanced_indices(groups, args.validation_per_group, 123)
            return DataLoader(Subset(subset, idx), batch_size=args.batch_size, num_workers=args.num_workers), idx

        eval_a, selected = reduced_val(eval_a)
        eval_b, _ = reduced_val(eval_b)
        validation_indices = validation_indices[selected]
    dense = build_model(args.architecture, pretrained=False).eval()
    dense.load_state_dict(torch.load(args.ckpt_dir / f"{args.teacher}_seed{seed}.pt",
                                     map_location="cpu", weights_only=True))
    teacher = feature_model(dense, device)
    dense_val_b = predict_logits(teacher, eval_b, device)
    task, bias, shortcut = fit_probes(*dense_val_b, seed)
    task, shortcut = task.to(device), shortcut.to(device)
    budgets = {}

    def record(model, criterion, recovery):
        model.cpu()
        if criterion not in budgets:
            budgets[criterion] = inference_budget(model)
        params, macs = budgets[criterion]
        backbone = teacher if criterion == "dense" else feature_model(model, device)
        f_a, y_a, g_a = predict_logits(backbone, eval_a, device)
        with torch.no_grad():
            native = classifier_layer(model)(torch.from_numpy(f_a)).argmax(dim=1).numpy()
        write_row(seed, criterion, recovery, "native", params, macs, summarize(native, y_a, g_a))
        # Fixed-C refit on val_b. Eval_a is never used to fit the head.
        f_b, y_b, g_b = dense_val_b if criterion == "dense" else predict_logits(backbone, eval_b, device)
        idx = balanced_indices(g_b, len(g_b), seed)
        w, b = fit_affine_probe(f_b[idx], y_b[idx])
        dfr = (f_a @ w.numpy() + b > 0).astype(int)
        write_row(seed, criterion, recovery, "dfr_fixed_c", params, macs,
                  summarize(dfr, y_a, g_a))
        if write_predictions is not None:
            write_predictions(seed, criterion, recovery, validation_indices, y_a, g_a, native, dfr)

    record(dense, "dense", "none")
    balanced = balanced_indices(train.group, args.calibration_per_group, seed)
    uniform = np.random.default_rng(seed).choice(len(train), len(balanced), replace=False).tolist()

    def calibration(indices):
        return DataLoader(Subset(train, indices), batch_size=args.batch_size, num_workers=args.num_workers)

    print(json.dumps({"seed": seed, "balanced_calibration": balanced, "uniform_calibration": uniform}),
          flush=True)
    pooled_loader = calibration(uniform)
    balanced_loader = calibration(balanced)

    def binary_loss(score, labels):
        return F.binary_cross_entropy_with_logits(score, labels.float(), reduction="none")

    pooled_grad = probe_grad = shortcut_grad = None
    if "taylor_pooled" in args.criteria:
        head = copy.deepcopy(classifier_layer(dense)).to(device).requires_grad_(False)
        pooled_grad = saliency_gradients(
            teacher, pooled_loader, lambda f, y: F.cross_entropy(head(f), y, reduction="none"), device,
        )
    if any(c in args.criteria for c in ("taylor_probe", "isgp")):
        probe_grad = saliency_gradients(teacher, balanced_loader,
                                       lambda f, y: binary_loss(f @ task + bias, y), device)
    if "isgp" in args.criteria:
        shortcut_grad = saliency_gradients(teacher, balanced_loader,
                                          lambda f, _: 0.5 * (f @ shortcut).square(), device)
    factories = {
        "taylor_pooled": taylor_factory(pooled_grad),
        "taylor_probe": taylor_factory(probe_grad),
        "isgp": taylor_factory(probe_grad, shortcut_grad, args.shortcut_penalty),
    }
    teacher.requires_grad_(False)
    recovery_data = train
    if args.augment:
        recovery_data = copy.copy(train)
        recovery_data.transform = get_train_transform(True)
    for criterion in args.criteria:
        base = apply_structured_pruning(dense, args.sparsity, torch.zeros(1, 3, 224, 224),
                                        criterion=criterion, train_ds=train, device=device, seed=seed,
                                        max_per_group=args.calibration_per_group,
                                        importance_factory=factories.get(criterion))
        if base is None:
            raise RuntimeError("Install torch-pruning to run the pilot")
        for recovery in args.recoveries:
            if recovery == "none":
                model = base
            elif recovery in ("bn", "bn_gb"):
                loader = pooled_loader if recovery == "bn" else balanced_loader
                model = bn_recal(copy.deepcopy(base), loader, device)
            else:
                model = recover_gdro(base, teacher, recovery_data, recovery, task, bias, args, seed, device)
            record(model, criterion, recovery)
            del model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--dataset", choices=DATASETS, default="waterbirds")
    ap.add_argument("--architecture", choices=ARCHITECTURES, default="resnet18")
    ap.add_argument("--val_split_path", required=True)
    ap.add_argument("--ckpt_dir", type=Path, default=Path("checkpoints"))
    ap.add_argument("--results_csv", type=Path, required=True)
    ap.add_argument("--predictions_csv", type=Path, help="save paired per-image val_a predictions")
    ap.add_argument("--require_cuda", action="store_true")
    ap.add_argument("--teacher", choices=("erm", "gdro"), default="gdro")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sparsity", type=float, default=0.4)
    ap.add_argument("--criteria", nargs="+", default=["l1", "taylor_pooled", "taylor_minimax", "taylor_probe", "isgp"],
                    choices=("l1", "taylor_pooled", "taylor_bal", "taylor_minimax", "taylor_probe", "isgp"))
    ap.add_argument("--recoveries", nargs="+", default=["none", "bn", "bn_gb", "ft_gdro", "logit_kd", "ird"],
                    choices=("none", "bn", "bn_gb", "ft_gdro", "logit_kd", "ird"))
    ap.add_argument("--calibration_per_group", type=int, default=56)
    ap.add_argument("--recovery_samples", type=int, default=0, help="0 uses a full training epoch")
    ap.add_argument("--validation_per_group", type=int, default=0,
                    help="cap both validation halves for smoke tests only")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--cpu_threads", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--shortcut_penalty", type=float, default=0.5)
    ap.add_argument("--distill_weight", type=float, default=0.1)
    ap.add_argument("--augment", action="store_true", help="augment recovery images only")
    args = ap.parse_args()
    if not (0 < args.sparsity < 1 and args.batch_size >= 4 and args.epochs > 0
            and args.calibration_per_group > 0 and args.recovery_samples >= 0 and args.validation_per_group >= 0
            and args.shortcut_penalty >= 0 and args.distill_weight >= 0 and args.lr > 0
            and args.cpu_threads > 0 and args.num_workers >= 0):
        ap.error("invalid pruning ratio, batch size, epoch count, sample count, or optimization setting")
    if args.batch_size % 4:
        ap.error("batch size must be a multiple of four for the balanced BatchNorm control")
    if not Path(args.val_split_path).is_file():
        ap.error("provide an existing frozen validation split")
    for seed in args.seeds:
        if not (args.ckpt_dir / f"{args.teacher}_seed{seed}.pt").is_file():
            ap.error(f"missing {args.teacher} checkpoint for seed {seed} in {args.ckpt_dir}")
    torch.set_num_threads(args.cpu_threads)
    device = get_device()
    if args.require_cuda and device != "cuda":
        ap.error("CUDA GPU required. Enable the GPU accelerator before running the notebook")
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.predictions_csv is not None:
        args.predictions_csv.parent.mkdir(parents=True, exist_ok=True)
        if args.predictions_csv.exists():
            ap.error("choose a new predictions CSV path")
    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as files:
        f = files.enter_context(args.results_csv.open("x", newline="", encoding="utf-8"))
        columns = ["dataset", "architecture", "teacher", "seed", "split", "criterion", "sparsity", "recovery", "head",
                   "validation_per_group", "calibration_per_group", "recovery_samples", "epochs",
                   "parameters", "conv_linear_macs", "overall", "g0", "g1", "g2", "g3", "wga"]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()

        prediction_writer = None
        if args.predictions_csv is not None:
            prediction_file = files.enter_context(args.predictions_csv.open("x", newline="", encoding="utf-8"))
            prediction_writer = csv.writer(prediction_file)
            prediction_writer.writerow(["seed", "criterion", "recovery", "val_index", "label", "group",
                                        "native", "dfr_fixed_c"])

        def write_predictions(seed, criterion, recovery, indices, labels, groups, native, dfr):
            prediction_writer.writerows((seed, criterion, recovery, i, y, g, p, q)
                                        for i, y, g, p, q in zip(indices, labels, groups, native, dfr))
            prediction_file.flush()

        def write_row(seed, criterion, recovery, head, parameters, macs, metrics):
            writer.writerow(dict(dataset=args.dataset, architecture=args.architecture,
                                 teacher=args.teacher, seed=seed, split="val_a",
                                 criterion=criterion, sparsity=0 if criterion == "dense" else args.sparsity,
                                 validation_per_group=args.validation_per_group,
                                 calibration_per_group=args.calibration_per_group,
                                 recovery_samples=args.recovery_samples, epochs=args.epochs,
                                 recovery=recovery, head=head, parameters=parameters,
                                 conv_linear_macs=macs, **metrics))
            f.flush()
            print(f"seed={seed} {criterion}/{recovery}/{head}: WGA={metrics['wga']:.2%}", flush=True)

        started = time.perf_counter()
        print(json.dumps(vars(args), default=str), flush=True)
        for seed in args.seeds:
            run_seed(args, seed, device, write_row, write_predictions if prediction_writer is not None else None)
        print(f"Completed in {time.perf_counter() - started:.1f}s on {device}", flush=True)


if __name__ == "__main__":
    main()
