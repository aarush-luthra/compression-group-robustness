"""Diagnose Study 09 and rerun matched MobileViTv3 recovery at two parent budgets."""

import json

import numpy as np
import pandas as pd
import torch

from .data import get_loaders, get_train_transform
from .evaluate import predict_logits
from .journal_matched import file_hash, run_arm, write_json
from .journal_mobilevit import BOOTSTRAPS, BOOTSTRAP_SEED, LEVELS, RECOVERY, SEEDS, TEACHER
from .journal_mobilevit import MobileWaterbirds, export, preflight, prune_bottlenecks
from .metrics import summarize
from .train_erm import set_seed
from .train_gdro import build_balanced_train_loader, gdro_step


DURATIONS = (30, 60)
PARENT_WD = 1e-4
MIN_CLASS_SHARE = .05
MIN_WGA = .25


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def inspect_margin(margin, y, groups):
    margin = np.asarray(margin, dtype=np.float64)
    if not np.isfinite(margin).all() or set(groups) != {0, 1, 2, 3}:
        raise ValueError("Invalid or incomplete validation scores")
    pred = (margin > 0).astype(int)
    losses = np.logaddexp(0, -(2*y.astype(float)-1)*margin)
    result = summarize(pred, y, groups)
    share = float(pred.mean())
    result.update(positive_share=share, logit_std=float(margin.std()),
                  logit_span=float(np.ptp(margin)),
                  group_log_losses=[float(losses[groups == g].mean()) for g in range(4)])
    result["viable"] = bool(MIN_CLASS_SHARE <= share <= 1-MIN_CLASS_SHARE and result["wga"] >= MIN_WGA)
    return result


def evaluate(model, loader):
    previous_mode = model.training
    model.eval()
    logits, labels, groups = predict_logits(model, loader, "cuda")
    model.train(previous_mode)
    return inspect_margin(logits[:, 1]-logits[:, 0], labels, groups)


def diagnose_old(state, loader, input_root, expected):
    """Verify and inspect old checkpoints before drawing a training-stage diagnosis."""
    results = []
    for seed, fingerprints in expected.items():
        parents = sorted(input_root.rglob(f"parent_seed{seed}.pt"))
        path = next((p for p in parents if file_hash(p) == fingerprints["parent"]), None)
        if path is None:
            results.append(dict(seed=int(seed), stage="study09_parent", status="unavailable"))
        else:
            model = MobileWaterbirds(state)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            results.append(dict(seed=int(seed), stage="study09_parent", status="verified",
                                **evaluate(model.cuda(), loader)))
            del model
        for level in LEVELS:
            candidates = sorted(input_root.rglob(f"seed{seed}_{level:02d}_gdro/features.npz"))
            cache = next((p for p in candidates if file_hash(p) == fingerprints["features"][str(level)]), None)
            row = dict(seed=int(seed), stage="study09_recovery", pruning_pct=level,
                       status="verified" if cache else "unavailable")
            if cache:
                with np.load(cache, allow_pickle=False) as data:
                    np.testing.assert_array_equal(data["val_b_id"], loader.dataset.indices)
                    row.update(inspect_margin(data["val_b_native_margin"], data["val_b_y"], data["val_b_g"]))
            results.append(row)
    return results


def train_parent(model, train, loader, root, seed, epochs, path, journal):
    set_seed(seed)
    batches, counts = build_balanced_train_loader(root, batch_size=TEACHER["batch_size"],
                                                 num_workers=TEACHER["num_workers"], seed=seed, train_ds=train)
    model.cuda().train()
    opt = torch.optim.SGD(model.parameters(), lr=TEACHER["lr"], weight_decay=PARENT_WD, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    q = torch.full((4,), .25, device="cuda")
    trace = []
    for epoch in range(1, epochs+1):
        for batch in batches:
            x, y, g = (item.cuda(non_blocking=True) for item in batch)
            q = gdro_step(model, x, y, g, q, .01, 1., counts, opt)
        lr = scheduler.get_last_lr()[0]
        scheduler.step()
        if not torch.isfinite(q).all():
            raise RuntimeError(f"Nonfinite parent group weights at epoch {epoch}")
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            row = dict(epoch=epoch, lr=lr, group_weights=q.detach().cpu().tolist(), **evaluate(model, loader))
            trace.append(row)
            write_json(journal, trace)
            print(f"Seed {seed}, schedule {epochs}: epoch {epoch}, val_b WGA {row['wga']:.2%}, "
                  f"waterbird predictions {row['positive_share']:.2%}", flush=True)
    pending = path.with_suffix(".tmp")
    torch.save(model.cpu().eval().state_dict(), pending)
    pending.replace(path)


def run(data_root, split_path, pretrained, work, input_root, selected_seeds, durations, previous=None,
        stop_on_collapsed_pair=False):
    loaders = get_loaders(data_root, RECOVERY.batch_size, RECOVERY.num_workers, val_split_path=split_path,
                          strict_split=True)
    train = loaders["train"].dataset
    train.transform = get_train_transform(True)
    state = torch.load(pretrained, map_location="cpu", weights_only=True)
    if len(train) != 4795:
        raise ValueError("Unexpected Waterbirds training count")
    write_json(work / "preflight.json", preflight(state, train))
    if previous:
        stage = diagnose_old(state, loaders["val_b"], input_root, previous)
        pd.DataFrame(stage).to_csv(work / "study09_stage_diagnosis.csv", index=False)
    weights = torch.as_tensor(1 / np.bincount(train.group, minlength=4)[train.group])
    for seed in selected_seeds:
        generator = torch.Generator().manual_seed(seed)
        draws = torch.multinomial(weights, RECOVERY.epochs*len(train), replacement=True,
                                  generator=generator).numpy().reshape(RECOVERY.epochs, len(train))
        for epochs in durations:
            directory = work / f"epochs{epochs}"
            directory.mkdir(exist_ok=True)
            record = directory / f"seed{seed}_status.json"
            if record.exists():
                if stop_on_collapsed_pair and read_json(record)["status"] != "viable_pair":
                    return
                continue
            current = dict(seed=seed, epochs=epochs)
            model = None
            failure_path = directory / f"seed{seed}_runtime_failure.json"
            failure_path.unlink(missing_ok=True)
            try:
                set_seed(seed)
                model = MobileWaterbirds(state)
                parent = directory / f"parent_seed{seed}.pt"
                transcript = directory / f"seed{seed}_parent_learning.json"
                if parent.exists():
                    model.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True), strict=True)
                else:
                    train_parent(model, train, loaders["val_b"], data_root, seed, epochs, parent, transcript)
                current["parent"] = read_json(transcript)[-1]
                if not current["parent"]["viable"]:
                    write_json(record, dict(**current, status="parent_gate_failed"))
                    print("Parent failed fixed validation gate. Skipping paired recovery:", seed, epochs, flush=True)
                    if stop_on_collapsed_pair:
                        return
                    continue
                pruned, structure = prune_bottlenecks(model, .4)
                write_json(directory / f"pruning_seed{seed}.json", structure)
                np.save(directory / f"seed{seed}_training_draws.npy", draws)
                recovery_checks = {}
                for level, base in zip(LEVELS, (model, pruned)):
                    run_arm(RECOVERY, seed, file_hash(parent), base, train, loaders, draws, level, "gdro", directory)
                    with np.load(directory / f"seed{seed}_{level:02d}_gdro" / "features.npz", allow_pickle=False) as c:
                        np.testing.assert_array_equal(c["val_b_id"], loaders["val_b"].dataset.indices)
                        recovery_checks[str(level)] = inspect_margin(c["val_b_native_margin"], c["val_b_y"], c["val_b_g"])
                status = "viable_pair" if all(c["viable"] for c in recovery_checks.values()) else "recovery_gate_failed"
                write_json(record, dict(**current, status=status, recovery=recovery_checks))
                if stop_on_collapsed_pair and status != "viable_pair":
                    print("Recovered retained head failed the validation check:", seed, epochs, flush=True)
                    return
            except (RuntimeError, ValueError, OSError, AssertionError) as exc:
                write_json(failure_path, dict(**current, error=repr(exc)))
                print(f"Seed {seed}, {epochs}-epoch run failed: {exc}", flush=True)
                # Preserve prior seeds while leaving this pair retryable.
                raise
            finally:
                del model


def duration_effect(frames, seeds):
    """Difference in the pruning/refit interaction between separately scheduled budgets."""
    data = pd.concat([frame.assign(parent_epochs=epochs) for epochs, frame in frames.items()])
    data = data[data["seed"].isin(seeds) & data["head"].isin(["native", "dfr_l1_20"])]
    rows = data[["val_index", "group"]].drop_duplicates().sort_values("val_index")
    pools = [np.flatnonzero(rows.group.to_numpy()==g) for g in range(4)]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    images = [rng.choice(pool,size=(BOOTSTRAPS,len(pool)),replace=True) for pool in pools]
    draw_seeds = rng.integers(len(seeds),size=(len(seeds),BOOTSTRAPS))
    point, sim = {}, {}
    for key, frame in data.groupby(["parent_epochs","pruning_pct","head"]):
        matrix = frame.pivot(index="seed",columns="val_index",values="correct").loc[seeds,rows.val_index].to_numpy(dtype=bool)
        point[key] = np.minimum.reduce([matrix[:,pool].mean(axis=1) for pool in pools])
        sim[key] = np.minimum.reduce([matrix[:,draw].mean(axis=-1) for draw in images])
    def interaction(table, e):
        return table[e,40,"dfr_l1_20"]-table[e,40,"native"]-table[e,0,"dfr_l1_20"]+table[e,0,"native"]
    a, b = (100*interaction(point,e) for e in DURATIONS)
    boot = 100*(interaction(sim,60)-interaction(sim,30))
    lo, hi = np.quantile(boot.mean(axis=0), [.025,.975])
    clo, chi = (np.quantile(boot[draw_seeds,np.arange(BOOTSTRAPS)].mean(axis=0),[.025,.975])
                if len(seeds)>1 else (None,None))
    summary = dict(seeds=list(seeds), mean_change_pp=float((b-a).mean()), example_low_pp=float(lo),
                   example_high_pp=float(hi), crossed_low_pp=None if clo is None else float(clo),
                   crossed_high_pp=None if chi is None else float(chi))
    return summary, pd.DataFrame(dict(seed=seeds, interaction_30_pp=a, interaction_60_pp=b, change_pp=b-a))


def compare_duration_reference(reference, reference_schedules, report, status, split):
    """Pair the newly run 60-epoch arms with the audited 30-epoch predictions."""
    seeds = status["completed"][60]
    if not seeds:
        return
    predictions = pd.read_csv(report / "epochs60" / "validation_predictions.csv")
    budgets = pd.read_csv(report / "epochs60" / "backbone_budgets.csv")
    for seed, pair in budgets.groupby("seed"):
        if set(pair["schedule_sha256"]) != {reference_schedules[str(seed)]}:
            raise ValueError(f"The 30- and 60-epoch recovery draws differ at seed {seed}.")
    identity_cols = ["val_index", "label", "group"]
    for data in (reference, predictions):
        rows = data[identity_cols].drop_duplicates().sort_values("val_index").reset_index(drop=True)
        np.testing.assert_array_equal(rows["val_index"], split["val_a"])
        np.testing.assert_array_equal(rows[identity_cols], reference[identity_cols].drop_duplicates()
                                      .sort_values("val_index").reset_index(drop=True))
    summary, individual = duration_effect({30: reference, 60: predictions}, seeds)
    summary["interpretation"] = "viable_complete_matrix" if status["all_viable"] else "diagnostic_only"
    write_json(report / "duration_interaction.json", summary)
    individual.to_csv(report / "per_seed_duration_interaction.csv", index=False)
    print("60 minus 30 epochs, change in the pruning/refit interaction (pp):", summary["mean_change_pp"])


def summarize_runs(work, split, metadata, report, durations=DURATIONS):
    states, completed, frames = {}, {}, {}
    for epochs in durations:
        source = work / f"epochs{epochs}"
        target = report / source.name
        target.mkdir(exist_ok=True)
        logs = sorted(source.glob("seed*.json"))
        for path in logs:
            (target / path.name).write_bytes(path.read_bytes())
        states[epochs] = [read_json(path) for path in logs if path.name.endswith(("_status.json","_runtime_failure.json"))]
        if any(all((source / f"seed{seed}_{l:02d}_gdro" / "complete.json").is_file() for l in LEVELS) for seed in SEEDS):
            completed[epochs] = export(source, split, metadata, target)
            frames[epochs] = pd.read_csv(target / "validation_predictions.csv")
        else:
            completed[epochs] = []
    complete_seeds = sorted(set.intersection(*(set(completed[e]) for e in durations)))
    full_matrix = complete_seeds == list(SEEDS)
    all_viable = full_matrix and all(any(s["seed"]==seed and s.get("status")=="viable_pair" for s in states[e])
                                     for seed in complete_seeds for e in durations)
    if set(durations) == set(DURATIONS) and complete_seeds:
        delta, per_seed = duration_effect(frames,complete_seeds)
        delta["interpretation"] = "viable_complete_matrix" if all_viable else "diagnostic_only"
        write_json(report / "duration_interaction.json", delta)
        per_seed.to_csv(report / "per_seed_duration_interaction.csv", index=False)
    return dict(completed=completed, states=states, full_matrix=full_matrix, all_viable=all_viable)
