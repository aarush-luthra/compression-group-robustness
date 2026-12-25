"""Frozen development replay and held-out analysis on saved journal models."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .journal_matched import file_hash, write_json
from .journal_pilot import feature_model
from .journal_spuco import model as spuco_model
from .prune import apply_structured_pruning, load_structured_ckpt


BOOTSTRAPS = 10_000
RNG_SEED = 20261226


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def find_private_roots(input_root, overrides, experiments):
    roots = {}
    for name, info in experiments.items():
        candidates = ([Path(overrides[name])] if name in overrides
                      else sorted(p for p in input_root.rglob(info["private_root"]) if p.is_dir()))
        possible = [root for root in candidates if (root / info["arms"][0]["private_arm_path"]).is_dir()]
        if len(possible) != 1:
            raise FileNotFoundError(f"{name}: expected exactly one mounted {info['private_root']} with its jobs; found {possible}.")
        roots[name] = possible[0]
    return roots


def checked_artifacts(root, item):
    arm = root / item["private_arm_path"]
    marker = read_json(arm / "complete.json")
    evidence = marker.get("checksums", marker)
    budget_path = arm / ("budget.json" if "checksums" in marker else "backbone_complete.json")
    if budget_path.name in evidence and file_hash(budget_path) != evidence[budget_path.name]:
        raise ValueError(f"The budget file changed at {arm}.")
    budget = read_json(budget_path)
    for field in ("parent_sha256", "schedule_sha256", "seed", "pruning_pct"):
        if budget[field] != item[field]:
            raise ValueError(f"Mismatched {field} at {arm}.")
    if budget["updates"] != 750:
        raise ValueError(f"Unexpected recovery budget at {arm}.")
    expected = {
        item["checkpoint_file"]: item["checkpoint_sha256"] or evidence[item["checkpoint_file"]],
        item["head_file"]: item["head_sha256"] or evidence[item["head_file"]],
        "features.npz": budget.get("features_sha256") or evidence["features.npz"],
    }
    for name, digest in expected.items():
        if not digest or file_hash(arm / name) != digest:
            raise ValueError(f"Saved artifact failed verification: {arm / name}")
        if name in evidence and evidence[name] != digest:
            raise ValueError(f"Completion marker disagrees with the pinned hash at {arm / name}.")
    parent = arm.parent / "parent.pt"
    if "checksums" in marker and file_hash(parent) != item["parent_sha256"]:
        raise ValueError(f"Saved SpuCo parent failed verification: {parent}")
    return arm, expected


def load_model(name, item, arm):
    checkpoint = arm / item["checkpoint_file"]
    if name == "spuco_resnet18":
        model = spuco_model(pretrained=False)
        parent = torch.load(arm.parent / "parent.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(parent, strict=True)
        if item["pruning_pct"]:
            model = apply_structured_pruning(model, .4, torch.zeros(1, 3, 224, 224))
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        return model.eval()
    # These user-owned model pickles are loaded only after comparison with the audited SHA-256.
    return load_structured_ckpt(checkpoint)


def load_heads(name, item, arm):
    raw = read_json(arm / item["head_file"])
    heads = {}
    for label, candidate in item["candidates"].items():
        head = candidate["archived_head"]
        if name == "spuco_resnet18":
            w, b = raw["raw_heads"][head]
        else:
            model = raw["heads_raw_coordinates"][head]
            w, b = model["weight"], model["bias"]
        weight_dtype = np.float64 if label == "tuned_dfr" else np.float32
        bias_dtype = np.float32 if label == "native" or (label == "intercept_only" and name != "spuco_resnet18") else np.float64
        heads[label] = np.asarray(w, dtype=weight_dtype), np.asarray(b, dtype=bias_dtype)
    return heads


def classify(x, head):
    w, b = head
    scores = x @ w.T + b
    if scores.ndim == 1:
        return (scores > 0).astype(int), np.column_stack((np.zeros_like(scores), scores))
    return scores.argmax(1), scores


def group_scores(correct, group):
    return np.asarray([correct[group == g].mean() for g in range(int(group.max())+1)])


def replay_arm(name, item, root, dataset, split):
    arm, hashes = checked_artifacts(root, item)
    heads = load_heads(name, item, arm)
    with np.load(arm / "features.npz", allow_pickle=False) as cache:
        ids, x, y, g = (cache[k] for k in ("val_a_id", "val_a_x", "val_a_y", "val_a_g"))
        np.testing.assert_array_equal(ids, split["val_a"])
        np.testing.assert_array_equal(cache["val_b_id"], split["val_b"])
        np.testing.assert_array_equal(dataset.y[ids], y)
        np.testing.assert_array_equal(dataset.group[ids], g)
        for label, head in heads.items():
            p, _ = classify(x, head)
            correct = p == y
            candidate = item["candidates"][label]
            np.testing.assert_allclose([group_scores(correct, g).min(), correct.mean()],
                                       [candidate["wga"], candidate["overall"]], atol=1e-10, rtol=0,
                                       err_msg=f"Archived development metric mismatch: {arm.name}/{label}")
        chosen = np.sort(np.concatenate([np.flatnonzero(g == group)[:2] for group in np.unique(g)]))
        image_batch = torch.stack([dataset[int(index)][0] for index in ids[chosen]]).cuda()
        model = load_model(name, item, arm).cuda()
        encoder = feature_model(model, "cuda")
        with torch.inference_mode():
            actual = encoder(image_batch)
            np.testing.assert_allclose(actual.cpu().numpy(), x[chosen], atol=3e-5, rtol=3e-4,
                                       err_msg=f"Development feature parity failed at {arm}.")
            torch.testing.assert_close(model.fc(actual), model(image_batch), atol=1e-5, rtol=1e-4)
        del model, encoder
    return dict(experiment=name, seed=item["seed"], pruning_pct=item["pruning_pct"], hashes=hashes,
                validation_examples=int(len(y)), native_feature_checks=int(len(chosen)))


def preflight(registry, roots, dataset_for, refs):
    verified = []
    for name, info in registry["experiments"].items():
        val = dataset_for(name, "val")
        if "split" in refs[name]:
            split = refs[name]["split"]
        else:
            path = roots[name] / "val_split.json"
            if file_hash(path) != info["fitting_split_sha256"]:
                raise ValueError("The saved CelebA validation split failed verification.")
            split = read_json(path)
        for arm in info["arms"]:
            row = replay_arm(name, arm, roots[name], val, split)
            verified.append(row)
            print(f"Verified {name}, seed {arm['seed']}, pruning {arm['pruning_pct']}%", flush=True)
    return verified


def predictions(name, item, root, dataset):
    arm, _ = checked_artifacts(root, item)
    net = load_model(name, item, arm)
    encoder = feature_model(net, "cuda")
    del net
    batches = DataLoader(dataset, batch_size=32, num_workers=2, shuffle=False, pin_memory=True)
    out = []
    # The SpuCo pruned model needs autograd while load_model rebuilds its graph.
    with torch.inference_mode():
        for x, _, _ in batches:
            out.append(encoder(x.cuda(non_blocking=True)).cpu().numpy())
    del encoder
    features = np.concatenate(out)
    if not np.isfinite(features).all():
        raise ValueError("The frozen model returned nonfinite features.")
    heads = load_heads(name, item, arm)
    ids = dataset.files if hasattr(dataset, "files") else dataset.images
    for label, head in heads.items():
        pred, scores = classify(features, head)
        if not np.isfinite(scores).all():
            raise ValueError("A frozen head returned nonfinite scores.")
        yield pd.DataFrame(dict(seed=item["seed"], pruning_pct=item["pruning_pct"], head=label,
                                sample_id=ids, label=dataset.y, group=dataset.group, predicted=pred,
                                correct=pred == dataset.y,
                                **{f"logit{k}": scores[:,k] for k in range(scores.shape[1])}))


def bootstrap_wga(correct, groups, rng):
    """Reuse every group draw across models while bounding memory on CelebA."""
    boot = np.ones((*correct.shape[:-1], BOOTSTRAPS))
    for start in range(0, BOOTSTRAPS, 64):
        stop = min(start+64, BOOTSTRAPS)
        view = boot[...,start:stop]
        for pool in groups:
            draw = rng.choice(pool,size=(stop-start,len(pool)),replace=True)
            np.minimum(view,correct[...,draw].mean(axis=-1),out=view)
    return boot


def effects(frame):
    seeds = sorted(frame.seed.unique())
    head_order = ("native", "tuned_dfr", "intercept_only")
    subjects = frame[["sample_id","group"]].drop_duplicates().sort_values("sample_id")
    g = subjects["group"].to_numpy()
    pools = [np.flatnonzero(g==i) for i in sorted(np.unique(g))]
    matrices = []
    for level in (0,40):
        heads = []
        for head in head_order:
            records = frame[(frame.pruning_pct==level)&(frame["head"]==head)]
            heads.append(records.pivot(index="seed",columns="sample_id",values="correct")
                         .loc[seeds,subjects["sample_id"]].to_numpy(dtype=bool))
        matrices.append(heads)
    correct = np.array(matrices)
    point = np.minimum.reduce([correct[...,p].mean(axis=-1) for p in pools])
    rng = np.random.default_rng(RNG_SEED)
    boot = bootstrap_wga(correct,pools,rng)
    seed_draw = rng.integers(len(seeds),size=(len(seeds),BOOTSTRAPS))
    summary,individual = [],[]
    for i in (1,2):
        def contrasts(values):
            d = values[0,i]-values[0,0]
            p = values[1,i]-values[1,0]
            return 100*np.array([d,p,p-d])
        for scope, obs, z in zip(("dense","pruned","pruned_minus_dense"),contrasts(point),contrasts(boot)):
            lo,hi = np.quantile(z.mean(axis=0),[.025,.975])
            c0,c1 = np.quantile(z[seed_draw,np.arange(BOOTSTRAPS)].mean(axis=0),[.025,.975])
            labels = dict(head=head_order[i],scope=scope,seeds=len(seeds))
            summary.append(dict(**labels,mean_pp=obs.mean(),example_low_pp=lo,example_high_pp=hi,
                                crossed_low_pp=c0,crossed_high_pp=c1))
            individual.extend(dict(**labels,seed=seed,effect_pp=value) for seed,value in zip(seeds,obs))
    return pd.DataFrame(summary),pd.DataFrame(individual)


def summarize_predictions(frame, arms):
    metrics, details, errors, policies = [],[],[],[]
    for (seed,pruning), paired in frame.groupby(["seed","pruning_pct"]):
        paired = paired.sort_values("sample_id")
        native = paired[paired["head"]=="native"].set_index("sample_id")["correct"]
        individual = {}
        for head, rows in paired.groupby("head"):
            correct = rows["correct"].to_numpy()
            labels,groups,pred = (rows[k].to_numpy() for k in ("label","group","predicted"))
            count = np.bincount(groups)
            rates = group_scores(correct,groups)
            row = dict(seed=seed,pruning_pct=pruning,head=head,wga=rates.min(),overall=correct.mean(),
                       mean_group_accuracy=rates.mean(),worst_best_gap=rates.max()-rates.min(),
                       worst_groups="|".join(map(str,np.flatnonzero(rates==rates.min()))),
                       near_worst_groups="|".join(map(str,np.flatnonzero(rates<=rates.min()+.01))))
            base = native.loc[rows["sample_id"]].to_numpy()
            changes = []
            for group, (n,acc) in enumerate(zip(count,rates)):
                mask = groups==group
                fix = int((mask&correct&~base).sum())
                harm = int((mask&~correct&base).sum())
                changes.append(100*(fix-harm)/n)
                details.append(dict(seed=seed,pruning_pct=pruning,head=head,group=group,n=n,
                                    accuracy=acc,wrong_to_right=fix,right_to_wrong=harm,delta_pp=changes[-1]))
            row["largest_group_loss_pp"] = max(0,-min(changes))
            metrics.append(row)
            individual[head] = row
            classes = sorted(np.unique(labels))
            strata = [(str(b),groups%2==b) for b in (0,1)] if len(classes)==2 else [("overall",np.ones(len(labels),dtype=bool))]
            for stratum, mask in strata:
                for cls in classes:
                    if len(classes)==2 and cls==0:
                        continue
                    positive,negative = mask&(labels==cls),mask&(labels!=cls)
                    errors.append(dict(seed=seed,pruning_pct=pruning,head=head,stratum=stratum,label=cls,
                                       positives=int(positive.sum()),negatives=int(negative.sum()),
                                       false_positive=float((pred[negative]==cls).mean()) if negative.any() else None,
                                       false_negative=float((pred[positive]!=cls).mean()) if positive.any() else None))
        arm = next(a for a in arms if (a["seed"],a["pruning_pct"])==(seed,pruning))
        oracle = max(m["wga"] for m in individual.values())
        choices = dict(always_keep="native",always_dfr="tuned_dfr",**arm["selected"])
        for policy, head in choices.items():
            policies.append(dict(policy=policy,regret_pp=100*(oracle-individual[head]["wga"]),**individual[head]))
    return {name:pd.DataFrame(records) for name,records in
            dict(metrics=metrics,groups=details,error_rates=errors,policies=policies).items()}


def evaluate_all(registry, roots, dataset_for, destination):
    for name, experiment in registry["experiments"].items():
        dataset = dataset_for(name,"test")
        rows = []
        for arm in experiment["arms"]:
            rows.extend(predictions(name,arm,roots[name],dataset))
            print(f"Scored {name}, seed {arm['seed']}, pruning {arm['pruning_pct']}%",flush=True)
        frame = pd.concat(rows,ignore_index=True)
        if frame.duplicated(["seed","pruning_pct","head","sample_id"]).any():
            raise ValueError("Duplicate test predictions")
        output = destination / name
        output.mkdir(exist_ok=True)
        frame.to_csv(output / "test_predictions.csv.gz",compression={"method":"gzip","mtime":0},index=False)
        results = summarize_predictions(frame,experiment["arms"])
        results["paired_effects"],results["per_seed_effects"] = effects(frame)
        results["confusion"] = frame.groupby(["seed","pruning_pct","head","label","predicted"]).size().rename("count").reset_index()
        for title, table in results.items():
            table.to_csv(output / f"{title}.csv",index=False)
