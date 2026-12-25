"""Matched ResNet-18 channel-pruning replication on official SpuCo Animals."""

import hashlib
import itertools
import json
import time
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
import tarfile

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from .data import get_train_transform, get_transform
from .evaluate import predict_logits
from .journal_heads import C_GRID
from .journal_matched import file_hash, recover, write_json
from .journal_pilot import feature_model, inference_budget
from .prune import apply_structured_pruning
from .train_erm import build_resnet18, set_seed
from .train_gdro import build_balanced_train_loader, gdro_step


SEEDS = (3, 4, 5, 6, 7)
LEVELS = (0, 40)
HEADS = ("native", "dfr_l1_20_ovr", "intercept_only")
TEACHER = dict(epochs=30, samples_per_epoch=4795, batch_size=64, lr=.001, weight_decay=.0001, num_workers=2)
RECOVERY = SimpleNamespace(epochs=5, batch_size=32, num_workers=2, lr=.0001)
BOOTSTRAPS, BOOTSTRAP_SEED = 10_000, 20261226
GROUPS = [
    ("spuco_birds", "landbirds", "land"),
    ("spuco_birds", "landbirds", "water"),
    ("spuco_birds", "waterbirds", "land"),
    ("spuco_birds", "waterbirds", "water"),
    ("spuco_dogs", "small_dogs", "indoor"),
    ("spuco_dogs", "small_dogs", "outdoor"),
    ("spuco_dogs", "big_dogs", "indoor"),
    ("spuco_dogs", "big_dogs", "outdoor"),
]
ASSETS = {
    "spuco_birds": ("https://ucla.box.com/shared/static/zrsx09ik7lqad1e389w06f1c4nbajo9z", 3022914213),
    "spuco_dogs": ("https://ucla.box.com/shared/static/u3dkllvq7a2py4x443pqul295wwd549e", 2656189334),
}


def download_archive(url, total, archive, request):
    if archive.is_file() and archive.stat().st_size == total:
        return
    partial = archive.with_suffix(".part")
    for attempt in range(3):
        start = partial.stat().st_size if partial.exists() else 0
        if start > total:
            partial.unlink()
            start = 0
        if start == total:
            partial.replace(archive)
            return
        headers = {"Range": f"bytes={start}-{total-1}"} if start else {}
        try:
            with request(url, headers=headers, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                if start and response.status_code == 200:
                    start = 0
                if response.status_code == 206 and response.headers.get("Content-Range") != f"bytes {start}-{total-1}/{total}":
                    raise OSError("The dataset server returned an unexpected byte range.")
                with partial.open("ab" if start else "wb") as output, tqdm(
                    total=total, initial=start, unit="B", unit_scale=True, desc=archive.name
                ) as bar:
                    for chunk in response.iter_content(2**20):
                        if chunk:
                            output.write(chunk)
                            bar.update(len(chunk))
            if partial.stat().st_size != total:
                raise OSError(f"Incomplete archive: {archive.name}")
            with partial.open("rb") as stream:
                if stream.read(2) != bytes((31, 139)):
                    raise ValueError(f"Wrong format from official host: {archive.name}")
            partial.replace(archive)
            return
        except OSError as exc:
            print(f"Download attempt {attempt+1} failed: {exc}", flush=True)
    raise OSError(f"Could not retrieve the official archive {archive.name}. Attach the official files as Kaggle input.")


def archive_members(archive, folder, splits):
    valid_groups = {(label, background) for source,label,background in GROUPS if source == folder}
    for member in archive:
        path = PurePosixPath(member.name)
        if len(path.parts) != 5 or path.parts[0] != folder or path.parts[1] not in splits:
            continue
        if (not member.isfile() or ".." in path.parts or tuple(path.parts[2:4]) not in valid_groups
                or path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".bmp")):
            continue
        yield member


def extract_development(archive, root, folder, splits=("train", "val")):
    with tarfile.open(archive, "r|gz") as source:
        source.extractall(root, members=archive_members(source, folder, splits), filter="data")


def manifest(root, splits=("train", "val")):
    rows = []
    for split, majority, minority in (("train", 10000, 500), ("val", 500, 25), ("test", 500, 500)):
        if split not in splits:
            continue
        for group, (folder, label, back) in enumerate(GROUPS):
            relative = Path(folder) / split / label / back
            files = sorted(p for p in (root / relative).iterdir() if p.is_file()
                           and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"))
            expected = majority if group in (0, 3, 4, 7) else minority
            if len(files) != expected:
                raise ValueError(f"{relative}: expected {expected} official images, found {len(files)}")
            rows.extend(dict(split=split, image=(relative / p.name).as_posix(), label=group//2,
                             group=group, bytes=p.stat().st_size) for p in files)
    data = pd.DataFrame(rows)
    if data["image"].duplicated().any() or not data["bytes"].gt(0).all():
        raise ValueError("The development manifest contains duplicate paths or empty images.")
    return data


def freeze_validation(development):
    val = development.query("split == 'val'").reset_index(drop=True)
    fit, score = [], []
    rng = np.random.default_rng(123)
    for _, rows in val.groupby("group"):
        ix = rng.permutation(rows.index.to_numpy())
        fit.extend(ix[:len(ix)//2])
        score.extend(ix[len(ix)//2:])
    if len(fit)!=1048 or len(score)!=1052 or set(fit)&set(score):
        raise ValueError("Unexpected SpuCo development split")
    return dict(val_b=sorted(map(int, fit)), val_a=sorted(map(int, score)))


class Animals(Dataset):
    def __init__(self, root, rows, transform):
        self.root, self.transform = root, transform
        self.images = rows["image"].tolist()
        self.y = rows["label"].to_numpy()
        self.group = rows["group"].to_numpy()
        self.ids = rows.index.to_numpy()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        with Image.open(self.root / self.images[index]) as image:
            x = self.transform(image.convert("RGB"))
        return x, int(self.y[index]), int(self.group[index])


def accuracy(pred, y, groups):
    correct = pred == y
    by_group = [float(correct[groups==i].mean()) for i in range(8)]
    return dict(wga=min(by_group), overall=float(correct.mean()), mean_group_accuracy=float(np.mean(by_group)),
                **{f"g{i}":v for i,v in enumerate(by_group)})


def balanced_draws(groups, seed):
    rng = np.random.default_rng(seed)
    pools = [np.flatnonzero(groups==i) for i in range(8)]
    width = min(map(len,pools))
    if width < 1:
        raise ValueError("All eight groups are required in each fitting fold")
    return [np.column_stack([rng.choice(p,width,replace=False) for p in pools]).ravel() for _ in range(20)]


def dfr_family(x, y, g, draws, candidates):
    scaler = StandardScaler().fit(x)
    transformed = scaler.transform(x)
    for strength in candidates:
        weights, biases = [], []
        for indices in draws:
            head = OneVsRestClassifier(LogisticRegression(
                C=strength, penalty="l1", solver="liblinear", max_iter=4000, random_state=0
            ))
            head.fit(transformed[indices], y[indices])
            if not np.array_equal(head.classes_, np.arange(4)):
                raise ValueError("Multiclass DFR changed class ordering.")
            if any(m.n_iter_.max() >= m.max_iter for m in head.estimators_):
                raise RuntimeError(f"Multiclass DFR did not converge at C={strength}")
            weights.append(np.stack([m.coef_[0] for m in head.estimators_])/scaler.scale_)
            biases.append([m.intercept_[0] for m in head.estimators_])
        weight = np.mean(weights,axis=0)
        yield strength, (weight,np.mean(biases,axis=0)-weight @ scaler.mean_)


def intercept(logits, y, g, strength):
    counts = np.bincount(g,minlength=8)
    weights = 1/(8*counts[g])
    target = np.eye(4)[y]
    def loss(offset):
        adjusted = logits+offset
        value = np.sum(weights*(logsumexp(adjusted,axis=1)-adjusted[np.arange(len(y)),y]))
        grad = np.sum(weights[:,None]*(softmax(adjusted,axis=1)-target),axis=0)
        return value+strength*np.dot(offset,offset)/2, grad+strength*offset
    fit = minimize(loss,np.zeros(4),jac=True,method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"Intercept fit failed: {fit.message}")
    return fit.x


def fit_heads(data, native, seed):
    x,y,g,ids = data
    folds = list(StratifiedKFold(n_splits=3,shuffle=True,random_state=123).split(x,g))
    weight,bias = native
    raw = x @ weight.T + bias
    trace, fold_rows = [], []
    for i,(fit,check) in enumerate(folds):
        draws = balanced_draws(g[fit],seed*100+i)
        fold_rows.append(dict(fit=ids[fit].tolist(), check=ids[check].tolist(),
                              balanced_draws=[ids[fit[d]].tolist() for d in draws]))
        for C,(w,b) in dfr_family(x[fit],y[fit],g[fit],draws,C_GRID):
            score = accuracy((x[check] @ w.T+b).argmax(1),y[check],g[check])
            trace.append(dict(head=HEADS[1],fold=i,parameter=C,**score))
        for strength in (1e-4,1e-2,1.):
            offset = intercept(raw[fit],y[fit],g[fit],strength)
            score = accuracy((raw[check]+offset).argmax(1),y[check],g[check])
            trace.append(dict(head=HEADS[2],fold=i,parameter=strength,**score))
    outcome = pd.DataFrame(trace).groupby(["head","parameter"])[["wga","mean_group_accuracy"]].mean()
    def select(name, prefer):
        rows = outcome.loc[name]
        return max(rows.index,key=lambda v:(rows.loc[v,"wga"],rows.loc[v,"mean_group_accuracy"],prefer*v))
    strength = select(HEADS[1],-1)
    reg = select(HEADS[2],1)
    draws = balanced_draws(g,seed*100+99)
    head = next(dfr_family(x,y,g,draws,[strength]))[1]
    heads = {HEADS[0]:native,HEADS[1]:head,HEADS[2]:(weight,bias+intercept(raw,y,g,reg))}
    log = dict(tuning=trace, folds=fold_rows, balanced_final_draws=[ids[d].tolist() for d in draws],
               selected={HEADS[1]:float(strength),HEADS[2]:float(reg)},
               raw_heads={name:[a.tolist() for a in h] for name,h in heads.items()})
    return heads,log


def model(pretrained):
    net = build_resnet18(pretrained=pretrained)
    net.fc = nn.Linear(net.fc.in_features,4)
    return net


def save_weights(net,path):
    tmp = path.with_suffix(".tmp")
    torch.save(net.state_dict(),tmp)
    tmp.replace(path)


def native_metrics(net, loader):
    logits,y,g = predict_logits(net,loader,"cuda")
    if not np.isfinite(logits).all():
        raise ValueError("The retained classifier produced nonfinite logits")
    pred = logits.argmax(1)
    return dict(**accuracy(pred,y,g), predicted_counts=np.bincount(pred,minlength=4).tolist())


def train_parent(net, train, fit_loader, seed, destination):
    set_seed(seed)
    loader, group_count = build_balanced_train_loader(None, batch_size=TEACHER["batch_size"],
        num_workers=TEACHER["num_workers"],seed=seed,train_ds=train,samples_per_epoch=TEACHER["samples_per_epoch"])
    net.cuda().train()
    opt = torch.optim.SGD(net.parameters(),lr=TEACHER["lr"],momentum=.9,weight_decay=TEACHER["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,TEACHER["epochs"])
    q = torch.full((8,),1/8,device="cuda")
    trace = []
    for epoch in range(1,TEACHER["epochs"]+1):
        net.train()
        for batch in loader:
            x,y,g = (v.cuda(non_blocking=True) for v in batch)
            q = gdro_step(net,x,y,g,q,.01,1.,group_count,opt)
        if not torch.isfinite(q).all():
            raise ValueError("Nonfinite group weights during parent training")
        schedule.step()
        if epoch in (1,5,10,15,20,25,30):
            row = dict(epoch=epoch,group_weights=q.detach().cpu().tolist(),**native_metrics(net,fit_loader))
            trace.append(row)
            write_json(destination / "parent_learning.json",trace)
            print(f"{destination.name}: parent round {epoch}/{TEACHER['epochs']}, fit WGA {row['wga']:.2%}",flush=True)
    return net.cpu().eval()


def acceptable(metrics):
    return min(metrics["predicted_counts"]) > 0 and metrics["wga"] > 0


def process_pair(seed, work, train, fit, score):
    seed_path = work / f"seed{seed}"
    seed_path.mkdir(exist_ok=True)
    set_seed(seed)
    parent_file = seed_path / "parent.pt"
    model_initial = model(pretrained=not parent_file.exists())
    if parent_file.exists():
        model_initial.load_state_dict(torch.load(parent_file,map_location="cpu",weights_only=True),strict=True)
        model_initial.eval()
    else:
        model_initial = train_parent(model_initial,train,fit,seed,seed_path)
        save_weights(model_initial,parent_file)
    parent_fit = native_metrics(model_initial.cuda(),fit)
    model_initial.cpu()
    if not acceptable(parent_fit):
        write_json(seed_path / "status.json",dict(status="parent_degenerate",seed=seed,parent_fit=parent_fit))
        return False
    x = torch.zeros(1,3,224,224)
    pruned = apply_structured_pruning(model_initial,.4,x)
    sizes = [inference_budget(m) for m in (model_initial,pruned)]
    if not all(a>b for a,b in zip(*sizes)):
        raise ValueError("Physical pruning did not reduce parameters and counted MACs")
    draws = torch.multinomial(torch.as_tensor(1/np.bincount(train.group,minlength=8)[train.group]),
            RECOVERY.epochs*TEACHER["samples_per_epoch"],replacement=True,generator=torch.Generator().manual_seed(seed)
    ).numpy().reshape(RECOVERY.epochs,-1)
    np.save(seed_path / "draws.npy",draws)
    draw_hash = hashlib.sha256(draws.tobytes()).hexdigest()
    viable = {'0':False,'40':False}
    for level,base in zip(LEVELS,(model_initial,pruned)):
        arm = seed_path / f"prune{level}"
        arm.mkdir(exist_ok=True)
        done = arm / "complete.json"
        if done.exists():
            record = json.loads(done.read_text(encoding="utf8"))
            for name,digest in record["checksums"].items():
                if file_hash(arm / name) != digest:
                    raise ValueError(f"Changed result: {arm / name}")
            viable[str(level)] = record["viable"]
            continue
        start = time.perf_counter()
        recovered, steps = recover(base,train,draws,"gdro",seed,RECOVERY)
        if steps != 750:
            raise ValueError(f"Unexpected recovery step count: {steps}")
        params, macs = inference_budget(recovered)
        with torch.inference_mode():
            probe = next(iter(fit))[0][:4].cuda()
            recovered.cuda().eval()
            features = feature_model(recovered,"cuda")
            torch.testing.assert_close(recovered(probe), recovered.fc(features(probe)))
        native = tuple(v.detach().cpu().numpy().copy() for v in (recovered.fc.weight,recovered.fc.bias))
        recovered_fit = native_metrics(recovered,fit)
        recovered.cpu()
        save_weights(recovered,arm / "recovered.pt")
        fitx,fity,fitg = predict_logits(features,fit,"cuda")
        x,y,g = predict_logits(features,score,"cuda")
        if not np.isfinite(x).all() or not np.isfinite(fitx).all():
            raise ValueError("Invalid recovered features")
        del features
        np.savez_compressed(arm / "features.npz",val_b_x=fitx,val_b_y=fity,val_b_g=fitg,val_b_id=fit.dataset.ids,
                            val_a_x=x,val_a_y=y,val_a_g=g,val_a_id=score.dataset.ids)
        with threadpool_limits(limits=1):
            heads,log = fit_heads((fitx,fity,fitg,fit.dataset.ids),native,seed)
        write_json(arm / "head_fitting.json",log)
        predictions, metrics = [], []
        for name, (weight,bias) in heads.items():
            scores = x @ weight.T + bias
            predicted = scores.argmax(1)
            common = dict(seed=seed,pruning_pct=level,head=name)
            metrics.append(dict(**common,**accuracy(predicted,y,g)))
            predictions.append(pd.DataFrame(dict(**common,val_index=score.dataset.ids,label=y,group=g,
                                                 predicted=predicted,correct=predicted==y,
                                                 **{f"logit{i}":scores[:,i] for i in range(4)})))
        pd.concat(predictions).to_csv(arm / "predictions.csv",index=False)
        pd.DataFrame(metrics).to_csv(arm / "metrics.csv",index=False)
        write_json(arm / "budget.json",dict(seed=seed,pruning_pct=level,parameters=params,conv_linear_macs=macs,
                updates=steps,parent_sha256=file_hash(parent_file),schedule_sha256=draw_hash,
                val_b_retained=recovered_fit,elapsed_seconds=time.perf_counter()-start))
        viable[str(level)] = acceptable(recovered_fit)
        write_json(done,dict(viable=viable[str(level)],checksums={
            name:file_hash(arm / name) for name in
            ("recovered.pt","features.npz","head_fitting.json","predictions.csv","metrics.csv","budget.json")
        }))
        print(f"Completed {arm} with retained fit WGA {recovered_fit['wga']:.2%}",flush=True)
    good = all(viable.values())
    write_json(seed_path / "status.json",dict(seed=seed,status="viable" if good else "recovered_degenerate",
                                             parent_fit=parent_fit,arm_viability=viable))
    return good


def paired_effects(predictions, scoring):
    seeds = sorted(predictions.seed.unique())
    ids = scoring.index.tolist()
    groups = scoring["group"].to_numpy()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    pools = [np.flatnonzero(groups==g) for g in range(8)]
    draws = [rng.choice(pool,size=(BOOTSTRAPS,len(pool)),replace=True) for pool in pools]
    crossed = rng.integers(len(seeds),size=(len(seeds),BOOTSTRAPS))
    point, bootstrap = {}, {}
    for k,frame in predictions.groupby(["pruning_pct","head"]):
        v = frame.pivot(index="seed",columns="val_index",values="correct").loc[seeds,ids].to_numpy()
        point[k] = np.minimum.reduce([v[:,p].mean(axis=1) for p in pools])
        bootstrap[k] = np.minimum.reduce([v[:,d].mean(axis=-1) for d in draws])
    rows, per_seed = [], []
    for head in HEADS[1:]:
        def effects(data):
            dense = data[0,head]-data[0,"native"]
            pruned = data[40,head]-data[40,"native"]
            return 100*np.array([dense,pruned,pruned-dense])
        for scope, obs, boot in zip(("dense","pruned","pruned_minus_dense"),effects(point),effects(bootstrap)):
            lo,hi = np.quantile(boot.mean(axis=0),[.025,.975])
            c0,c1 = (np.quantile(boot[crossed,np.arange(BOOTSTRAPS)].mean(axis=0),[.025,.975])
                     if len(seeds)>1 else (None,None))
            info = dict(head=head, scope=scope,primary=head==HEADS[1] and scope=="pruned_minus_dense")
            rows.append(dict(**info,seeds=len(seeds),mean_pp=obs.mean(),
                             example_low_pp=lo,example_high_pp=hi,crossed_low_pp=c0,crossed_high_pp=c1))
            per_seed.extend(dict(**info,seed=seed,effect_pp=effect) for seed,effect in zip(seeds,obs))
    return pd.DataFrame(rows),pd.DataFrame(per_seed)


def export(work, output, scoring):
    predictions, metrics, budgets, states, seeds = [], [], [], [], []
    for seed in SEEDS:
        directory = work / f"seed{seed}"
        status = directory / "status.json"
        if status.is_file():
            states.append(json.loads(status.read_text(encoding="utf8")))
        for row in ("parent_learning.json","status.json"):
            if (directory / row).is_file():
                (output / f"seed{seed}_{row}").write_bytes((directory / row).read_bytes())
        arms = [directory / f"prune{level}" for level in LEVELS]
        if not all((arm / "complete.json").is_file() for arm in arms):
            continue
        seeds.append(seed)
        pair = []
        for arm in arms:
            complete = json.loads((arm / "complete.json").read_text(encoding="utf8"))
            for name,digest in complete["checksums"].items():
                if file_hash(arm / name) != digest:
                    raise ValueError(f"Invalid result hash: {arm / name}")
            pair.append(json.loads((arm / "budget.json").read_text(encoding="utf8")))
            predictions.append(pd.read_csv(arm / "predictions.csv"))
            metrics.append(pd.read_csv(arm / "metrics.csv"))
            (output / f"seed{seed}_{arm.name}_head_fitting.json").write_bytes((arm / "head_fitting.json").read_bytes())
        if pair[0]["parent_sha256"] != pair[1]["parent_sha256"] or pair[0]["schedule_sha256"] != pair[1]["schedule_sha256"]:
            raise ValueError(f"Unmatched recovery arms for seed {seed}")
        budgets.extend(pair)
    if predictions:
        preds, scores = pd.concat(predictions,ignore_index=True),pd.concat(metrics,ignore_index=True)
        keys = ["seed","pruning_pct","head"]
        expected = set(itertools.product(seeds, LEVELS, HEADS))
        if (preds.duplicated(keys+["val_index"]).any() or scores.duplicated(keys).any()
                or set(scores[keys].itertuples(index=False,name=None)) != expected):
            raise ValueError("Missing or duplicate metric or prediction rows")
        np.testing.assert_array_equal(preds.predicted,preds[[f"logit{i}" for i in range(4)]].to_numpy().argmax(1))
        np.testing.assert_array_equal(preds.correct,preds.predicted==preds.label)
        for _,frame in preds.sort_values("val_index").groupby(keys):
            np.testing.assert_array_equal(frame.val_index,scoring.index)
            np.testing.assert_array_equal(frame.label,scoring.label)
            np.testing.assert_array_equal(frame.group,scoring.group)
        check = preds.groupby(keys+["group"]).correct.mean().unstack().sort_index()
        indexed = scores.set_index(keys).sort_index()
        np.testing.assert_allclose(check,indexed[[f"g{i}" for i in range(8)]])
        np.testing.assert_allclose(check.min(axis=1),indexed.wga)
        paired,individual = paired_effects(preds,scoring)
        for name,frame in dict(validation_predictions=preds,validation_metrics=scores,
                               backbone_budgets=pd.DataFrame(budgets),paired_contrasts=paired,
                               per_seed_contrasts=individual).items():
            frame.to_csv(output / f"{name}.csv",index=False)
        print(paired.to_string(index=False))
    return dict(seeds_completed=seeds,states=states,
                all_viable=seeds==list(SEEDS) and len(states)==len(SEEDS) and all(s["status"]=="viable" for s in states))
