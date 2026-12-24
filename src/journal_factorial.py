"""Validate and summarize the Waterbirds development factorial."""

import hashlib
import json
import math
import shutil
from itertools import product

import numpy as np
import pandas as pd

from .journal_matched import HEADS, PRIMARY_HEAD, RECOVERIES, file_hash, write_json


LEVELS = (0, 20, 40, 60)
SEEDS = (3, 4, 5, 6, 7)
REPLICATES = 10_000
BOOTSTRAP_SEED = 20261223
KEYS = ["seed", "pruning_pct", "recovery", "head"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_interactions(predictions, seeds, ids, groups):
    """Cross seed resampling with shared within-group draws of scoring images."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    pools = [np.flatnonzero(groups == group) for group in range(4)]
    samples = [rng.choice(pool, size=(REPLICATES, len(pool)), replace=True) for pool in pools]
    resampled_seeds = rng.integers(len(seeds), size=(len(seeds), REPLICATES))
    replication_ids = np.arange(REPLICATES)
    point, bootstrap = {}, {}
    for arm, frame in predictions.groupby(["pruning_pct", "recovery", "head"]):
        if arm[2] not in ("native", PRIMARY_HEAD, "dfr_fixed_c", "last_layer_gdro", "dfr_l2_20"):
            continue
        correct = frame.pivot(index="seed", columns="val_index", values="correct").loc[seeds, ids]
        correct = correct.to_numpy(dtype=bool)
        point[arm] = np.min([correct[:, pool].mean(axis=1) for pool in pools], axis=0)
        draws = np.ones((len(seeds), REPLICATES))
        for sample in samples:
            np.minimum(draws, correct[:, sample].mean(axis=-1), out=draws)
        bootstrap[arm] = draws

    def refit_effect(values, level, recovery, head):
        return values[level, recovery, head] - values[level, recovery, "native"]

    def intervals(draws):
        example = np.percentile(100 * draws.mean(axis=0), [2.5, 97.5])
        crossed = (np.percentile(100 * draws[resampled_seeds, replication_ids].mean(axis=0), [2.5, 97.5])
                   if len(seeds) > 1 else (None, None))
        return dict(example_low_pp=example[0], example_high_pp=example[1],
                    seed_and_example_low_pp=crossed[0], seed_and_example_high_pp=crossed[1])

    paired, summary, recovery_summary = [], [], []
    for level, head in product(LEVELS, ("dfr_fixed_c", PRIMARY_HEAD, "last_layer_gdro", "dfr_l2_20")):
        interactions, interaction_draws = {}, {}
        for recovery in RECOVERIES:
            effect = refit_effect(point, level, recovery, head)
            dense = refit_effect(point, 0, recovery, head)
            interaction = interactions[recovery] = effect - dense
            effect_draws = refit_effect(bootstrap, level, recovery, head)
            draw = interaction_draws[recovery] = effect_draws - refit_effect(bootstrap, 0, recovery, head)
            core = dict(pruning_pct=level, recovery=recovery, refit=head,
                        role="primary" if (level, recovery, head) == (40, "gdro", PRIMARY_HEAD) else "secondary")
            paired.extend(dict(**core, seed=seed, dense_effect_pp=100*d, refit_effect_pp=100*e,
                               interaction_pp=100*i) for seed, d, e, i in zip(seeds, dense, effect, interaction))
            nonzero = interaction[interaction != 0]
            k = min(np.sum(nonzero > 0), np.sum(nonzero < 0))
            sign_p = (min(1., 2 * sum(math.comb(len(nonzero), j) for j in range(k + 1)) / 2**len(nonzero))
                      if len(seeds) == len(SEEDS) and len(nonzero) and core["role"] == "primary" else None)
            summary.append(dict(**core, n_seeds=len(seeds), dense_effect_pp=100*dense.mean(),
                                refit_effect_pp=100*effect.mean(), interaction_pp=100*interaction.mean(),
                                seed_sd_pp=100*interaction.std(ddof=1) if len(seeds) > 1 else None,
                                sign_p=sign_p, **intervals(draw),
                                **{f"refit_effect_{key}": value for key, value in intervals(effect_draws).items()}))
        contrast = interactions["gdro"] - interactions["erm"]
        recovery_summary.append(dict(pruning_pct=level, refit=head, n_seeds=len(seeds),
                                     recovery_interaction_pp=100*contrast.mean(),
                                     **intervals(interaction_draws["gdro"] - interaction_draws["erm"])))
    return pd.DataFrame(paired), pd.DataFrame(summary), pd.DataFrame(recovery_summary)


def export(root, split, metadata_path, runtime_path):
    results = root / "results"
    results.mkdir(exist_ok=True)
    ids = sorted(split["val_a"])
    validation = pd.read_csv(metadata_path).query("split == 1").reset_index(drop=True).loc[ids]
    labels = validation["y"].to_numpy()
    groups = 2 * labels + validation["place"].to_numpy()
    artifacts, seeds, predictions, metrics, transitions, budgets, stages = [], [], [], [], [], [], []
    for seed in SEEDS:
        directory = root / f"seed{seed}"
        if not (directory / "seed_complete.json").is_file():
            continue
        seeds.append(seed)
        jobs = directory / "jobs"
        manifest = read_json(jobs / "manifest.json")
        teacher = read_json(directory / "teacher.json")
        if (manifest["runtime_sha256"] != file_hash(runtime_path)
                or manifest["val_split_sha256"] != read_json(runtime_path)["split_sha256"]
                or manifest["data_metadata_sha256"]["metadata.csv"] != file_hash(metadata_path)
                or teacher["runtime_sha256"] != file_hash(runtime_path)
                or teacher["sha256"] != manifest["parent_sha256"][str(seed)]
                or teacher["sha256"] != file_hash(directory / "teachers" / f"gdro_seed{seed}.pt")
                or manifest["levels_pct"] != list(LEVELS)
                or (manifest["fit_split"], manifest["score_split"]) != ("val_b", "val_a")):
            raise ValueError(f"Provenance mismatch for seed {seed}")
        artifacts.extend([jobs / "manifest.json", directory / "teacher.json", directory / "seed_complete.json",
                          jobs / f"seed{seed}_training_draws.npy"])
        artifacts.extend(directory.glob("*.log"))
        seed_budgets = []
        for level in LEVELS:
            stage = jobs / f"seed{seed}_{level:02d}_before_recovery.json"
            stages.append(read_json(stage))
            artifacts.append(stage)
            for recovery in RECOVERIES:
                arm = jobs / f"seed{seed}_{level:02d}_{recovery}"
                for name, digest in read_json(arm / "complete.json").items():
                    if file_hash(arm / name) != digest:
                        raise ValueError(f"Changed head output: {arm / name}")
                budget_path = arm / "backbone_complete.json"
                budget = read_json(budget_path)
                if (budget["seed"], budget["pruning_pct"], budget["recovery"]) != (seed, level, recovery):
                    raise ValueError(f"Wrong arm identity: {arm}")
                for name, field in (("features.npz", "features_sha256"), ("recovered.pt", "checkpoint_sha256")):
                    if file_hash(arm / name) != budget[field]:
                        raise ValueError(f"Changed backbone output: {arm / name}")
                if budget["parent_sha256"] != teacher["sha256"] or budget["updates"] != 750 or budget["train_samples"] != 23975:
                    raise ValueError(f"Unexpected recovery budget or parent: {arm}")
                if (budget["parameters"], budget["conv_linear_macs"]) != (
                        stages[-1]["parameters"], stages[-1]["conv_linear_macs"]):
                    raise ValueError(f"Pruned widths changed during recovery: {arm}")
                seed_budgets.append(budget)
                metrics.append(pd.read_csv(arm / "metrics.csv"))
                predictions.append(pd.read_csv(arm / "predictions.csv"))
                transitions.append(pd.read_csv(arm / "group_transitions.csv"))
                artifacts.extend([arm / "head_fitting.json", arm / "complete.json", budget_path])
        draw_arrays = np.load(jobs / f"seed{seed}_training_draws.npy", allow_pickle=False)
        if {row["schedule_sha256"] for row in seed_budgets} != {hashlib.sha256(draw_arrays.tobytes()).hexdigest()}:
            raise ValueError(f"Training draws disagree for seed {seed}")
        macs = [row["conv_linear_macs"] for row in seed_budgets if row["recovery"] == "erm"]
        if any(a <= b for a, b in zip(macs, macs[1:])):
            raise ValueError(f"MACs should decrease with severity for seed {seed}")
        budgets.extend(dict(**row, removed_mac_fraction=1-row["conv_linear_macs"]/macs[0]) for row in seed_budgets)

    if not seeds:
        raise ValueError("At least one complete seed is required")
    metrics = pd.concat(metrics, ignore_index=True)
    predictions = pd.concat(predictions, ignore_index=True)
    expected = set(product(seeds, LEVELS, RECOVERIES, HEADS))
    if metrics.duplicated(KEYS).any() or set(metrics[KEYS].itertuples(index=False, name=None)) != expected:
        raise ValueError("Unexpected metric rows")
    if set(predictions[KEYS].itertuples(index=False, name=None)) != expected:
        raise ValueError("Unexpected prediction arms")
    sorted_predictions = predictions.sort_values("val_index")
    if not np.isfinite(sorted_predictions["raw_margin"]).all():
        raise ValueError("Nonfinite classifier margin")
    for _, arm in sorted_predictions.groupby(KEYS):
        np.testing.assert_array_equal(arm["val_index"], ids)
        np.testing.assert_array_equal(arm["label"], labels)
        np.testing.assert_array_equal(arm["group"], groups)
    predictions["correct"] = predictions["predicted"] == predictions["label"]
    checked = predictions.groupby([*KEYS, "group"])["correct"].mean().unstack("group").sort_index()
    np.testing.assert_allclose(checked, metrics.set_index(KEYS).sort_index()[["g0", "g1", "g2", "g3"]])
    np.testing.assert_allclose(checked.min(axis=1), metrics.set_index(KEYS).sort_index()["wga"])
    individual, summary, recovery = summarize_interactions(predictions, seeds, ids, groups)
    budgets = pd.DataFrame(budgets)
    for filename, table in {
        "validation_metrics": metrics, "validation_predictions": predictions,
        "group_transitions": pd.concat(transitions, ignore_index=True), "backbone_budgets": budgets,
        "pre_recovery_metrics": pd.DataFrame(stages).drop(columns="widths"), "per_seed_interactions": individual,
        "paired_interactions": summary, "recovery_interaction": recovery,
    }.items():
        table.to_csv(results / f"{filename}.csv", index=False)
    for source in artifacts:
        target = results / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    shutil.copyfile(runtime_path, results / "runtime.json")
    write_json(results / "val_split.json", split)
    development = pd.read_csv(metadata_path).query("split in [0, 1]").copy()
    development["sample_id"] = development["img_filename"]
    development["group"] = 2 * development["y"] + development["place"]
    development["partition"] = "train"
    val_index = development.index[development["split"] == 1]
    for part in ("val_a", "val_b"):
        development.loc[val_index[split[part]], "partition"] = part
    development[["sample_id", "y", "place", "group", "partition"]].to_csv(
        results / "development_rows.csv", index=False)
    pending = sorted(set(SEEDS) - set(seeds))
    failures = [read_json(path) for path in sorted(root.glob("seed*/failure.json"))]
    write_json(results / "manifest.json", dict(
        study="06_waterbirds_factorial_v1", run_status="partial" if pending else "complete",
        seeds_completed=seeds, seeds_pending=pending, validation_only=True, material_effect_pp=3,
        bootstrap_replicates=REPLICATES, bootstrap_seed=BOOTSTRAP_SEED,
        runtime_sha256=file_hash(runtime_path), per_seed_manifests=True,
        failures=failures,
    ))
    plot_interactions(summary, budgets, results)
    primary = summary.loc[summary["role"] == "primary"]
    (results / "SUMMARY.md").write_text(
        f"# Waterbirds factorial development results\n\n"
        f"Complete seeds: {seeds}\n\nPending seeds: {pending}\n\n"
        f"Primary contrast: tuned DFR at 40% pruning under Group-DRO recovery.\n\n"
        f"```text\n{primary.to_string(index=False)}\n```\n", encoding="utf-8")
    with (results / "checksums.sha256").open("w", encoding="utf-8") as stream:
        for path in sorted(results.rglob("*")):
            if path.is_file() and path.name != "checksums.sha256":
                print(file_hash(path), path.relative_to(results).as_posix(), file=stream)
    print(primary.to_string(index=False))
    return results, not pending


def plot_interactions(summary, budgets, results):
    import matplotlib.pyplot as plt

    macs = budgets.groupby("pruning_pct")["removed_mac_fraction"].mean() * 100
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for recovery, axis in zip(RECOVERIES, axes):
        rows = summary[(summary["recovery"] == recovery) & (summary["refit"] == PRIMARY_HEAD)]
        x = macs.loc[rows["pruning_pct"]].to_numpy()
        axis.plot(x, rows["refit_effect_pp"], marker="o")
        interval = ("seed_and_example" if rows["n_seeds"].iloc[0] > 1 else "example")
        axis.fill_between(x, rows[f"refit_effect_{interval}_low_pp"].to_numpy(dtype=float),
                          rows[f"refit_effect_{interval}_high_pp"].to_numpy(dtype=float), alpha=0.18)
        axis.axhline(rows.loc[rows["pruning_pct"] == 0, "refit_effect_pp"].iloc[0], linestyle="--", color="grey")
        axis.set(title={"erm": "ERM", "gdro": "Group-DRO"}[recovery], xlabel="Convolution and linear MACs removed (%)")
    axes[0].set_ylabel("Tuned DFR effect on worst-group accuracy (pp)")
    fig.savefig(results / "refit_effect_by_removed_macs.png", dpi=160)
    plt.close(fig)
