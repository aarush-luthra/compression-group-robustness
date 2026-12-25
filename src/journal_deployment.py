"""Study 13 CPU deployment benchmark for the frozen Waterbirds cohorts."""

import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort


PROVIDER = "CPUExecutionProvider"
HEADS = ("native", "tuned_dfr")
WARMUPS = 50
REPEATS = 500
ROUNDS = 3
EVAL_BATCH = 16
EVAL_THREADS = 2
CALIBRATION_PER_GROUP = 48


def make_session(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options, providers=[PROVIDER])


def timing_worker(artifact, sample_path, core):
    import resource

    os.sched_setaffinity(0, {core})
    image = np.load(sample_path)
    baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = perf_counter_ns()
    session = make_session(artifact, 1)
    load_ms = (perf_counter_ns() - start) / 1e6
    inputs = {session.get_inputs()[0].name: image}
    for _ in range(WARMUPS):
        session.run(None, inputs)
    times = []
    for _ in range(REPEATS):
        start = perf_counter_ns()
        session.run(None, inputs)
        times.append((perf_counter_ns() - start) / 1e6)
    return dict(load_ms=load_ms, process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                process_baseline_peak_rss_kib=baseline, times_ms=times)


def cache_images(dataset, indices, path):
    array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                     shape=(len(indices), 3, 224, 224))
    for offset, idx in enumerate(indices):
        array[offset] = dataset[int(idx)][0].numpy()
    array.flush()
    return array


def training_calibration(dataset):
    rng = np.random.default_rng(13031)
    return np.concatenate([
        rng.choice(np.flatnonzero(dataset.group == group), CALIBRATION_PER_GROUP, replace=False)
        for group in range(4)
    ])


def export_backbone(backbone, dummy, output):
    import torch

    torch.onnx.export(backbone, dummy, str(output), dynamo=False, opset_version=17,
                      input_names=["image"], output_names=["features"],
                      dynamic_axes={"image": {0: "batch"}, "features": {0: "batch"}})
    onnx.checker.check_model(str(output))


def quantize_features(source, destination, samples):
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                          QuantFormat, QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.rewind()

        def rewind(self):
            self.batches = iter(range(0, len(samples), EVAL_BATCH))

        def get_next(self):
            start = next(self.batches, None)
            return None if start is None else {"image": samples[start:start + EVAL_BATCH]}

    prepared = destination.with_suffix(".prepared.onnx")
    quant_pre_process(str(source), str(prepared), skip_optimization=True, skip_symbolic_shape=True)
    quantize_static(str(prepared), str(destination), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, per_channel=True,
                    op_types_to_quantize=["Conv"])
    model = onnx.load(destination)
    onnx.checker.check_model(model)
    producers = {output: node.op_type for node in model.graph.node for output in node.output}
    count = sum(node.op_type == "Conv" and
                all(producers.get(name) == "DequantizeLinear" for name in node.input[:2])
                for node in model.graph.node)
    if not count:
        raise ValueError("Static PTQ produced no QDQ convolution with quantized weights and activations.")
    return count


def package_head(backbone_path, path, head):
    from onnx import TensorProto, helper, numpy_helper

    weight, bias = head
    binary_margin = weight.ndim == 1
    weight = np.atleast_2d(weight).T.copy()
    bias = np.atleast_1d(bias).astype(weight.dtype)
    dtype = TensorProto.DOUBLE if weight.dtype == np.float64 else TensorProto.FLOAT
    model = onnx.load(backbone_path)
    graph = model.graph
    feature_name = graph.output[0].name
    graph.ClearField("output")
    graph.initializer.extend([
        numpy_helper.from_array(weight, "deployment.weight"),
        numpy_helper.from_array(bias, "deployment.bias"),
    ])
    graph.node.extend([
        helper.make_node("Cast", [feature_name], ["deployment.features"], to=dtype),
        helper.make_node("MatMul", ["deployment.features", "deployment.weight"], ["deployment.product"]),
        helper.make_node("Add", ["deployment.product", "deployment.bias"], ["deployment.score"]),
    ])
    if binary_margin:
        graph.initializer.append(numpy_helper.from_array(np.zeros(1, dtype=weight.dtype), "deployment.zero"))
        graph.node.extend([
            helper.make_node("Mul", ["deployment.score", "deployment.zero"], ["deployment.zero_column"]),
            helper.make_node("Concat", ["deployment.zero_column", "deployment.score"], ["logits"], axis=1),
        ])
    else:
        graph.node.append(helper.make_node("Identity", ["deployment.score"], ["logits"]))
    graph.output.append(helper.make_tensor_value_info("logits", dtype, ["batch", 2]))
    onnx.checker.check_model(model)
    onnx.save(model, path)


def score(path, inputs, threads=EVAL_THREADS):
    session = make_session(path, threads)
    name = session.get_inputs()[0].name
    logits = np.concatenate([
        session.run(None, {name: inputs[start:start + EVAL_BATCH]})[0]
        for start in range(0, len(inputs), EVAL_BATCH)
    ])
    if logits.shape != (len(inputs), 2) or not np.isfinite(logits).all():
        raise ValueError(f"Invalid deployment logits for {path.name}")
    return logits


def reference_for(archive, cohort, seed, level, head, dataset):
    table = archive[cohort].loc[(seed, level, head)].reindex(dataset.files)
    if len(table) != len(dataset) or table.isna().any().any():
        raise ValueError("Study 12 reference does not cover every test sample.")
    np.testing.assert_array_equal(table.label.to_numpy(), dataset.y)
    np.testing.assert_array_equal(table.group.to_numpy(), dataset.group)
    return table


def accuracy(predicted, dataset):
    correct = predicted == dataset.y
    groups = [float(correct[dataset.group == group].mean()) for group in range(4)]
    return dict(overall=float(correct.mean()), wga=min(groups),
                **{f"g{group}": value for group, value in enumerate(groups)})


def run(data_root, scratch, report, artifacts, registry, roots, reference, reference_receipt):
    import pandas as pd
    import torch
    from .data import Waterbirds
    from .journal_final import checked_artifacts, classify, load_heads, load_model
    from .journal_matched import file_hash
    from .journal_pilot import feature_model, inference_budget

    torch.set_num_threads(EVAL_THREADS)
    train, val, test = (Waterbirds(data_root, split) for split in ("train", "val", "test"))
    np.testing.assert_array_equal(np.bincount(train.group), [3498, 184, 56, 1057])
    np.testing.assert_array_equal(np.bincount(test.group), [2255, 2255, 642, 642])
    selected = training_calibration(train)
    calibration = cache_images(train, selected, scratch / "calibration.npy")
    pd.DataFrame(dict(sample_id=np.asarray(train.files)[selected], label=train.y[selected],
                      group=train.group[selected])).to_csv(report / "calibration_train_rows.csv", index=False)
    val_ids = [i for g in range(4) for i in np.flatnonzero(val.group == g)[:16]]
    val_images = cache_images(val, val_ids, scratch / "validation.npy")
    test_images = cache_images(test, range(len(test)), scratch / "test.npy")
    sample_path = scratch / "timing_input.npy"
    np.save(sample_path, np.asarray(val_images[:1]))
    dummy = torch.from_numpy(np.array(val_images[:1], copy=True))
    verified = {(r["experiment"], r["seed"], r["pruning_pct"]): r["hashes"]
                for r in reference_receipt["verified_arms"]}
    rows = []
    for cohort, experiment in registry.items():
        for item in experiment["arms"]:
            seed, level = item["seed"], item["pruning_pct"]
            prefix = f"{cohort}_seed{seed}_{level:02d}"
            print(f"Exporting and scoring {prefix}", flush=True)
            arm, hashes = checked_artifacts(roots[cohort], item)
            if hashes != verified[cohort, seed, level]:
                raise ValueError(f"Private files differ from the Study 12 receipt for {prefix}")
            backbone = feature_model(load_model(cohort, item, arm), "cpu")
            backbone_parameters, backbone_macs = inference_budget(backbone)
            with torch.inference_mode():
                val_features = np.concatenate([
                    backbone(torch.from_numpy(np.array(val_images[start:start + EVAL_BATCH]))).numpy()
                    for start in range(0, len(val_images), EVAL_BATCH)
                ])
            heads = load_heads(cohort, item, arm)
            fp = scratch / "backbone_fp32.onnx"
            export_backbone(backbone, dummy, fp)
            paths = [("fp32", fp, 0)]
            if cohort == "waterbirds_resnet18":
                quant = scratch / "backbone_int8.onnx"
                paths.append(("conv_int8", quant, quantize_features(fp, quant, calibration)))
            for head in HEADS:
                saved = reference_for(reference, cohort, seed, level, head, test)
                _, expected_val = classify(val_features, heads[head])
                baseline_pred = None
                for precision, graph, quantized_convs in paths:
                    artifact = artifacts / f"{prefix}_{head}_{precision}.onnx"
                    package_head(graph, artifact, heads[head])
                    actual_val = score(artifact, val_images)
                    if precision == "fp32":
                        np.testing.assert_allclose(actual_val, expected_val, atol=3e-4, rtol=3e-4,
                                                   err_msg=artifact.name)
                        np.testing.assert_array_equal(actual_val.argmax(1), expected_val.argmax(1))
                    logits = score(artifact, test_images)
                    predicted = logits.argmax(1)
                    saved_logits = saved[["logit0", "logit1"]].to_numpy()
                    saved_prediction = saved.predicted.to_numpy()
                    if precision == "fp32":
                        np.testing.assert_allclose(logits, saved_logits, atol=5e-4, rtol=5e-4,
                                                   err_msg=artifact.name)
                        disagreements = predicted != saved_prediction
                        saved_margin = np.abs(saved_logits[:, 1] - saved_logits[:, 0])
                        if (disagreements & (saved_margin > 1e-3)).any():
                            raise ValueError(f"FP32 disagrees away from near-ties in {artifact.name}")
                        baseline_pred = predicted.copy()
                    metrics = accuracy(predicted, test)
                    baseline = accuracy(baseline_pred, test)
                    reference_metrics = accuracy(saved_prediction, test)
                    w, b = heads[head]
                    rows.append(dict(artifact=artifact.name, sha256=file_hash(artifact),
                                     cohort=cohort, seed=seed, pruning_pct=level, precision=precision, head=head,
                                     head_dtype=str(w.dtype), qdq_conv_count=quantized_convs,
                                     parameter_count=backbone_parameters + w.size + b.size,
                                     conv_linear_macs=backbone_macs + w.size, artifact_bytes=artifact.stat().st_size,
                                     val_max_logit_error=float(np.max(np.abs(actual_val - expected_val))),
                                     test_max_logit_error_vs_study12=float(np.max(np.abs(logits - saved_logits))),
                                     prediction_agreement_vs_study12=float((predicted == saved_prediction).mean()),
                                     prediction_agreement_vs_fp32=float((predicted == baseline_pred).mean()),
                                     wga_delta_vs_fp32_pp=100*(metrics["wga"]-baseline["wga"]),
                                     wga_delta_vs_study12_pp=100*(metrics["wga"]-reference_metrics["wga"]),
                                     **{f"agreement_study12_g{g}": float(
                                         (predicted[test.group == g] == saved_prediction[test.group == g]).mean())
                                        for g in range(4)}, **metrics))
                    pd.DataFrame(dict(sample_id=test.files, label=test.y, group=test.group, predicted=predicted,
                                      logit0=logits[:, 0], logit1=logits[:, 1])).to_csv(
                        report / "predictions" / f"{artifact.stem}.csv.gz", index=False,
                        compression={"method": "gzip", "mtime": 0})
                    pd.DataFrame(rows).to_csv(report / "artifacts.csv", index=False)
    if len(rows) != 50:
        raise ValueError(f"Expected 50 deployable candidates, got {len(rows)}")

    core = min(os.sched_getaffinity(0))
    worker_env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    timings = []
    for round_index in range(ROUNDS):
        order = np.random.default_rng(13040 + round_index).permutation(len(rows))
        for position, index in enumerate(order):
            name = rows[index]["artifact"]
            output = subprocess.check_output(
                [sys.executable, str(Path(__file__).resolve()), str(artifacts / name), str(sample_path), str(core)],
                text=True, env=worker_env,
            )
            result = json.loads(output)
            samples = np.array(result.pop("times_ms"))
            np.save(report / "timing_samples" / f"{Path(name).stem}_round{round_index}.npy", samples)
            timings.append(dict(artifact=name, round=round_index, order=position, core=core,
                                latency_mean_ms=float(samples.mean()), latency_p50_ms=float(np.median(samples)),
                                latency_p95_ms=float(np.percentile(samples, 95)), **result))
            pd.DataFrame(timings).to_csv(report / "timing_sessions.csv", index=False)
        print(f"Completed timing round {round_index + 1}/{ROUNDS}", flush=True)

    deploy = pd.DataFrame(rows)
    durations = pd.DataFrame(timings)
    medians = durations.groupby("artifact", as_index=False)[
        ["latency_mean_ms", "latency_p50_ms", "latency_p95_ms", "process_peak_rss_kib"]
    ].median()
    deploy = deploy.merge(medians, on="artifact", validate="one_to_one")
    deploy.to_csv(report / "deployment.csv", index=False)
    columns = ["wga", "artifact_bytes", "latency_p50_ms", "latency_p95_ms", "process_peak_rss_kib"]
    primary = deploy.query("cohort == 'waterbirds_resnet18' and pruning_pct == 0 and precision == 'fp32'")
    paired = deploy.merge(primary[["seed", "head", *columns]], on=["seed", "head"],
                          suffixes=("", "_dense_fp32"), validate="many_to_one")
    paired["wga_difference_pp"] = 100*(paired.wga - paired.wga_dense_fp32)
    for measure in columns[1:]:
        paired[f"{measure}_ratio"] = paired[measure]/paired[f"{measure}_dense_fp32"]
    paired.to_csv(report / "matched_dense_fp32_comparisons.csv", index=False)
    summary = deploy.groupby(["cohort", "pruning_pct", "precision", "head"], as_index=False)[columns].mean()
    for axis in ("artifact_bytes", "latency_p50_ms"):
        x, y = summary[axis].to_numpy(), summary.wga.to_numpy()
        dominated = ((x[None, :] <= x[:, None]) & (y[None, :] >= y[:, None]) &
                     ((x[None, :] < x[:, None]) | (y[None, :] > y[:, None]))).any(axis=1)
        summary[f"pareto_{axis}"] = ~dominated
    summary.to_csv(report / "frontier.csv", index=False)
    plot_frontier(summary, report)


def plot_frontier(summary, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    for ax, (column, label, scale) in zip(axes, [
        ("latency_p50_ms", "Median batch-1 CPU latency (ms)", 1),
        ("artifact_bytes", "Full ONNX artifact (MB)", 1e6),
    ]):
        for name, group in summary.groupby(["cohort", "pruning_pct", "precision"]):
            cohort, pruning, precision = name
            family = "MobileViTv3-XS" if "mobile" in cohort else "ResNet-18"
            ax.scatter(group[column]/scale, 100*group.wga, s=34,
                       label=f"{family}, {pruning}% target, {precision}")
        front = summary[summary[f"pareto_{column}"]].sort_values(column)
        ax.plot(front[column]/scale, 100*front.wga, color="0.45", linewidth=1, zorder=0)
        ax.set_xlabel(label)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Worst-group accuracy (%)")
    axes[1].legend(fontsize=7, loc="best")
    fig.savefig(report / "deployment_frontiers.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(timing_worker(sys.argv[1], sys.argv[2], int(sys.argv[3]))))
