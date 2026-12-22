"""Fold a benchmark DFR head into FP32 affine logits and compare on val_a."""

import argparse
import csv
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from .data import get_loaders
from .evaluate import predict_ort_logits
from .metrics import summarize
from .quantize_ort import make_ort_session


def fold_packaged_dfr(source, output, single_head=False):
    """Rewrite the DFR suffix emitted by benchmark_dfr.package_dfr."""
    model = onnx.load(source)
    graph = model.graph
    cast_index = next((i for i, node in enumerate(graph.node)
                       if list(node.output) == ["dfr_features64"]), None)
    if (cast_index is None or list(graph.node[-1].output) != ["dfr_probabilities"]
            or len(graph.output) != 1 or graph.output[0].name != "dfr_probabilities"):
        raise ValueError("Expected a single packaged DFR output from src.benchmark_dfr")
    features = graph.node[cast_index].input[0]
    dfr_names = {"dfr_weights", "dfr_biases", "dfr_means", "dfr_scales", "dfr_one"}
    dfr = {a.name: numpy_helper.to_array(a) for a in graph.initializer if a.name in dfr_names}
    if set(dfr) != dfr_names or any(not node.output[0].startswith("dfr_") for node in graph.node[cast_index:]):
        raise ValueError("Unrecognized packaged DFR suffix")
    weights = dfr["dfr_weights"][:, :, 0] / dfr["dfr_scales"][:, 0, :]
    biases = dfr["dfr_biases"].ravel() - (dfr["dfr_means"][:, 0, :] * weights).sum(axis=1)
    if single_head:
        weights = weights.mean(axis=0, keepdims=True)
        biases = biases.mean(keepdims=True)

    del graph.node[cast_index:]
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name in dfr_names:
            del graph.initializer[i]
    for i in reversed(range(len(graph.value_info))):
        if graph.value_info[i].name.startswith("dfr_"):
            del graph.value_info[i]
    del graph.output[:]
    graph.initializer.extend([
        numpy_helper.from_array(weights.T.astype(np.float32), "dfr_folded_weight"),
        numpy_helper.from_array(biases.astype(np.float32), "dfr_folded_bias"),
        numpy_helper.from_array(np.array(1., dtype=np.float32), "dfr_folded_one"),
    ])
    node = helper.make_node
    graph.node.extend([
        node("MatMul", [features, "dfr_folded_weight"], ["dfr_folded_product"]),
        node("Add", ["dfr_folded_product", "dfr_folded_bias"], ["dfr_folded_logit"]),
        node("Sigmoid", ["dfr_folded_logit"], ["dfr_folded_probability"]),
    ])
    positive = "dfr_folded_probability"
    if not single_head:
        positive = "dfr_folded_mean"
        opset = next(item.version for item in model.opset_import if not item.domain)
        inputs = ["dfr_folded_probability"]
        attrs = {"keepdims": 1}
        if opset >= 18:
            inputs.append("dfr_folded_axes")
            graph.initializer.append(numpy_helper.from_array(np.array([1], dtype=np.int64), inputs[-1]))
        else:
            attrs["axes"] = [1]
        graph.node.append(node("ReduceMean", inputs, [positive], **attrs))
    graph.node.extend([
        node("Sub", ["dfr_folded_one", positive], ["dfr_folded_negative"]),
        node("Concat", ["dfr_folded_negative", positive], ["dfr_probabilities"], axis=1),
    ])
    graph.output.append(helper.make_tensor_value_info("dfr_probabilities", TensorProto.FLOAT, ["batch", 2]))
    onnx.checker.check_model(model)
    with Path(output).open("xb") as file:
        file.write(model.SerializeToString())


def compare_latency(sessions, image, blocks, iterations):
    bindings = {name: {sess.get_inputs()[0].name: image} for name, sess in sessions.items()}
    times = {name: [] for name in sessions}
    for name, sess in sessions.items():
        for _ in range(10):
            sess.run(None, bindings[name])
    names = list(sessions)
    for block in range(blocks):
        order = names[block % len(names):] + names[:block % len(names)]
        for name in order:
            for _ in range(iterations):
                start = perf_counter_ns()
                sessions[name].run(None, bindings[name])
                times[name].append((perf_counter_ns() - start) / 1e6)
    return times


def worst_group_ece(probs, labels, groups, bins=10):
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    bucket = np.minimum((confidence * bins).astype(int), bins - 1)
    values = []
    for group in np.unique(groups):
        in_group = groups == group
        error = 0.0
        for i in range(bins):
            selected = in_group & (bucket == i)
            if selected.any():
                error += selected.sum() / in_group.sum() * abs(correct[selected].mean() - confidence[selected].mean())
        values.append(error)
    return max(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--val_split_path", default="results/phase3/val_split.json")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--results_csv", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if min(args.batch_size, args.blocks, args.iterations) < 1:
        parser.error("batch size, blocks, and iterations must be positive")
    val = get_loaders(args.data_root, args.batch_size, 0, val_split_path=args.val_split_path,
                      strict_split=True)["val_a"]
    paths = {"packaged_fp64": args.source}
    for name in ("folded_fp32", "single_fp32"):
        paths[name] = args.out_dir / f"{args.source.stem}_{name}.onnx"
    if args.results_csv.exists() or any(paths[n].exists() for n in ("folded_fp32", "single_fp32")):
        parser.error("choose new output paths to preserve existing benchmark artifacts")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("folded_fp32", "single_fp32"):
        fold_packaged_dfr(args.source, paths[name], single_head=(name == "single_fp32"))
    sessions = {name: make_ort_session(str(path), threads=1) for name, path in paths.items()}
    results = {name: predict_ort_logits(sess, val) for name, sess in sessions.items()}
    reference = results["packaged_fp64"][0]
    np.testing.assert_allclose(results["folded_fp32"][0], reference, atol=2e-6, rtol=2e-6)
    image = val.dataset[0][0].unsqueeze(0).numpy()
    latencies = compare_latency(sessions, image, args.blocks, args.iterations)
    rows = []
    for name, (probs, labels, groups) in results.items():
        times = latencies[name]
        rows.append(dict(artifact=paths[name].name, head=name, split="val_a", n=len(labels),
                         **summarize(probs.argmax(axis=1), labels, groups),
                         wg_ece=worst_group_ece(probs, labels, groups),
                         changed_predictions=int(np.count_nonzero(probs.argmax(axis=1) != reference.argmax(axis=1))),
                         max_probability_difference=float(np.max(np.abs(probs - reference))),
                         size_mb=paths[name].stat().st_size / 1e6, latency_ms=np.mean(times),
                         latency_p50_ms=np.median(times), latency_p95_ms=np.percentile(times, 95),
                         cpu=platform.processor() or platform.machine(), ort_version=ort.__version__,
                         cpu_threads=1, latency_batch_size=1, blocks=args.blocks, iterations=args.iterations))
    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.results_csv.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['head']}: val WGA={row['wga']:.2%}, WG-ECE={row['wg_ece']:.2%}, "
              f"p50={row['latency_p50_ms']:.2f} ms, {row['size_mb']:.2f} MB")


if __name__ == "__main__":
    main()
