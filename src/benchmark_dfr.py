"""Benchmark packaged FP32 and INT8 Group-DRO + DFR models on the same CPU."""
import argparse
import csv
import json
import os
import platform
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

from .data import Waterbirds, get_loaders
from .dfr import dfr_probabilities, fit_dfr_heads
from .evaluate import predict_ort_logits
from .metrics import summarize
from .prune import build_resnet18_fp32
from .quantize_ort import export_and_quantize_ort, make_ort_session, sample_calib_images


def package_dfr(backbone_path, heads, output_path):
    """Append a binary DFR probability ensemble to a feature-extractor graph."""
    model = onnx.load(backbone_path)
    graph = model.graph
    features = graph.output[0].name
    graph.ClearField("output")
    constants = {
        "dfr_means": np.stack([sc.mean_ for sc, _ in heads])[:, None, :],
        "dfr_scales": np.stack([sc.scale_ for sc, _ in heads])[:, None, :],
        "dfr_weights": np.stack([clf.coef_[0] for _, clf in heads])[:, :, None],
        "dfr_biases": np.stack([clf.intercept_ for _, clf in heads])[:, None, :],
        "dfr_one": np.array(1.0, dtype=np.float64),
    }
    graph.initializer.extend(
        numpy_helper.from_array(np.asarray(v, dtype=np.float64), name=k)
        for k, v in constants.items()
    )

    def node(op, inputs, output, **attributes):
        return helper.make_node(op, inputs, [output], **attributes)

    # StandardScaler uses double statistics and rounds each operation back to float32.
    graph.node.extend([
        node("Cast", [features], "dfr_features64", to=TensorProto.DOUBLE),
        node("Sub", ["dfr_features64", "dfr_means"], "dfr_centered64"),
        node("Cast", ["dfr_centered64"], "dfr_centered32", to=TensorProto.FLOAT),
        node("Cast", ["dfr_centered32"], "dfr_centered", to=TensorProto.DOUBLE),
        node("Div", ["dfr_centered", "dfr_scales"], "dfr_scaled64"),
        node("Cast", ["dfr_scaled64"], "dfr_scaled32", to=TensorProto.FLOAT),
        node("Cast", ["dfr_scaled32"], "dfr_scaled", to=TensorProto.DOUBLE),
        node("MatMul", ["dfr_scaled", "dfr_weights"], "dfr_weighted"),
        node("Add", ["dfr_weighted", "dfr_biases"], "dfr_logits"),
        node("Sigmoid", ["dfr_logits"], "dfr_positive_by_head"),
        node("ReduceMean", ["dfr_positive_by_head"], "dfr_positive", axes=[0], keepdims=0),
        node("Sub", ["dfr_one", "dfr_positive"], "dfr_negative"),
        node("Concat", ["dfr_negative", "dfr_positive"], "dfr_probabilities", axis=1),
    ])
    graph.output.append(helper.make_tensor_value_info(
        "dfr_probabilities", TensorProto.DOUBLE, ["batch", 2],
    ))
    onnx.checker.check_model(model)
    onnx.save(model, output_path)


def measure_latency(session, image, warmup=20, iterations=100):
    """Time complete probability inference on a preprocessed batch of one."""
    inputs = {session.get_inputs()[0].name: image}
    for _ in range(warmup):
        session.run(None, inputs)
    times = np.empty(iterations)
    for i in range(iterations):
        start = perf_counter_ns()
        session.run(None, inputs)
        times[i] = (perf_counter_ns() - start) / 1e6
    return {
        "latency_ms": float(times.mean()),
        "latency_p50_ms": float(np.median(times)),
        "latency_p95_ms": float(np.percentile(times, 95)),
    }


def benchmark_seed(seed, args, loaders, calib_images, phase3):
    print(f"Seed {seed}: exporting FP32 and calibrating INT8", flush=True)
    model = build_resnet18_fp32(str(args.ckpt_dir / f"gdro_seed{seed}.pt"), device="cpu")
    model.fc = torch.nn.Identity()
    image = loaders["test"].dataset[0][0].unsqueeze(0).numpy()
    calib = sample_calib_images(calib_images, mode="random", seed=seed)
    with tempfile.TemporaryDirectory(dir=args.out_dir) as scratch:
        fp32 = Path(scratch) / "fp32.onnx"
        int8 = Path(scratch) / "int8.onnx"
        export_and_quantize_ort(model, calib, str(int8), str(fp32))
        for precision, backbone in [("fp32", fp32), ("int8", int8)]:
            print(f"{precision.upper()} seed {seed}: fitting DFR heads", flush=True)
            feature_session = make_ort_session(str(backbone), threads=args.eval_threads)
            val_a, val_b = (
                predict_ort_logits(feature_session, loaders[split])
                for split in ("val_a", "val_b")
            )
            del feature_session
            _, heads = fit_dfr_heads(val_a, val_b)
            reference = dfr_probabilities(heads, val_a[0])

            artifact = Path(scratch) / f"gdro_{precision}_dfr_seed{seed}.onnx"
            package_dfr(backbone, heads, artifact)
            session = make_ort_session(str(artifact), threads=args.eval_threads)
            checks, _, _ = predict_ort_logits(session, loaders["val_a"])
            np.testing.assert_allclose(checks, reference, atol=1e-6, rtol=1e-6)
            np.testing.assert_array_equal(checks.argmax(axis=1), reference.argmax(axis=1))

            print(f"{precision.upper()} seed {seed}: evaluating test predictions", flush=True)
            probs, labels, groups = predict_ort_logits(session, loaders["test"])
            del session
            result = summarize(probs.argmax(axis=1), labels, groups)
            phase3_wga = phase3[(precision, seed)]
            session = make_ort_session(str(artifact), threads=1)
            row = {
                "seed": seed,
                "precision": precision,
                **result,
                "phase3_wga": phase3_wga,
                "wga_delta_pp": 100 * (result["wga"] - phase3_wga),
                "size_mb": artifact.stat().st_size / 1e6,
                **measure_latency(session, image),
                "cpu": platform.processor() or platform.machine(),
                "ort_version": ort.__version__,
                "cpu_threads": 1,
                "batch_size": 1,
            }
            del session
            final_path = args.out_dir / artifact.name
            os.replace(artifact, final_path)
            print(
                f"{precision.upper()} seed {seed}: WGA {result['wga']:.2%} "
                f"({row['wga_delta_pp']:+.2f} pp vs Phase 3), "
                f"{row['size_mb']:.2f} MB, median {row['latency_p50_ms']:.2f} ms",
                flush=True,
            )
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--ckpt_dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out_dir", type=Path, default=Path("checkpoints/dfr_benchmark"))
    parser.add_argument("--val_split_path", default="results/phase3/val_split.json")
    parser.add_argument("--reference_csv", default="results/phase3/results.csv")
    parser.add_argument("--results_csv", type=Path, default=Path("results/phase3/dfr_benchmark.csv"))
    parser.add_argument("--seeds", type=int, nargs="+", choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for accuracy evaluation")
    parser.add_argument("--eval_threads", type=int, default=4, help="Threads for accuracy evaluation")
    args = parser.parse_args()
    if args.eval_threads < 1 or args.batch_size < 1:
        parser.error("--eval_threads and --batch_size must be positive")

    # Require the saved split before get_loaders can create a new one.
    with open(args.val_split_path, encoding="utf-8") as file:
        split = json.load(file)
    val_count = len(Waterbirds(args.data_root, "val"))
    if split["n_val"] != val_count or sorted(split["val_a"] + split["val_b"]) != list(range(val_count)):
        raise ValueError("Frozen validation indices do not partition the validation set")
    names = {"gdro_none_dfr": "fp32", "gdro_int8_random_dfr": "int8"}
    with open(args.reference_csv, newline="", encoding="utf-8") as file:
        phase3 = {
            (names[row["model"]], int(row["seed"])): float(row["wga"])
            for row in csv.DictReader(file)
            if row["split"] == "test" and row["model"] in names
        }
    loaders = get_loaders(args.data_root, args.batch_size, 0, val_split_path=args.val_split_path)
    train = Waterbirds(args.data_root, "train")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.results_csv.open("w", newline="", encoding="utf-8") as file:
        writer = None
        for seed in dict.fromkeys(args.seeds):
            for row in benchmark_seed(seed, args, loaders, train, phase3):
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                file.flush()


if __name__ == "__main__":
    main()
