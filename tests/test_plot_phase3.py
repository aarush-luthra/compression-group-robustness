"""Tests for Phase 3 analysis & plotting utilities (`src/plot_phase3.py`)."""
import os

import pandas as pd
import pytest

from src.evaluate import CSV_COLUMNS
from src.plot_phase3 import (
    aggregate_results,
    classify_family,
    compute_pareto_frontier,
    make_phase3_plots,
    summarize_recovery_ladder,
)


def _row(model, method, comp, sp, rec, seed, overall, wga, size_mb, lat,
         g=(0.95, 0.70, 0.60, 0.90), split="test", size_gz_mb=float("nan"),
         nonzero_params=float("nan"), frac_removed=float("nan")):
    return {
        "model": model,
        "method": method,
        "compression": comp,
        "sparsity": sp,
        "recovery": rec,
        "seed": seed,
        "split": split,
        "overall": overall,
        "g0": g[0],
        "g1": g[1],
        "g2": g[2],
        "g3": g[3],
        "wga": wga,
        "wga_ci_low": max(0.0, wga - 0.03),
        "wga_ci_high": min(1.0, wga + 0.03),
        "size_mb": size_mb,
        "latency_ms": lat,
        "size_gz_mb": size_gz_mb,
        "nonzero_params": nonzero_params,
        "frac_removed": frac_removed,
    }


def test_compute_pareto_frontier_selects_nondominated_points():
    df = pd.DataFrame([
        {"model": "tiny_bad", "size_mb": 2.0, "wga_mean": 0.40},
        {"model": "tiny_best", "size_mb": 2.0, "wga_mean": 0.65},
        {"model": "mid_dom", "size_mb": 10.0, "wga_mean": 0.60},   # dominated by tiny_best
        {"model": "mid_good", "size_mb": 10.0, "wga_mean": 0.80},
        {"model": "big_good", "size_mb": 44.0, "wga_mean": 0.88},
        {"model": "big_dom", "size_mb": 44.0, "wga_mean": 0.85},   # dominated by big_good
    ])
    frontier = compute_pareto_frontier(df, x_col="size_mb", y_col="wga_mean")
    assert list(frontier["model"]) == ["tiny_best", "mid_good", "big_good"]


def test_aggregate_results_handles_single_and_multi_seed_and_empty_raises(tmp_path):
    csv_path = tmp_path / "results.csv"
    pd.DataFrame([
        _row("erm", "erm", "none", 0.0, "none", 0, 0.80, 0.48, 44.7, 55.0, split="val_a"),
        _row("erm", "erm", "none", 0.0, "none", 0, 0.80, 0.48, 44.7, 55.0),
        _row("erm", "erm", "none", 0.0, "none", 1, 0.82, 0.52, 44.7, 57.0),
        _row("gdro", "gdro", "none", 0.0, "none", 0, 0.88, 0.86, 44.7, 56.0),
    ], columns=CSV_COLUMNS).to_csv(csv_path, index=False)

    agg = aggregate_results(str(csv_path), split="test")
    assert len(agg) == 2
    erm_row = agg[agg["model"] == "erm"].iloc[0]
    gdro_row = agg[agg["model"] == "gdro"].iloc[0]
    assert erm_row["wga_mean"] == pytest.approx(0.50)
    assert erm_row["wga_std"] == pytest.approx(0.02828427, abs=1e-5)
    assert gdro_row["wga_std"] == pytest.approx(0.0)

    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame([_row("erm", "erm", "none", 0.0, "none", 0, 0.8, 0.5, 44.7, 55.0, split="val_a")],
                 columns=CSV_COLUMNS).to_csv(empty_csv, index=False)
    with pytest.raises(ValueError, match="No test rows"):
        aggregate_results(str(empty_csv), split="test")


def test_make_phase3_plots_creates_all_figures(tmp_path):
    csv_path = tmp_path / "results.csv"
    out_dir = tmp_path / "figs"
    rows = [
        _row("erm", "erm", "none", 0.0, "none", 0, 0.80, 0.48, 44.8, 56.0, size_gz_mb=41.5),
        _row("erm_bias", "erm", "none", 0.0, "logit_bias", 0, 0.78, 0.72, 44.8, 56.0),
        _row("gdro", "gdro", "none", 0.0, "none", 0, 0.89, 0.85, 44.8, 56.0),
        _row("erm_unstructured_p60", "erm", "unstructured", 0.6, "none", 0, 0.79, 0.18, 44.8, 56.0, size_gz_mb=20.8),
        _row("erm_unstructured_p60_ft_gdro", "erm", "unstructured", 0.6, "ft_gdro", 0, 0.86, 0.71, 44.8, 52.0, size_gz_mb=20.8),
        _row("erm_rand_p60", "erm", "random_unstructured", 0.6, "none", 0, 0.81, 0.35, 44.8, 56.0),
        _row("erm_structured_p40_none", "erm", "structured", 0.4, "none", 0, 0.78, 0.00, 16.1, 29.0),
        _row("erm_structured_p40_bn", "erm", "structured", 0.4, "bn", 0, 0.82, 0.31, 16.1, 29.0),
        _row("erm_structured_p40_bn_gb", "erm", "structured", 0.4, "bn_gb", 0, 0.83, 0.52, 16.1, 29.0),
        _row("erm_structured_p40_ft_gdro", "erm", "structured", 0.4, "ft_gdro", 0, 0.87, 0.80, 16.1, 29.0),
        _row("gdro_structured_random_p40_none", "gdro", "structured_random", 0.4, "none", 0, 0.76, 0.12, 16.1, 29.0),
        _row("gdro_structured_taylor_pooled_p40_ft_gdro", "gdro", "structured_taylor_pooled", 0.4, "ft_gdro", 0, 0.86, 0.78, 16.1, 29.0),
        _row("gdro_structured_taylor_minimax_p40_none", "gdro", "structured_taylor_minimax", 0.4, "none", 0, 0.81, 0.55, 16.1, 29.0),
        _row("gdro_structured_taylor_minimax_p40_ft_gdro", "gdro", "structured_taylor_minimax", 0.4, "ft_gdro", 0, 0.89, 0.83, 16.1, 29.0),
        _row("gdro_int8_random", "gdro", "int8_random", 0.0, "none", 0, 0.87, 0.81, 11.3, 18.0),
        _row("gdro_int8_balanced", "gdro", "int8_balanced", 0.0, "none", 0, 0.88, 0.84, 11.3, 18.0),
        _row("gdro_int8_balanced_bias", "gdro", "int8_balanced", 0.0, "logit_bias", 0, 0.88, 0.85, 11.3, 18.0),
        _row("gdro_int8_balanced_dfr", "gdro", "int8_balanced", 0.0, "dfr", 0, 0.90, 0.87, 11.3, 18.0),
        _row("erm_none_dfr", "erm", "none", 0.0, "dfr", 0, 0.89, 0.86, 44.8, 56.0),
    ]
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(csv_path, index=False)

    paths = make_phase3_plots(str(csv_path), str(out_dir))
    expected_names = {
        "phase3_pareto_frontier.png",
        "phase3_criterion_ablation.png",
        "phase3_recovery_ladder.png",
        "phase3_int8_calibration.png",
        "phase3_unstructured_recovery.png",
    }
    assert set(os.path.basename(p) for p in paths) == expected_names
    for p in paths:
        assert os.path.exists(p)
        assert os.path.getsize(p) > 5000


def test_summarize_recovery_ladder_keeps_methods_and_criteria_distinct(tmp_path):
    csv_path = tmp_path / "ladder.csv"
    rows = [
        _row("erm_structured_p40_none", "erm", "structured", 0.4, "none", 0, 0.78, 0.00, 16.1, 29.0),
        _row("erm_structured_p40_ft_gdro", "erm", "structured", 0.4, "ft_gdro", 0, 0.85, 0.72, 16.1, 29.0),
        _row("erm_structured_p40_bn_dfr", "erm", "structured", 0.4, "dfr", 0, 0.70, 0.68, 16.1, 29.0),
        _row("erm_structured_taylor_minimax_p40_none", "erm", "structured_taylor_minimax", 0.4, "none", 0, 0.80, 0.40, 16.1, 29.0),
        _row("erm_structured_taylor_minimax_p40_ft_gdro", "erm", "structured_taylor_minimax", 0.4, "ft_gdro", 0, 0.88, 0.81, 16.1, 29.0),
        _row("erm_structured_taylor_minimax_p40_ft_gdro_dfr", "erm", "structured", 0.4, "dfr", 0, 0.73, 0.65, 16.1, 29.0),
        _row("gdro_structured_p40_ft_gdro", "gdro", "structured", 0.4, "ft_gdro", 0, 0.89, 0.83, 16.1, 29.0),
    ]
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(csv_path, index=False)
    agg = aggregate_results(str(csv_path), split="test")

    ladder = summarize_recovery_ladder(agg, sparsity=0.4)
    assert ("erm", "l1", "none") in ladder
    assert ("erm", "taylor_minimax", "none") in ladder
    assert ladder[("erm", "l1", "ft_gdro")]["wga_mean"] == pytest.approx(0.72)
    assert ladder[("erm", "l1", "dfr")]["wga_mean"] == pytest.approx(0.68)
    assert ladder[("erm", "taylor_minimax", "ft_gdro")]["wga_mean"] == pytest.approx(0.81)
    assert ladder[("erm", "taylor_minimax", "dfr")]["wga_mean"] == pytest.approx(0.65)
    assert ladder[("gdro", "l1", "ft_gdro")]["wga_mean"] == pytest.approx(0.83)


def test_make_phase3_plots_minimal_single_method_csv(tmp_path):
    csv_path = tmp_path / "min.csv"
    out_dir = tmp_path / "min_figs"
    pd.DataFrame([
        _row("erm", "erm", "none", 0.0, "none", 0, 0.80, 0.48, 44.8, 56.0),
        _row("erm_structured_p40_none", "erm", "structured", 0.4, "none", 0, 0.78, 0.00, 16.1, 29.0),
    ], columns=CSV_COLUMNS).to_csv(csv_path, index=False)
    paths = make_phase3_plots(str(csv_path), str(out_dir))
    assert len(paths) == 5
    assert all(os.path.getsize(p) > 5000 for p in paths)


def test_make_phase3_plots_includes_controls_supplement_when_provided(tmp_path):
    csv_path = tmp_path / "main.csv"
    supp_path = tmp_path / "supp.csv"
    out_dir = tmp_path / "figs"
    pd.DataFrame([_row("erm", "erm", "none", 0.0, "none", 0, 0.80, 0.48, 44.8, 56.0)],
                 columns=CSV_COLUMNS).to_csv(csv_path, index=False)
    pd.DataFrame([
        _row("gdro_int8_random", "gdro", "int8_random", 0.0, "none", 0, 0.88, 0.73, 11.3, 18.0),
        _row("gdro_int8_random_bias", "gdro", "int8_random", 0.0, "logit_bias", 0, 0.87, 0.77, 11.3, 18.0),
        _row("gdro_structured_taylor_pooled_p40_bn", "gdro", "structured_taylor_pooled", 0.4, "bn", 0, 0.67, 0.55, 16.1, 11.3),
        _row("gdro_structured_taylor_pooled_p40_bn_gb", "gdro", "structured_taylor_pooled", 0.4, "bn_gb", 0, 0.73, 0.51, 16.1, 11.4),
    ], columns=CSV_COLUMNS).to_csv(supp_path, index=False)

    paths = make_phase3_plots(str(csv_path), str(out_dir), supp_csv_path=str(supp_path))
    assert any(os.path.basename(p) == "phase3_controls_supplement.png" for p in paths)
    assert len(paths) == 6
    assert all(os.path.getsize(p) > 5000 for p in paths)


def test_classify_family_distinguishes_dynamic_and_ort_static():
    assert classify_family(pd.Series({"compression": "int8_dynamic", "recovery": "none"})) == "INT8 Dynamic (PyTorch)"
    assert classify_family(pd.Series({"compression": "int8_balanced", "recovery": "none"})) == "INT8 Static (ORT)"
    assert classify_family(pd.Series({"compression": "structured_int8_balanced", "recovery": "dfr"})) == "DFR (last-layer retrained)"
