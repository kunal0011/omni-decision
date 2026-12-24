"""Tests for evaluation metrics, macro aggregation, latency benchmarking, and release gates."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from omni_decision.calibration import CalibrationArtifact
from omni_decision.evaluation import (
    RELEASE_GATES,
    benchmark_latency,
    check_release_gates,
    collect_hardware_metadata,
    compute_auroc,
    compute_ece_mce,
    compute_qwk,
    compute_selective_accuracy,
    evaluate_predictions,
    main,
)


def _passing_flat_report() -> dict[str, Any]:
    return {
        "overall_macro_accuracy": 0.80,
        "typed_decisions_accuracy": 0.72,
        "overall_macro_ece": 0.04,
        "typed_decisions_ece": 0.05,
        "boolean_auroc": 0.88,
        "helpsteer2_mae": 0.85,
        "selective_acc_50": 0.92,
        "onnx_fp32_max_abs_diff": 1e-4,
        "onnx_int8_top1_agreement": 0.985,
        "onnx_int8_ece_delta": 0.015,
        "gpu_fp16_p50_ms": 20.0,
        "cpu_int8_p50_ms": 60.0,
    }


def test_ece_mce_auroc_qwk_and_selective_accuracy_exact() -> None:
    # 1) ECE / MCE on 2D multiclass probabilities:
    #    sample 0: conf=0.9 (bin 13: (13/15, 14/15] -> 0.8667..0.9333), pred=0, label=0 (correct=1) -> gap=0.1
    #    sample 1: conf=0.9 (same bin 13), pred=1, label=0 (correct=0) -> bin mean conf=0.9, acc=0.5 -> gap=0.4
    #    sample 2: conf=0.6 (bin 8: (8/15, 9/15] -> 0.5333..0.6000), pred=0, label=0 (correct=1) -> gap=0.4
    #    sample 3: conf=0.6 (same bin 8), pred=0, label=0 (correct=1) -> bin mean conf=0.6, acc=1.0 -> gap=0.4
    #    ECE = (2/4)*0.4 + (2/4)*0.4 = 0.4; MCE = 0.4
    probs_2d = np.array(
        [
            [0.9, 0.1],
            [0.1, 0.9],
            [0.6, 0.4],
            [0.6, 0.4],
        ],
        dtype=np.float64,
    )
    labels_2d = np.array([0, 0, 0, 0], dtype=np.int64)
    ece, mce = compute_ece_mce(probs_2d, labels_2d, n_bins=15)
    assert ece == pytest.approx(0.4)
    assert mce == pytest.approx(0.4)

    # 1D confidence/correctness input with distinct bins:
    #    bin A: [0.8] -> acc=1.0, gap=0.2 (weight 1/4)
    #    bin B: [0.2, 0.2, 0.2] -> acc=1/3, gap=|1/3 - 0.2| = 2/15 (weight 3/4)
    #    ECE = 0.25*0.2 + 0.75*(2/15) = 0.05 + 0.10 = 0.15; MCE = 0.20
    ece_1d, mce_1d = compute_ece_mce(
        np.array([0.8, 0.2, 0.2, 0.2]),
        np.array([1, 1, 0, 0]),
        n_bins=5,
    )
    assert ece_1d == pytest.approx(0.15)
    assert mce_1d == pytest.approx(0.20)

    # 2) AUROC exact (with and without ties):
    #    scores [0.1, 0.4, 0.35, 0.8], labels [0, 0, 1, 1] -> 3/4 = 0.75
    assert compute_auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == pytest.approx(
        0.75
    )
    assert compute_auroc(np.array([0.5, 0.5]), np.array([0, 1])) == pytest.approx(0.5)
    assert compute_auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([1, 1, 0, 0])) == pytest.approx(
        1.0
    )
    assert math.isnan(compute_auroc(np.array([0.5, 0.6]), np.array([1, 1])))

    # 3) QWK exact:
    #    3 classes (0, 1, 2):
    #    y_true = [0, 1, 2, 0, 1, 2]
    #    y_pred = [0, 2, 1, 0, 1, 2]
    #    W[i,j] = (i-j)^2 / 4. Disagreements at (1,2) and (2,1): each weight 1/4 -> sum(W*O) = 0.5.
    #    hist_true = [2, 2, 2], hist_pred = [2, 2, 2] -> E[i,j] = 4/6 = 2/3 for all i,j.
    #    sum(W) = 2*(1/4 + 1/4 + 1) = 3.0 -> sum(W*E) = (2/3) * 3.0 = 2.0.
    #    QWK = 1 - 0.5 / 2.0 = 0.75.
    assert compute_qwk(
        np.array([0, 2, 1, 0, 1, 2]),
        np.array([0, 1, 2, 0, 1, 2]),
        num_classes=3,
    ) == pytest.approx(0.75)
    assert compute_qwk(np.array([0, 1, 2]), np.array([0, 1, 2]), num_classes=3) == pytest.approx(1.0)

    # 4) Selective accuracy exact:
    #    confidences = [0.95, 0.85, 0.75, 0.60], correct = [1, 1, 0, 0]
    #    @ 50% -> top 2: [1, 1] -> 1.0
    #    @ 75% -> top 3: [1, 1, 0] -> 2/3
    #    @ 100% -> all 4: [1, 1, 0, 0] -> 0.5
    confs = np.array([0.60, 0.95, 0.75, 0.85])
    corr = np.array([0, 1, 0, 1])
    assert compute_selective_accuracy(confs, corr, 0.50) == pytest.approx(1.0)
    assert compute_selective_accuracy(confs, corr, 0.75) == pytest.approx(2.0 / 3.0)
    assert compute_selective_accuracy(confs, corr, 1.00) == pytest.approx(0.5)


def test_evaluate_predictions_uses_macro_average_not_dominated_by_large_dataset() -> None:
    cal = CalibrationArtifact.identity()
    records: list[dict[str, Any]] = []

    # 1,000 perfect snli predictions (acc = 1.0)
    for _ in range(1000):
        records.append(
            {
                "dataset_id": "snli",
                "qtype": "choice",
                "option_keys": ["entailment", "neutral", "contradiction"],
                "logits": [10.0, -10.0, -10.0],
                "target_label": 0,
            }
        )

    # 100 wrong typed_decisions predictions (acc = 0.0)
    for _ in range(100):
        records.append(
            {
                "dataset_id": "typed_decisions",
                "qtype": "choice",
                "option_keys": ["a", "b", "c"],
                "logits": [-10.0, 10.0, -10.0],
                "target_label": 0,
            }
        )

    report = evaluate_predictions(records, cal)

    assert report["per_dataset"]["snli"]["accuracy"] == pytest.approx(1.0)
    assert report["per_dataset"]["typed_decisions"]["accuracy"] == pytest.approx(0.0)
    assert report["overall"]["macro_accuracy"] == pytest.approx(0.5)
    assert report["overall_macro_accuracy"] == pytest.approx(0.5)
    assert report["overall"]["micro_accuracy"] == pytest.approx(1000.0 / 1100.0)
    assert report["overall"]["macro_ece"] == pytest.approx(0.5)
    assert report["overall_macro_ece"] == pytest.approx(0.5)
    assert report["typed_decisions_accuracy"] == pytest.approx(0.0)
    assert report["typed_decisions_ece"] == pytest.approx(1.0, abs=1e-6)
    assert report["selective_acc_50"] == pytest.approx(report["overall"]["selective_acc_50"])


def test_evaluate_predictions_all_modalities_and_clinc_oos_abstention() -> None:
    cal = CalibrationArtifact(
        temperatures={"boolean:2": 1.0, "score:2-5": 1.0, "choice:3-5": 1.0, "multi_label": 1.0},
        parent_temperatures={"boolean": 1.0, "score": 1.0, "choice": 1.0, "multi_label": 1.0},
        conformal_q_hats={
            "boolean:2": {"0.05": 0.6, "0.10": 0.4, "0.20": 0.2},
            "choice:3-5": {"0.05": 0.8, "0.10": 0.5, "0.20": 0.2},
            "score:2-5": {"0.05": 0.8, "0.10": 0.5, "0.20": 0.2},
        },
        bucket_counts={"boolean:2": 100, "score:2-5": 100, "choice:3-5": 100, "multi_label": 100},
    )
    records: list[dict[str, Any]] = [
        # Boolean (perfect separation)
        {
            "dataset_id": "boolq",
            "qtype": "boolean",
            "option_keys": ["false", "true"],
            "logits": [2.0, -2.0],
            "target_label": 0,
        },
        {
            "dataset_id": "boolq",
            "qtype": "boolean",
            "option_keys": ["false", "true"],
            "logits": [-2.0, 2.0],
            "target_label": 1,
        },
        # Ordinal score (helpsteer2)
        {
            "dataset_id": "helpsteer2",
            "qtype": "score",
            "option_keys": ["0", "1", "2", "3", "4"],
            "logits": [-10.0, -10.0, 10.0, -10.0, -10.0],
            "target_label": 2,
        },
        {
            "dataset_id": "helpsteer2",
            "qtype": "score",
            "option_keys": ["0", "1", "2", "3", "4"],
            "logits": [-10.0, -10.0, -10.0, 10.0, -10.0],
            "target_label": 2,
        },
        # Multi-label
        {
            "dataset_id": "go_emotions",
            "qtype": "multi_label",
            "option_keys": ["joy", "anger", "sadness"],
            "logits": [3.0, -3.0, -3.0],
            "target_multi_label": [1.0, 0.0, 0.0],
        },
        {
            "dataset_id": "go_emotions",
            "qtype": "multi_label",
            "option_keys": ["joy", "anger", "sadness"],
            "logits": [-3.0, 3.0, -3.0],
            "target_multi_label": [0.0, 1.0, 0.0],
        },
        # clinc_oos: in-scope high confidence, OOS near-uniform low confidence
        {
            "dataset_id": "clinc_oos",
            "qtype": "choice",
            "option_keys": ["a", "b", "c"],
            "logits": [5.0, -1.0, -1.0],
            "target_label": 0,
            "is_oos": False,
        },
        {
            "dataset_id": "clinc_oos",
            "qtype": "choice",
            "option_keys": ["a", "b", "c"],
            "logits": [0.1, 0.0, 0.0],
            "target_label": None,
            "is_oos": True,
        },
    ]

    report = evaluate_predictions(records, cal)

    assert report["boolean_auroc"] == pytest.approx(1.0)
    assert report["boolean"]["count"] == 2
    assert report["helpsteer2_mae"] == pytest.approx(0.5, abs=1e-4)
    assert report["per_dataset"]["helpsteer2"]["qwk"] == pytest.approx(0.0)
    assert report["multi_label"]["macro_f1"] == pytest.approx(2.0 / 3.0)
    assert report["multi_label"]["micro_f1"] == pytest.approx(1.0)
    assert report["multi_label"]["bce"] < 0.1
    assert report["clinc_oos_abstention"]["auroc"] == pytest.approx(1.0)
    assert report["clinc_oos_abstention"]["in_scope_count"] == 1
    assert report["clinc_oos_abstention"]["oos_count"] == 1
    # Conformal coverage reported for all 3 alphas
    assert set(report["overall"]["conformal_coverage"].keys()) == {"0.05", "0.10", "0.20"}
    assert report["overall"]["conformal_coverage"]["0.10"]["target"] == pytest.approx(0.90)
    # OOS record excluded from clinc_oos single-label accuracy
    assert report["per_dataset"]["clinc_oos"]["accuracy"] == pytest.approx(1.0)
    assert report["per_dataset"]["clinc_oos"]["count"] == 1


def test_check_release_gates_pass_and_fail_paths() -> None:
    expected_gates = {
        "overall_macro_accuracy": 0.80,
        "typed_decisions_accuracy": 0.72,
        "overall_macro_ece": 0.04,
        "typed_decisions_ece": 0.05,
        "boolean_auroc": 0.88,
        "helpsteer2_mae": 0.85,
        "selective_acc_50": 0.92,
        "onnx_fp32_max_abs_diff": 1e-4,
        "onnx_int8_top1_agreement": 0.985,
        "onnx_int8_ece_delta": 0.015,
        "gpu_fp16_p50_ms": 20.0,
        "cpu_int8_p50_ms": 60.0,
    }
    assert RELEASE_GATES == expected_gates

    # Exact boundary values pass both with and without require_latency_gates.
    boundary = _passing_flat_report()
    res = check_release_gates(boundary, require_latency_gates=True)
    assert res["gates_passed"] is True
    assert set(res["checks"].keys()) == set(RELEASE_GATES.keys())
    for name, check in res["checks"].items():
        assert check["threshold"] == RELEASE_GATES[name]
        assert check["passed"] is True
        assert check["op"] in {">=", "<="}

    # Missing latency gates still pass when require_latency_gates=False, fail when True.
    no_latency = _passing_flat_report()
    del no_latency["gpu_fp16_p50_ms"]
    del no_latency["cpu_int8_p50_ms"]
    assert check_release_gates(no_latency, require_latency_gates=False)["gates_passed"] is True
    res_lat_req = check_release_gates(no_latency, require_latency_gates=True)
    assert res_lat_req["gates_passed"] is False
    assert res_lat_req["checks"]["gpu_fp16_p50_ms"]["passed"] is False
    assert res_lat_req["checks"]["cpu_int8_p50_ms"]["passed"] is False

    # Every single non-latency gate missing its boundary fails gates_passed.
    for name, threshold in RELEASE_GATES.items():
        if name in {"gpu_fp16_p50_ms", "cpu_int8_p50_ms"}:
            bad = _passing_flat_report()
            bad[name] = threshold + 0.01
            assert check_release_gates(bad, require_latency_gates=False)["gates_passed"] is True
            assert check_release_gates(bad, require_latency_gates=True)["gates_passed"] is False
            continue
        bad = _passing_flat_report()
        op = res["checks"][name]["op"]
        bad[name] = threshold - 1e-6 if op == ">=" else threshold + 1e-6
        failed = check_release_gates(bad, require_latency_gates=False)
        assert failed["gates_passed"] is False, f"Expected failure when {name}={bad[name]}"
        assert failed["checks"][name]["passed"] is False

    # Missing required non-latency gate fails.
    missing_req = _passing_flat_report()
    del missing_req["onnx_fp32_max_abs_diff"]
    failed_missing = check_release_gates(missing_req)
    assert failed_missing["gates_passed"] is False
    assert failed_missing["checks"]["onnx_fp32_max_abs_diff"]["passed"] is False

    # Nested report structure also resolves cleanly.
    nested = {
        "overall": {"macro_accuracy": 0.85, "macro_ece": 0.02, "selective_acc_50": 0.95},
        "per_dataset": {
            "typed_decisions": {"accuracy": 0.78, "ece": 0.03},
            "helpsteer2": {"mae": 0.70},
        },
        "boolean": {"auroc": 0.91},
        "onnx_parity": {
            "fp32_max_abs_diff": 5e-5,
            "int8_top1_agreement": 0.99,
            "int8_ece_delta": 0.005,
        },
        "latency": {
            "gpu_fp16": {"p50_ms": 12.0},
            "cpu_int8": {"p50_ms": 40.0},
        },
    }
    assert check_release_gates(nested, require_latency_gates=True)["gates_passed"] is True


def test_benchmark_latency_returns_ordered_percentiles() -> None:
    calls = 0

    def fn() -> int:
        nonlocal calls
        calls += 1
        time.sleep(0.001)
        return calls

    stats = benchmark_latency(fn, warmup=3, iterations=10)
    assert calls == 13
    assert set(stats.keys()) == {"p50_ms", "p95_ms", "p99_ms"}
    assert 0.0 <= stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"]

    hw = collect_hardware_metadata()
    assert {"platform", "cpu_count", "gpu_name"}.issubset(hw.keys())
    assert hw["cpu_count"] is None or hw["cpu_count"] >= 1


def test_eval_cli_writes_report(tmp_path: Path) -> None:
    preds_path = tmp_path / "preds.jsonl"
    out_path = tmp_path / "eval_report.json"
    cal_path = tmp_path / "calibration.json"
    CalibrationArtifact.identity().save(cal_path)

    rows = [
        {
            "dataset_id": "snli",
            "qtype": "choice",
            "option_keys": ["entailment", "neutral", "contradiction"],
            "logits": [6.0, -2.0, -2.0],
            "target_label": 0,
        },
        {
            "dataset_id": "boolq",
            "qtype": "boolean",
            "option_keys": ["false", "true"],
            "logits": [-4.0, 4.0],
            "target_label": 1,
        },
    ]
    preds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    exit_code = main(
        [
            "--predictions",
            str(preds_path),
            "--calibration",
            str(cal_path),
            "--output",
            str(out_path),
        ]
    )
    assert exit_code == 0
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["overall_macro_accuracy"] == pytest.approx(1.0)
    assert "release_gates" in saved
    assert "hardware" in saved
    assert saved["release_gates"]["gates_passed"] is False
    assert saved["gates_passed"] is False
    assert saved["checks"] == saved["release_gates"]["checks"]


def test_zero_shot_and_oos_excluded_from_in_domain_macro_metrics() -> None:
    cal = CalibrationArtifact.identity()
    records: list[dict[str, Any]] = [
        # Perfect in-domain dataset
        {
            "dataset_id": "ag_news",
            "qtype": "choice",
            "option_keys": ["a", "b"],
            "logits": [8.0, -8.0],
            "target_label": 0,
        },
        # Terrible zero-shot and OOS datasets (should NOT contaminate overall macro/micro metrics)
        {
            "dataset_id": "massive_zs",
            "qtype": "choice",
            "option_keys": ["a", "b"],
            "logits": [-8.0, 8.0],
            "target_label": 0,
        },
        {
            "dataset_id": "arc_challenge_zs",
            "qtype": "choice",
            "option_keys": ["a", "b"],
            "logits": [-8.0, 8.0],
            "target_label": 0,
        },
        {
            "dataset_id": "clinc_oos_abstention",
            "qtype": "choice",
            "option_keys": ["a", "b"],
            "logits": [-8.0, 8.0],
            "target_label": 0,
            "is_oos": False,
        },
        {
            "dataset_id": "clinc_oos_abstention",
            "qtype": "choice",
            "option_keys": ["a", "b"],
            "logits": [0.1, 0.0],
            "target_label": None,
            "is_oos": True,
        },
    ]

    report = evaluate_predictions(records, cal)
    assert report["overall"]["macro_accuracy"] == pytest.approx(1.0)
    assert report["overall"]["micro_accuracy"] == pytest.approx(1.0)
    assert report["overall"]["macro_ece"] == pytest.approx(0.0, abs=1e-3)
    assert report["overall"]["num_single_label_datasets"] == 1
    assert report["overall"]["num_single_label_records"] == 1
    # Zero-shot and OOS datasets still appear in per_dataset and clinc_oos_abstention
    assert report["per_dataset"]["massive_zs"]["accuracy"] == pytest.approx(0.0)
    assert report["per_dataset"]["arc_challenge_zs"]["accuracy"] == pytest.approx(0.0)
    assert report["per_dataset"]["clinc_oos_abstention"]["accuracy"] == pytest.approx(0.0)
    assert "clinc_oos_abstention" in report
    assert report["clinc_oos_abstention"]["oos_count"] == 1
    assert report["clinc_oos_abstention"]["in_scope_count"] == 1


def test_eval_cli_sanitizes_non_finite_floats_to_null(tmp_path: Path) -> None:
    preds_path = tmp_path / "preds.jsonl"
    out_path = tmp_path / "eval_report.json"
    cal_path = tmp_path / "calibration.json"
    CalibrationArtifact.identity().save(cal_path)

    # Single-class boolean produces NaN AUROC -> must serialize as strict JSON null
    rows = [
        {
            "dataset_id": "boolq",
            "qtype": "boolean",
            "option_keys": ["false", "true"],
            "logits": [-4.0, 4.0],
            "target_label": 1,
        }
    ]
    preds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    exit_code = main(
        [
            "--predictions",
            str(preds_path),
            "--calibration",
            str(cal_path),
            "--output",
            str(out_path),
        ]
    )
    assert exit_code == 0
    raw = out_path.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    saved = json.loads(raw)
    assert saved["boolean_auroc"] is None
    assert saved["gates_passed"] is False
