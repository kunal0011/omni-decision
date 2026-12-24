"""Tests for bucketed temperature scaling, split conformal prediction, and decoding."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from omni_decision.calibration import (
    CONFORMAL_ALPHAS,
    MIN_BUCKET_SAMPLES,
    CalibrationArtifact,
    CalibrationRecord,
    decode_decision,
    fit_calibration,
    get_calibration_bucket,
)


def _mean_nll(records: list[CalibrationRecord], temperature: float) -> float:
    losses: list[float] = []
    for rec in records:
        z = np.asarray(rec.logits, dtype=np.float64) / temperature
        z = z - np.max(z)
        log_probs = z - np.log(np.sum(np.exp(z)))
        if rec.target_probs is not None:
            t = np.asarray(rec.target_probs, dtype=np.float64)
            t = t / np.sum(t)
            losses.append(float(-np.sum(t * log_probs)))
        else:
            assert rec.target_label is not None
            losses.append(float(-log_probs[rec.target_label]))
    return float(np.mean(losses))


def test_get_calibration_bucket_mappings() -> None:
    assert get_calibration_bucket("boolean", 2) == "boolean:2"
    assert get_calibration_bucket("noul", 2) == "boolean:2"
    assert get_calibration_bucket("choice", 2) == "choice:2"
    assert get_calibration_bucket("routing", 2) == "choice:2"
    assert get_calibration_bucket("choice", 3) == "choice:3-5"
    assert get_calibration_bucket("choice", 5) == "choice:3-5"
    assert get_calibration_bucket("choice", 6) == "choice:6-10"
    assert get_calibration_bucket("routing", 10) == "choice:6-10"
    assert get_calibration_bucket("choice", 11) == "choice:11+"
    assert get_calibration_bucket("choice", 150) == "choice:11+"
    assert get_calibration_bucket("score", 2) == "score:2-5"
    assert get_calibration_bucket("score", 5) == "score:2-5"
    assert get_calibration_bucket("score", 6) == "score:6+"
    assert get_calibration_bucket("score", 10) == "score:6+"
    assert get_calibration_bucket("multi_label", 28) == "multi_label"

    with pytest.raises(ValueError):
        get_calibration_bucket("unknown_type", 3)
    with pytest.raises(ValueError):
        get_calibration_bucket("choice", 0)


def test_temperature_scaling_reduces_nll_on_overconfident_logits() -> None:
    rng = np.random.default_rng(42)
    records: list[CalibrationRecord] = []
    # True underlying temperature is 2.5 (logits are 2.5x overconfident).
    true_scale = 2.5
    for _ in range(300):
        base_logits = rng.normal(loc=0.0, scale=1.0, size=4)
        shifted = base_logits - np.max(base_logits)
        true_probs = np.exp(shifted) / np.sum(np.exp(shifted))
        label = int(rng.choice(4, p=true_probs))
        records.append(
            CalibrationRecord(
                qtype="choice",
                num_options=4,
                logits=(base_logits * true_scale).tolist(),
                target_label=label,
            )
        )

    artifact = fit_calibration(records)
    temp = artifact.temperature_for("choice", 4)
    assert temp > 1.2
    assert 0.1 <= temp <= 10.0

    raw_nll = _mean_nll(records, 1.0)
    cal_nll = _mean_nll(records, temp)
    assert cal_nll < raw_nll

    assert artifact.bucket_counts["choice:3-5"] == 300
    assert set(artifact.conformal_q_hats["choice:3-5"].keys()) == {"0.05", "0.10", "0.20"}
    q05 = artifact.q_hat_for("choice", 4, alpha=0.05)
    q10 = artifact.q_hat_for("choice", 4, alpha=0.10)
    q20 = artifact.q_hat_for("choice", 4, alpha=0.20)
    assert q05 is not None and q10 is not None and q20 is not None
    assert q05 >= q10 >= q20


def test_temperature_scaling_soft_targets_and_multi_label() -> None:
    rng = np.random.default_rng(7)
    records: list[CalibrationRecord] = []

    # Soft-target choice records (overconfident by 2x).
    for _ in range(80):
        base = rng.normal(size=3)
        shifted = base - np.max(base)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        records.append(
            CalibrationRecord(
                qtype="choice",
                num_options=3,
                logits=(base * 2.0).tolist(),
                target_probs=probs.tolist(),
            )
        )

    # Multi-label records (overconfident by 3x).
    for _ in range(80):
        base = rng.normal(size=5)
        probs = 1.0 / (1.0 + np.exp(-base))
        labels = rng.binomial(1, probs).astype(float).tolist()
        records.append(
            CalibrationRecord(
                qtype="multi_label",
                num_options=5,
                logits=(base * 3.0).tolist(),
                target_multi_label=labels,
            )
        )

    artifact = fit_calibration(records)
    assert artifact.temperature_for("choice", 3) > 1.2
    assert artifact.temperature_for("multi_label", 5) > 1.2
    assert "multi_label" not in artifact.conformal_q_hats
    assert artifact.q_hat_for("multi_label", 5) is None


def test_conformal_set_never_empty_and_small_bucket_fallback() -> None:
    rng = np.random.default_rng(123)
    # 1) Small bucket (10 samples) with parent also < 50 falls back to T=1.0.
    tiny_only_records = [
        CalibrationRecord(
            qtype="choice",
            num_options=12,
            logits=[10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            target_label=1,
        )
        for _ in range(10)
    ]
    tiny_artifact = fit_calibration(tiny_only_records, min_bucket_samples=MIN_BUCKET_SAMPLES)
    assert "choice:11+" not in tiny_artifact.temperatures
    assert tiny_artifact.parent_temperatures["choice"] == 1.0
    assert tiny_artifact.temperature_for("choice", 12) == 1.0
    assert tiny_artifact.q_hat_for("choice", 12, alpha=0.10) is None

    # 2) Small bucket (10 samples) with large parent bucket (>= 50) falls back to parent T.
    mixed_records: list[CalibrationRecord] = []
    for _ in range(120):
        base = rng.normal(loc=0.0, scale=1.0, size=4)
        shifted = base - np.max(base)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        mixed_records.append(
            CalibrationRecord(
                qtype="choice",
                num_options=4,
                logits=(base * 3.0).tolist(),
                target_label=int(rng.choice(4, p=probs)),
            )
        )
    mixed_records.extend(tiny_only_records)

    mixed_artifact = fit_calibration(mixed_records, min_bucket_samples=MIN_BUCKET_SAMPLES)
    assert mixed_artifact.bucket_counts["choice:11+"] == 10
    assert "choice:11+" not in mixed_artifact.temperatures
    parent_t = mixed_artifact.parent_temperatures["choice"]
    assert parent_t > 1.2
    assert mixed_artifact.temperature_for("choice", 12) == pytest.approx(parent_t)

    # 3) Extreme OOD uniform-low logits still return non-empty [argmax_key] prediction_set.
    strict_artifact = CalibrationArtifact(
        temperatures={"choice:3-5": 1.0},
        parent_temperatures={"choice": 1.0},
        conformal_q_hats={"choice:3-5": {"0.05": 0.15, "0.10": 0.10, "0.20": 0.05}},
        bucket_counts={"choice:3-5": 200},
    )
    keys = ["a", "b", "c", "d", "e"]
    ood_logits = np.array([-100.0, -100.0, -99.99, -100.0, -100.0], dtype=np.float32)
    decoded = decode_decision(
        qtype="choice",
        requested_type="choice",
        option_keys=keys,
        raw_logits=ood_logits,
        calibration=strict_artifact,
        conformal_alpha=0.10,
    )
    assert decoded["prediction_set"] == ["c"]
    assert len(decoded["prediction_set"]) == 1


def test_calibration_json_roundtrip(tmp_path: Path) -> None:
    artifact = CalibrationArtifact(
        temperatures={"boolean:2": 1.23, "choice:3-5": 1.87, "multi_label": 0.94},
        parent_temperatures={"boolean": 1.23, "choice": 1.65, "score": 1.11, "multi_label": 0.94},
        conformal_q_hats={
            "boolean:2": {"0.05": 0.42, "0.10": 0.25, "0.20": 0.12},
            "choice:3-5": {"0.05": 0.68, "0.10": 0.51, "0.20": 0.33},
        },
        bucket_counts={"boolean:2": 150, "choice:3-5": 300, "multi_label": 80},
    )
    out_path = tmp_path / "nested" / "calibration.json"
    artifact.save(out_path)
    loaded = CalibrationArtifact.load(out_path)

    assert loaded.temperatures == artifact.temperatures
    assert loaded.parent_temperatures == artifact.parent_temperatures
    assert loaded.conformal_q_hats == artifact.conformal_q_hats
    assert loaded.bucket_counts == artifact.bucket_counts

    identity = CalibrationArtifact.identity()
    assert identity.temperature_for("boolean", 2) == 1.0
    assert identity.temperature_for("choice", 50) == 1.0
    assert identity.temperature_for("score", 7) == 1.0
    assert identity.temperature_for("multi_label", 28) == 1.0
    assert identity.conformal_q_hats == {}
    assert identity.q_hat_for("choice", 4, alpha=0.10) is None


def test_decode_decision_all_primitives_and_routing_modes() -> None:
    artifact = CalibrationArtifact(
        temperatures={
            "boolean:2": 1.0,
            "choice:3-5": 1.0,
            "score:2-5": 1.0,
            "multi_label": 1.0,
        },
        parent_temperatures={"boolean": 1.0, "choice": 1.0, "score": 1.0, "multi_label": 1.0},
        conformal_q_hats={
            "boolean:2": {"0.05": 0.5, "0.10": 0.3, "0.20": 0.2},
            "choice:3-5": {"0.05": 0.8, "0.10": 0.65, "0.20": 0.3},
            "score:2-5": {"0.05": 0.8, "0.10": 0.65, "0.20": 0.3},
        },
        bucket_counts={"boolean:2": 100, "choice:3-5": 100, "score:2-5": 100, "multi_label": 100},
    )

    # Boolean / noul
    bool_out = decode_decision(
        qtype="boolean",
        requested_type="noul",
        option_keys=["false", "true"],
        raw_logits=np.array([0.0, 2.0]),
        calibration=artifact,
        abstain_threshold=0.5,
        conformal_alpha=0.10,
        route_mode="threshold",
    )
    expected_p_true = 1.0 / (1.0 + math.exp(-2.0))
    assert bool_out["type"] == "noul"
    assert bool_out["decision"] is True
    assert bool_out["noul"] == pytest.approx(expected_p_true)
    assert bool_out["probabilities"]["true"] == pytest.approx(expected_p_true)
    assert bool_out["probabilities"]["false"] == pytest.approx(1.0 - expected_p_true)
    assert bool_out["confidence"] == pytest.approx(expected_p_true)
    assert bool_out["prediction_set"] == ["true"]
    assert bool_out["abstain"] is False
    assert bool_out["route"] == "auto"
    assert bool_out["temperature"] == 1.0

    # Routing (echoed requested type) with ambiguous logits to contrast routing modes.
    route_logits = np.array([math.log(0.55), math.log(0.40), math.log(0.05)])
    route_threshold = decode_decision(
        qtype="choice",
        requested_type="routing",
        option_keys=["billing", "technical", "general"],
        raw_logits=route_logits,
        calibration=artifact,
        abstain_threshold=0.5,
        conformal_alpha=0.10,
        route_mode="threshold",
    )
    assert route_threshold["type"] == "routing"
    assert route_threshold["decision"] == "billing"
    assert route_threshold["confidence"] == pytest.approx(0.55)
    assert route_threshold["prediction_set"] == ["billing", "technical"]
    assert route_threshold["abstain"] is False
    assert route_threshold["route"] == "auto"

    route_conformal = decode_decision(
        qtype="choice",
        requested_type="routing",
        option_keys=["billing", "technical", "general"],
        raw_logits=route_logits,
        calibration=artifact,
        abstain_threshold=0.5,
        conformal_alpha=0.10,
        route_mode="conformal",
    )
    assert route_conformal["prediction_set"] == ["billing", "technical"]
    assert route_conformal["abstain"] is True
    assert route_conformal["route"] == "review"

    # Score (expected_score, normalized_score)
    score_probs = np.array([0.05, 0.10, 0.25, 0.50, 0.10])
    score_out = decode_decision(
        qtype="score",
        requested_type="score",
        option_keys=["0", "1", "2", "3", "4"],
        raw_logits=np.log(score_probs),
        calibration=artifact,
        abstain_threshold=0.6,
        conformal_alpha=0.10,
        route_mode="threshold",
    )
    expected_score = float(np.sum(np.arange(5) * score_probs))
    assert score_out["type"] == "score"
    assert score_out["decision"] == "3"
    assert score_out["expected_score"] == pytest.approx(expected_score)
    assert score_out["normalized_score"] == pytest.approx(expected_score / 4.0)
    assert score_out["confidence"] == pytest.approx(0.50)
    assert score_out["abstain"] is True
    assert score_out["route"] == "review"
    assert score_out["prediction_set"] == ["3"]

    # Multi-label (prediction_set is None, min binary margin confidence)
    ml_probs = np.array([0.96, 0.14, 0.03])
    ml_logits = np.log(ml_probs / (1.0 - ml_probs))
    ml_out = decode_decision(
        qtype="multi_label",
        requested_type="multi_label",
        option_keys=["duplicate_charge", "churn_risk", "security"],
        raw_logits=ml_logits,
        calibration=artifact,
        abstain_threshold=0.5,
        conformal_alpha=0.10,
        route_mode="conformal",
        multi_label_threshold=0.5,
    )
    assert ml_out["type"] == "multi_label"
    assert ml_out["decision"] == ["duplicate_charge"]
    assert ml_out["prediction_set"] is None
    assert ml_out["confidence"] == pytest.approx(0.86)
    assert ml_out["abstain"] is False
    assert ml_out["route"] == "auto"
    assert CONFORMAL_ALPHAS == (0.05, 0.10, 0.20)


def test_decode_decision_invalid_inputs() -> None:
    artifact = CalibrationArtifact.identity()
    with pytest.raises(ValueError, match="route_mode"):
        decode_decision(
            qtype="choice",
            requested_type="choice",
            option_keys=["a", "b"],
            raw_logits=np.array([0.0, 1.0]),
            calibration=artifact,
            route_mode="invalid",
        )
    with pytest.raises(ValueError, match="mismatch|length"):
        decode_decision(
            qtype="choice",
            requested_type="choice",
            option_keys=["a", "b"],
            raw_logits=np.array([0.0, 1.0, 2.0]),
            calibration=artifact,
        )
