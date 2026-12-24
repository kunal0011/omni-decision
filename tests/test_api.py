from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from omni_decision.calibration import CalibrationArtifact
from omni_decision.export_and_publish import export_onnx_fp32
from omni_decision.modeling_omni_decision import OmniDecisionForDecision


def _make_calibration() -> CalibrationArtifact:
    return CalibrationArtifact(
        temperatures={
            "boolean:2": 1.18,
            "choice:3-5": 1.12,
            "score:2-5": 1.09,
            "multi_label": 1.04,
        },
        parent_temperatures={
            "boolean": 1.18,
            "choice": 1.12,
            "score": 1.09,
            "multi_label": 1.04,
        },
        conformal_q_hats={
            "boolean:2": {"0.05": 0.6, "0.10": 0.45, "0.20": 0.3},
            "choice:3-5": {"0.05": 0.85, "0.10": 0.75, "0.20": 0.55},
            "score:2-5": {"0.05": 0.85, "0.10": 0.75, "0.20": 0.55},
        },
        bucket_counts={
            "boolean:2": 100,
            "choice:3-5": 100,
            "score:2-5": 100,
            "multi_label": 100,
        },
    )


def _spec_10_2_payload() -> dict[str, Any]:
    return {
        "state": {"subject": "Refund request", "body": "Charged twice for order #9912."},
        "questions": {
            "needs_escalation": {
                "type": "boolean",
                "instructions": "Does this ticket require urgent human escalation?",
                "criteria": {
                    "false": "Standard automated resolution is fine.",
                    "true": "Requires human billing review.",
                },
            },
            "queue": {
                "type": "routing",
                "instructions": "Which team should handle this ticket?",
                "criteria": {
                    "billing": "Payment, duplicate charge, or refund issues.",
                    "technical": "Bugs or outages.",
                    "general": "Account or general inquiries.",
                },
            },
            "severity": {
                "type": "score",
                "instructions": "How severe is the customer impact?",
                "criteria": ["None", "Low", "Medium", "High", "Critical"],
            },
            "tags": {
                "type": "multi_label",
                "instructions": "Which tags apply?",
                "criteria": {
                    "duplicate_charge": "Customer reports double billing.",
                    "churn_risk": "Customer threatens to cancel.",
                    "security": "Potential fraud or unauthorized access.",
                },
            },
        },
        "abstain_threshold": 0.5,
        "conformal_alpha": 0.1,
        "route_mode": "threshold",
        "multi_label_threshold": 0.5,
    }


def _make_client(
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer: Any,
    tmp_path: Path,
    model_id: str = "kunal0011/omni-decision-v1",
) -> TestClient:
    from omni_decision.api.app import create_app
    from omni_decision.runtime import OnnxDecisionEngine

    fp32_dir = tmp_path / "onnx" / "fp32"
    export_onnx_fp32(tiny_model, fp32_dir, opset=17)
    cal_path = tmp_path / "calibration.json"
    _make_calibration().save(cal_path)

    engine = OnnxDecisionEngine(
        onnx_dir=fp32_dir,
        tokenizer=tiny_tokenizer,
        calibration=cal_path,
        providers=["CPUExecutionProvider"],
        precision="fp32",
        model_id=model_id,
        max_state_length=64,
        max_option_length=32,
        head_chunk_size=16,
    )
    app = create_app(engine, model_id=model_id)
    return TestClient(app)


def test_api_decide_full_contract_and_metrics(
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer: Any,
    tmp_path: Path,
) -> None:
    client = _make_client(tiny_model, tiny_tokenizer, tmp_path)

    resp = client.post("/v1/decide", json=_spec_10_2_payload())
    assert resp.status_code == 200
    body = resp.json()

    assert body["model"] == "kunal0011/omni-decision-v1"
    assert isinstance(body["latency_ms"], float)
    assert body["latency_ms"] >= 0.0

    decisions = body["decisions"]
    assert set(decisions.keys()) == {"needs_escalation", "queue", "severity", "tags"}

    # boolean
    esc = decisions["needs_escalation"]
    assert set(esc.keys()) == {
        "type",
        "decision",
        "noul",
        "probabilities",
        "confidence",
        "prediction_set",
        "abstain",
        "route",
        "temperature",
    }
    assert esc["type"] == "boolean"
    assert isinstance(esc["decision"], bool)
    assert 0.0 <= esc["noul"] <= 1.0
    assert set(esc["probabilities"].keys()) == {"false", "true"}
    assert sum(esc["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert isinstance(esc["prediction_set"], list) and len(esc["prediction_set"]) >= 1
    assert isinstance(esc["abstain"], bool)
    assert esc["route"] == ("review" if esc["abstain"] else "auto")
    assert esc["temperature"] == pytest.approx(1.18, abs=1e-5)

    # routing (choice alias echoed)
    queue = decisions["queue"]
    assert set(queue.keys()) == {
        "type",
        "decision",
        "probabilities",
        "confidence",
        "prediction_set",
        "abstain",
        "route",
        "temperature",
    }
    assert queue["type"] == "routing"
    assert queue["decision"] in {"billing", "technical", "general"}
    assert set(queue["probabilities"].keys()) == {"billing", "technical", "general"}
    assert sum(queue["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert isinstance(queue["prediction_set"], list) and len(queue["prediction_set"]) >= 1

    # score
    sev = decisions["severity"]
    assert set(sev.keys()) == {
        "type",
        "decision",
        "expected_score",
        "normalized_score",
        "probabilities",
        "confidence",
        "prediction_set",
        "abstain",
        "route",
        "temperature",
    }
    assert sev["type"] == "score"
    assert sev["decision"] in {"0", "1", "2", "3", "4"}
    assert 0.0 <= sev["expected_score"] <= 4.0
    assert 0.0 <= sev["normalized_score"] <= 1.0
    assert set(sev["probabilities"].keys()) == {"0", "1", "2", "3", "4"}
    assert sum(sev["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)

    # multi_label
    tags = decisions["tags"]
    assert set(tags.keys()) == {
        "type",
        "decision",
        "probabilities",
        "confidence",
        "prediction_set",
        "abstain",
        "route",
        "temperature",
    }
    assert tags["type"] == "multi_label"
    assert isinstance(tags["decision"], list)
    assert set(tags["decision"]).issubset({"duplicate_charge", "churn_risk", "security"})
    assert set(tags["probabilities"].keys()) == {"duplicate_charge", "churn_risk", "security"}
    assert tags["prediction_set"] is None

    # Second identical call should hit the option embedding cache
    resp2 = client.post("/v1/decide", json=_spec_10_2_payload())
    assert resp2.status_code == 200

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["backend"] == "onnx"
    assert health["precision"] == "fp32"
    assert health["providers"] == ["CPUExecutionProvider"]
    assert health["model_id"] == "kunal0011/omni-decision-v1"
    assert health["option_cache_size"] == 13  # 2 + 3 + 5 + 3 unique options
    assert health["option_cache_hits"] == 13
    assert health["option_cache_misses"] == 13

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "text/plain" in metrics_resp.headers["content-type"]
    assert "version=0.0.4" in metrics_resp.headers["content-type"]
    metrics_text = metrics_resp.text
    for metric_name in (
        "omni_decision_requests_total",
        "omni_decision_latency_ms",
        "omni_decision_option_cache_hits_total",
        "omni_decision_option_cache_misses_total",
        "omni_decision_abstentions_total",
    ):
        assert metric_name in metrics_text
    assert 'omni_decision_latency_ms_bucket{le="+Inf"} 2' in metrics_text
    assert "omni_decision_requests_total 2" in metrics_text
    assert "omni_decision_option_cache_hits_total 13" in metrics_text
    assert "omni_decision_option_cache_misses_total 13" in metrics_text


def test_api_batch_decide(
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer: Any,
    tmp_path: Path,
) -> None:
    client = _make_client(tiny_model, tiny_tokenizer, tmp_path)

    req_1 = {
        "state": "Billing refund help",
        "questions": {
            "is_refund": {
                "type": "boolean",
                "instructions": "Is this a refund request?",
            }
        },
    }
    req_2 = {
        "state": {"body": "Technical error ticket"},
        "questions": {
            "queue": {
                "type": "choice",
                "instructions": "Route ticket",
                "criteria": {"billing": "refund charge", "technical": "error help"},
            }
        },
    }

    resp = client.post("/v1/decide/batch", json={"requests": [req_1, req_2]})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["responses"]) == 2
    assert set(body["responses"][0]["decisions"].keys()) == {"is_refund"}
    assert set(body["responses"][1]["decisions"].keys()) == {"queue"}
    assert body["responses"][0]["model"] == "kunal0011/omni-decision-v1"
    assert body["responses"][1]["model"] == "kunal0011/omni-decision-v1"

    metrics_text = client.get("/metrics").text
    assert "omni_decision_requests_total 2" in metrics_text
    assert 'omni_decision_latency_ms_bucket{le="+Inf"} 1' in metrics_text


def test_api_validation_and_aliases(
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer: Any,
    tmp_path: Path,
) -> None:
    client = _make_client(tiny_model, tiny_tokenizer, tmp_path)

    # 0 questions -> 422
    assert client.post("/v1/decide", json={"state": "hello", "questions": {}}).status_code == 422

    # 65 questions -> 422
    too_many_q = {
        f"q{i}": {"type": "boolean", "instructions": f"Question {i}"} for i in range(65)
    }
    assert (
        client.post("/v1/decide", json={"state": "hello", "questions": too_many_q}).status_code
        == 422
    )

    # 0 batch items -> 422
    assert client.post("/v1/decide/batch", json={"requests": []}).status_code == 422

    # 33 batch items -> 422
    single_req = {
        "state": "hello",
        "questions": {"q": {"type": "boolean", "instructions": "Test?"}},
    }
    assert (
        client.post("/v1/decide/batch", json={"requests": [single_req] * 33}).status_code == 422
    )

    # choice with < 2 options -> 422
    bad_choice = {
        "state": "hello",
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"only_one": "single option"},
            }
        },
    }
    assert client.post("/v1/decide", json=bad_choice).status_code == 422

    # routing with < 2 options -> 422
    bad_routing = {
        "state": "hello",
        "questions": {
            "q": {
                "type": "routing",
                "instructions": "Route",
                "criteria": {"only_one": "single queue"},
            }
        },
    }
    assert client.post("/v1/decide", json=bad_routing).status_code == 422

    # score with < 2 rubric strings -> 422
    bad_score = {
        "state": "hello",
        "questions": {
            "q": {"type": "score", "instructions": "Rate", "criteria": ["only_one"]}
        },
    }
    assert client.post("/v1/decide", json=bad_score).status_code == 422

    # multi_label with empty criteria -> 422
    bad_ml = {
        "state": "hello",
        "questions": {"q": {"type": "multi_label", "instructions": "Tags", "criteria": {}}},
    }
    assert client.post("/v1/decide", json=bad_ml).status_code == 422

    # boolean with invalid criteria key -> 422
    bad_bool = {
        "state": "hello",
        "questions": {
            "q": {
                "type": "boolean",
                "instructions": "Flag?",
                "criteria": {"yes": "invalid key"},
            }
        },
    }
    assert client.post("/v1/decide", json=bad_bool).status_code == 422

    # invalid conformal_alpha / route_mode / abstain_threshold -> 422
    assert (
        client.post(
            "/v1/decide",
            json={**single_req, "conformal_alpha": 0.15},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/v1/decide",
            json={**single_req, "route_mode": "invalid"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/v1/decide",
            json={**single_req, "abstain_threshold": 1.2},
        ).status_code
        == 422
    )

    # Valid noul + routing aliases and route_mode="conformal"
    alias_resp = client.post(
        "/v1/decide",
        json={
            "state": "customer refund ticket",
            "questions": {
                "flag": {"type": "noul", "instructions": "Urgent refund?"},
                "flag_with_criteria": {
                    "type": "noul",
                    "instructions": "Escalate?",
                    "criteria": {"false": "no", "true": "yes"},
                },
                "route_q": {
                    "type": "routing",
                    "instructions": "Which queue?",
                    "criteria": {"billing": "charge", "technical": "error", "general": "help"},
                },
            },
            "conformal_alpha": 0.05,
            "route_mode": "conformal",
        },
    )
    assert alias_resp.status_code == 200
    alias_body = alias_resp.json()
    assert alias_body["decisions"]["flag"]["type"] == "noul"
    assert alias_body["decisions"]["flag_with_criteria"]["type"] == "noul"
    assert alias_body["decisions"]["route_q"]["type"] == "routing"
    assert isinstance(alias_body["decisions"]["flag"]["decision"], bool)
    assert 0.0 <= alias_body["decisions"]["flag"]["noul"] <= 1.0
    assert alias_body["decisions"]["route_q"]["route"] in {"auto", "review"}


def test_server_cli_parser_and_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    from omni_decision.api.server import build_parser, parse_providers
    from omni_decision.runtime import DEFAULT_PROVIDERS

    assert parse_providers(None) is None
    assert parse_providers("  ") is None
    assert parse_providers("CoreMLExecutionProvider, CPUExecutionProvider") == [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]

    monkeypatch.delenv("OMNI_DECISION_PROVIDERS", raising=False)
    monkeypatch.setenv("OMNI_DECISION_MODEL_DIR", "/models/omni")
    monkeypatch.setenv("OMNI_DECISION_BACKEND", "onnx")
    monkeypatch.setenv("OMNI_DECISION_PRECISION", "int8")
    monkeypatch.setenv("OMNI_DECISION_HOST", "127.0.0.1")
    monkeypatch.setenv("OMNI_DECISION_PORT", "9001")

    args = build_parser().parse_args([])
    assert args.model_dir == "/models/omni"
    assert args.backend == "onnx"
    assert args.precision == "int8"
    assert args.host == "127.0.0.1"
    assert args.port == 9001
    assert parse_providers(args.providers) is None
    assert DEFAULT_PROVIDERS == ("CUDAExecutionProvider", "CPUExecutionProvider")

    monkeypatch.setenv(
        "OMNI_DECISION_PROVIDERS",
        "CoreMLExecutionProvider,CPUExecutionProvider",
    )
    args_env = build_parser().parse_args([])
    assert parse_providers(args_env.providers) == [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]

    args_cli = build_parser().parse_args(
        ["--model-dir", "/tmp/m", "--providers", "CPUExecutionProvider"]
    )
    assert args_cli.model_dir == "/tmp/m"
    assert parse_providers(args_cli.providers) == ["CPUExecutionProvider"]
