from __future__ import annotations

import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from omni_decision.calibration import CalibrationArtifact
from omni_decision.export_and_publish import export_onnx_fp32
from omni_decision.modeling_omni_decision import OmniDecisionForDecision


def _sample_questions() -> dict[str, dict[str, Any]]:
    return {
        "needs_escalation": {
            "type": "boolean",
            "instructions": "Does this ticket require urgent human escalation?",
            "criteria": {
                "false": "no urgent escalation",
                "true": "yes urgent billing escalation",
            },
        },
        "is_duplicate": {
            "type": "noul",
            "instructions": "Customer reports duplicate charge error?",
        },
        "topic": {
            "type": "choice",
            "instructions": "Select ticket topic",
            "criteria": {
                "billing": "charge refund billing",
                "technical": "error technical help",
                "general": "general customer order",
            },
        },
        "queue": {
            "type": "routing",
            "instructions": "Which team should handle this ticket?",
            "criteria": {
                "billing": "refund charge",
                "technical": "error",
                "general": "general",
            },
        },
        "severity": {
            "type": "score",
            "instructions": "Rate ticket severity",
            "criteria": ["low", "medium", "high", "urgent"],
        },
        "tags": {
            "type": "multi_label",
            "instructions": "Select matching tags",
            "criteria": {
                "refund": "refund request",
                "urgent": "urgent ticket",
                "error": "technical error",
            },
        },
    }


def _make_calibration() -> CalibrationArtifact:
    return CalibrationArtifact(
        temperatures={
            "boolean:2": 1.15,
            "choice:3-5": 1.25,
            "score:2-5": 0.9,
            "multi_label": 1.1,
        },
        parent_temperatures={
            "boolean": 1.15,
            "choice": 1.25,
            "score": 0.9,
            "multi_label": 1.1,
        },
        conformal_q_hats={
            "boolean:2": {"0.10": 0.35},
            "choice:3-5": {"0.10": 0.45},
            "score:2-5": {"0.10": 0.55},
        },
        bucket_counts={
            "boolean:2": 100,
            "choice:3-5": 100,
            "score:2-5": 100,
            "multi_label": 100,
        },
    )


def test_runtime_module_does_not_import_torch_at_top_level() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import omni_decision.runtime; assert 'torch' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_option_embedding_cache_lru_and_counters() -> None:
    from omni_decision.runtime import OptionEmbeddingCache

    cache = OptionEmbeddingCache(max_entries=2)
    assert cache.size == 0
    assert cache.hits == 0
    assert cache.misses == 0

    vec_a = np.array([1.0, 2.0], dtype=np.float32)
    vec_b = np.array([3.0, 4.0], dtype=np.float32)
    vec_c = np.array([5.0, 6.0], dtype=np.float32)

    cache.put_many({"a": vec_a, "b": vec_b})
    assert cache.size == 2

    # Access "a" so "b" becomes least recently used
    got = cache.get_many(["a", "missing"])
    assert set(got.keys()) == {"a"}
    np.testing.assert_allclose(got["a"], vec_a)
    assert cache.hits == 1
    assert cache.misses == 1

    # Inserting "c" should evict "b", not "a"
    cache.put_many([("c", vec_c)])
    assert cache.size == 2
    got2 = cache.get_many(["a", "b", "c"])
    assert set(got2.keys()) == {"a", "c"}
    assert cache.hits == 3
    assert cache.misses == 2


def test_onnx_engine_matches_pytorch_engine_on_all_primitives(
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer: Any,
    tmp_path: Path,
) -> None:
    from omni_decision.runtime import OnnxDecisionEngine, PyTorchDecisionEngine

    fp32_dir = tmp_path / "onnx" / "fp32"
    export_onnx_fp32(tiny_model, fp32_dir, opset=17)
    calibration = _make_calibration()
    cal_path = tmp_path / "calibration.json"
    calibration.save(cal_path)

    onnx_engine = OnnxDecisionEngine(
        onnx_dir=fp32_dir,
        tokenizer=tiny_tokenizer,
        calibration=cal_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        precision="fp32",
        model_id="test/tiny-omni-decision",
        max_state_length=64,
        max_option_length=32,
        head_chunk_size=16,
    )
    pt_engine = PyTorchDecisionEngine(
        model=tiny_model,
        tokenizer=tiny_tokenizer,
        calibration=calibration,
        device="cpu",
        precision="fp32",
        model_id="test/tiny-omni-decision",
        max_state_length=64,
        max_option_length=32,
    )

    state = {"subject": "refund", "body": "customer charge order error help"}
    questions = _sample_questions()

    onnx_out = onnx_engine.decide(state=state, questions=questions, conformal_alpha=0.10)
    pt_out = pt_engine.decide(state=state, questions=questions, conformal_alpha=0.10)

    assert onnx_out["model"] == "test/tiny-omni-decision"
    assert pt_out["model"] == "test/tiny-omni-decision"
    assert onnx_out["latency_ms"] >= 0.0
    assert pt_out["latency_ms"] >= 0.0
    assert set(onnx_out["decisions"].keys()) == set(questions.keys())
    assert set(pt_out["decisions"].keys()) == set(questions.keys())

    for qkey, qspec in questions.items():
        ox = onnx_out["decisions"][qkey]
        pt = pt_out["decisions"][qkey]
        assert ox["type"] == qspec["type"]
        assert pt["type"] == qspec["type"]
        assert set(ox["probabilities"].keys()) == set(pt["probabilities"].keys())
        for opt_key in pt["probabilities"]:
            assert ox["probabilities"][opt_key] == pytest.approx(
                pt["probabilities"][opt_key], abs=1e-4
            )
        assert ox["confidence"] == pytest.approx(pt["confidence"], abs=1e-4)
        assert ox["decision"] == pt["decision"]
        assert ox["prediction_set"] == pt["prediction_set"]
        assert ox["abstain"] == pt["abstain"]
        assert ox["route"] == pt["route"]
        assert ox["temperature"] == pytest.approx(pt["temperature"], abs=1e-6)
        if qspec["type"] in {"boolean", "noul"}:
            assert ox["noul"] == pytest.approx(pt["noul"], abs=1e-4)
        if qspec["type"] == "score":
            assert ox["expected_score"] == pytest.approx(pt["expected_score"], abs=1e-4)
            assert ox["normalized_score"] == pytest.approx(pt["normalized_score"], abs=1e-4)

    for engine, expected_backend in ((onnx_engine, "onnx"), (pt_engine, "pytorch")):
        health = engine.health()
        assert health["status"] == "ok"
        assert health["backend"] == expected_backend
        assert health["precision"] == "fp32"
        assert isinstance(health["providers"], list) and len(health["providers"]) >= 1
        assert health["model_id"] == "test/tiny-omni-decision"
        assert "option_cache_size" in health
        assert "option_cache_hits" in health
        assert "option_cache_misses" in health
    assert onnx_engine.providers == ["CPUExecutionProvider"]


def test_default_providers_exclude_coreml_and_handle_dynamic_shapes(
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer: Any,
    tmp_path: Path,
) -> None:
    from omni_decision.runtime import DEFAULT_PROVIDERS, OnnxDecisionEngine

    assert "CoreMLExecutionProvider" not in DEFAULT_PROVIDERS
    assert DEFAULT_PROVIDERS == ("CUDAExecutionProvider", "CPUExecutionProvider")

    fp32_dir = tmp_path / "onnx" / "fp32"
    export_onnx_fp32(tiny_model, fp32_dir, opset=17)

    # Default providers=None must work across differently-sized states and question counts.
    engine = OnnxDecisionEngine(
        onnx_dir=fp32_dir,
        tokenizer=tiny_tokenizer,
        max_state_length=64,
        max_option_length=32,
    )
    assert "CoreMLExecutionProvider" not in engine.providers

    out_small = engine.decide(
        state="refund",
        questions={
            "q1": {"type": "boolean", "instructions": "urgent ticket"},
        },
    )
    out_larger = engine.decide(
        state="customer refund charge order error ticket help hello world test billing technical",
        questions=_sample_questions(),
    )
    assert set(out_small["decisions"].keys()) == {"q1"}
    assert set(out_larger["decisions"].keys()) == set(_sample_questions().keys())


def test_pytorch_engine_matches_model_dtype_for_ordinal_positions(
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer: Any,
) -> None:
    import torch

    from omni_decision.runtime import PyTorchDecisionEngine

    bf16_model = tiny_model.to(dtype=torch.bfloat16)
    engine = PyTorchDecisionEngine(
        model=bf16_model,
        tokenizer=tiny_tokenizer,
        device="cpu",
        precision="bf16",
        max_state_length=64,
        max_option_length=32,
    )
    out = engine.decide(
        state="customer refund charge order",
        questions={
            "severity": {
                "type": "score",
                "instructions": "rate severity",
                "criteria": ["low", "medium", "high", "urgent"],
            },
        },
    )
    assert set(out["decisions"].keys()) == {"severity"}
    assert len(out["decisions"]["severity"]["probabilities"]) == 4


def test_onnx_engine_filters_unavailable_providers_to_cpu_fallback(
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer: Any,
    tmp_path: Path,
) -> None:
    from omni_decision.runtime import OnnxDecisionEngine

    fp32_dir = tmp_path / "onnx" / "fp32"
    export_onnx_fp32(tiny_model, fp32_dir, opset=17)

    engine = OnnxDecisionEngine(
        onnx_dir=fp32_dir,
        tokenizer=tiny_tokenizer,
        providers=["NonExistentExecutionProvider"],
    )
    assert engine.providers == ["CPUExecutionProvider"]


def test_onnx_engine_chunks_large_question_batches_and_caches_options(
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer: Any,
    tmp_path: Path,
) -> None:
    from omni_decision.runtime import OnnxDecisionEngine

    fp32_dir = tmp_path / "onnx" / "fp32"
    export_onnx_fp32(tiny_model, fp32_dir, opset=17)

    max_entries = 64
    engine = OnnxDecisionEngine(
        onnx_dir=fp32_dir,
        tokenizer=tiny_tokenizer,
        calibration=CalibrationArtifact.identity(),
        providers=["CPUExecutionProvider"],
        precision="fp32",
        max_state_length=64,
        max_option_length=32,
        head_chunk_size=16,
        max_cache_entries=max_entries,
    )

    # Track decision_head batch sizes to verify chunking at <= 16
    chunk_sizes: list[int] = []
    orig_head_run = engine._head_sess.run

    def spying_head_run(output_names: Any, input_feed: dict[str, Any], *args: Any, **kwargs: Any):
        chunk_sizes.append(int(input_feed["state_hidden"].shape[0]))
        return orig_head_run(output_names, input_feed, *args, **kwargs)

    engine._head_sess.run = spying_head_run  # type: ignore[method-assign]

    questions: dict[str, dict[str, Any]] = {}
    for i in range(20):
        questions[f"q_{i}"] = {
            "type": "boolean" if i % 2 == 0 else "choice",
            "instructions": f"ticket question {i}",
            "criteria": (
                {"false": "no", "true": "yes"}
                if i % 2 == 0
                else {"billing": "billing", "technical": "technical", "general": "general"}
            ),
        }

    state = "customer refund charge order error ticket"
    cold = engine.decide(state=state, questions=questions)
    assert len(cold["decisions"]) == 20
    assert all(sz <= 16 for sz in chunk_sizes)
    assert sum(chunk_sizes) == 20
    assert len(chunk_sizes) == 2

    cold_health = engine.health()
    cold_hits = cold_health["option_cache_hits"]
    cold_misses = cold_health["option_cache_misses"]
    assert cold_misses > 0
    assert cold_health["option_cache_size"] <= max_entries

    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    def worker() -> dict[str, Any]:
        try:
            barrier.wait(timeout=10)
            return engine.decide(state=state, questions=questions)
        except BaseException as exc:  # pragma: no cover - surfaced in assertion
            errors.append(exc)
            raise

    with ThreadPoolExecutor(max_workers=4) as pool:
        warm_results = list(pool.map(lambda _: worker(), range(4)))

    assert not errors
    for warm in warm_results:
        assert set(warm["decisions"].keys()) == set(questions.keys())
        for qkey in questions:
            for opt_key, prob in cold["decisions"][qkey]["probabilities"].items():
                assert warm["decisions"][qkey]["probabilities"][opt_key] == pytest.approx(
                    prob, abs=1e-6
                )

    warm_health = engine.health()
    assert warm_health["option_cache_hits"] > cold_hits
    assert warm_health["option_cache_misses"] == cold_misses
    assert warm_health["option_cache_size"] <= max_entries


def test_decide_batch_shares_batched_state_encoder(
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer: Any,
    tmp_path: Path,
) -> None:
    from omni_decision.runtime import OnnxDecisionEngine

    fp32_dir = tmp_path / "onnx" / "fp32"
    export_onnx_fp32(tiny_model, fp32_dir, opset=17)

    engine = OnnxDecisionEngine(
        onnx_dir=fp32_dir,
        tokenizer=tiny_tokenizer,
        calibration=_make_calibration(),
        providers=["CPUExecutionProvider"],
        precision="fp32",
        max_state_length=64,
        max_option_length=32,
        head_chunk_size=16,
    )

    requests: list[dict[str, Any]] = [
        {
            "state": "billing refund charge order",
            "questions": {
                "is_billing": {
                    "type": "boolean",
                    "instructions": "billing issue",
                },
                "queue": {
                    "type": "routing",
                    "instructions": "route ticket",
                    "criteria": {
                        "billing": "billing refund",
                        "technical": "error help",
                        "general": "general order",
                    },
                },
            },
        },
        {
            "state": {"message": "technical error hello world test"},
            "questions": {
                "severity": {
                    "type": "score",
                    "instructions": "rate severity",
                    "criteria": ["low", "medium", "high", "urgent"],
                },
            },
            "abstain_threshold": 0.99,
            "route_mode": "conformal",
        },
        {
            "state": ["general", "customer", "order", "help"],
            "questions": {
                "tags": {
                    "type": "multi_label",
                    "instructions": "applicable tags",
                    "criteria": {"refund": "refund", "urgent": "urgent", "error": "error"},
                },
            },
            "multi_label_threshold": 0.3,
        },
    ]

    singles = [engine.decide(**req) for req in requests]

    # Spy on backbone calls to confirm the 3 states share a single batched encoder call
    backbone_batch_sizes: list[int] = []
    orig_bb_run = engine._backbone_sess.run

    def spying_bb_run(output_names: Any, input_feed: dict[str, Any], *args: Any, **kwargs: Any):
        backbone_batch_sizes.append(int(input_feed["input_ids"].shape[0]))
        return orig_bb_run(output_names, input_feed, *args, **kwargs)

    engine._backbone_sess.run = spying_bb_run  # type: ignore[method-assign]

    batched = engine.decide_batch(requests)
    assert len(batched) == 3
    # Options are already warm in cache, so backbone runs once with batch size 3 for all states
    assert backbone_batch_sizes == [3]

    for single, batch_item in zip(singles, batched):
        assert set(batch_item["decisions"].keys()) == set(single["decisions"].keys())
        for qkey in single["decisions"]:
            s_dec = single["decisions"][qkey]
            b_dec = batch_item["decisions"][qkey]
            for opt_key in s_dec["probabilities"]:
                assert b_dec["probabilities"][opt_key] == pytest.approx(
                    s_dec["probabilities"][opt_key], abs=1e-4
                )
            assert b_dec["decision"] == s_dec["decision"]
            assert b_dec["abstain"] == s_dec["abstain"]
            assert b_dec["route"] == s_dec["route"]
