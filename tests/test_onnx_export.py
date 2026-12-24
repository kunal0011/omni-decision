from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import onnx
import pytest
import torch

from omni_decision.calibration import CalibrationArtifact
from omni_decision.modeling_omni_decision import OmniDecisionForDecision


def _make_batch(
    seed: int,
    num_states: int,
    state_len: int,
    num_options: int,
    opt_len: int,
    question_state_index: list[int],
    question_option_indices: list[list[int]],
    question_type_ids: list[int],
    ordinal_positions: list[list[float]],
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    state_input_ids = torch.randint(5, 100, (num_states, state_len), generator=gen)
    state_attention_mask = torch.ones((num_states, state_len), dtype=torch.long)
    if state_len > 4:
        state_attention_mask[0, -2:] = 0

    option_input_ids = torch.randint(5, 100, (num_options, opt_len), generator=gen)
    option_attention_mask = torch.ones((num_options, opt_len), dtype=torch.long)
    if opt_len > 3:
        option_attention_mask[0, -1:] = 0

    opt_idx = torch.tensor(question_option_indices, dtype=torch.long)
    opt_mask_q = (opt_idx >= 0).long()

    return {
        "state_input_ids": state_input_ids,
        "state_attention_mask": state_attention_mask,
        "option_input_ids": option_input_ids,
        "option_attention_mask": option_attention_mask,
        "question_option_indices": opt_idx,
        "option_attention_mask_q": opt_mask_q,
        "question_state_index": torch.tensor(question_state_index, dtype=torch.long),
        "question_type_ids": torch.tensor(question_type_ids, dtype=torch.long),
        "ordinal_positions": torch.tensor(ordinal_positions, dtype=torch.float32),
    }


def _dim_info(value_info: onnx.ValueInfoProto) -> list[str | int]:
    dims: list[str | int] = []
    for d in value_info.type.tensor_type.shape.dim:
        if d.dim_param:
            dims.append(d.dim_param)
        else:
            dims.append(int(d.dim_value))
    return dims


def test_export_three_graphs_exact_io_names_and_dynamic_axes(
    tiny_model: OmniDecisionForDecision,
    tmp_path: Path,
) -> None:
    from omni_decision.export_and_publish import export_onnx_fp32

    fp32_dir = tmp_path / "onnx" / "fp32"
    exported = export_onnx_fp32(tiny_model, fp32_dir, opset=17)

    expected_files = {
        "backbone_encoder": fp32_dir / "backbone_encoder.onnx",
        "option_pooler": fp32_dir / "option_pooler.onnx",
        "decision_head": fp32_dir / "decision_head.onnx",
    }
    assert set(exported.keys()) == set(expected_files.keys())
    for key, expected_path in expected_files.items():
        assert exported[key] == expected_path
        assert expected_path.is_file()
        model_proto = onnx.load(str(expected_path))
        onnx.checker.check_model(model_proto)

    backbone = onnx.load(str(expected_files["backbone_encoder"]))
    assert [i.name for i in backbone.graph.input] == ["input_ids", "attention_mask"]
    assert [o.name for o in backbone.graph.output] == ["last_hidden_state"]
    assert _dim_info(backbone.graph.input[0]) == ["batch", "seq_len"]
    assert _dim_info(backbone.graph.input[1]) == ["batch", "seq_len"]
    assert _dim_info(backbone.graph.output[0])[:2] == ["batch", "seq_len"]

    pooler = onnx.load(str(expected_files["option_pooler"]))
    assert [i.name for i in pooler.graph.input] == ["last_hidden_state", "attention_mask"]
    assert [o.name for o in pooler.graph.output] == ["option_embeddings"]
    assert _dim_info(pooler.graph.input[0])[:2] == ["num_options", "opt_len"]
    assert _dim_info(pooler.graph.input[1]) == ["num_options", "opt_len"]
    assert _dim_info(pooler.graph.output[0])[0] == "num_options"

    head = onnx.load(str(expected_files["decision_head"]))
    assert [i.name for i in head.graph.input] == [
        "state_hidden",
        "state_attention_mask",
        "option_embeddings",
        "option_attention_mask",
        "question_type_ids",
        "ordinal_positions",
    ]
    assert [o.name for o in head.graph.output] == ["logits"]
    assert _dim_info(head.graph.input[0])[:2] == ["num_questions", "state_len"]
    assert _dim_info(head.graph.input[1]) == ["num_questions", "state_len"]
    assert _dim_info(head.graph.input[2])[:2] == ["num_questions", "max_options"]
    assert _dim_info(head.graph.input[3]) == ["num_questions", "max_options"]
    assert _dim_info(head.graph.input[4]) == ["num_questions"]
    assert _dim_info(head.graph.input[5]) == ["num_questions", "max_options"]
    assert _dim_info(head.graph.output[0]) == ["num_questions", "max_options"]
    assert head.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT


def test_fp32_and_int8_onnx_parity_against_pytorch(
    tiny_model: OmniDecisionForDecision,
    tmp_path: Path,
) -> None:
    from omni_decision.export_and_publish import (
        export_onnx_fp32,
        quantize_onnx_int8,
        verify_onnx_parity,
    )

    fp32_dir = tmp_path / "onnx" / "fp32"
    int8_dir = tmp_path / "onnx" / "int8"

    export_onnx_fp32(tiny_model, fp32_dir, opset=17)
    quantized = quantize_onnx_int8(fp32_dir, int8_dir)

    assert (int8_dir / "option_pooler.onnx").read_bytes() == (
        fp32_dir / "option_pooler.onnx"
    ).read_bytes()
    for path in quantized.values():
        assert path.is_file()
        onnx.checker.check_model(str(path))

    # Batch 1: 2 states (len 10), 5 options (len 6), 3 questions, max_options=3
    batch1 = _make_batch(
        seed=42,
        num_states=2,
        state_len=10,
        num_options=5,
        opt_len=6,
        question_state_index=[0, 0, 1],
        question_option_indices=[[0, 1, -1], [2, 3, 4], [0, 4, -1]],
        question_type_ids=[0, 1, 2],
        ordinal_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    # Batch 2: different (num_questions, state_len, max_options) to verify dynamic axes
    batch2 = _make_batch(
        seed=99,
        num_states=3,
        state_len=17,
        num_options=7,
        opt_len=9,
        question_state_index=[0, 1, 2, 0, 2],
        question_option_indices=[
            [0, 1, -1, -1, -1],
            [2, 3, 4, -1, -1],
            [1, 2, 3, 4, 5],
            [0, 6, -1, -1, -1],
            [3, 4, 5, 6, -1],
        ],
        question_type_ids=[0, 1, 2, 3, 1],
        ordinal_positions=[
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 2.0, 3.0, 4.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ],
    )

    for batch in (batch1, batch2):
        fp32_metrics = verify_onnx_parity(tiny_model, fp32_dir, batch, atol=1e-4)
        assert fp32_metrics["max_abs_diff"] <= 1e-4
        assert fp32_metrics["top1_agreement"] == 1.0

        int8_metrics = verify_onnx_parity(tiny_model, int8_dir, batch, atol=1e-4)
        assert int8_metrics["max_abs_diff"] >= 0.0
        assert torch.isfinite(torch.tensor(int8_metrics["max_abs_diff"]))
        assert 0.0 <= int8_metrics["top1_agreement"] <= 1.0


def test_package_hf_manifest_and_private_on_fail_publish(
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from omni_decision import export_and_publish as mod

    model_dir = tmp_path / "model"
    model_dir.mkdir(parents=True)
    tiny_model.save_pretrained(model_dir, safe_serialization=True)
    tiny_tokenizer.save_pretrained(model_dir)

    onnx_root = tmp_path / "onnx"
    mod.export_onnx_fp32(tiny_model, onnx_root / "fp32", opset=17)
    mod.quantize_onnx_int8(onnx_root / "fp32", onnx_root / "int8")

    eval_report = {
        "gates_passed": False,
        "gates": {"overall_macro_accuracy": {"value": 0.65, "threshold": 0.80, "passed": False}},
        "metrics": {"overall_macro_accuracy": 0.65},
    }
    calibration = CalibrationArtifact(
        temperatures={"boolean:2": 1.15},
        parent_temperatures={"boolean": 1.15},
        conformal_q_hats={"boolean:2": {"0.10": 0.25}},
        bucket_counts={"boolean:2": 100},
    )

    staged_dir = tmp_path / "staged"
    result_dir = mod.package_hf_repo(
        model_dir=model_dir,
        onnx_root=onnx_root,
        eval_report=eval_report,
        calibration=calibration,
        output_dir=staged_dir,
    )
    assert result_dir == staged_dir

    required_files = [
        "config.json",
        "configuration_omni_decision.py",
        "modeling_omni_decision.py",
        "processing_omni_decision.py",
        "calibration.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "eval_report.json",
        "onnx/fp32/backbone_encoder.onnx",
        "onnx/fp32/option_pooler.onnx",
        "onnx/fp32/decision_head.onnx",
        "onnx/int8/backbone_encoder.onnx",
        "onnx/int8/option_pooler.onnx",
        "onnx/int8/decision_head.onnx",
        "README.md",
    ]
    for rel in required_files:
        assert (staged_dir / rel).is_file(), f"Missing staged file: {rel}"

    cfg = json.loads((staged_dir / "config.json").read_text(encoding="utf-8"))
    assert "auto_map" in cfg
    assert "AutoConfig" in cfg["auto_map"]
    assert "AutoModel" in cfg["auto_map"]

    readme = (staged_dir / "README.md").read_text(encoding="utf-8")
    assert "apache-2.0" in readme.lower()

    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            calls.append(("init", {"token": token}))

        def create_repo(self, **kwargs: Any) -> SimpleNamespace:
            calls.append(("create_repo", kwargs))
            return SimpleNamespace(repo_id=kwargs["repo_id"])

        def upload_folder(self, **kwargs: Any) -> None:
            calls.append(("upload_folder", kwargs))

        def update_repo_settings(self, **kwargs: Any) -> None:
            calls.append(("update_repo_settings", kwargs))

    monkeypatch.setattr(mod, "HfApi", FakeHfApi)
    monkeypatch.setenv("HF_TOKEN", "hf_env_test_token")

    # gates_passed=False MUST stay private even with make_public_if_passed=True
    pub_fail = mod.publish_to_hf_hub(
        staged_dir=staged_dir,
        repo_id="kunal0011/omni-decision-v1",
        make_public_if_passed=True,
        token=None,
    )
    assert pub_fail["private"] is True
    assert pub_fail["gates_passed"] is False
    assert ("init", {"token": "hf_env_test_token"}) in calls
    create_call = next(k for name, k in calls if name == "create_repo")
    assert create_call["private"] is True
    assert all(name != "update_repo_settings" for name, _ in calls)

    # gates_passed=True with make_public_if_passed=True flips public
    calls.clear()
    (staged_dir / "eval_report.json").write_text(
        json.dumps({"gates_passed": True}), encoding="utf-8"
    )
    pub_pass = mod.publish_to_hf_hub(
        staged_dir=staged_dir,
        repo_id="kunal0011/omni-decision-v1",
        make_public_if_passed=True,
        token="hf_explicit",
    )
    assert pub_pass["private"] is False
    assert pub_pass["gates_passed"] is True
    assert ("init", {"token": "hf_explicit"}) in calls
    create_call = next(k for name, k in calls if name == "create_repo")
    assert create_call["private"] is False
    update_call = next(k for name, k in calls if name == "update_repo_settings")
    assert update_call["private"] is False


def test_verify_onnx_parity_accepts_collated_batch_with_extra_keys(
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer: Any,
    tmp_path: Path,
) -> None:
    from omni_decision.export_and_publish import export_onnx_fp32, verify_onnx_parity
    from omni_decision.processing_omni_decision import (
        DecisionExample,
        QuestionSpec,
        collate_decision_batch,
        format_option_texts,
    )

    keys, texts = format_option_texts(
        "routing",
        "route ticket",
        {"billing": "refund charge", "technical": "error help"},
    )
    ex = DecisionExample(
        example_id="ex_1",
        dataset_id="demo",
        state="refund charge customer",
        questions=[
            QuestionSpec(
                key="queue",
                qtype="choice",
                requested_type="routing",
                instructions="route ticket",
                option_keys=keys,
                option_texts=texts,
                ordinal_positions=[0.0, 0.0],
                target_label=0,
            )
        ],
    )
    collated = collate_decision_batch(
        [ex],
        tiny_tokenizer,
        max_state_length=32,
        max_option_length=16,
        shuffle_options=False,
    )
    assert len(collated) > 10  # includes target/metadata keys

    fp32_dir = tmp_path / "onnx" / "fp32"
    export_onnx_fp32(tiny_model, fp32_dir, opset=17)
    metrics = verify_onnx_parity(tiny_model, fp32_dir, collated, atol=1e-4)
    assert metrics["max_abs_diff"] <= 1e-4
    assert metrics["top1_agreement"] == 1.0


def test_eval_report_integration_with_package_and_publish(
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from omni_decision import export_and_publish as mod
    from omni_decision.evaluation import check_release_gates, evaluate_predictions

    model_dir = tmp_path / "model"
    model_dir.mkdir(parents=True)
    tiny_model.save_pretrained(model_dir, safe_serialization=True)
    tiny_tokenizer.save_pretrained(model_dir)

    onnx_root = tmp_path / "onnx"
    mod.export_onnx_fp32(tiny_model, onnx_root / "fp32", opset=17)
    mod.quantize_onnx_int8(onnx_root / "fp32", onnx_root / "int8")

    cal = CalibrationArtifact.identity()
    records = [
        {
            "dataset_id": "typed_decisions",
            "qtype": "choice",
            "option_keys": ["a", "b"],
            "logits": [6.0, -6.0],
            "target_label": 0,
        },
        {
            "dataset_id": "boolq",
            "qtype": "boolean",
            "option_keys": ["false", "true"],
            "logits": [6.0, -6.0],
            "target_label": 0,
        },
        {
            "dataset_id": "boolq",
            "qtype": "boolean",
            "option_keys": ["false", "true"],
            "logits": [-6.0, 6.0],
            "target_label": 1,
        },
        {
            "dataset_id": "helpsteer2",
            "qtype": "score",
            "option_keys": ["0", "1", "2", "3", "4"],
            "logits": [-10.0, -10.0, 10.0, -10.0, -10.0],
            "target_label": 2,
        },
    ]

    # Case 1: real report with passing gates (only nested release_gates, no top-level gates_passed)
    pass_report = evaluate_predictions(records, cal)
    pass_report["onnx_parity"] = {
        "fp32_max_abs_diff": 1e-5,
        "int8_top1_agreement": 0.995,
        "int8_ece_delta": 0.005,
    }
    pass_report["release_gates"] = check_release_gates(pass_report)
    assert pass_report["release_gates"]["gates_passed"] is True

    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            calls.append(("init", {"token": token}))

        def create_repo(self, **kwargs: Any) -> SimpleNamespace:
            calls.append(("create_repo", kwargs))
            return SimpleNamespace(repo_id=kwargs["repo_id"])

        def upload_folder(self, **kwargs: Any) -> None:
            calls.append(("upload_folder", kwargs))

        def update_repo_settings(self, **kwargs: Any) -> None:
            calls.append(("update_repo_settings", kwargs))

    monkeypatch.setattr(mod, "HfApi", FakeHfApi)

    staged_pass = mod.package_hf_repo(
        model_dir=model_dir,
        onnx_root=onnx_root,
        eval_report=pass_report,
        calibration=cal,
        output_dir=tmp_path / "staged_pass",
    )
    readme_pass = (staged_pass / "README.md").read_text(encoding="utf-8")
    assert "**PASS**" in readme_pass
    assert "overall.macro_accuracy" in readme_pass
    assert "overall_macro_accuracy" in readme_pass
    pub_pass = mod.publish_to_hf_hub(
        staged_dir=staged_pass,
        repo_id="kunal0011/omni-decision-v1",
        make_public_if_passed=True,
        token="hf_test",
    )
    assert pub_pass["gates_passed"] is True
    assert pub_pass["private"] is False

    # Case 2: real report with failing gates stays private
    fail_report = evaluate_predictions(records, cal)
    fail_report["release_gates"] = check_release_gates(fail_report)  # missing onnx_parity -> fail
    assert fail_report["release_gates"]["gates_passed"] is False
    fail_report["gates_passed"] = False
    fail_report["checks"] = fail_report["release_gates"]["checks"]

    staged_fail = mod.package_hf_repo(
        model_dir=model_dir,
        onnx_root=onnx_root,
        eval_report=fail_report,
        calibration=cal,
        output_dir=tmp_path / "staged_fail",
    )
    readme_fail = (staged_fail / "README.md").read_text(encoding="utf-8")
    assert "FAIL (private staging)" in readme_fail
    pub_fail = mod.publish_to_hf_hub(
        staged_dir=staged_fail,
        repo_id="kunal0011/omni-decision-v1",
        make_public_if_passed=True,
        token="hf_test",
    )
    assert pub_fail["gates_passed"] is False
    assert pub_fail["private"] is True
