"""3-graph modular ONNX export (FP32/FP16/INT8), parity verification, and HF Hub packager."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from huggingface_hub import HfApi
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from .calibration import CalibrationArtifact
from .configuration_omni_decision import OmniDecisionConfig
from .evaluation import RELEASE_GATES
from .modeling_omni_decision import OmniDecisionForDecision

logger = logging.getLogger(__name__)

DEFAULT_REPO_ID = "kunal0011/omni-decision-v1"
_GRAPH_FILENAMES: dict[str, str] = {
    "backbone_encoder": "backbone_encoder.onnx",
    "option_pooler": "option_pooler.onnx",
    "decision_head": "decision_head.onnx",
}
_CUSTOM_CODE_FILES: tuple[str, ...] = (
    "configuration_omni_decision.py",
    "modeling_omni_decision.py",
    "processing_omni_decision.py",
)
_REQUIRED_TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
)
_OPTIONAL_TOKENIZER_FILES: tuple[str, ...] = ("special_tokens_map.json",)
_MODEL_INPUT_KEYS: tuple[str, ...] = (
    "state_input_ids",
    "state_attention_mask",
    "option_input_ids",
    "option_attention_mask",
    "question_option_indices",
    "option_attention_mask_q",
    "question_state_index",
    "question_type_ids",
    "ordinal_positions",
    "state_embedding",
)
_FP16_OP_BLOCK_LIST: tuple[str, ...] = (
    "LayerNormalization",
    "SimplifiedLayerNormalization",
    "Softmax",
    "ReduceMean",
    "Pow",
    "Sqrt",
)


class _BackboneWrapper(nn.Module):
    """ONNX wrapper for the shared ModernBERT encoder backbone."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state


class _OptionPoolerWrapper(nn.Module):
    """ONNX wrapper for the learned-query option attention pooler."""

    def __init__(self, option_pooler: nn.Module) -> None:
        super().__init__()
        self.option_pooler = option_pooler

    def forward(
        self,
        last_hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.option_pooler(last_hidden_state, attention_mask)


class _DecisionHeadWrapper(nn.Module):
    """ONNX wrapper for the cross-attention decision head (always float32 logits)."""

    def __init__(self, decision_head: nn.Module) -> None:
        super().__init__()
        self.decision_head = decision_head

    def forward(
        self,
        state_hidden: torch.Tensor,
        state_attention_mask: torch.Tensor,
        option_embeddings: torch.Tensor,
        option_attention_mask: torch.Tensor,
        question_type_ids: torch.Tensor,
        ordinal_positions: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.decision_head(
            state_hidden=state_hidden,
            state_attention_mask=state_attention_mask,
            option_embeddings=option_embeddings,
            option_attention_mask=option_attention_mask,
            question_type_ids=question_type_ids,
            ordinal_positions=ordinal_positions,
        )
        return logits.float()


def _onnx_export_compat(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    output_path: Path,
    *,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    opset_version: int,
) -> None:
    kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "export_params": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(module, args, str(output_path), **kwargs)


def export_onnx_fp32(
    model: OmniDecisionForDecision,
    output_dir: Path,
    opset: int = 17,
) -> dict[str, Path]:
    """Export backbone, option pooler, and decision head as FP32 ONNX graphs."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    was_training = model.training
    first_param = next(model.parameters(), None)
    orig_device = first_param.device if first_param is not None else torch.device("cpu")
    orig_dtype = first_param.dtype if first_param is not None else torch.float32
    moved = orig_device != torch.device("cpu") or orig_dtype != torch.float32

    try:
        model.eval()
        if moved:
            model.to(device=torch.device("cpu"), dtype=torch.float32)

        hidden_size = int(model.config.hidden_size)
        vocab_size = int(model.config.get_backbone_config().vocab_size)
        safe_hi = max(min(vocab_size, 100), 6)

        backbone_path = out_dir / _GRAPH_FILENAMES["backbone_encoder"]
        pooler_path = out_dir / _GRAPH_FILENAMES["option_pooler"]
        head_path = out_dir / _GRAPH_FILENAMES["decision_head"]

        # 1. backbone_encoder.onnx
        bb_input_ids = torch.randint(5, safe_hi, (2, 8), dtype=torch.long)
        bb_attention_mask = torch.tensor(
            [[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]],
            dtype=torch.long,
        )
        _onnx_export_compat(
            _BackboneWrapper(model.encoder),
            (bb_input_ids, bb_attention_mask),
            backbone_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq_len"},
                "attention_mask": {0: "batch", 1: "seq_len"},
                "last_hidden_state": {0: "batch", 1: "seq_len"},
            },
            opset_version=opset,
        )

        # 2. option_pooler.onnx
        pool_hidden = torch.randn(3, 6, hidden_size, dtype=torch.float32)
        pool_mask = torch.tensor(
            [
                [1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 1],
            ],
            dtype=torch.long,
        )
        _onnx_export_compat(
            _OptionPoolerWrapper(model.option_pooler),
            (pool_hidden, pool_mask),
            pooler_path,
            input_names=["last_hidden_state", "attention_mask"],
            output_names=["option_embeddings"],
            dynamic_axes={
                "last_hidden_state": {0: "num_options", 1: "opt_len"},
                "attention_mask": {0: "num_options", 1: "opt_len"},
                "option_embeddings": {0: "num_options"},
            },
            opset_version=opset,
        )

        # 3. decision_head.onnx
        state_hidden = torch.randn(3, 8, hidden_size, dtype=torch.float32)
        state_mask = torch.tensor(
            [
                [1, 1, 1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 1, 1],
            ],
            dtype=torch.long,
        )
        option_embeddings = torch.randn(3, 4, hidden_size, dtype=torch.float32)
        option_mask = torch.tensor(
            [
                [1, 1, 0, 0],
                [1, 1, 1, 0],
                [1, 1, 1, 1],
            ],
            dtype=torch.long,
        )
        question_type_ids = torch.tensor([0, 1, 2], dtype=torch.long)
        ordinal_positions = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 2.0, 3.0],
            ],
            dtype=torch.float32,
        )
        _onnx_export_compat(
            _DecisionHeadWrapper(model.decision_head),
            (
                state_hidden,
                state_mask,
                option_embeddings,
                option_mask,
                question_type_ids,
                ordinal_positions,
            ),
            head_path,
            input_names=[
                "state_hidden",
                "state_attention_mask",
                "option_embeddings",
                "option_attention_mask",
                "question_type_ids",
                "ordinal_positions",
            ],
            output_names=["logits"],
            dynamic_axes={
                "state_hidden": {0: "num_questions", 1: "state_len"},
                "state_attention_mask": {0: "num_questions", 1: "state_len"},
                "option_embeddings": {0: "num_questions", 1: "max_options"},
                "option_attention_mask": {0: "num_questions", 1: "max_options"},
                "question_type_ids": {0: "num_questions"},
                "ordinal_positions": {0: "num_questions", 1: "max_options"},
                "logits": {0: "num_questions", 1: "max_options"},
            },
            opset_version=opset,
        )
    finally:
        if moved:
            model.to(device=orig_device, dtype=orig_dtype)
        model.train(was_training)

    exported = {
        "backbone_encoder": backbone_path,
        "option_pooler": pooler_path,
        "decision_head": head_path,
    }
    for path in exported.values():
        onnx.checker.check_model(str(path))
    return exported


def quantize_onnx_int8(fp32_dir: Path, int8_dir: Path) -> dict[str, Path]:
    """Dynamically quantize backbone & head to QInt8; copy FP32 option pooler unchanged."""
    src_dir = Path(fp32_dir)
    dst_dir = Path(int8_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {}
    for key, filename in _GRAPH_FILENAMES.items():
        src_path = src_dir / filename
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing FP32 ONNX graph: {src_path}")
        dst_path = dst_dir / filename
        if key == "option_pooler":
            shutil.copy2(src_path, dst_path)
        else:
            quantize_dynamic(
                model_input=str(src_path),
                model_output=str(dst_path),
                op_types_to_quantize=["MatMul", "Gemm"],
                weight_type=QuantType.QInt8,
            )
        onnx.checker.check_model(str(dst_path))
        outputs[key] = dst_path
    return outputs


def convert_onnx_fp16(fp32_dir: Path, fp16_dir: Path) -> dict[str, Path]:
    """Convert FP32 ONNX graphs to FP16 via ``onnxconverter-common`` when installed."""
    try:
        from onnxconverter_common import float16 as onnx_float16
    except ImportError as exc:
        raise ImportError(
            "onnxconverter-common is required for FP16 ONNX conversion. "
            "Install it with `pip install onnxconverter-common`."
        ) from exc

    src_dir = Path(fp32_dir)
    dst_dir = Path(fp16_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    default_block = list(getattr(onnx_float16, "DEFAULT_OP_BLOCK_LIST", ()))
    op_block_list = list(dict.fromkeys([*default_block, *_FP16_OP_BLOCK_LIST]))

    outputs: dict[str, Path] = {}
    for key, filename in _GRAPH_FILENAMES.items():
        src_path = src_dir / filename
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing FP32 ONNX graph: {src_path}")
        dst_path = dst_dir / filename
        model_fp32 = onnx.load(str(src_path))
        model_fp16 = onnx_float16.convert_float_to_float16(
            model_fp32,
            keep_io_types=True,
            op_block_list=op_block_list,
        )
        onnx.save(model_fp16, str(dst_path))
        onnx.checker.check_model(str(dst_path))
        outputs[key] = dst_path
    return outputs


def _to_numpy_int64(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().to(torch.int64).numpy()


def _to_numpy_float32(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().to(torch.float32).numpy()


def verify_onnx_parity(
    model: OmniDecisionForDecision,
    onnx_dir: Path,
    batch: dict[str, torch.Tensor],
    atol: float = 1e-4,
) -> dict[str, float]:
    """Compare 3-graph ONNX Runtime logits against PyTorch reference logits."""
    graph_dir = Path(onnx_dir)
    backbone_sess = ort.InferenceSession(
        str(graph_dir / _GRAPH_FILENAMES["backbone_encoder"]),
        providers=["CPUExecutionProvider"],
    )
    pooler_sess = ort.InferenceSession(
        str(graph_dir / _GRAPH_FILENAMES["option_pooler"]),
        providers=["CPUExecutionProvider"],
    )
    head_sess = ort.InferenceSession(
        str(graph_dir / _GRAPH_FILENAMES["decision_head"]),
        providers=["CPUExecutionProvider"],
    )

    was_training = model.training
    first_param = next(model.parameters(), None)
    model_device = first_param.device if first_param is not None else torch.device("cpu")
    try:
        model.eval()
        with torch.no_grad():
            pt_inputs = {
                k: v.to(model_device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
                if k in _MODEL_INPUT_KEYS
            }
            pt_logits = model(**pt_inputs)["logits"].detach().cpu().to(torch.float32).numpy()
    finally:
        model.train(was_training)

    state_ids = _to_numpy_int64(batch["state_input_ids"])
    state_mask = _to_numpy_int64(batch["state_attention_mask"])
    option_ids = _to_numpy_int64(batch["option_input_ids"])
    option_mask = _to_numpy_int64(batch["option_attention_mask"])
    q_state_idx = _to_numpy_int64(batch["question_state_index"])
    q_opt_idx = _to_numpy_int64(batch["question_option_indices"])
    q_opt_mask = _to_numpy_int64(batch["option_attention_mask_q"])
    q_type_ids = _to_numpy_int64(batch["question_type_ids"])
    ord_pos = _to_numpy_float32(batch["ordinal_positions"])

    state_hidden = backbone_sess.run(
        ["last_hidden_state"],
        {"input_ids": state_ids, "attention_mask": state_mask},
    )[0]
    option_hidden = backbone_sess.run(
        ["last_hidden_state"],
        {"input_ids": option_ids, "attention_mask": option_mask},
    )[0]
    unique_opt_emb = pooler_sess.run(
        ["option_embeddings"],
        {"last_hidden_state": option_hidden, "attention_mask": option_mask},
    )[0]

    state_hidden_q = state_hidden[q_state_idx]
    state_mask_q = state_mask[q_state_idx]
    safe_opt_idx = np.clip(q_opt_idx, 0, None)
    q_count, c_max = safe_opt_idx.shape
    option_emb_q = unique_opt_emb[safe_opt_idx.reshape(-1)].reshape(q_count, c_max, -1)

    onnx_logits = head_sess.run(
        ["logits"],
        {
            "state_hidden": state_hidden_q.astype(np.float32, copy=False),
            "state_attention_mask": state_mask_q,
            "option_embeddings": option_emb_q.astype(np.float32, copy=False),
            "option_attention_mask": q_opt_mask,
            "question_type_ids": q_type_ids,
            "ordinal_positions": ord_pos,
        },
    )[0]

    valid_mask = q_opt_mask.astype(bool)
    if np.any(valid_mask):
        max_abs_diff = float(np.max(np.abs(pt_logits[valid_mask] - onnx_logits[valid_mask])))
    else:
        max_abs_diff = 0.0

    valid_rows = np.any(valid_mask, axis=1)
    if np.any(valid_rows):
        pt_masked = np.where(valid_mask[valid_rows], pt_logits[valid_rows], -np.inf)
        ox_masked = np.where(valid_mask[valid_rows], onnx_logits[valid_rows], -np.inf)
        pt_top1 = np.argmax(pt_masked, axis=-1)
        ox_top1 = np.argmax(ox_masked, axis=-1)
        top1_agreement = float(np.mean(pt_top1 == ox_top1))
    else:
        top1_agreement = 1.0

    if max_abs_diff > atol:
        logger.warning(
            "ONNX parity diff %.6e exceeds atol=%.6e in %s (top1_agreement=%.4f).",
            max_abs_diff,
            atol,
            graph_dir,
            top1_agreement,
        )

    return {
        "max_abs_diff": max_abs_diff,
        "top1_agreement": top1_agreement,
    }


def _resolve_gates_passed(eval_report: dict[str, Any]) -> bool:
    if "gates_passed" in eval_report:
        return eval_report.get("gates_passed") is True
    release_gates = eval_report.get("release_gates")
    if isinstance(release_gates, dict):
        return release_gates.get("gates_passed") is True
    return False


def _render_model_card(
    repo_id: str,
    eval_report: dict[str, Any],
) -> str:
    gates_passed = _resolve_gates_passed(eval_report)
    gate_status = "PASS" if gates_passed else "FAIL (private staging)"

    metrics: dict[str, Any] = {}
    overall = eval_report.get("overall")
    if isinstance(overall, dict):
        for key, value in overall.items():
            if isinstance(value, (int, float, str, bool)) or value is None:
                metrics[f"overall.{key}"] = value
    checks = eval_report.get("checks")
    if not isinstance(checks, dict):
        release_gates = eval_report.get("release_gates")
        checks = release_gates.get("checks") if isinstance(release_gates, dict) else None
    if isinstance(checks, dict):
        for key, entry in checks.items():
            if isinstance(entry, dict):
                val = entry.get("value")
                status = "PASS" if entry.get("passed") is True else "FAIL"
                metrics[key] = f"{val} ({status})"
    if not metrics and isinstance(eval_report.get("metrics"), dict):
        metrics = dict(eval_report["metrics"])

    gate_lines = [
        "| Gate | Threshold |",
        "|---|---|",
    ]
    for gate_name, threshold in RELEASE_GATES.items():
        gate_lines.append(f"| `{gate_name}` | `{threshold}` |")

    metric_lines = []
    if metrics:
        metric_lines.extend(["## Evaluation Summary", "", "| Metric | Value |", "|---|---|"])
        for key, value in sorted(metrics.items()):
            metric_lines.append(f"| `{key}` | `{value}` |")
        metric_lines.append("")

    metric_block = "\n".join(metric_lines)
    gate_table = "\n".join(gate_lines)

    return f"""---
license: apache-2.0
library_name: transformers
tags:
  - decision-model
  - modernbert
  - calibrated
  - conformal-prediction
  - onnx
---

# OmniDecision v1

Non-autoregressive System 1 decision encoder built on `ModernBERT-large` with a shared-state
cross-attention decision head, post-hoc bucketed temperature scaling, split conformal prediction,
and a 3-graph shared-backbone ONNX runtime bundle.

- **Repository:** `{repo_id}`
- **License:** Apache-2.0
- **Release Gates:** **{gate_status}**

{metric_block}## Release Gate Thresholds

{gate_table}

## ONNX Layout (Zero Backbone Duplication)

- `onnx/fp32/` — `backbone_encoder.onnx`, `option_pooler.onnx`, `decision_head.onnx`
- `onnx/fp16/` — optional GPU FP16 graphs (`decision_head.onnx` keeps float32 `logits`)
- `onnx/int8/` — dynamic QInt8 `backbone_encoder.onnx` & `decision_head.onnx`, FP32 `option_pooler.onnx`

## Quickstart (`transformers`)

```python
from transformers import AutoConfig, AutoModel

config = AutoConfig.from_pretrained("{repo_id}", trust_remote_code=True)
model = AutoModel.from_pretrained("{repo_id}", trust_remote_code=True)
```

## Quickstart (API Server)

```bash
omni-decision-serve --model-dir ./omni-decision-v1 --backend onnx --precision int8 --port 8000
```
"""


def package_hf_repo(
    model_dir: Path,
    onnx_root: Path,
    eval_report: dict[str, Any],
    calibration: CalibrationArtifact,
    output_dir: Path,
    repo_id: str = DEFAULT_REPO_ID,
) -> Path:
    """Assemble a complete Spec §9.3 Hugging Face repository staging directory."""
    src_model = Path(model_dir)
    src_onnx = Path(onnx_root)
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)

    # 1. config.json with guaranteed auto_map
    config_src = src_model / "config.json"
    if not config_src.is_file():
        raise FileNotFoundError(f"Missing config.json in {src_model}")
    config_data = json.loads(config_src.read_text(encoding="utf-8"))
    if "auto_map" not in config_data or not isinstance(config_data["auto_map"], dict):
        config_data["auto_map"] = dict(OmniDecisionConfig.DEFAULT_AUTO_MAP)
    else:
        for k, v in OmniDecisionConfig.DEFAULT_AUTO_MAP.items():
            config_data["auto_map"].setdefault(k, v)
    (dst / "config.json").write_text(
        json.dumps(config_data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # 2. Custom modeling/config/processing modules
    pkg_dir = Path(__file__).resolve().parent
    for filename in _CUSTOM_CODE_FILES:
        src_file = pkg_dir / filename
        if not src_file.is_file():
            raise FileNotFoundError(f"Missing custom code module: {src_file}")
        shutil.copy2(src_file, dst / filename)

    # 3. Calibration artifact
    calibration.save(dst / "calibration.json")

    # 4. Model weights
    weights_src = src_model / "model.safetensors"
    if not weights_src.is_file():
        raise FileNotFoundError(f"Missing model.safetensors in {src_model}")
    shutil.copy2(weights_src, dst / "model.safetensors")

    # 5. Tokenizer files
    for filename in _REQUIRED_TOKENIZER_FILES:
        tok_src = src_model / filename
        if not tok_src.is_file():
            raise FileNotFoundError(f"Missing tokenizer file {filename} in {src_model}")
        shutil.copy2(tok_src, dst / filename)
    for filename in _OPTIONAL_TOKENIZER_FILES:
        tok_src = src_model / filename
        if tok_src.is_file():
            shutil.copy2(tok_src, dst / filename)

    # 6. Eval report
    (dst / "eval_report.json").write_text(
        json.dumps(eval_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # 7. ONNX artifacts (fp32 + int8 required, fp16 optional)
    for precision, required in (("fp32", True), ("int8", True), ("fp16", False)):
        p_src = src_onnx / precision
        if not p_src.is_dir():
            if required:
                raise FileNotFoundError(f"Missing required ONNX directory: {p_src}")
            continue
        p_dst = dst / "onnx" / precision
        p_dst.mkdir(parents=True, exist_ok=True)
        for filename in _GRAPH_FILENAMES.values():
            g_src = p_src / filename
            if not g_src.is_file():
                if required:
                    raise FileNotFoundError(f"Missing required ONNX graph: {g_src}")
                continue
            shutil.copy2(g_src, p_dst / filename)

    # 8. README.md model card
    (dst / "README.md").write_text(_render_model_card(repo_id, eval_report), encoding="utf-8")
    return dst


def publish_to_hf_hub(
    staged_dir: Path,
    repo_id: str = DEFAULT_REPO_ID,
    make_public_if_passed: bool = False,
    token: str | None = None,
) -> dict[str, Any]:
    """Upload staged directory to HF Hub; stay private unless gates strictly passed."""
    staged = Path(staged_dir)
    if not staged.is_dir():
        raise FileNotFoundError(f"Staged directory does not exist: {staged}")

    eval_report_path = staged / "eval_report.json"
    if eval_report_path.is_file():
        eval_report = json.loads(eval_report_path.read_text(encoding="utf-8"))
        gates_passed = _resolve_gates_passed(eval_report)
    else:
        gates_passed = False

    private = not (make_public_if_passed and gates_passed)
    resolved_token = token if token is not None else os.environ.get("HF_TOKEN")

    api = HfApi(token=resolved_token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(staged),
    )
    if not private:
        api.update_repo_settings(
            repo_id=repo_id,
            repo_type="model",
            private=False,
        )

    return {
        "repo_id": repo_id,
        "private": private,
        "gates_passed": gates_passed,
        "url": f"https://huggingface.co/{repo_id}",
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="omni-decision-export",
        description="Export OmniDecision 3-graph ONNX bundle, package manifest, and optionally publish.",
    )
    parser.add_argument("--model-dir", type=Path, required=True, help="Trained checkpoint dir.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output root dir.")
    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="Path to calibration.json (defaults to identity if omitted).",
    )
    parser.add_argument(
        "--eval-report",
        type=Path,
        default=None,
        help="Path to eval_report.json (defaults to {'gates_passed': False}).",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    parser.add_argument("--skip-fp16", action="store_true", help="Skip FP16 conversion.")
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID, help="HF Hub repo ID.")
    parser.add_argument("--publish", action="store_true", help="Upload staged repo to HF Hub.")
    parser.add_argument(
        "--make-public-if-passed",
        action="store_true",
        help="Flip HF repo public only when eval_report.json has gates_passed=true.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``omni-decision-export``."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    model = OmniDecisionForDecision.from_pretrained(args.model_dir)
    onnx_root = args.output_dir / "onnx"
    fp32_dir = onnx_root / "fp32"
    int8_dir = onnx_root / "int8"

    export_onnx_fp32(model, fp32_dir, opset=args.opset)
    quantize_onnx_int8(fp32_dir, int8_dir)

    if not args.skip_fp16:
        try:
            convert_onnx_fp16(fp32_dir, onnx_root / "fp16")
        except ImportError as exc:
            logger.warning("Skipping FP16 ONNX export: %s", exc)

    if args.calibration is not None:
        calibration = CalibrationArtifact.load(args.calibration)
    else:
        calibration = CalibrationArtifact.identity()

    if args.eval_report is not None:
        eval_report = json.loads(args.eval_report.read_text(encoding="utf-8"))
    else:
        eval_report = {"gates_passed": False}

    staged_dir = package_hf_repo(
        model_dir=args.model_dir,
        onnx_root=onnx_root,
        eval_report=eval_report,
        calibration=calibration,
        output_dir=args.output_dir / "hf_staged",
        repo_id=args.repo_id,
    )
    logger.info("Staged HF repository at %s", staged_dir)

    if args.publish:
        summary = publish_to_hf_hub(
            staged_dir=staged_dir,
            repo_id=args.repo_id,
            make_public_if_passed=args.make_public_if_passed,
        )
        print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
