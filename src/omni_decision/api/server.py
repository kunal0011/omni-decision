"""``omni-decision-serve`` CLI entrypoint for running the FastAPI Decision API."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from ..runtime import DEFAULT_MODEL_ID, DecisionEngine, OnnxDecisionEngine, PyTorchDecisionEngine
from .app import create_app


def parse_providers(raw: str | None) -> list[str] | None:
    """Parse a comma-separated execution provider list, returning ``None`` if unset."""
    if raw is None:
        return None
    providers = [item.strip() for item in raw.split(",") if item.strip()]
    return providers or None


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with ``OMNI_DECISION_*`` environment variable defaults."""
    parser = argparse.ArgumentParser(
        prog="omni-decision-serve",
        description="Serve an OmniDecision model over HTTP via FastAPI + Uvicorn.",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.environ.get("OMNI_DECISION_MODEL_DIR"),
        help="Path to the packaged model directory (env: OMNI_DECISION_MODEL_DIR).",
    )
    parser.add_argument(
        "--backend",
        choices=("onnx", "pytorch"),
        default=os.environ.get("OMNI_DECISION_BACKEND", "onnx"),
        help="Inference runtime backend (env: OMNI_DECISION_BACKEND).",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "int8"),
        default=os.environ.get("OMNI_DECISION_PRECISION", "fp32"),
        help="Model precision variant (env: OMNI_DECISION_PRECISION).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.environ.get("OMNI_DECISION_HOST", "0.0.0.0"),
        help="Bind host (env: OMNI_DECISION_HOST).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("OMNI_DECISION_PORT", "8000")),
        help="Bind port (env: OMNI_DECISION_PORT).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=os.environ.get("OMNI_DECISION_MODEL_ID", DEFAULT_MODEL_ID),
        help="Model identifier reported in responses and /health (env: OMNI_DECISION_MODEL_ID).",
    )
    parser.add_argument(
        "--providers",
        type=str,
        default=os.environ.get("OMNI_DECISION_PROVIDERS"),
        help=(
            "Comma-separated ONNX Runtime execution providers "
            "(env: OMNI_DECISION_PROVIDERS). Defaults to CUDA, then CPU."
        ),
    )
    parser.add_argument(
        "--max-state-length",
        type=int,
        default=int(os.environ.get("OMNI_DECISION_MAX_STATE_LENGTH", "2048")),
        help="Maximum state token length (env: OMNI_DECISION_MAX_STATE_LENGTH).",
    )
    parser.add_argument(
        "--max-option-length",
        type=int,
        default=int(os.environ.get("OMNI_DECISION_MAX_OPTION_LENGTH", "128")),
        help="Maximum option token length (env: OMNI_DECISION_MAX_OPTION_LENGTH).",
    )
    parser.add_argument(
        "--head-chunk-size",
        type=int,
        default=int(os.environ.get("OMNI_DECISION_HEAD_CHUNK_SIZE", "16")),
        help="Questions scored per decision-head batch chunk (env: OMNI_DECISION_HEAD_CHUNK_SIZE).",
    )
    parser.add_argument(
        "--max-cache-entries",
        type=int,
        default=int(os.environ.get("OMNI_DECISION_MAX_CACHE_ENTRIES", "4096")),
        help="Maximum LRU option embedding cache entries (env: OMNI_DECISION_MAX_CACHE_ENTRIES).",
    )
    return parser


def _resolve_onnx_dir(model_dir: Path, precision: str) -> Path:
    candidate = model_dir / "onnx" / precision
    if (candidate / "backbone_encoder.onnx").is_file():
        return candidate
    if (model_dir / "backbone_encoder.onnx").is_file():
        return model_dir
    return candidate


def load_engine(args: argparse.Namespace) -> DecisionEngine:
    """Construct the configured ``OnnxDecisionEngine`` or ``PyTorchDecisionEngine``."""
    if not args.model_dir:
        raise ValueError(
            "Missing --model-dir (or OMNI_DECISION_MODEL_DIR environment variable)."
        )

    from transformers import AutoTokenizer

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    cal_path = model_dir / "calibration.json"
    calibration = cal_path if cal_path.is_file() else None

    if args.backend == "onnx":
        onnx_dir = _resolve_onnx_dir(model_dir, args.precision)
        providers = parse_providers(args.providers)
        return OnnxDecisionEngine(
            onnx_dir=onnx_dir,
            tokenizer=tokenizer,
            calibration=calibration,
            providers=providers,
            precision=args.precision,
            model_id=args.model_id,
            max_state_length=args.max_state_length,
            max_option_length=args.max_option_length,
            head_chunk_size=args.head_chunk_size,
            max_cache_entries=args.max_cache_entries,
        )

    if args.precision == "int8":
        raise ValueError(
            "Precision 'int8' is only supported with --backend onnx; "
            "use 'fp32' or 'fp16' with --backend pytorch."
        )

    import torch

    from ..modeling_omni_decision import OmniDecisionForDecision

    model = OmniDecisionForDecision.from_pretrained(str(model_dir))
    if args.precision == "fp16":
        model = model.to(dtype=torch.float16)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return PyTorchDecisionEngine(
        model=model,
        tokenizer=tokenizer,
        calibration=calibration,
        device=device,
        precision=args.precision,
        model_id=args.model_id,
        max_state_length=args.max_state_length,
        max_option_length=args.max_option_length,
        head_chunk_size=args.head_chunk_size,
        max_cache_entries=args.max_cache_entries,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments, load the decision engine, and launch Uvicorn."""
    import uvicorn

    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.model_dir:
        parser.error("--model-dir (or OMNI_DECISION_MODEL_DIR) is required.")

    engine = load_engine(args)
    app = create_app(engine, model_id=args.model_id)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
