"""Thread-safe shared-state inference engines for ONNX Runtime and PyTorch."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .calibration import CalibrationArtifact, decode_decision

DEFAULT_MODEL_ID = "kunal0011/omni-decision-v1"
DEFAULT_PROVIDERS: tuple[str, ...] = (
    "CUDAExecutionProvider",
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
)
_GRAPH_FILENAMES: dict[str, str] = {
    "backbone_encoder": "backbone_encoder.onnx",
    "option_pooler": "option_pooler.onnx",
    "decision_head": "decision_head.onnx",
}


class OptionEmbeddingCache:
    """Thread-safe LRU cache mapping SHA-256 option keys to float32 vectors."""

    def __init__(self, max_entries: int = 4096) -> None:
        if max_entries < 0:
            raise ValueError(f"max_entries must be non-negative, got {max_entries}.")
        self.max_entries = int(max_entries)
        self._lock = threading.RLock()
        self._store: OrderedDict[str, np.ndarray] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._store)

    def get_many(self, keys: Sequence[str]) -> dict[str, np.ndarray]:
        """Return cached embeddings for ``keys``, refreshing LRU order and counters."""
        found: dict[str, np.ndarray] = {}
        with self._lock:
            for key in keys:
                vec = self._store.get(key)
                if vec is None:
                    self._misses += 1
                    continue
                self._store.move_to_end(key)
                self._hits += 1
                found[key] = vec
        return found

    def put_many(
        self,
        items: Mapping[str, np.ndarray] | Iterable[tuple[str, np.ndarray]],
    ) -> None:
        """Insert embeddings into the cache, evicting least-recently-used entries."""
        pairs = items.items() if isinstance(items, Mapping) else items
        with self._lock:
            if self.max_entries == 0:
                return
            for key, value in pairs:
                arr = np.array(value, dtype=np.float32, copy=True)
                arr.setflags(write=False)
                if key in self._store:
                    self._store.move_to_end(key)
                self._store[key] = arr
                while len(self._store) > self.max_entries:
                    self._store.popitem(last=False)


class DecisionEngine(Protocol):
    """Unified inference interface implemented by ONNX and PyTorch engines."""

    def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: dict[str, dict[str, Any]],
        abstain_threshold: float = 0.5,
        conformal_alpha: float = 0.10,
        route_mode: str = "threshold",
        multi_label_threshold: float = 0.5,
    ) -> dict[str, Any]: ...

    def decide_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]: ...

    def health(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class _RequestParams:
    abstain_threshold: float
    conformal_alpha: float
    route_mode: str
    multi_label_threshold: float


@dataclass(frozen=True)
class _PreparedQuestion:
    state_idx: int
    question_key: str
    requested_type: str
    norm_type: str
    option_keys: list[str]
    option_cache_keys: list[str]
    ordinal_positions: list[float]
    type_id: int


def _resolve_calibration(
    calibration: CalibrationArtifact | str | Path | None,
) -> CalibrationArtifact:
    if calibration is None:
        return CalibrationArtifact.identity()
    if isinstance(calibration, CalibrationArtifact):
        return calibration
    return CalibrationArtifact.load(calibration)


def _ordinal_positions(num_options: int, norm_type: str) -> list[float]:
    if norm_type == "score" and num_options > 1:
        return [i / (num_options - 1) for i in range(num_options)]
    return [0.0] * num_options


def _prepare_requests(
    requests: Sequence[Mapping[str, Any]],
) -> tuple[
    list[str],
    list[_PreparedQuestion],
    list[str],
    list[str],
    list[_RequestParams],
]:
    # Lazy imports keep `import omni_decision.runtime` free of torch/transformers.
    from .configuration_omni_decision import QUESTION_TYPE_TO_ID
    from .processing_omni_decision import (
        canonicalize_state,
        format_option_texts,
        normalize_question_type,
        option_cache_key,
    )

    state_texts: list[str] = []
    prepared_questions: list[_PreparedQuestion] = []
    request_params: list[_RequestParams] = []
    unique_option_keys: list[str] = []
    unique_option_texts: list[str] = []
    seen_option_keys: set[str] = set()

    for state_idx, req in enumerate(requests):
        state_texts.append(canonicalize_state(req["state"]))
        request_params.append(
            _RequestParams(
                abstain_threshold=float(req.get("abstain_threshold", 0.5)),
                conformal_alpha=float(req.get("conformal_alpha", 0.10)),
                route_mode=str(req.get("route_mode", "threshold")),
                multi_label_threshold=float(req.get("multi_label_threshold", 0.5)),
            )
        )
        questions = req["questions"]
        if not isinstance(questions, Mapping):
            raise TypeError(f"questions must be a mapping, got {type(questions).__name__}.")
        for q_key, q_spec in questions.items():
            requested_type = str(q_spec["type"])
            norm_type = normalize_question_type(requested_type)
            instructions = str(q_spec.get("instructions", ""))
            criteria = q_spec.get("criteria")
            opt_keys, opt_texts = format_option_texts(norm_type, instructions, criteria)
            if not opt_keys:
                raise ValueError(f"Question {q_key!r} produced no candidate options.")
            opt_ckeys: list[str] = []
            for text in opt_texts:
                ckey = option_cache_key(text)
                opt_ckeys.append(ckey)
                if ckey not in seen_option_keys:
                    seen_option_keys.add(ckey)
                    unique_option_keys.append(ckey)
                    unique_option_texts.append(text)
            prepared_questions.append(
                _PreparedQuestion(
                    state_idx=state_idx,
                    question_key=str(q_key),
                    requested_type=requested_type,
                    norm_type=norm_type,
                    option_keys=opt_keys,
                    option_cache_keys=opt_ckeys,
                    ordinal_positions=_ordinal_positions(len(opt_keys), norm_type),
                    type_id=QUESTION_TYPE_TO_ID[norm_type],
                )
            )

    return state_texts, prepared_questions, unique_option_keys, unique_option_texts, request_params


def _assemble_chunk_arrays(
    chunk: Sequence[_PreparedQuestion],
    option_embeddings: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    chunk_q = len(chunk)
    c_max = max(len(pq.option_keys) for pq in chunk)
    hidden_size = int(next(iter(option_embeddings.values())).shape[-1])

    state_indices = np.array([pq.state_idx for pq in chunk], dtype=np.int64)
    opt_emb_c = np.zeros((chunk_q, c_max, hidden_size), dtype=np.float32)
    opt_mask_c = np.zeros((chunk_q, c_max), dtype=np.int64)
    type_ids_c = np.array([pq.type_id for pq in chunk], dtype=np.int64)
    ord_pos_c = np.zeros((chunk_q, c_max), dtype=np.float32)

    for row, pq in enumerate(chunk):
        n_opts = len(pq.option_keys)
        for col, ckey in enumerate(pq.option_cache_keys):
            opt_emb_c[row, col] = option_embeddings[ckey]
        opt_mask_c[row, :n_opts] = 1
        ord_pos_c[row, :n_opts] = np.asarray(pq.ordinal_positions, dtype=np.float32)

    return state_indices, opt_emb_c, opt_mask_c, type_ids_c, ord_pos_c


def _decode_chunk_into(
    chunk: Sequence[_PreparedQuestion],
    logits_c: np.ndarray,
    request_params: Sequence[_RequestParams],
    calibration: CalibrationArtifact,
    decisions_by_req: list[dict[str, dict[str, Any]]],
) -> None:
    for row, pq in enumerate(chunk):
        params = request_params[pq.state_idx]
        valid_logits = logits_c[row, : len(pq.option_keys)]
        decisions_by_req[pq.state_idx][pq.question_key] = decode_decision(
            qtype=pq.norm_type,
            requested_type=pq.requested_type,
            option_keys=pq.option_keys,
            raw_logits=valid_logits,
            calibration=calibration,
            abstain_threshold=params.abstain_threshold,
            conformal_alpha=params.conformal_alpha,
            route_mode=params.route_mode,
            multi_label_threshold=params.multi_label_threshold,
        )


def _format_health(
    *,
    backend: str,
    precision: str,
    providers: Sequence[str],
    model_id: str,
    option_cache: OptionEmbeddingCache,
) -> dict[str, Any]:
    return {
        "status": "ok",
        "backend": backend,
        "precision": precision,
        "providers": list(providers),
        "model_id": model_id,
        "option_cache_size": option_cache.size,
        "option_cache_hits": option_cache.hits,
        "option_cache_misses": option_cache.misses,
    }


def _input_float_dtype(session: Any, input_name: str) -> Any:
    for inp in session.get_inputs():
        if inp.name == input_name and inp.type == "tensor(float16)":
            return np.float16
    return np.float32


class OnnxDecisionEngine:
    """3-graph shared-backbone ONNX Runtime decision engine with LRU option cache."""

    backend = "onnx"

    def __init__(
        self,
        onnx_dir: str | Path,
        tokenizer: Any,
        calibration: CalibrationArtifact | str | Path | None = None,
        providers: list[str] | tuple[str, ...] | None = None,
        precision: str = "fp32",
        model_id: str = DEFAULT_MODEL_ID,
        max_state_length: int = 2048,
        max_option_length: int = 128,
        head_chunk_size: int = 16,
        max_cache_entries: int = 4096,
        option_cache: OptionEmbeddingCache | None = None,
    ) -> None:
        if head_chunk_size < 1:
            raise ValueError(f"head_chunk_size must be >= 1, got {head_chunk_size}.")
        if max_state_length < 1 or max_option_length < 1:
            raise ValueError("max_state_length and max_option_length must be >= 1.")

        import onnxruntime as ort

        graph_dir = Path(onnx_dir)
        for key, filename in _GRAPH_FILENAMES.items():
            path = graph_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"Missing ONNX graph for {key}: {path}")

        available = set(ort.get_available_providers())
        requested = list(providers) if providers is not None else list(DEFAULT_PROVIDERS)
        resolved = [p for p in requested if p in available]
        if not resolved:
            if "CPUExecutionProvider" in available:
                resolved = ["CPUExecutionProvider"]
            else:
                raise RuntimeError(
                    f"No requested ONNX providers {requested} available; found {sorted(available)}."
                )

        self.onnx_dir = graph_dir
        self.tokenizer = tokenizer
        self.calibration = _resolve_calibration(calibration)
        self.providers = resolved
        self.precision = precision
        self.model_id = model_id
        self.max_state_length = int(max_state_length)
        self.max_option_length = int(max_option_length)
        self.head_chunk_size = int(head_chunk_size)
        self.option_cache = (
            option_cache if option_cache is not None else OptionEmbeddingCache(max_cache_entries)
        )

        self._backbone_sess = ort.InferenceSession(
            str(graph_dir / _GRAPH_FILENAMES["backbone_encoder"]),
            providers=self.providers,
        )
        self._pooler_sess = ort.InferenceSession(
            str(graph_dir / _GRAPH_FILENAMES["option_pooler"]),
            providers=self.providers,
        )
        self._head_sess = ort.InferenceSession(
            str(graph_dir / _GRAPH_FILENAMES["decision_head"]),
            providers=self.providers,
        )
        self._pooler_hidden_dtype = _input_float_dtype(self._pooler_sess, "last_hidden_state")
        self._head_state_dtype = _input_float_dtype(self._head_sess, "state_hidden")
        self._head_opt_dtype = _input_float_dtype(self._head_sess, "option_embeddings")
        self._head_ord_dtype = _input_float_dtype(self._head_sess, "ordinal_positions")

    def _resolve_option_embeddings(
        self,
        unique_keys: Sequence[str],
        unique_texts: Sequence[str],
    ) -> dict[str, np.ndarray]:
        from .processing_omni_decision import tokenize_option_protected

        embeddings = self.option_cache.get_many(unique_keys)
        missed_keys: list[str] = []
        missed_texts: list[str] = []
        for key, text in zip(unique_keys, unique_texts):
            if key not in embeddings:
                missed_keys.append(key)
                missed_texts.append(text)

        if missed_keys:
            enc = tokenize_option_protected(
                tokenizer=self.tokenizer,
                option_texts=missed_texts,
                max_length=self.max_option_length,
            )
            opt_ids = enc["input_ids"].detach().cpu().numpy().astype(np.int64, copy=False)
            opt_mask = enc["attention_mask"].detach().cpu().numpy().astype(np.int64, copy=False)
            opt_hidden = self._backbone_sess.run(
                ["last_hidden_state"],
                {"input_ids": opt_ids, "attention_mask": opt_mask},
            )[0]
            opt_embs = self._pooler_sess.run(
                ["option_embeddings"],
                {
                    "last_hidden_state": opt_hidden.astype(self._pooler_hidden_dtype, copy=False),
                    "attention_mask": opt_mask,
                },
            )[0]
            opt_embs_f32 = np.asarray(opt_embs, dtype=np.float32)
            new_items = {key: opt_embs_f32[i] for i, key in enumerate(missed_keys)}
            self.option_cache.put_many(new_items)
            embeddings.update(new_items)

        return embeddings

    def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: dict[str, dict[str, Any]],
        abstain_threshold: float = 0.5,
        conformal_alpha: float = 0.10,
        route_mode: str = "threshold",
        multi_label_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Evaluate one state against 1..N typed questions."""
        return self.decide_batch(
            [
                {
                    "state": state,
                    "questions": questions,
                    "abstain_threshold": abstain_threshold,
                    "conformal_alpha": conformal_alpha,
                    "route_mode": route_mode,
                    "multi_label_threshold": multi_label_threshold,
                }
            ]
        )[0]

    def decide_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Evaluate multiple requests sharing a single batched state encoder pass."""
        if not requests:
            return []

        t0 = time.perf_counter()
        state_texts, prepared_questions, unique_opt_keys, unique_opt_texts, req_params = (
            _prepare_requests(requests)
        )
        decisions_by_req: list[dict[str, dict[str, Any]]] = [{} for _ in requests]

        if prepared_questions:
            state_enc = self.tokenizer(
                state_texts,
                truncation=True,
                max_length=self.max_state_length,
                padding=True,
                return_tensors="np",
            )
            state_ids = np.asarray(state_enc["input_ids"], dtype=np.int64)
            state_mask = np.asarray(state_enc["attention_mask"], dtype=np.int64)
            state_hidden = self._backbone_sess.run(
                ["last_hidden_state"],
                {"input_ids": state_ids, "attention_mask": state_mask},
            )[0]

            option_embeddings = self._resolve_option_embeddings(unique_opt_keys, unique_opt_texts)

            for start in range(0, len(prepared_questions), self.head_chunk_size):
                chunk = prepared_questions[start : start + self.head_chunk_size]
                state_indices, opt_emb_c, opt_mask_c, type_ids_c, ord_pos_c = (
                    _assemble_chunk_arrays(chunk, option_embeddings)
                )
                state_hidden_c = state_hidden[state_indices]
                state_mask_c = state_mask[state_indices]
                logits_c = self._head_sess.run(
                    ["logits"],
                    {
                        "state_hidden": state_hidden_c.astype(self._head_state_dtype, copy=False),
                        "state_attention_mask": state_mask_c,
                        "option_embeddings": opt_emb_c.astype(self._head_opt_dtype, copy=False),
                        "option_attention_mask": opt_mask_c,
                        "question_type_ids": type_ids_c,
                        "ordinal_positions": ord_pos_c.astype(self._head_ord_dtype, copy=False),
                    },
                )[0]
                _decode_chunk_into(
                    chunk=chunk,
                    logits_c=np.asarray(logits_c, dtype=np.float32),
                    request_params=req_params,
                    calibration=self.calibration,
                    decisions_by_req=decisions_by_req,
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return [
            {
                "model": self.model_id,
                "latency_ms": latency_ms,
                "decisions": decisions,
            }
            for decisions in decisions_by_req
        ]

    def health(self) -> dict[str, Any]:
        """Return runtime status and option-cache telemetry."""
        return _format_health(
            backend=self.backend,
            precision=self.precision,
            providers=self.providers,
            model_id=self.model_id,
            option_cache=self.option_cache,
        )


class PyTorchDecisionEngine:
    """PyTorch shared-state decision engine backed by ``OmniDecisionForDecision``."""

    backend = "pytorch"

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        calibration: CalibrationArtifact | str | Path | None = None,
        device: str | Any | None = None,
        precision: str = "fp32",
        model_id: str = DEFAULT_MODEL_ID,
        max_state_length: int = 2048,
        max_option_length: int = 128,
        head_chunk_size: int = 16,
        max_cache_entries: int = 4096,
        option_cache: OptionEmbeddingCache | None = None,
    ) -> None:
        if head_chunk_size < 1:
            raise ValueError(f"head_chunk_size must be >= 1, got {head_chunk_size}.")
        if max_state_length < 1 or max_option_length < 1:
            raise ValueError("max_state_length and max_option_length must be >= 1.")

        import torch

        first_param = next(model.parameters(), None)
        if device is None:
            resolved_device = first_param.device if first_param is not None else torch.device("cpu")
        else:
            resolved_device = torch.device(device)

        self.model = model.to(resolved_device)
        self.model.eval()
        self._device = resolved_device
        self._model_dtype = first_param.dtype if first_param is not None else torch.float32
        self.tokenizer = tokenizer
        self.calibration = _resolve_calibration(calibration)
        self.providers = [str(resolved_device)]
        self.precision = precision
        self.model_id = model_id
        self.max_state_length = int(max_state_length)
        self.max_option_length = int(max_option_length)
        self.head_chunk_size = int(head_chunk_size)
        self.option_cache = (
            option_cache if option_cache is not None else OptionEmbeddingCache(max_cache_entries)
        )

    def _resolve_option_embeddings(
        self,
        unique_keys: Sequence[str],
        unique_texts: Sequence[str],
    ) -> dict[str, np.ndarray]:
        from .processing_omni_decision import tokenize_option_protected

        embeddings = self.option_cache.get_many(unique_keys)
        missed_keys: list[str] = []
        missed_texts: list[str] = []
        for key, text in zip(unique_keys, unique_texts):
            if key not in embeddings:
                missed_keys.append(key)
                missed_texts.append(text)

        if missed_keys:
            enc = tokenize_option_protected(
                tokenizer=self.tokenizer,
                option_texts=missed_texts,
                max_length=self.max_option_length,
            )
            opt_ids = enc["input_ids"].to(self._device)
            opt_mask = enc["attention_mask"].to(self._device)
            opt_embs = self.model.encode_options(input_ids=opt_ids, attention_mask=opt_mask)
            opt_embs_f32 = opt_embs.detach().cpu().float().numpy()
            new_items = {key: opt_embs_f32[i] for i, key in enumerate(missed_keys)}
            self.option_cache.put_many(new_items)
            embeddings.update(new_items)

        return embeddings

    def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: dict[str, dict[str, Any]],
        abstain_threshold: float = 0.5,
        conformal_alpha: float = 0.10,
        route_mode: str = "threshold",
        multi_label_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Evaluate one state against 1..N typed questions."""
        return self.decide_batch(
            [
                {
                    "state": state,
                    "questions": questions,
                    "abstain_threshold": abstain_threshold,
                    "conformal_alpha": conformal_alpha,
                    "route_mode": route_mode,
                    "multi_label_threshold": multi_label_threshold,
                }
            ]
        )[0]

    def decide_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Evaluate multiple requests sharing a single batched state encoder pass."""
        if not requests:
            return []

        import torch

        t0 = time.perf_counter()
        state_texts, prepared_questions, unique_opt_keys, unique_opt_texts, req_params = (
            _prepare_requests(requests)
        )
        decisions_by_req: list[dict[str, dict[str, Any]]] = [{} for _ in requests]

        if prepared_questions:
            with torch.inference_mode():
                state_enc = self.tokenizer(
                    state_texts,
                    truncation=True,
                    max_length=self.max_state_length,
                    padding=True,
                    return_tensors="pt",
                )
                state_ids = state_enc["input_ids"].to(device=self._device, dtype=torch.long)
                state_mask = state_enc["attention_mask"].to(device=self._device, dtype=torch.long)
                state_hidden, state_mask = self.model.encode_states(
                    input_ids=state_ids,
                    attention_mask=state_mask,
                )

                option_embeddings = self._resolve_option_embeddings(
                    unique_opt_keys, unique_opt_texts
                )

                for start in range(0, len(prepared_questions), self.head_chunk_size):
                    chunk = prepared_questions[start : start + self.head_chunk_size]
                    state_indices, opt_emb_c, opt_mask_c, type_ids_c, ord_pos_c = (
                        _assemble_chunk_arrays(chunk, option_embeddings)
                    )
                    idx_t = torch.from_numpy(state_indices).to(
                        device=self._device, dtype=torch.long
                    )
                    logits_t = self.model.score_questions(
                        state_hidden=state_hidden.index_select(0, idx_t),
                        state_attention_mask=state_mask.index_select(0, idx_t),
                        option_embeddings=torch.from_numpy(opt_emb_c).to(
                            device=self._device, dtype=self._model_dtype
                        ),
                        option_attention_mask=torch.from_numpy(opt_mask_c).to(
                            device=self._device, dtype=torch.long
                        ),
                        question_type_ids=torch.from_numpy(type_ids_c).to(
                            device=self._device, dtype=torch.long
                        ),
                        ordinal_positions=torch.from_numpy(ord_pos_c).to(
                            device=self._device, dtype=torch.float32
                        ),
                    )
                    _decode_chunk_into(
                        chunk=chunk,
                        logits_c=logits_t.detach().cpu().float().numpy(),
                        request_params=req_params,
                        calibration=self.calibration,
                        decisions_by_req=decisions_by_req,
                    )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return [
            {
                "model": self.model_id,
                "latency_ms": latency_ms,
                "decisions": decisions,
            }
            for decisions in decisions_by_req
        ]

    def health(self) -> dict[str, Any]:
        """Return runtime status and option-cache telemetry."""
        return _format_health(
            backend=self.backend,
            precision=self.precision,
            providers=self.providers,
            model_id=self.model_id,
            option_cache=self.option_cache,
        )
