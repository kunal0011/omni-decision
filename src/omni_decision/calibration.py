"""Post-hoc bucketed temperature scaling, split conformal prediction, and decoding."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

CONFORMAL_ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.20)
MIN_BUCKET_SAMPLES: int = 50

_MIN_TEMP: float = 0.1
_MAX_TEMP: float = 10.0
_LOG_TEMP_BOUNDS: list[tuple[float, float]] = [(math.log(_MIN_TEMP), math.log(_MAX_TEMP))]
_PROB_EPS: float = 1e-12
_PARENT_TYPES: tuple[str, ...] = ("boolean", "choice", "score", "multi_label")
_ALL_BUCKETS: tuple[str, ...] = (
    "boolean:2",
    "choice:2",
    "choice:3-5",
    "choice:6-10",
    "choice:11+",
    "score:2-5",
    "score:6+",
    "multi_label",
)
_TYPE_ALIASES: dict[str, str] = {
    "noul": "boolean",
    "routing": "choice",
}
_VALID_ROUTE_MODES: frozenset[str] = frozenset({"threshold", "conformal"})


def _normalize_qtype(qtype: str) -> str:
    """Normalize type aliases (``noul`` -> ``boolean``, ``routing`` -> ``choice``)."""
    raw = qtype.strip().lower()
    norm = _TYPE_ALIASES.get(raw, raw)
    if norm not in _PARENT_TYPES:
        raise ValueError(
            f"Unsupported question type {qtype!r}; expected one of "
            f"{sorted(set(_PARENT_TYPES) | set(_TYPE_ALIASES))}."
        )
    return norm


def get_calibration_bucket(qtype: str, num_options: int) -> str:
    """Map ``(qtype, num_options)`` to its Spec §6.1 calibration bucket name."""
    norm = _normalize_qtype(qtype)
    if num_options < 1:
        raise ValueError(f"num_options must be >= 1, got {num_options}.")
    if norm == "boolean":
        return "boolean:2"
    if norm == "multi_label":
        return "multi_label"
    if norm == "choice":
        if num_options <= 2:
            return "choice:2"
        if num_options <= 5:
            return "choice:3-5"
        if num_options <= 10:
            return "choice:6-10"
        return "choice:11+"
    # norm == "score"
    if num_options <= 5:
        return "score:2-5"
    return "score:6+"


def _clamp_temperature(value: float) -> float:
    return float(np.clip(float(value), _MIN_TEMP, _MAX_TEMP))


def _format_alpha(alpha: float) -> str:
    return f"{float(alpha):.2f}"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    return shifted - np.log(np.sum(np.exp(shifted)))


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    pos = logits >= 0.0
    out = np.empty_like(logits, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-logits[pos]))
    exp_neg = np.exp(logits[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def _normalize_target_probs(target_probs: list[float], num_options: int) -> np.ndarray:
    arr = np.asarray(target_probs, dtype=np.float64).reshape(-1)
    if arr.shape[0] != num_options:
        raise ValueError(
            f"target_probs length ({arr.shape[0]}) does not match num_options ({num_options})."
        )
    arr = np.clip(arr, 0.0, None)
    total = float(np.sum(arr))
    if total <= 0.0:
        raise ValueError("target_probs must sum to a positive value.")
    return arr / total


@dataclass
class CalibrationRecord:
    """Single held-out calibration observation."""

    qtype: str
    num_options: int
    logits: list[float]
    target_label: int | None = None
    target_probs: list[float] | None = None
    target_multi_label: list[float] | None = None


@dataclass
class CalibrationArtifact:
    """Persisted post-hoc temperature scaling and split conformal parameters."""

    temperatures: dict[str, float] = field(default_factory=dict)
    parent_temperatures: dict[str, float] = field(default_factory=dict)
    conformal_q_hats: dict[str, dict[str, float]] = field(default_factory=dict)
    bucket_counts: dict[str, int] = field(default_factory=dict)

    def temperature_for(self, qtype: str, num_options: int) -> float:
        """Return clamped temperature for bucket, falling back to parent then ``1.0``."""
        bucket = get_calibration_bucket(qtype, num_options)
        if bucket in self.temperatures:
            return _clamp_temperature(self.temperatures[bucket])
        parent = _normalize_qtype(qtype)
        if parent in self.parent_temperatures:
            return _clamp_temperature(self.parent_temperatures[parent])
        return 1.0

    def q_hat_for(self, qtype: str, num_options: int, alpha: float = 0.10) -> float | None:
        """Return conformal nonconformity quantile for ``(qtype, num_options, alpha)``."""
        if _normalize_qtype(qtype) == "multi_label":
            return None
        bucket = get_calibration_bucket(qtype, num_options)
        bucket_map = self.conformal_q_hats.get(bucket)
        if not bucket_map:
            return None
        key = _format_alpha(alpha)
        if key in bucket_map:
            return float(bucket_map[key])
        for k, v in bucket_map.items():
            if abs(float(k) - alpha) < 1e-9:
                return float(v)
        return None

    def save(self, path: Path | str) -> None:
        """Serialize calibration artifact to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "temperatures": {k: _clamp_temperature(v) for k, v in self.temperatures.items()},
            "parent_temperatures": {
                k: _clamp_temperature(v) for k, v in self.parent_temperatures.items()
            },
            "conformal_q_hats": {
                bucket: {alpha_k: float(q) for alpha_k, q in q_map.items()}
                for bucket, q_map in self.conformal_q_hats.items()
            },
            "bucket_counts": {k: int(v) for k, v in self.bucket_counts.items()},
        }
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> CalibrationArtifact:
        """Deserialize calibration artifact from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            temperatures={
                k: _clamp_temperature(v) for k, v in data.get("temperatures", {}).items()
            },
            parent_temperatures={
                k: _clamp_temperature(v) for k, v in data.get("parent_temperatures", {}).items()
            },
            conformal_q_hats={
                bucket: {alpha_k: float(q) for alpha_k, q in q_map.items()}
                for bucket, q_map in data.get("conformal_q_hats", {}).items()
            },
            bucket_counts={k: int(v) for k, v in data.get("bucket_counts", {}).items()},
        )

    @classmethod
    def identity(cls) -> CalibrationArtifact:
        """Return an uncalibrated artifact (all ``T=1.0``, no conformal cutoffs)."""
        return cls(
            temperatures={bucket: 1.0 for bucket in _ALL_BUCKETS},
            parent_temperatures={parent: 1.0 for parent in _PARENT_TYPES},
            conformal_q_hats={},
            bucket_counts={},
        )


def _fit_single_label_temperature(records: list[CalibrationRecord]) -> float:
    examples: list[tuple[np.ndarray, np.ndarray, float]] = []
    for rec in records:
        logits = np.asarray(rec.logits, dtype=np.float64).reshape(-1)
        if logits.shape[0] < 1:
            continue
        if rec.target_probs is not None:
            target = _normalize_target_probs(rec.target_probs, logits.shape[0])
            pos = target > 0.0
            entropy = float(-np.sum(target[pos] * np.log(np.clip(target[pos], _PROB_EPS, None))))
            examples.append((logits, target, entropy))
        elif rec.target_label is not None:
            label = int(rec.target_label)
            if not (0 <= label < logits.shape[0]):
                raise ValueError(
                    f"target_label {label} out of range for {logits.shape[0]} options."
                )
            target = np.zeros(logits.shape[0], dtype=np.float64)
            target[label] = 1.0
            examples.append((logits, target, 0.0))

    if not examples:
        return 1.0

    inv_n = 1.0 / len(examples)

    def objective_and_grad(log_t_arr: np.ndarray) -> tuple[float, np.ndarray]:
        inv_t = math.exp(-float(log_t_arr[0]))
        total_loss = 0.0
        total_grad = 0.0
        for logits, target, entropy in examples:
            scaled = logits * inv_t
            log_p = _log_softmax(scaled)
            probs = np.exp(log_p)
            total_loss += float(-np.sum(target * log_p)) - entropy
            total_grad += float(np.sum((target - probs) * scaled))
        return total_loss * inv_n, np.array([total_grad * inv_n], dtype=np.float64)

    res = minimize(
        objective_and_grad,
        x0=np.array([0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=_LOG_TEMP_BOUNDS,
    )
    return _clamp_temperature(math.exp(float(res.x[0])))


def _fit_multi_label_temperature(records: list[CalibrationRecord]) -> float:
    logit_chunks: list[np.ndarray] = []
    target_chunks: list[np.ndarray] = []
    for rec in records:
        if rec.target_multi_label is None:
            continue
        logits = np.asarray(rec.logits, dtype=np.float64).reshape(-1)
        targets = np.asarray(rec.target_multi_label, dtype=np.float64).reshape(-1)
        if logits.shape != targets.shape:
            raise ValueError(
                f"multi_label logits shape {logits.shape} != targets shape {targets.shape}."
            )
        if logits.size == 0:
            continue
        logit_chunks.append(logits)
        target_chunks.append(targets)

    if not logit_chunks:
        return 1.0

    all_logits = np.concatenate(logit_chunks)
    all_targets = np.concatenate(target_chunks)

    def objective_and_grad(log_t_arr: np.ndarray) -> tuple[float, np.ndarray]:
        inv_t = math.exp(-float(log_t_arr[0]))
        scaled = all_logits * inv_t
        loss = float(np.mean(np.logaddexp(0.0, scaled) - all_targets * scaled))
        probs = _sigmoid(scaled)
        grad = float(np.mean((all_targets - probs) * scaled))
        return loss, np.array([grad], dtype=np.float64)

    res = minimize(
        objective_and_grad,
        x0=np.array([0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=_LOG_TEMP_BOUNDS,
    )
    return _clamp_temperature(math.exp(float(res.x[0])))


def _parent_for_bucket(bucket: str) -> str:
    return bucket.split(":", 1)[0]


def fit_calibration(
    records: list[CalibrationRecord],
    min_bucket_samples: int = MIN_BUCKET_SAMPLES,
    alphas: tuple[float, ...] = CONFORMAL_ALPHAS,
) -> CalibrationArtifact:
    """Fit bucketed temperatures and split conformal LAC quantiles on held-out records."""
    by_bucket: dict[str, list[CalibrationRecord]] = defaultdict(list)
    by_parent: dict[str, list[CalibrationRecord]] = defaultdict(list)
    for rec in records:
        parent = _normalize_qtype(rec.qtype)
        bucket = get_calibration_bucket(parent, rec.num_options)
        by_bucket[bucket].append(rec)
        by_parent[parent].append(rec)

    bucket_counts = {bucket: len(recs) for bucket, recs in sorted(by_bucket.items())}

    parent_temperatures: dict[str, float] = {}
    for parent in _PARENT_TYPES:
        parent_recs = by_parent.get(parent, [])
        if len(parent_recs) >= min_bucket_samples:
            if parent == "multi_label":
                parent_temperatures[parent] = _fit_multi_label_temperature(parent_recs)
            else:
                parent_temperatures[parent] = _fit_single_label_temperature(parent_recs)
        else:
            parent_temperatures[parent] = 1.0

    temperatures: dict[str, float] = {}
    for bucket, recs in sorted(by_bucket.items()):
        if len(recs) < min_bucket_samples:
            continue
        if bucket == "multi_label":
            temperatures[bucket] = _fit_multi_label_temperature(recs)
        else:
            temperatures[bucket] = _fit_single_label_temperature(recs)

    conformal_q_hats: dict[str, dict[str, float]] = {}
    for bucket, recs in sorted(by_bucket.items()):
        if bucket == "multi_label":
            continue
        parent = _parent_for_bucket(bucket)
        temp = temperatures.get(bucket, parent_temperatures[parent])
        scores: list[float] = []
        for rec in recs:
            logits = np.asarray(rec.logits, dtype=np.float64).reshape(-1)
            if rec.target_label is not None:
                y = int(rec.target_label)
            elif rec.target_probs is not None:
                t_probs = _normalize_target_probs(rec.target_probs, logits.shape[0])
                y = int(np.argmax(t_probs))
            else:
                continue
            if not (0 <= y < logits.shape[0]):
                raise ValueError(f"target_label {y} out of range for {logits.shape[0]} options.")
            probs = _softmax(logits / temp)
            scores.append(1.0 - float(probs[y]))

        n = len(scores)
        if n < min_bucket_samples:
            continue
        score_arr = np.asarray(scores, dtype=np.float64)
        q_map: dict[str, float] = {}
        for alpha in alphas:
            q_level = min(1.0, math.ceil((n + 1) * (1.0 - float(alpha))) / n)
            q_map[_format_alpha(alpha)] = float(np.quantile(score_arr, q_level, method="higher"))
        conformal_q_hats[bucket] = q_map

    return CalibrationArtifact(
        temperatures=temperatures,
        parent_temperatures=parent_temperatures,
        conformal_q_hats=conformal_q_hats,
        bucket_counts=bucket_counts,
    )


def decode_decision(
    qtype: str,
    requested_type: str,
    option_keys: list[str],
    raw_logits: np.ndarray,
    calibration: CalibrationArtifact,
    abstain_threshold: float = 0.5,
    conformal_alpha: float = 0.10,
    route_mode: str = "threshold",
    multi_label_threshold: float = 0.5,
) -> dict[str, Any]:
    """Decode calibrated logits into the Spec §4.6 / §10.2 decision dictionary."""
    if route_mode not in _VALID_ROUTE_MODES:
        raise ValueError(
            f"Unsupported route_mode {route_mode!r}; expected one of {sorted(_VALID_ROUTE_MODES)}."
        )
    norm_type = _normalize_qtype(qtype)
    logits = np.asarray(raw_logits, dtype=np.float64).reshape(-1)
    num_options = len(option_keys)
    if num_options < 1:
        raise ValueError("option_keys must be non-empty.")
    if logits.shape[0] != num_options:
        raise ValueError(
            f"Logit length ({logits.shape[0]}) does not match option_keys length ({num_options})."
        )
    if norm_type == "boolean" and num_options != 2:
        raise ValueError(f"Boolean questions require exactly 2 options, got {num_options}.")

    temperature = calibration.temperature_for(norm_type, num_options)
    scaled_logits = logits / temperature

    extra: dict[str, Any] = {}
    prediction_set: list[str] | None
    decision: bool | str | list[str]

    if norm_type == "multi_label":
        probs_arr = _sigmoid(scaled_logits)
        probabilities = {k: float(p) for k, p in zip(option_keys, probs_arr)}
        decision = [k for k, p in zip(option_keys, probs_arr) if float(p) >= multi_label_threshold]
        confidence = float(np.min(np.maximum(probs_arr, 1.0 - probs_arr)))
        prediction_set = None
    else:
        probs_arr = _softmax(scaled_logits)
        probabilities = {k: float(p) for k, p in zip(option_keys, probs_arr)}
        argmax_idx = int(np.argmax(probs_arr))
        confidence = float(probs_arr[argmax_idx])

        if norm_type == "boolean":
            p_true = probabilities["true"] if "true" in probabilities else float(probs_arr[1])
            decision = bool(p_true >= 0.5)
            extra["noul"] = float(p_true)
        elif norm_type == "score":
            decision = str(argmax_idx)
            indices = np.arange(num_options, dtype=np.float64)
            expected_score = float(np.sum(indices * probs_arr))
            denom = max(num_options - 1, 1)
            extra["expected_score"] = expected_score
            extra["normalized_score"] = float(expected_score / denom)
        else:
            decision = option_keys[argmax_idx]

        q_hat = calibration.q_hat_for(norm_type, num_options, alpha=conformal_alpha)
        if q_hat is not None:
            prediction_set = [
                k for k, p in zip(option_keys, probs_arr) if (1.0 - float(p)) <= q_hat
            ]
            if not prediction_set:
                prediction_set = [option_keys[argmax_idx]]
        else:
            prediction_set = [option_keys[argmax_idx]]

    conformal_abstain = (
        route_mode == "conformal" and prediction_set is not None and len(prediction_set) > 1
    )
    abstain = bool((confidence < abstain_threshold) or conformal_abstain)
    route = "review" if abstain else "auto"

    return {
        "type": requested_type,
        "decision": decision,
        **extra,
        "probabilities": probabilities,
        "confidence": confidence,
        "prediction_set": prediction_set,
        "abstain": abstain,
        "route": route,
        "temperature": float(temperature),
    }
