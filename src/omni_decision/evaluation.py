"""Evaluation metrics, macro-averaged reporting, latency benchmarking, and release gates."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import (
    CONFORMAL_ALPHAS,
    CalibrationArtifact,
    decode_decision,
)

RELEASE_GATES: dict[str, float] = {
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

_GATE_OPS: dict[str, str] = {
    "overall_macro_accuracy": ">=",
    "typed_decisions_accuracy": ">=",
    "overall_macro_ece": "<=",
    "typed_decisions_ece": "<=",
    "boolean_auroc": ">=",
    "helpsteer2_mae": "<=",
    "selective_acc_50": ">=",
    "onnx_fp32_max_abs_diff": "<=",
    "onnx_int8_top1_agreement": ">=",
    "onnx_int8_ece_delta": "<=",
    "gpu_fp16_p50_ms": "<=",
    "cpu_int8_p50_ms": "<=",
}

_LATENCY_GATES: frozenset[str] = frozenset({"gpu_fp16_p50_ms", "cpu_int8_p50_ms"})
ZERO_SHOT_OR_OOS_DATASETS: frozenset[str] = frozenset(
    {"massive_zs", "arc_challenge_zs", "clinc_oos_abstention"}
)
_TYPE_ALIASES: dict[str, str] = {"noul": "boolean", "routing": "choice"}
_PROB_EPS: float = 1e-12


def _normalize_qtype(qtype: str) -> str:
    raw = qtype.strip().lower()
    return _TYPE_ALIASES.get(raw, raw)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    pos = logits >= 0.0
    out = np.empty_like(logits, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-logits[pos]))
    exp_neg = np.exp(logits[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def compute_ece_mce(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, float]:
    """Compute equal-width Expected and Maximum Calibration Error.

    Accepts either:
    - 2D class probabilities ``(N, C)`` with integer class indices ``(N,)``, or
    - 1D confidences ``(N,)`` with binary correctness labels ``(N,)``.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")

    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels)

    if p.size == 0 or y.size == 0:
        return 0.0, 0.0

    if p.ndim == 2:
        if p.shape[0] != y.shape[0]:
            raise ValueError(f"probs batch size {p.shape[0]} != labels length {y.shape[0]}.")
        conf = np.max(p, axis=1)
        preds = np.argmax(p, axis=1)
        acc = (preds == y.astype(np.int64)).astype(np.float64)
    elif p.ndim == 1:
        if p.shape[0] != y.shape[0]:
            raise ValueError(f"probs length {p.shape[0]} != labels length {y.shape[0]}.")
        conf = p
        acc = y.astype(np.float64)
    else:
        raise ValueError(f"probs must be 1D or 2D, got shape {p.shape}.")

    conf = np.clip(conf, 0.0, 1.0)
    n = conf.shape[0]
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    mce = 0.0
    for i in range(n_bins):
        low = bin_edges[i]
        high = bin_edges[i + 1]
        if i == 0:
            mask = (conf >= low) & (conf <= high)
        else:
            mask = (conf > low) & (conf <= high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        gap = abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
        ece += (count / n) * gap
        mce = max(mce, gap)

    return float(ece), float(mce)


def compute_auroc(scores: np.ndarray, binary_labels: np.ndarray) -> float:
    """Compute exact AUROC via Mann-Whitney U with average ranks for ties."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(binary_labels, dtype=np.int64).reshape(-1)
    if s.shape[0] != y.shape[0]:
        raise ValueError(f"scores length {s.shape[0]} != binary_labels length {y.shape[0]}.")

    pos_mask = y == 1
    neg_mask = y == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    n = sorted_scores.shape[0]
    ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1

    rank_sum_pos = float(np.sum(ranks[pos_mask]))
    auroc = (rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0) / (n_pos * n_neg)
    return float(np.clip(auroc, 0.0, 1.0))


def compute_qwk(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
    """Compute Quadratic Weighted Kappa for ordinal predictions in ``[0, num_classes - 1]``."""
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

    p = np.asarray(preds, dtype=np.int64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if p.shape[0] != y.shape[0]:
        raise ValueError(f"preds length {p.shape[0]} != labels length {y.shape[0]}.")
    n = p.shape[0]
    if n == 0:
        return float("nan")

    if np.any(p < 0) or np.any(p >= num_classes) or np.any(y < 0) or np.any(y >= num_classes):
        raise ValueError(f"preds and labels must lie in [0, {num_classes - 1}].")

    observed = np.zeros((num_classes, num_classes), dtype=np.float64)
    np.add.at(observed, (y, p), 1.0)

    hist_true = np.sum(observed, axis=1)
    hist_pred = np.sum(observed, axis=0)
    expected = np.outer(hist_true, hist_pred) / float(n)

    idx = np.arange(num_classes, dtype=np.float64)
    weights = ((idx[:, None] - idx[None, :]) ** 2) / float((num_classes - 1) ** 2)

    num = float(np.sum(weights * observed))
    den = float(np.sum(weights * expected))
    if den == 0.0:
        return 1.0 if num == 0.0 else 0.0
    return float(1.0 - num / den)


def compute_selective_accuracy(
    confidences: np.ndarray,
    correct: np.ndarray,
    coverage: float,
) -> float:
    """Compute accuracy on the top-``coverage`` fraction of predictions by confidence."""
    if not (0.0 < coverage <= 1.0):
        raise ValueError(f"coverage must be in (0, 1], got {coverage}.")

    conf = np.asarray(confidences, dtype=np.float64).reshape(-1)
    corr = np.asarray(correct, dtype=np.float64).reshape(-1)
    if conf.shape[0] != corr.shape[0]:
        raise ValueError(f"confidences length {conf.shape[0]} != correct length {corr.shape[0]}.")
    n = conf.shape[0]
    if n == 0:
        return float("nan")

    k = max(1, min(n, math.ceil(n * float(coverage))))
    top_idx = np.argsort(-conf, kind="mergesort")[:k]
    return float(np.mean(corr[top_idx]))


def _compute_macro_f1(preds: np.ndarray, labels: np.ndarray) -> float:
    classes = np.unique(np.concatenate([preds, labels]))
    if classes.size == 0:
        return float("nan")
    f1_sum = 0.0
    for c in classes:
        tp = float(np.sum((preds == c) & (labels == c)))
        fp = float(np.sum((preds == c) & (labels != c)))
        fn = float(np.sum((preds != c) & (labels == c)))
        denom = 2.0 * tp + fp + fn
        f1_sum += (2.0 * tp / denom) if denom > 0.0 else 0.0
    return float(f1_sum / classes.size)


def _compute_binary_bce(probs_list: list[np.ndarray], targets_list: list[np.ndarray]) -> float:
    if not probs_list:
        return float("nan")
    all_p = np.clip(np.concatenate(probs_list), _PROB_EPS, 1.0 - _PROB_EPS)
    all_t = np.concatenate(targets_list)
    return float(-np.mean(all_t * np.log(all_p) + (1.0 - all_t) * np.log(1.0 - all_p)))


def _compute_multi_label_metrics(
    cal_probs: list[np.ndarray],
    raw_probs: list[np.ndarray],
    targets: list[np.ndarray],
    threshold: float = 0.5,
) -> dict[str, float]:
    if not targets:
        return {
            "macro_f1": float("nan"),
            "micro_f1": float("nan"),
            "bce": float("nan"),
            "raw_bce": float("nan"),
        }

    bce = _compute_binary_bce(cal_probs, targets)
    raw_bce = _compute_binary_bce(raw_probs, targets)

    all_pred = np.concatenate([(p >= threshold).astype(np.int64) for p in cal_probs])
    all_true = np.concatenate([(t >= 0.5).astype(np.int64) for t in targets])
    tp_all = float(np.sum((all_pred == 1) & (all_true == 1)))
    fp_all = float(np.sum((all_pred == 1) & (all_true == 0)))
    fn_all = float(np.sum((all_pred == 0) & (all_true == 1)))
    micro_denom = 2.0 * tp_all + fp_all + fn_all
    micro_f1 = (2.0 * tp_all / micro_denom) if micro_denom > 0.0 else 0.0

    widths = {t.shape[0] for t in targets}
    if len(widths) == 1:
        p_mat = np.stack([(p >= threshold).astype(np.int64) for p in cal_probs], axis=0)
        t_mat = np.stack([(t >= 0.5).astype(np.int64) for t in targets], axis=0)
        num_labels = p_mat.shape[1]
        class_f1s = []
        for c in range(num_labels):
            tp = float(np.sum((p_mat[:, c] == 1) & (t_mat[:, c] == 1)))
            fp = float(np.sum((p_mat[:, c] == 1) & (t_mat[:, c] == 0)))
            fn = float(np.sum((p_mat[:, c] == 0) & (t_mat[:, c] == 1)))
            denom = 2.0 * tp + fp + fn
            class_f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
        macro_f1 = float(np.mean(class_f1s)) if class_f1s else 0.0
    else:
        sample_f1s = []
        for p, t in zip(cal_probs, targets):
            pb = (p >= threshold).astype(np.int64)
            tb = (t >= 0.5).astype(np.int64)
            tp = float(np.sum((pb == 1) & (tb == 1)))
            fp = float(np.sum((pb == 1) & (tb == 0)))
            fn = float(np.sum((pb == 0) & (tb == 1)))
            denom = 2.0 * tp + fp + fn
            sample_f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
        macro_f1 = float(np.mean(sample_f1s)) if sample_f1s else 0.0

    return {
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "bce": float(bce),
        "raw_bce": float(raw_bce),
    }


def _default_option_keys(norm_type: str, num_options: int) -> list[str]:
    if norm_type == "boolean" and num_options == 2:
        return ["false", "true"]
    return [str(i) for i in range(num_options)]


def _extract_single_target(rec: dict[str, Any], num_options: int) -> int | None:
    if rec.get("target_label") is not None:
        return int(rec["target_label"])
    if rec.get("target_probs") is not None:
        arr = np.asarray(rec["target_probs"], dtype=np.float64).reshape(-1)
        if arr.shape[0] != num_options:
            raise ValueError(
                f"target_probs length ({arr.shape[0]}) does not match logits ({num_options})."
            )
        return int(np.argmax(arr))
    return None


def _summarize_single_label(items: list[dict[str, Any]]) -> dict[str, Any]:
    confs = np.asarray([x["conf"] for x in items], dtype=np.float64)
    raw_confs = np.asarray([x["raw_conf"] for x in items], dtype=np.float64)
    preds = np.asarray([x["pred"] for x in items], dtype=np.int64)
    raw_preds = np.asarray([x["raw_pred"] for x in items], dtype=np.int64)
    labels = np.asarray([x["label"] for x in items], dtype=np.int64)
    correct = (preds == labels).astype(np.float64)
    raw_correct = (raw_preds == labels).astype(np.float64)

    ece, mce = compute_ece_mce(confs, correct, n_bins=15)
    raw_ece, raw_mce = compute_ece_mce(raw_confs, raw_correct, n_bins=15)
    nll = float(np.mean([x["nll"] for x in items]))
    raw_nll = float(np.mean([x["raw_nll"] for x in items]))
    brier = float(np.mean([x["brier"] for x in items]))
    raw_brier = float(np.mean([x["raw_brier"] for x in items]))

    conformal_coverage: dict[str, dict[str, float]] = {}
    for alpha in CONFORMAL_ALPHAS:
        key = f"{alpha:.2f}"
        covered = [x["conformal_covered"][key] for x in items if key in x["conformal_covered"]]
        sizes = [x["conformal_size"][key] for x in items if key in x["conformal_size"]]
        if covered:
            conformal_coverage[key] = {
                "empirical": float(np.mean(covered)),
                "target": float(1.0 - alpha),
                "avg_set_size": float(np.mean(sizes)),
            }

    return {
        "count": len(items),
        "accuracy": float(np.mean(correct)),
        "macro_f1": _compute_macro_f1(preds, labels),
        "ece": ece,
        "mce": mce,
        "nll": nll,
        "brier": brier,
        "raw_ece": raw_ece,
        "raw_mce": raw_mce,
        "raw_nll": raw_nll,
        "raw_brier": raw_brier,
        "selective_acc_50": compute_selective_accuracy(confs, correct, 0.50),
        "selective_acc_80": compute_selective_accuracy(confs, correct, 0.80),
        "conformal_coverage": conformal_coverage,
    }


def _summarize_boolean(items: list[dict[str, Any]]) -> dict[str, Any]:
    scores = np.asarray([x["p_true"] for x in items], dtype=np.float64)
    labels = np.asarray([x["y_bin"] for x in items], dtype=np.int64)
    return {
        "count": len(items),
        "auroc": compute_auroc(scores, labels),
        "brier": float(np.mean((scores - labels.astype(np.float64)) ** 2)),
    }


def _summarize_ordinal(items: list[dict[str, Any]]) -> dict[str, Any]:
    mae = float(np.mean([abs(x["expected_score"] - float(x["label"])) for x in items]))
    preds = np.asarray([x["pred"] for x in items], dtype=np.int64)
    labels = np.asarray([x["label"] for x in items], dtype=np.int64)
    num_classes = max(int(x["num_options"]) for x in items)
    qwk = compute_qwk(preds, labels, num_classes=num_classes) if num_classes >= 2 else float("nan")
    return {
        "count": len(items),
        "mae": mae,
        "qwk": qwk,
    }


def evaluate_predictions(
    records: list[dict[str, Any]],
    calibration: CalibrationArtifact,
    multi_label_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate prediction records using calibrated decoding and macro aggregation."""
    per_ds_single: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_ds_bool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_ds_score: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_ds_ml: dict[str, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]] = defaultdict(
        lambda: ([], [], [])
    )

    in_domain_single: list[dict[str, Any]] = []
    in_domain_ds_ids: set[str] = set()
    all_bool: list[dict[str, Any]] = []
    all_score: list[dict[str, Any]] = []
    all_ml_cal: list[np.ndarray] = []
    all_ml_raw: list[np.ndarray] = []
    all_ml_tgt: list[np.ndarray] = []

    oos_scores: list[float] = []
    oos_labels: list[int] = []

    for rec in records:
        dataset_id = str(rec.get("dataset_id", "unknown"))
        raw_qtype = str(rec["qtype"])
        norm_type = _normalize_qtype(raw_qtype)
        requested_type = str(rec.get("requested_type", raw_qtype))
        logits = np.asarray(rec["logits"], dtype=np.float64).reshape(-1)
        num_options = int(logits.shape[0])
        option_keys = list(rec.get("option_keys") or _default_option_keys(norm_type, num_options))

        decoded = decode_decision(
            qtype=norm_type,
            requested_type=requested_type,
            option_keys=option_keys,
            raw_logits=logits,
            calibration=calibration,
            multi_label_threshold=multi_label_threshold,
        )

        is_oos_flag = rec.get("is_oos")
        if is_oos_flag is not None:
            oos_scores.append(1.0 - float(decoded["confidence"]))
            oos_labels.append(1 if bool(is_oos_flag) else 0)
            if bool(is_oos_flag):
                continue

        exclude_from_in_domain = (
            dataset_id in ZERO_SHOT_OR_OOS_DATASETS
            or bool(rec.get("eval_only", False))
            or is_oos_flag is not None
        )

        if norm_type == "multi_label":
            if rec.get("target_multi_label") is None:
                continue
            target = np.asarray(rec["target_multi_label"], dtype=np.float64).reshape(-1)
            cal_p = np.asarray([decoded["probabilities"][k] for k in option_keys], dtype=np.float64)
            raw_p = _sigmoid(logits)
            ds_cal, ds_raw, ds_tgt = per_ds_ml[dataset_id]
            ds_cal.append(cal_p)
            ds_raw.append(raw_p)
            ds_tgt.append(target)
            if not exclude_from_in_domain:
                all_ml_cal.append(cal_p)
                all_ml_raw.append(raw_p)
                all_ml_tgt.append(target)
            continue

        target_label = _extract_single_target(rec, num_options)
        if target_label is None:
            continue
        if not (0 <= target_label < num_options):
            raise ValueError(f"target_label {target_label} out of range for {num_options} options.")

        cal_probs = np.asarray([decoded["probabilities"][k] for k in option_keys], dtype=np.float64)
        raw_probs = _softmax(logits)
        one_hot = np.zeros(num_options, dtype=np.float64)
        one_hot[target_label] = 1.0

        conformal_covered: dict[str, float] = {}
        conformal_size: dict[str, float] = {}
        argmax_idx = int(np.argmax(cal_probs))
        for alpha in CONFORMAL_ALPHAS:
            key = f"{alpha:.2f}"
            q_hat = calibration.q_hat_for(norm_type, num_options, alpha=alpha)
            if q_hat is not None:
                pred_set = [
                    i for i, p in enumerate(cal_probs) if (1.0 - float(p)) <= q_hat
                ]
                if not pred_set:
                    pred_set = [argmax_idx]
            else:
                pred_set = [argmax_idx]
            conformal_covered[key] = 1.0 if target_label in pred_set else 0.0
            conformal_size[key] = float(len(pred_set))

        item = {
            "conf": float(cal_probs[argmax_idx]),
            "raw_conf": float(np.max(raw_probs)),
            "pred": argmax_idx,
            "raw_pred": int(np.argmax(raw_probs)),
            "label": target_label,
            "nll": float(-math.log(max(float(cal_probs[target_label]), _PROB_EPS))),
            "raw_nll": float(-math.log(max(float(raw_probs[target_label]), _PROB_EPS))),
            "brier": float(np.sum((cal_probs - one_hot) ** 2)),
            "raw_brier": float(np.sum((raw_probs - one_hot) ** 2)),
            "conformal_covered": conformal_covered,
            "conformal_size": conformal_size,
        }
        per_ds_single[dataset_id].append(item)
        if not exclude_from_in_domain:
            in_domain_single.append(item)
            in_domain_ds_ids.add(dataset_id)

        if norm_type == "boolean":
            bool_item = {
                "p_true": float(decoded["noul"]),
                "y_bin": 1 if target_label == 1 else 0,
            }
            per_ds_bool[dataset_id].append(bool_item)
            if not exclude_from_in_domain:
                all_bool.append(bool_item)

        if norm_type == "score":
            score_item = {
                "expected_score": float(decoded["expected_score"]),
                "pred": argmax_idx,
                "label": target_label,
                "num_options": num_options,
            }
            per_ds_score[dataset_id].append(score_item)
            if not exclude_from_in_domain:
                all_score.append(score_item)

    dataset_ids = sorted(set(per_ds_single.keys()) | set(per_ds_ml.keys()))
    per_dataset: dict[str, dict[str, Any]] = {}
    for ds in dataset_ids:
        entry: dict[str, Any] = {}
        if ds in per_ds_single:
            entry.update(_summarize_single_label(per_ds_single[ds]))
        if ds in per_ds_bool:
            bool_stats = _summarize_boolean(per_ds_bool[ds])
            entry["boolean_auroc"] = bool_stats["auroc"]
            entry["boolean_brier"] = bool_stats["brier"]
        if ds in per_ds_score:
            ord_stats = _summarize_ordinal(per_ds_score[ds])
            entry["mae"] = ord_stats["mae"]
            entry["qwk"] = ord_stats["qwk"]
        if ds in per_ds_ml:
            ds_cal, ds_raw, ds_tgt = per_ds_ml[ds]
            ml_stats = _compute_multi_label_metrics(
                ds_cal, ds_raw, ds_tgt, threshold=multi_label_threshold
            )
            entry["multi_label_count"] = len(ds_tgt)
            entry["multi_label_macro_f1"] = ml_stats["macro_f1"]
            entry["multi_label_micro_f1"] = ml_stats["micro_f1"]
            entry["multi_label_bce"] = ml_stats["bce"]
            entry["multi_label_raw_bce"] = ml_stats["raw_bce"]
            if "count" not in entry:
                entry["count"] = len(ds_tgt)
        per_dataset[ds] = entry

    single_ds_ids = sorted(in_domain_ds_ids)
    if in_domain_single:
        pooled = _summarize_single_label(in_domain_single)
        macro_acc = float(np.mean([per_dataset[ds]["accuracy"] for ds in single_ds_ids]))
        macro_f1 = float(np.mean([per_dataset[ds]["macro_f1"] for ds in single_ds_ids]))
        macro_ece = float(np.mean([per_dataset[ds]["ece"] for ds in single_ds_ids]))
        raw_macro_ece = float(np.mean([per_dataset[ds]["raw_ece"] for ds in single_ds_ids]))
        macro_nll = float(np.mean([per_dataset[ds]["nll"] for ds in single_ds_ids]))
        raw_macro_nll = float(np.mean([per_dataset[ds]["raw_nll"] for ds in single_ds_ids]))
        overall = {
            "macro_accuracy": macro_acc,
            "micro_accuracy": pooled["accuracy"],
            "macro_f1": macro_f1,
            "macro_ece": macro_ece,
            "micro_ece": pooled["ece"],
            "raw_macro_ece": raw_macro_ece,
            "raw_micro_ece": pooled["raw_ece"],
            "macro_nll": macro_nll,
            "micro_nll": pooled["nll"],
            "raw_macro_nll": raw_macro_nll,
            "raw_micro_nll": pooled["raw_nll"],
            "selective_acc_50": pooled["selective_acc_50"],
            "selective_acc_80": pooled["selective_acc_80"],
            "conformal_coverage": pooled["conformal_coverage"],
            "num_single_label_datasets": len(single_ds_ids),
            "num_single_label_records": len(in_domain_single),
            "num_multi_label_records": len(all_ml_tgt),
        }
    else:
        overall = {
            "macro_accuracy": float("nan"),
            "micro_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "macro_ece": float("nan"),
            "micro_ece": float("nan"),
            "raw_macro_ece": float("nan"),
            "raw_micro_ece": float("nan"),
            "macro_nll": float("nan"),
            "micro_nll": float("nan"),
            "raw_macro_nll": float("nan"),
            "raw_micro_nll": float("nan"),
            "selective_acc_50": float("nan"),
            "selective_acc_80": float("nan"),
            "conformal_coverage": {},
            "num_single_label_datasets": 0,
            "num_single_label_records": 0,
            "num_multi_label_records": len(all_ml_tgt),
        }

    report: dict[str, Any] = {
        "overall": overall,
        "per_dataset": per_dataset,
        "overall_macro_accuracy": overall["macro_accuracy"],
        "overall_micro_accuracy": overall["micro_accuracy"],
        "overall_macro_ece": overall["macro_ece"],
        "overall_micro_ece": overall["micro_ece"],
        "selective_acc_50": overall["selective_acc_50"],
        "selective_acc_80": overall["selective_acc_80"],
    }

    if all_bool:
        bool_summary = _summarize_boolean(all_bool)
        report["boolean"] = bool_summary
        report["boolean_auroc"] = bool_summary["auroc"]

    if all_score:
        report["ordinal"] = _summarize_ordinal(all_score)

    if all_ml_tgt:
        ml_summary = _compute_multi_label_metrics(
            all_ml_cal, all_ml_raw, all_ml_tgt, threshold=multi_label_threshold
        )
        ml_summary["count"] = len(all_ml_tgt)
        report["multi_label"] = ml_summary

    typed_entry = per_dataset.get("typed_decisions") or per_dataset.get("typed-decisions")
    if typed_entry is not None and "accuracy" in typed_entry:
        report["typed_decisions_accuracy"] = typed_entry["accuracy"]
        report["typed_decisions_ece"] = typed_entry["ece"]

    hs2_entry = per_dataset.get("helpsteer2")
    if hs2_entry is not None and "mae" in hs2_entry:
        report["helpsteer2_mae"] = hs2_entry["mae"]

    if oos_scores:
        in_scope_count = sum(1 for label in oos_labels if label == 0)
        oos_count = sum(1 for label in oos_labels if label == 1)
        oos_auroc = compute_auroc(np.asarray(oos_scores), np.asarray(oos_labels))
        report["clinc_oos_abstention"] = {
            "auroc": oos_auroc,
            "in_scope_count": in_scope_count,
            "oos_count": oos_count,
        }
        report["clinc_oos_abstention_auroc"] = oos_auroc

    return report


def _lookup_nested(report: dict[str, Any], *path: str) -> Any:
    cur: Any = report
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _extract_gate_value(report: dict[str, Any], gate_name: str) -> float | None:
    if gate_name in report and report[gate_name] is not None:
        return float(report[gate_name])

    fallbacks: dict[str, tuple[tuple[str, ...], ...]] = {
        "overall_macro_accuracy": (("overall", "macro_accuracy"),),
        "typed_decisions_accuracy": (
            ("per_dataset", "typed_decisions", "accuracy"),
            ("per_dataset", "typed-decisions", "accuracy"),
        ),
        "overall_macro_ece": (("overall", "macro_ece"),),
        "typed_decisions_ece": (
            ("per_dataset", "typed_decisions", "ece"),
            ("per_dataset", "typed-decisions", "ece"),
        ),
        "boolean_auroc": (("boolean", "auroc"),),
        "helpsteer2_mae": (("per_dataset", "helpsteer2", "mae"),),
        "selective_acc_50": (
            ("overall", "selective_acc_50"),
            ("selective", "acc_50"),
        ),
        "onnx_fp32_max_abs_diff": (("onnx_parity", "fp32_max_abs_diff"),),
        "onnx_int8_top1_agreement": (("onnx_parity", "int8_top1_agreement"),),
        "onnx_int8_ece_delta": (("onnx_parity", "int8_ece_delta"),),
        "gpu_fp16_p50_ms": (
            ("latency", "gpu_fp16_p50_ms"),
            ("latency", "gpu_fp16", "p50_ms"),
        ),
        "cpu_int8_p50_ms": (
            ("latency", "cpu_int8_p50_ms"),
            ("latency", "cpu_int8", "p50_ms"),
        ),
    }
    for path in fallbacks.get(gate_name, ()):
        val = _lookup_nested(report, *path)
        if val is not None:
            return float(val)
    return None


def check_release_gates(
    report: dict[str, Any],
    require_latency_gates: bool = False,
) -> dict[str, Any]:
    """Check an evaluation report against all Spec §9.2 release gate thresholds."""
    checks: dict[str, dict[str, Any]] = {}
    all_required_passed = True

    for name, threshold in RELEASE_GATES.items():
        op = _GATE_OPS[name]
        value = _extract_gate_value(report, name)
        if value is None or not math.isfinite(value):
            passed = False
        elif op == ">=":
            passed = bool(value >= threshold)
        else:
            passed = bool(value <= threshold)

        checks[name] = {
            "value": value,
            "threshold": threshold,
            "op": op,
            "passed": passed,
        }
        if (name not in _LATENCY_GATES or require_latency_gates) and not passed:
            all_required_passed = False

    return {"gates_passed": all_required_passed, "checks": checks}


def benchmark_latency(
    predict_fn: Callable[[], Any],
    warmup: int = 5,
    iterations: int = 30,
) -> dict[str, float]:
    """Benchmark ``predict_fn`` and return warmed-up latency percentiles in milliseconds."""
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}.")
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}.")

    for _ in range(warmup):
        predict_fn()

    samples_ms = np.empty(iterations, dtype=np.float64)
    for i in range(iterations):
        t0 = time.perf_counter()
        predict_fn()
        samples_ms[i] = (time.perf_counter() - t0) * 1000.0

    p50, p95, p99 = np.percentile(samples_ms, [50.0, 95.0, 99.0])
    return {
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
    }


def collect_hardware_metadata() -> dict[str, Any]:
    """Collect host CPU/GPU metadata for interpreting latency gate applicability."""
    cpu_count = os.cpu_count()
    machine = platform.machine()
    system = platform.system()
    gpu_name: str | None = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = str(torch.cuda.get_device_name(0))
    except (ImportError, RuntimeError, AttributeError):
        gpu_name = None

    is_apple_silicon = system == "Darwin" and machine.lower() in {"arm64", "aarch64"}
    is_cpu_gate_eligible = bool(is_apple_silicon or (cpu_count is not None and cpu_count >= 8))
    return {
        "platform": platform.platform(),
        "machine": machine,
        "cpu_count": cpu_count,
        "gpu_name": gpu_name,
        "cpu_int8_gate_eligible": is_cpu_gate_eligible,
        "cpu_int8_note": (
            "eligible for CPU INT8 latency gate"
            if is_cpu_gate_eligible
            else "informational only (requires >=8-core AVX-512/VNNI or Apple M-series CPU)"
        ),
    }


def _sanitize_non_finite(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, dict):
        return {k: _sanitize_non_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_non_finite(v) for v in obj]
    return obj


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``omni-decision-eval``."""
    parser = argparse.ArgumentParser(
        prog="omni-decision-eval",
        description="Evaluate OmniDecision predictions and check Spec §9.2 release gates.",
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to JSONL file containing prediction records.",
    )
    parser.add_argument(
        "--calibration",
        default=None,
        help="Optional path to calibration.json (defaults to identity calibration).",
    )
    parser.add_argument(
        "--onnx-parity",
        default=None,
        help="Optional path to JSON file containing ONNX parity metrics.",
    )
    parser.add_argument(
        "--latency",
        default=None,
        help="Optional path to JSON file containing latency benchmark metrics.",
    )
    parser.add_argument(
        "--require-latency-gates",
        action="store_true",
        help="Require GPU FP16 and CPU INT8 latency gates to pass.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output path for eval_report.json.",
    )
    args = parser.parse_args(argv)

    records = _load_jsonl(Path(args.predictions))
    calibration = (
        CalibrationArtifact.load(args.calibration)
        if args.calibration is not None
        else CalibrationArtifact.identity()
    )

    report = evaluate_predictions(records, calibration)
    if args.onnx_parity is not None:
        report["onnx_parity"] = json.loads(Path(args.onnx_parity).read_text(encoding="utf-8"))
    if args.latency is not None:
        report["latency"] = json.loads(Path(args.latency).read_text(encoding="utf-8"))
    report["hardware"] = collect_hardware_metadata()
    release_gates = check_release_gates(
        report, require_latency_gates=args.require_latency_gates
    )
    report["release_gates"] = release_gates
    report["gates_passed"] = bool(release_gates["gates_passed"])
    report["checks"] = release_gates["checks"]

    sanitized = _sanitize_non_finite(report)
    serialized = json.dumps(sanitized, indent=2, sort_keys=True, allow_nan=False)
    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(serialized + "\n", encoding="utf-8")
    else:
        print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
