"""Multi-task proper-scoring calibrated losses for OmniDecision."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .configuration_omni_decision import QUESTION_TYPE_TO_ID

_BOOLEAN_ID = QUESTION_TYPE_TO_ID["boolean"]
_CHOICE_ID = QUESTION_TYPE_TO_ID["choice"]
_SCORE_ID = QUESTION_TYPE_TO_ID["score"]
_MULTI_LABEL_ID = QUESTION_TYPE_TO_ID["multi_label"]

_LOGIT_MASK_VALUE = -1e9
_PROB_EPS = 1e-12
_BRIER_WEIGHT = 0.5
_ORDINAL_EMD_WEIGHT = 1.0
_MULTI_LABEL_MSE_WEIGHT = 0.5


def _safe_mean(values: Tensor, mask: Tensor, zero: Tensor) -> Tensor:
    """Return mean over masked entries, or ``zero`` if mask is empty."""
    count = mask.sum()
    if count.item() == 0:
        return zero
    return values[mask].mean()


def compute_decision_loss(
    logits: Tensor,
    option_mask: Tensor,
    question_type_ids: Tensor,
    target_labels: Tensor | None = None,
    target_probs: Tensor | None = None,
    has_soft_targets: Tensor | None = None,
    target_multi_label: Tensor | None = None,
) -> dict[str, Tensor]:
    """Compute unit-weighted proper-scoring multi-task decision loss in ``float32``.

    Formulas (Spec §5):
      - Soft targets (``boolean``/``choice``/``routing``):
        ``KL(target || softmax(z)) + 0.5 * Brier(p, target)``
      - Hard-label ``boolean``/``choice``/``routing``:
        ``CE(z, y) + 0.5 * Brier(p, one_hot(y))``
      - Ordinal ``score`` (hard or soft):
        ``CE_or_KL(z, target) + 1.0 * mean((CDF_p[:-1] - CDF_y[:-1])^2)``
      - ``multi_label``:
        ``masked_mean(BCEWithLogits(z, y)) + 0.5 * masked_mean((sigmoid(z) - y)^2)``

    Padding positions indicated by ``~option_mask`` are masked before softmax /
    log_softmax with ``-1e9`` in ``float32`` and excluded from all per-option terms
    so ``NaN``/``Inf`` in padded slots cannot leak into forward loss or gradients.
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected logits with shape [Q, C_max], got {tuple(logits.shape)}.")
    num_q, c_max = logits.shape
    device = logits.device
    zero = torch.zeros((), dtype=torch.float32, device=device)

    if num_q == 0 or c_max == 0:
        return {
            "loss": zero,
            "loss_soft": zero,
            "loss_cls": zero,
            "loss_ord": zero,
            "loss_ml": zero,
            "num_questions": zero,
        }

    logits_f32 = logits.to(dtype=torch.float32)
    valid_mask = option_mask.to(dtype=torch.bool, device=device)
    valid_f32 = valid_mask.to(dtype=torch.float32)
    qtype = question_type_ids.to(dtype=torch.long, device=device)

    has_valid_opt = valid_mask.any(dim=-1)
    is_cls_type = (qtype == _BOOLEAN_ID) | (qtype == _CHOICE_ID)
    is_score = qtype == _SCORE_ID
    is_ml_type = qtype == _MULTI_LABEL_ID

    if has_soft_targets is not None:
        has_soft = has_soft_targets.to(dtype=torch.bool, device=device)
    else:
        has_soft = torch.zeros(num_q, dtype=torch.bool, device=device)

    if has_soft.any() and target_probs is None:
        raise ValueError("target_probs must be provided when has_soft_targets contains True.")

    # Single-label masked log-probabilities and probabilities in float32.
    neg_mask = torch.full_like(logits_f32, _LOGIT_MASK_VALUE)
    masked_logits = torch.where(valid_mask, logits_f32, neg_mask)
    log_p = F.log_softmax(masked_logits, dim=-1)
    probs = F.softmax(masked_logits, dim=-1) * valid_f32

    # Prepare normalized soft target distribution (zeros on invalid slots).
    zeros_like_logits = torch.zeros_like(logits_f32)
    if target_probs is not None:
        t_safe = torch.where(
            valid_mask, target_probs.to(dtype=torch.float32, device=device), zeros_like_logits
        )
        t_safe = t_safe.clamp(min=0.0)
        t_sum = t_safe.sum(dim=-1, keepdim=True).clamp(min=_PROB_EPS)
        soft_dist = t_safe / t_sum
    else:
        soft_dist = zeros_like_logits

    # Prepare hard labels and validity mask (labels < 0 are ignored).
    if target_labels is not None:
        labels_raw = target_labels.to(dtype=torch.long, device=device)
        has_hard_label = labels_raw >= 0
        labels_safe = labels_raw.clamp(min=0, max=c_max - 1)
    else:
        has_hard_label = torch.zeros(num_q, dtype=torch.bool, device=device)
        labels_safe = torch.zeros(num_q, dtype=torch.long, device=device)

    one_hot = F.one_hot(labels_safe, num_classes=c_max).to(dtype=torch.float32) * valid_f32

    # Partition active questions across the four loss buckets.
    soft_cls_mask = has_valid_opt & is_cls_type & has_soft
    hard_cls_mask = has_valid_opt & is_cls_type & ~has_soft & has_hard_label
    ord_soft_mask = has_valid_opt & is_score & has_soft
    ord_hard_mask = has_valid_opt & is_score & ~has_soft & has_hard_label
    ord_mask = ord_soft_mask | ord_hard_mask
    if target_multi_label is not None:
        ml_mask = has_valid_opt & is_ml_type
    else:
        if (has_valid_opt & is_ml_type).any():
            raise ValueError("target_multi_label must be provided for multi_label questions.")
        ml_mask = torch.zeros(num_q, dtype=torch.bool, device=device)

    # KL(target || p) and CE(z, y) per question.
    log_t = torch.log(soft_dist.clamp(min=_PROB_EPS))
    kl_terms = torch.where(valid_mask, -soft_dist * (log_p - log_t), zeros_like_logits)
    kl_per_q = kl_terms.sum(dim=-1)
    ce_per_q = -log_p.gather(dim=-1, index=labels_safe.unsqueeze(-1)).squeeze(-1)

    # 1. Soft-target KL + 0.5 * Brier (boolean / choice / routing).
    brier_soft_terms = torch.where(valid_mask, (probs - soft_dist).pow(2), zeros_like_logits)
    soft_per_q = kl_per_q + _BRIER_WEIGHT * brier_soft_terms.sum(dim=-1)

    # 2. Hard-label CE + 0.5 * Brier (boolean / choice / routing).
    brier_hard_terms = torch.where(valid_mask, (probs - one_hot).pow(2), zeros_like_logits)
    cls_per_q = ce_per_q + _BRIER_WEIGHT * brier_hard_terms.sum(dim=-1)

    # 3. Ordinal score: CE_or_KL + 1.0 * mean((CDF_p[:-1] - CDF_y[:-1])^2).
    ord_target_dist = torch.where(has_soft.unsqueeze(-1), soft_dist, one_hot)
    ord_ce_or_kl = torch.where(has_soft, kl_per_q, ce_per_q)
    if c_max > 1:
        cdf_p = torch.cumsum(probs, dim=-1)[:, :-1]
        cdf_y = torch.cumsum(ord_target_dist, dim=-1)[:, :-1]
        # Valid interior boundaries strictly between consecutive valid rubric levels.
        num_valid = valid_mask.sum(dim=-1, keepdim=True)
        cdf_mask = (torch.cumsum(valid_mask.to(dtype=torch.long), dim=-1)[:, :-1] < num_valid) & (
            valid_mask[:, 1:]
        )
        cdf_mask_f32 = cdf_mask.to(dtype=torch.float32)
        cdf_diff_sq = (cdf_p - cdf_y).pow(2) * cdf_mask_f32
        emd_per_q = cdf_diff_sq.sum(dim=-1) / cdf_mask_f32.sum(dim=-1).clamp(min=1.0)
    else:
        emd_per_q = torch.zeros(num_q, dtype=torch.float32, device=device)
    ord_per_q = ord_ce_or_kl + _ORDINAL_EMD_WEIGHT * emd_per_q

    # 4. Multi-label: masked_mean(BCEWithLogits) + 0.5 * masked_mean((sigmoid(z) - y)^2).
    if target_multi_label is not None:
        safe_ml_logits = torch.where(valid_mask, logits_f32, zeros_like_logits)
        safe_ml_targets = torch.where(
            valid_mask, target_multi_label.to(dtype=torch.float32, device=device), zeros_like_logits
        )
        bce_terms = F.binary_cross_entropy_with_logits(
            safe_ml_logits, safe_ml_targets, reduction="none"
        )
        bce_terms = torch.where(valid_mask, bce_terms, zeros_like_logits)
        ml_probs = torch.sigmoid(safe_ml_logits)
        mse_terms = torch.where(valid_mask, (ml_probs - safe_ml_targets).pow(2), zeros_like_logits)
        ml_denom = valid_f32.sum(dim=-1).clamp(min=1.0)
        ml_per_q = (bce_terms.sum(dim=-1) / ml_denom) + _MULTI_LABEL_MSE_WEIGHT * (
            mse_terms.sum(dim=-1) / ml_denom
        )
    else:
        ml_per_q = torch.zeros(num_q, dtype=torch.float32, device=device)

    # Combine with uniform unit (1.0) weight per active question.
    active_mask = soft_cls_mask | hard_cls_mask | ord_mask | ml_mask
    per_q_loss = torch.zeros(num_q, dtype=torch.float32, device=device)
    per_q_loss = torch.where(soft_cls_mask, soft_per_q, per_q_loss)
    per_q_loss = torch.where(hard_cls_mask, cls_per_q, per_q_loss)
    per_q_loss = torch.where(ord_mask, ord_per_q, per_q_loss)
    per_q_loss = torch.where(ml_mask, ml_per_q, per_q_loss)

    num_questions = active_mask.sum().to(dtype=torch.float32)
    safe_zero_grad = torch.where(valid_mask, logits_f32, zeros_like_logits).sum() * 0.0
    total_loss = _safe_mean(per_q_loss, active_mask, safe_zero_grad)

    return {
        "loss": total_loss,
        "loss_soft": _safe_mean(soft_per_q, soft_cls_mask, zero),
        "loss_cls": _safe_mean(cls_per_q, hard_cls_mask, zero),
        "loss_ord": _safe_mean(ord_per_q, ord_mask, zero),
        "loss_ml": _safe_mean(ml_per_q, ml_mask, zero),
        "num_questions": num_questions,
    }
