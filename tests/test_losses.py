"""Unit tests for multi-task proper-scoring calibrated losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from omni_decision.configuration_omni_decision import QUESTION_TYPE_TO_ID
from omni_decision.losses import compute_decision_loss


def test_soft_kl_brier_zero_at_exact_target_distribution() -> None:
    """Exact match yields loss < 1e-6 and ignores masked padding slots."""
    target_probs = torch.tensor(
        [
            [0.2, 0.5, 0.3, 0.99, float("nan")],
            [0.75, 0.25, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    # Logits match valid target probabilities; padded positions hold extreme/NaN values.
    logits = torch.tensor(
        [
            [torch.log(torch.tensor(0.2)), torch.log(torch.tensor(0.5)), torch.log(torch.tensor(0.3)), 1e6, float("nan")],
            [torch.log(torch.tensor(0.75)), torch.log(torch.tensor(0.25)), -1e6, float("inf"), float("nan")],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    option_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, False, False, False],
        ]
    )
    qtype_ids = torch.tensor([QUESTION_TYPE_TO_ID["choice"], QUESTION_TYPE_TO_ID["boolean"]])
    has_soft = torch.tensor([True, True])

    out = compute_decision_loss(
        logits=logits,
        option_mask=option_mask,
        question_type_ids=qtype_ids,
        target_probs=target_probs,
        has_soft_targets=has_soft,
    )

    expected_keys = {"loss", "loss_soft", "loss_cls", "loss_ord", "loss_ml", "num_questions"}
    assert set(out.keys()) == expected_keys
    for val in out.values():
        assert val.dtype == torch.float32
        assert val.ndim == 0
        assert torch.isfinite(val)

    assert out["loss"].item() < 1e-6
    assert out["loss_soft"].item() < 1e-6
    assert out["loss_cls"].item() == 0.0
    assert out["loss_ord"].item() == 0.0
    assert out["loss_ml"].item() == 0.0
    assert out["num_questions"].item() == 2.0

    out["loss"].backward()
    assert logits.grad is not None
    assert torch.all(logits.grad[~option_mask] == 0.0)
    assert torch.all(torch.isfinite(logits.grad))


def test_hard_cls_ce_plus_brier_and_bf16_upcast() -> None:
    """bf16 input logits produce float32 loss matching manual CE + 0.5 * Brier within 1e-5."""
    logits_f32 = torch.tensor(
        [
            [1.5, -0.5, 0.25, 99.0],
            [-1.0, 2.0, -50.0, -50.0],
        ],
        dtype=torch.float32,
    )
    logits_bf16 = logits_f32.to(torch.bfloat16)
    option_mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
        ]
    )
    qtype_ids = torch.tensor([QUESTION_TYPE_TO_ID["routing"], QUESTION_TYPE_TO_ID["noul"]])
    labels = torch.tensor([0, 1], dtype=torch.long)

    out = compute_decision_loss(
        logits=logits_bf16,
        option_mask=option_mask,
        question_type_ids=qtype_ids,
        target_labels=labels,
    )

    assert out["loss"].dtype == torch.float32
    assert out["loss_cls"].dtype == torch.float32

    # Manual calculation from the exact upcast bf16 logits
    z = logits_bf16.float().masked_fill(~option_mask, -1e9)
    ce = F.cross_entropy(z, labels, reduction="none")
    probs = F.softmax(z, dim=-1) * option_mask.float()
    one_hot = F.one_hot(labels, num_classes=4).float() * option_mask.float()
    brier = ((probs - one_hot) ** 2 * option_mask.float()).sum(dim=-1)
    expected = (ce + 0.5 * brier).mean()

    assert torch.allclose(out["loss"], expected, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out["loss_cls"], expected, atol=1e-5, rtol=1e-5)
    assert out["num_questions"].item() == 2.0


def test_ordinal_emd_penalizes_distant_errors_more_than_adjacent() -> None:
    """For gold level 0 on a 5-level rubric, confident 4 incurs strictly higher loss than 1."""
    option_mask = torch.ones((1, 5), dtype=torch.bool)
    qtype_ids = torch.tensor([QUESTION_TYPE_TO_ID["score"]])
    labels = torch.tensor([0], dtype=torch.long)

    # Identical wrong-class confidence (same CE and same Brier), only ordinal distance differs.
    logits_adj = torch.tensor([[0.0, 5.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    logits_far = torch.tensor([[0.0, 0.0, 0.0, 0.0, 5.0]], dtype=torch.float32)

    loss_adj = compute_decision_loss(
        logits=logits_adj,
        option_mask=option_mask,
        question_type_ids=qtype_ids,
        target_labels=labels,
    )
    loss_far = compute_decision_loss(
        logits=logits_far,
        option_mask=option_mask,
        question_type_ids=qtype_ids,
        target_labels=labels,
    )

    assert loss_far["loss"].item() > loss_adj["loss"].item()
    assert loss_far["loss_ord"].item() > loss_adj["loss_ord"].item()

    # Exact formula check with padding slots to verify padding invariance of CDF mean denominator.
    logits_padded = torch.tensor([[0.0, 0.0, 0.0, 0.0, 5.0, 100.0, float("nan")]])
    mask_padded = torch.tensor([[True, True, True, True, True, False, False]])
    loss_far_padded = compute_decision_loss(
        logits=logits_padded,
        option_mask=mask_padded,
        question_type_ids=qtype_ids,
        target_labels=labels,
    )
    assert torch.allclose(loss_far_padded["loss_ord"], loss_far["loss_ord"], atol=1e-6)

    # Soft ordinal target matches exact formula: KL + 1.0 * mean((CDF_p[:-1] - CDF_y[:-1])^2).
    soft_y = torch.tensor([[0.1, 0.2, 0.4, 0.2, 0.1]], dtype=torch.float32)
    logits_soft = torch.tensor([[0.2, -0.3, 1.0, 0.1, -0.8]], dtype=torch.float32)
    out_soft_ord = compute_decision_loss(
        logits=logits_soft,
        option_mask=option_mask,
        question_type_ids=qtype_ids,
        target_probs=soft_y,
        has_soft_targets=torch.tensor([True]),
    )
    log_p = F.log_softmax(logits_soft, dim=-1)
    p = F.softmax(logits_soft, dim=-1)
    kl = -(soft_y * (log_p - torch.log(soft_y.clamp(min=1e-12)))).sum(dim=-1)
    emd = (torch.cumsum(p, dim=-1)[:, :-1] - torch.cumsum(soft_y, dim=-1)[:, :-1]).pow(2).mean(dim=-1)
    expected_soft_ord = (kl + 1.0 * emd).mean()
    assert torch.allclose(out_soft_ord["loss_ord"], expected_soft_ord, atol=1e-6)
    assert torch.allclose(out_soft_ord["loss"], expected_soft_ord, atol=1e-6)


def test_multi_label_masked_bce_plus_mse() -> None:
    """Masked options have zero gradient and loss matches manual formula."""
    logits = torch.tensor(
        [
            [2.0, -1.5, 0.5, 100.0, float("nan")],
            [-0.2, 0.8, -50.0, 50.0, float("inf")],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    option_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, False, False, False],
        ]
    )
    targets = torch.tensor(
        [
            [1.0, 0.0, 1.0, 999.0, float("nan")],
            [0.0, 1.0, -999.0, float("inf"), 1.0],
        ],
        dtype=torch.float32,
    )
    qtype_ids = torch.tensor([QUESTION_TYPE_TO_ID["multi_label"], QUESTION_TYPE_TO_ID["multi_label"]])

    out = compute_decision_loss(
        logits=logits,
        option_mask=option_mask,
        question_type_ids=qtype_ids,
        target_multi_label=targets,
    )

    # Manual calculation per question
    per_q = []
    for i, valid_len in enumerate([3, 2]):
        z_i = logits[i, :valid_len].detach()
        y_i = targets[i, :valid_len]
        bce_i = F.binary_cross_entropy_with_logits(z_i, y_i, reduction="mean")
        mse_i = (torch.sigmoid(z_i) - y_i).pow(2).mean()
        per_q.append(bce_i + 0.5 * mse_i)
    expected = torch.stack(per_q).mean()

    assert torch.allclose(out["loss"], expected, atol=1e-6)
    assert torch.allclose(out["loss_ml"], expected, atol=1e-6)
    assert out["num_questions"].item() == 2.0

    out["loss"].backward()
    assert logits.grad is not None
    assert torch.all(logits.grad[~option_mask] == 0.0)
    assert torch.all(torch.isfinite(logits.grad))


def test_mixed_batch_uniform_unit_question_weight() -> None:
    """Batch mixing all 4 primitives produces finite loss equal to mean of individual losses."""
    # Row 0: boolean (soft)
    # Row 1: choice (hard)
    # Row 2: score (hard ordinal)
    # Row 3: multi_label
    logits = torch.tensor(
        [
            [0.4, -0.4, 1e4, -1e4, 1e4],
            [1.2, 0.3, -0.7, 0.1, 1e4],
            [-0.5, 0.2, 1.8, -0.1, -1.0],
            [0.9, -1.1, 0.4, 2.2, 1e4],
        ],
        dtype=torch.float32,
    )
    option_mask = torch.tensor(
        [
            [True, True, False, False, False],
            [True, True, True, True, False],
            [True, True, True, True, True],
            [True, True, True, True, False],
        ]
    )
    qtype_ids = torch.tensor(
        [
            QUESTION_TYPE_TO_ID["boolean"],
            QUESTION_TYPE_TO_ID["choice"],
            QUESTION_TYPE_TO_ID["score"],
            QUESTION_TYPE_TO_ID["multi_label"],
        ]
    )
    target_labels = torch.tensor([0, 2, 3, -100], dtype=torch.long)
    target_probs = torch.tensor(
        [
            [0.7, 0.3, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    has_soft = torch.tensor([True, False, False, False])
    target_ml = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )

    mixed = compute_decision_loss(
        logits=logits,
        option_mask=option_mask,
        question_type_ids=qtype_ids,
        target_labels=target_labels,
        target_probs=target_probs,
        has_soft_targets=has_soft,
        target_multi_label=target_ml,
    )

    indiv_losses = []
    for i in range(4):
        out_i = compute_decision_loss(
            logits=logits[i : i + 1],
            option_mask=option_mask[i : i + 1],
            question_type_ids=qtype_ids[i : i + 1],
            target_labels=target_labels[i : i + 1],
            target_probs=target_probs[i : i + 1],
            has_soft_targets=has_soft[i : i + 1],
            target_multi_label=target_ml[i : i + 1],
        )
        assert out_i["num_questions"].item() == 1.0
        indiv_losses.append(out_i["loss"])

    expected_mean = torch.stack(indiv_losses).mean()
    assert torch.isfinite(mixed["loss"])
    assert mixed["num_questions"].item() == 4.0
    assert torch.allclose(mixed["loss"], expected_mean, atol=1e-6)
    assert torch.allclose(mixed["loss_soft"], indiv_losses[0], atol=1e-6)
    assert torch.allclose(mixed["loss_cls"], indiv_losses[1], atol=1e-6)
    assert torch.allclose(mixed["loss_ord"], indiv_losses[2], atol=1e-6)
    assert torch.allclose(mixed["loss_ml"], indiv_losses[3], atol=1e-6)


def test_empty_or_ignored_batch_returns_finite_zeros() -> None:
    """No valid active questions returns zero float32 scalars without NaN."""
    logits = torch.zeros((2, 3), dtype=torch.float32, requires_grad=True)
    option_mask = torch.zeros((2, 3), dtype=torch.bool)
    qtype_ids = torch.tensor([QUESTION_TYPE_TO_ID["choice"], QUESTION_TYPE_TO_ID["boolean"]])
    labels = torch.tensor([-100, -100], dtype=torch.long)

    out = compute_decision_loss(
        logits=logits,
        option_mask=option_mask,
        question_type_ids=qtype_ids,
        target_labels=labels,
    )
    for key in ("loss", "loss_soft", "loss_cls", "loss_ord", "loss_ml", "num_questions"):
        assert out[key].dtype == torch.float32
        assert out[key].item() == 0.0
