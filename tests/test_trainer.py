from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from omni_decision.modeling_omni_decision import OmniDecisionForDecision
from omni_decision.processing_omni_decision import (
    DecisionExample,
    QuestionSpec,
    format_option_texts,
)
from omni_decision.trainer import (
    TrainConfig,
    build_optimizer_and_scheduler,
    load_checkpoint_if_exists,
    run_training,
    save_atomic_checkpoint,
    split_into_token_budget_microbatches,
)
from omni_decision.trainer import (
    main as trainer_main,
)


class _ListSampler:
    """Deterministic cycling sampler over a fixed list of DecisionExamples."""

    def __init__(self, examples: list[DecisionExample]) -> None:
        self._examples = examples
        self._cursor = 0

    def sample_batch(self, batch_size: int) -> list[DecisionExample]:
        out: list[DecisionExample] = []
        for _ in range(batch_size):
            out.append(self._examples[self._cursor % len(self._examples)])
            self._cursor += 1
        return out


def _make_choice_example(
    example_id: str,
    dataset_id: str,
    state_text: str,
    instructions: str,
    criteria: dict[str, str],
    target_label: int,
) -> DecisionExample:
    keys, texts = format_option_texts("choice", instructions, criteria)
    return DecisionExample(
        example_id=example_id,
        dataset_id=dataset_id,
        state=state_text,
        questions=[
            QuestionSpec(
                key="route",
                qtype="choice",
                requested_type="choice",
                instructions=instructions,
                option_keys=keys,
                option_texts=texts,
                ordinal_positions=[0.0] * len(keys),
                target_label=target_label,
            )
        ],
    )


def _make_mixed_examples() -> list[DecisionExample]:
    bool_keys, bool_texts = format_option_texts(
        "boolean",
        "urgent refund?",
        {"false": "no", "true": "yes"},
    )
    score_keys, score_texts = format_option_texts(
        "score",
        "help customer",
        ["low", "medium", "high"],
    )
    ml_keys, ml_texts = format_option_texts(
        "multi_label",
        "ticket tags",
        {"billing": "charge", "technical": "error"},
    )
    choice_keys, choice_texts = format_option_texts(
        "choice",
        "order route",
        {"billing": "refund charge", "technical": "help error", "general": "hello world"},
    )
    return [
        DecisionExample(
            example_id="ex_bool",
            dataset_id="ds_bool",
            state="customer urgent refund order charge",
            questions=[
                QuestionSpec(
                    key="is_urgent",
                    qtype="boolean",
                    requested_type="boolean",
                    instructions="urgent refund?",
                    option_keys=bool_keys,
                    option_texts=bool_texts,
                    ordinal_positions=[0.0, 0.0],
                    target_label=1,
                )
            ],
        ),
        DecisionExample(
            example_id="ex_choice",
            dataset_id="ds_choice",
            state="billing refund charge ticket customer",
            questions=[
                QuestionSpec(
                    key="queue",
                    qtype="choice",
                    requested_type="routing",
                    instructions="order route",
                    option_keys=choice_keys,
                    option_texts=choice_texts,
                    ordinal_positions=[0.0, 0.0, 0.0],
                    target_label=0,
                )
            ],
        ),
        DecisionExample(
            example_id="ex_score",
            dataset_id="ds_score",
            state="help customer order ticket",
            questions=[
                QuestionSpec(
                    key="severity",
                    qtype="score",
                    requested_type="score",
                    instructions="help customer",
                    option_keys=score_keys,
                    option_texts=score_texts,
                    ordinal_positions=[0.0, 0.5, 1.0],
                    target_label=2,
                )
            ],
        ),
        DecisionExample(
            example_id="ex_ml",
            dataset_id="ds_ml",
            state="error charge billing technical ticket",
            questions=[
                QuestionSpec(
                    key="tags",
                    qtype="multi_label",
                    requested_type="multi_label",
                    instructions="ticket tags",
                    option_keys=ml_keys,
                    option_texts=ml_texts,
                    ordinal_positions=[0.0, 0.0],
                    target_multi_label=[1.0, 1.0],
                )
            ],
        ),
    ]


def test_train_config_loads_all_yaml_files() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    s1 = TrainConfig.from_yaml(repo_root / "configs" / "stage1_a100.yaml")
    assert s1.stage == 1
    assert s1.max_steps == 8000
    assert s1.max_state_length == 1024
    assert s1.max_option_length == 96
    assert s1.max_train_options == 12
    assert s1.effective_batch_size == 64
    assert s1.max_tokens_per_microbatch == 16384
    assert s1.lr_backbone == pytest.approx(2.0e-5)
    assert s1.lr_head == pytest.approx(2.0e-4)
    assert s1.warmup_ratio == pytest.approx(0.05)
    assert s1.min_lr_ratio == pytest.approx(0.1)
    assert s1.save_every == 500
    assert s1.eval_every == 500
    assert s1.precision == "bf16"
    assert s1.betas == (0.9, 0.98)

    s2 = TrainConfig.from_yaml(repo_root / "configs" / "stage2_a100.yaml")
    assert s2.stage == 2
    assert s2.max_steps == 1500
    assert s2.max_state_length == 2048
    assert s2.lr_backbone == pytest.approx(5.0e-6)
    assert s2.lr_head == pytest.approx(5.0e-5)
    assert s2.min_lr_ratio == pytest.approx(0.0)
    assert s2.precision == "bf16"

    smoke = TrainConfig.from_yaml(repo_root / "configs" / "smoke_cpu.yaml")
    assert smoke.max_steps == 2
    assert smoke.effective_batch_size == 4
    assert smoke.max_state_length == 64
    assert smoke.max_option_length == 32
    assert smoke.precision == "fp32"
    assert smoke.gradient_checkpointing is False


def test_token_budget_splits_large_microbatches(tiny_tokenizer) -> None:
    examples = [
        _make_choice_example(
            example_id=f"ex_{i}",
            dataset_id="ds_a",
            state_text=" ".join(["hello", "world", "customer", "order", "ticket", "refund"] * 3),
            instructions=f"route ticket {i}",
            criteria={
                "billing": "refund charge customer order",
                "technical": "error help test ticket",
                "general": "hello world general",
            },
            target_label=i % 3,
        )
        for i in range(6)
    ]

    microbatches = split_into_token_budget_microbatches(
        examples=examples,
        tokenizer=tiny_tokenizer,
        max_state_length=64,
        max_option_length=32,
        max_tokens_per_microbatch=120,
    )
    assert len(microbatches) >= 2
    assert all(len(mb) > 0 for mb in microbatches)
    flattened = [ex.example_id for mb in microbatches for ex in mb]
    assert sorted(flattened) == sorted(ex.example_id for ex in examples)

    oversized = [
        _make_choice_example(
            example_id="huge",
            dataset_id="ds_a",
            state_text=" ".join(["customer"] * 80),
            instructions="route huge ticket",
            criteria={"billing": "refund charge", "technical": "error help"},
            target_label=0,
        )
    ]
    single_mbs = split_into_token_budget_microbatches(
        examples=oversized,
        tokenizer=tiny_tokenizer,
        max_state_length=64,
        max_option_length=32,
        max_tokens_per_microbatch=10,
    )
    assert len(single_mbs) == 1
    assert [ex.example_id for ex in single_mbs[0]] == ["huge"]


def test_atomic_checkpoint_and_resume_recovery(
    tmp_path: Path,
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer,
) -> None:
    examples = _make_mixed_examples()
    sampler = _ListSampler(examples)
    cal_examples = examples[:2]
    output_dir = tmp_path / "run"

    cfg_step2 = TrainConfig(
        stage=1,
        output_dir=str(output_dir),
        backbone_name_or_path=None,
        max_steps=2,
        effective_batch_size=4,
        max_tokens_per_microbatch=512,
        max_state_length=64,
        max_option_length=32,
        lr_backbone=1e-4,
        lr_head=5e-4,
        warmup_ratio=0.0,
        min_lr_ratio=0.1,
        precision="fp32",
        gradient_checkpointing=False,
        save_every=1,
        eval_every=1,
        seed=42,
    )
    res2 = run_training(
        cfg=cfg_step2,
        model=tiny_model,
        tokenizer=tiny_tokenizer,
        train_sampler=sampler,
        cal_examples=cal_examples,
        resume="none",
        device="cpu",
    )
    assert res2["final_step"] == 2

    latest_dir = output_dir / "latest"
    expected_files = {
        "model.safetensors",
        "config.json",
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
        "rng_state.pt",
    }
    assert expected_files.issubset({p.name for p in latest_dir.iterdir()})

    # Plant a corrupt latest.tmp directory to verify stale tmp cleanup and safe recovery.
    corrupt_tmp = output_dir / "latest.tmp"
    corrupt_tmp.mkdir(parents=True, exist_ok=True)
    (corrupt_tmp / "trainer_state.json").write_text("{corrupt json", encoding="utf-8")
    (corrupt_tmp / "model.safetensors").write_bytes(b"corrupt")

    fresh_model = OmniDecisionForDecision(tiny_model.config)
    opt, sched = build_optimizer_and_scheduler(fresh_model, cfg_step2)
    loaded = load_checkpoint_if_exists(output_dir, fresh_model, opt, sched, resume="auto")
    assert loaded is not None
    assert loaded["step"] == 2

    # Resume training from step 2 -> step 4 with resume="auto".
    cfg_step4 = TrainConfig(
        stage=1,
        output_dir=str(output_dir),
        backbone_name_or_path=None,
        max_steps=4,
        effective_batch_size=4,
        max_tokens_per_microbatch=512,
        max_state_length=64,
        max_option_length=32,
        lr_backbone=1e-4,
        lr_head=5e-4,
        warmup_ratio=0.0,
        min_lr_ratio=0.1,
        precision="fp32",
        gradient_checkpointing=False,
        save_every=1,
        eval_every=1,
        seed=42,
    )
    resumed_model = OmniDecisionForDecision(tiny_model.config)
    res4 = run_training(
        cfg=cfg_step4,
        model=resumed_model,
        tokenizer=tiny_tokenizer,
        train_sampler=sampler,
        cal_examples=cal_examples,
        resume="auto",
        device="cpu",
    )
    assert res4["final_step"] == 4
    assert not corrupt_tmp.exists()

    metrics_path = output_dir / "metrics.jsonl"
    assert metrics_path.exists()
    records = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_steps = [r["step"] for r in records if r.get("event") == "train"]
    assert 3 in train_steps and 4 in train_steps

    best_dir = output_dir / "best"
    assert (best_dir / "model.safetensors").exists()
    assert (best_dir / "trainer_state.json").exists()
    best_state = json.loads((best_dir / "trainer_state.json").read_text(encoding="utf-8"))
    assert math.isfinite(best_state["best_cal_loss"])


def test_trainer_end_to_end_cpu_smoke_updates_both_encoder_and_head(
    tmp_path: Path,
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer,
) -> None:
    examples = _make_mixed_examples()
    sampler = _ListSampler(examples)

    enc_before = {
        name: param.detach().clone()
        for name, param in tiny_model.encoder.named_parameters()
        if param.requires_grad
    }
    head_before = {
        name: param.detach().clone()
        for name, param in tiny_model.decision_head.named_parameters()
        if param.requires_grad
    }

    cfg = TrainConfig(
        stage=1,
        output_dir=str(tmp_path / "smoke"),
        backbone_name_or_path=None,
        max_steps=2,
        effective_batch_size=4,
        max_tokens_per_microbatch=128,  # force gradient accumulation across multiple microbatches
        max_state_length=64,
        max_option_length=32,
        lr_backbone=5e-4,
        lr_head=1e-3,
        warmup_ratio=0.0,
        min_lr_ratio=0.1,
        precision="fp32",
        gradient_checkpointing=False,
        save_every=2,
        eval_every=2,
        seed=7,
    )
    summary = run_training(
        cfg=cfg,
        model=tiny_model,
        tokenizer=tiny_tokenizer,
        train_sampler=sampler,
        cal_examples=examples[:2],
        resume="none",
        device="cpu",
    )

    assert summary["final_step"] == 2
    assert math.isfinite(summary["last_loss"])
    assert summary["projected_cu_cost"] is not None

    # Confirm non-zero gradients flowed to both encoder and decision_head on the final step.
    enc_grad_norms = [
        float(p.grad.abs().sum().item())
        for p in tiny_model.encoder.parameters()
        if p.grad is not None
    ]
    head_grad_norms = [
        float(p.grad.abs().sum().item())
        for p in tiny_model.decision_head.parameters()
        if p.grad is not None
    ]
    assert any(g > 0.0 for g in enc_grad_norms)
    assert any(g > 0.0 for g in head_grad_norms)

    # Confirm weights actually updated in both encoder and decision_head.
    enc_changed = any(
        not torch.equal(enc_before[name], param.detach())
        for name, param in tiny_model.encoder.named_parameters()
        if name in enc_before
    )
    head_changed = any(
        not torch.equal(head_before[name], param.detach())
        for name, param in tiny_model.decision_head.named_parameters()
        if name in head_before
    )
    assert enc_changed
    assert head_changed


def test_save_atomic_checkpoint_replaces_existing_directory(
    tmp_path: Path,
    tiny_model: OmniDecisionForDecision,
) -> None:
    cfg = TrainConfig(
        stage=1,
        output_dir=str(tmp_path),
        backbone_name_or_path=None,
        max_steps=10,
        precision="fp32",
        gradient_checkpointing=False,
    )
    opt, sched = build_optimizer_and_scheduler(tiny_model, cfg)
    ckpt = tmp_path / "latest"

    save_atomic_checkpoint(ckpt, tiny_model, opt, sched, {"step": 1, "best_cal_loss": 1.2})
    save_atomic_checkpoint(ckpt, tiny_model, opt, sched, {"step": 2, "best_cal_loss": 0.9})

    assert not (tmp_path / "latest.tmp").exists()
    assert not (tmp_path / "latest.bak").exists()
    state = json.loads((ckpt / "trainer_state.json").read_text(encoding="utf-8"))
    assert state["step"] == 2
    assert state["best_cal_loss"] == pytest.approx(0.9)


def test_gradient_accumulation_matches_unsplit_per_question_mean(
    tmp_path: Path,
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer,
) -> None:
    # Uneven question counts per example: 2 questions vs 1 question vs 1 question.
    mixed = _make_mixed_examples()
    unbalanced = [
        DecisionExample(
            example_id="two_q",
            dataset_id="ds_a",
            state=mixed[0].state,
            questions=[mixed[0].questions[0], mixed[1].questions[0]],
        ),
        mixed[2],
        mixed[3],
    ]

    model_full = OmniDecisionForDecision(tiny_model.config)
    model_full.load_state_dict(tiny_model.state_dict())
    model_split = OmniDecisionForDecision(tiny_model.config)
    model_split.load_state_dict(tiny_model.state_dict())

    base_kwargs = {
        "stage": 1,
        "backbone_name_or_path": None,
        "max_steps": 1,
        "effective_batch_size": 3,
        "max_state_length": 64,
        "max_option_length": 32,
        "lr_backbone": 1e-4,
        "lr_head": 1e-4,
        "warmup_ratio": 0.0,
        "precision": "fp32",
        "gradient_checkpointing": False,
        "save_every": 10,
        "eval_every": 10,
        "seed": 123,
    }
    res_full = run_training(
        cfg=TrainConfig(
            output_dir=str(tmp_path / "full"),
            max_tokens_per_microbatch=10000,
            **base_kwargs,
        ),
        model=model_full,
        tokenizer=tiny_tokenizer,
        train_sampler=_ListSampler(unbalanced),
        resume="none",
        device="cpu",
    )
    res_split = run_training(
        cfg=TrainConfig(
            output_dir=str(tmp_path / "split"),
            max_tokens_per_microbatch=120,
            **base_kwargs,
        ),
        model=model_split,
        tokenizer=tiny_tokenizer,
        train_sampler=_ListSampler(unbalanced),
        resume="none",
        device="cpu",
    )

    assert res_split["last_loss"] == pytest.approx(res_full["last_loss"], rel=1e-4, abs=1e-5)
    for (n1, p1), (n2, p2) in zip(
        model_full.named_parameters(), model_split.named_parameters(), strict=True
    ):
        assert n1 == n2
        assert (p1.grad is None) == (p2.grad is None), f"Grad presence mismatch in {n1}"
        if p1.grad is None or p2.grad is None:
            continue
        assert torch.allclose(p1.grad, p2.grad, rtol=1e-4, atol=1e-5), f"Grad mismatch in {n1}"
        # Softmax-invariant bias terms have exact zero gradient; skip AdamW sign-noise comparison.
        if p1.grad.abs().max().item() > 1e-6:
            assert torch.allclose(p1, p2, rtol=1e-4, atol=1e-5), f"Param mismatch in {n1}"


def test_cli_smoke_cpu_runs_end_to_end(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = tmp_path / "cli_smoke"
    rc = trainer_main(
        [
            "--config",
            str(repo_root / "configs" / "smoke_cpu.yaml"),
            "--output-dir",
            str(out_dir),
            "--max-steps",
            "2",
            "--resume",
            "none",
            "--smoke",
        ]
    )
    assert rc == 0
    assert (out_dir / "latest" / "model.safetensors").exists()
    assert (out_dir / "best" / "model.safetensors").exists()
    assert (out_dir / "metrics.jsonl").exists()


def test_gradient_checkpointing_forward_backward_transformers5(
    tmp_path: Path,
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer,
) -> None:
    examples = _make_mixed_examples()
    sampler = _ListSampler(examples)
    cfg = TrainConfig(
        stage=1,
        output_dir=str(tmp_path / "ckpt_run"),
        backbone_name_or_path=None,
        max_steps=1,
        effective_batch_size=4,
        max_tokens_per_microbatch=512,
        max_state_length=64,
        max_option_length=32,
        lr_backbone=1e-4,
        lr_head=5e-4,
        warmup_ratio=0.0,
        precision="fp32",
        gradient_checkpointing=True,
        save_every=1,
        eval_every=1,
        seed=11,
    )
    res = run_training(
        cfg=cfg,
        model=tiny_model,
        tokenizer=tiny_tokenizer,
        train_sampler=sampler,
        cal_examples=examples[:2],
        resume="none",
        device="cpu",
    )
    assert res["final_step"] == 1
    assert math.isfinite(res["last_loss"])
    # Verify both activation_checkpointing_enable and gradient_checkpointing_enable succeed.
    tiny_model.gradient_checkpointing_enable()
    tiny_model.activation_checkpointing_enable()


def test_bak_recovery_and_sampler_rng_persistence_and_lightweight_best(
    tmp_path: Path,
    tiny_model: OmniDecisionForDecision,
    tiny_tokenizer,
) -> None:
    import random as _random

    class _RngSampler:
        def __init__(self, examples: list[DecisionExample], seed: int) -> None:
            self._examples = examples
            self.rng = _random.Random(seed)

        def sample_batch(self, batch_size: int) -> list[DecisionExample]:
            return [self.rng.choice(self._examples) for _ in range(batch_size)]

    examples = _make_mixed_examples()
    output_dir = tmp_path / "recover"
    sampler = _RngSampler(examples, seed=99)

    cfg1 = TrainConfig(
        stage=1,
        output_dir=str(output_dir),
        backbone_name_or_path=None,
        max_steps=1,
        effective_batch_size=4,
        max_tokens_per_microbatch=512,
        max_state_length=64,
        max_option_length=32,
        lr_backbone=1e-4,
        lr_head=5e-4,
        warmup_ratio=0.0,
        precision="fp32",
        gradient_checkpointing=False,
        save_every=1,
        eval_every=1,
        seed=42,
    )
    run_training(
        cfg=cfg1,
        model=tiny_model,
        tokenizer=tiny_tokenizer,
        train_sampler=sampler,
        cal_examples=examples[:2],
        resume="none",
        device="cpu",
    )

    # best/ omits optimizer.pt, scheduler.pt, and rng_state.pt; latest/ keeps them.
    best_files = {p.name for p in (output_dir / "best").iterdir()}
    assert best_files == {"model.safetensors", "config.json", "trainer_state.json"}
    latest_files = {p.name for p in (output_dir / "latest").iterdir()}
    assert {"optimizer.pt", "scheduler.pt", "rng_state.pt"}.issubset(latest_files)

    # Record expected next random draw from sampler right after step 1 save.
    expected_next_draw = _random.Random()
    expected_next_draw.setstate(sampler.rng.getstate())
    expected_val = expected_next_draw.random()

    # Simulate crash where latest/ was moved to latest.bak/ before new latest/ replaced it.
    (output_dir / "latest").rename(output_dir / "latest.bak")
    assert not (output_dir / "latest").exists()

    # Create a fresh sampler with a different seed; resume should recover latest.bak and restore RNG.
    resumed_sampler = _RngSampler(examples, seed=12345)
    cfg2 = TrainConfig(
        stage=1,
        output_dir=str(output_dir),
        backbone_name_or_path=None,
        max_steps=1,
        effective_batch_size=4,
        max_tokens_per_microbatch=512,
        max_state_length=64,
        max_option_length=32,
        lr_backbone=1e-4,
        lr_head=5e-4,
        warmup_ratio=0.0,
        precision="fp32",
        gradient_checkpointing=False,
        save_every=1,
        eval_every=1,
        seed=42,
    )
    res2 = run_training(
        cfg=cfg2,
        model=OmniDecisionForDecision(tiny_model.config),
        tokenizer=tiny_tokenizer,
        train_sampler=resumed_sampler,
        cal_examples=examples[:2],
        resume="auto",
        device="cpu",
    )
    assert res2["final_step"] == 1
    assert (output_dir / "latest" / "model.safetensors").exists()
    assert not (output_dir / "latest.bak").exists()
    assert resumed_sampler.rng.random() == pytest.approx(expected_val)
