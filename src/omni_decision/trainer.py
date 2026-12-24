"""Token-budgeted bf16 trainer, live logging, atomic checkpointing, and CLI."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_model as safetensors_save_model
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from .configuration_omni_decision import QUESTION_TYPE_TO_ID, OmniDecisionConfig
from .data import (
    ADAPTER_REGISTRY,
    DatasetMixtureSampler,
    _extract_feature_label_names,
    assign_hash_split,
    load_dataset_registry,
)
from .losses import compute_decision_loss
from .modeling_omni_decision import OmniDecisionForDecision
from .processing_omni_decision import (
    DecisionExample,
    QuestionSpec,
    canonicalize_state,
    collate_decision_batch,
    format_option_texts,
    option_cache_key,
)

# Reference compute-unit burn rate for Colab Ultra A100 used for smoke-gate projections (Spec §8.2).
_REF_CU_PER_HOUR = 15.0
_CU_CEILING_WARNING = 250.0
_SMOKE_MAX_STEPS = 5

_BOOLEAN_ID = QUESTION_TYPE_TO_ID["boolean"]
_CHOICE_ID = QUESTION_TYPE_TO_ID["choice"]
_SCORE_ID = QUESTION_TYPE_TO_ID["score"]
_MULTI_LABEL_ID = QUESTION_TYPE_TO_ID["multi_label"]


@dataclass
class TrainConfig:
    """Training hyperparameters loaded from YAML stage configs."""

    stage: int = 1
    output_dir: str = "outputs/stage1"
    datasets_config: str = "configs/datasets.yaml"
    backbone_name_or_path: str | None = "answerdotai/ModernBERT-large"
    init_from_checkpoint: str | None = None
    max_steps: int = 8000
    effective_batch_size: int = 64
    max_tokens_per_microbatch: int = 16384
    max_state_length: int = 1024
    max_option_length: int = 96
    max_train_options: int = 12
    lr_backbone: float = 2.0e-5
    lr_head: float = 2.0e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.98)
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    head_dropout: float = 0.1
    precision: str = "bf16"
    gradient_checkpointing: bool = True
    save_every: int = 500
    eval_every: int = 500
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        """Load and validate a :class:`TrainConfig` from a YAML file."""
        cfg_path = Path(path)
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict):
            raise TypeError(f"Expected YAML mapping in {cfg_path}, got {type(raw).__name__}.")

        known_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(raw.keys()) - known_fields)
        if unknown:
            raise ValueError(f"Unknown TrainConfig keys in {cfg_path}: {unknown}")

        kwargs = dict(raw)
        if "betas" in kwargs and kwargs["betas"] is not None:
            betas_val = kwargs["betas"]
            if len(betas_val) != 2:
                raise ValueError(f"betas must have length 2, got {betas_val!r}")
            kwargs["betas"] = (float(betas_val[0]), float(betas_val[1]))

        for float_key in (
            "lr_backbone",
            "lr_head",
            "weight_decay",
            "warmup_ratio",
            "min_lr_ratio",
            "grad_clip",
            "head_dropout",
        ):
            if float_key in kwargs and kwargs[float_key] is not None:
                kwargs[float_key] = float(kwargs[float_key])

        for int_key in (
            "stage",
            "max_steps",
            "effective_batch_size",
            "max_tokens_per_microbatch",
            "max_state_length",
            "max_option_length",
            "max_train_options",
            "save_every",
            "eval_every",
            "seed",
        ):
            if int_key in kwargs and kwargs[int_key] is not None:
                kwargs[int_key] = int(kwargs[int_key])

        return cls(**kwargs)


def _encode_len(tokenizer: Any, text: str, max_length: int) -> int:
    try:
        ids = tokenizer.encode(text, add_special_tokens=True)
    except TypeError:
        ids = tokenizer.encode(text)
    return min(len(ids), max_length)


def split_into_token_budget_microbatches(
    examples: list[DecisionExample],
    tokenizer: Any,
    max_state_length: int,
    max_option_length: int,
    max_tokens_per_microbatch: int,
) -> list[list[DecisionExample]]:
    """Greedily pack examples into microbatches within a padded token budget.

    Token cost accounts for states plus deduplicated unique option texts in the
    microbatch. A single oversized example always forms a 1-element microbatch.
    """
    if not examples:
        return []
    if max_tokens_per_microbatch <= 0:
        raise ValueError(
            f"max_tokens_per_microbatch must be positive, got {max_tokens_per_microbatch}."
        )

    precomputed: list[tuple[DecisionExample, int, dict[str, int]]] = []
    for ex in examples:
        state_len = _encode_len(tokenizer, canonicalize_state(ex.state), max_state_length)
        opt_lens: dict[str, int] = {}
        for q in ex.questions:
            for text in q.option_texts:
                ckey = option_cache_key(text)
                if ckey not in opt_lens:
                    opt_lens[ckey] = _encode_len(tokenizer, text, max_option_length)
        precomputed.append((ex, state_len, opt_lens))

    microbatches: list[list[DecisionExample]] = []
    cur_examples: list[DecisionExample] = []
    cur_max_state = 0
    cur_opt_lens: dict[str, int] = {}
    cur_max_opt = 0

    for ex, state_len, opt_lens in precomputed:
        cand_max_state = max(cur_max_state, state_len)
        cand_opt_count = len(cur_opt_lens)
        cand_max_opt = cur_max_opt
        for ckey, olen in opt_lens.items():
            if ckey not in cur_opt_lens:
                cand_opt_count += 1
                cand_max_opt = max(cand_max_opt, olen)

        cand_tokens = (len(cur_examples) + 1) * cand_max_state + cand_opt_count * cand_max_opt
        if cur_examples and cand_tokens > max_tokens_per_microbatch:
            microbatches.append(cur_examples)
            cur_examples = [ex]
            cur_max_state = state_len
            cur_opt_lens = dict(opt_lens)
            cur_max_opt = max(opt_lens.values()) if opt_lens else 0
        else:
            cur_examples.append(ex)
            cur_max_state = cand_max_state
            cur_opt_lens.update(opt_lens)
            cur_max_opt = cand_max_opt

    if cur_examples:
        microbatches.append(cur_examples)

    return microbatches


def _fsync_file(path: Path) -> None:
    with path.open("rb") as f:
        os.fsync(f.fileno())


def _fsync_dir(path: Path) -> None:
    try:
        dir_fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _cleanup_stale_tmp_dirs(output_dir: Path) -> None:
    if not output_dir.exists():
        return
    # Recover any orphaned .bak checkpoint whose target directory is missing.
    for entry in sorted(output_dir.iterdir()):
        if entry.is_dir() and entry.name.endswith(".bak"):
            target = output_dir / entry.name[: -len(".bak")]
            if not target.exists():
                os.replace(entry, target)
    for entry in sorted(output_dir.iterdir()):
        if entry.is_dir() and (entry.name.endswith(".tmp") or entry.name.endswith(".bak")):
            shutil.rmtree(entry, ignore_errors=True)


def _capture_rng_state(sampler: Any = None) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    sampler_rng = getattr(sampler, "rng", None)
    if sampler_rng is not None and hasattr(sampler_rng, "getstate"):
        state["sampler_rng"] = sampler_rng.getstate()
    return state


def _restore_rng_state(state: dict[str, Any], sampler: Any = None) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch_state = state["torch"]
        if isinstance(torch_state, torch.Tensor):
            torch_state = torch_state.to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(torch_state)
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = [
            s.to(device="cpu", dtype=torch.uint8) if isinstance(s, torch.Tensor) else s
            for s in state["cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)
    sampler_rng = getattr(sampler, "rng", None)
    if "sampler_rng" in state and sampler_rng is not None and hasattr(sampler_rng, "setstate"):
        sampler_rng.setstate(state["sampler_rng"])


def save_atomic_checkpoint(
    ckpt_dir: Path,
    model: OmniDecisionForDecision,
    optimizer: Any,
    scheduler: Any,
    state: dict[str, Any],
    *,
    save_optimizer: bool = True,
    train_sampler: Any = None,
) -> None:
    """Atomically write a training checkpoint to ``ckpt_dir`` via ``<ckpt_dir>.tmp``."""
    target_dir = Path(ckpt_dir)
    parent = target_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = target_dir.with_name(f"{target_dir.name}.tmp")
    backup_dir = target_dir.with_name(f"{target_dir.name}.bak")

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        model_path = tmp_dir / "model.safetensors"
        safetensors_save_model(model, str(model_path))
        _fsync_file(model_path)

        config_path = tmp_dir / "config.json"
        model.config.to_json_file(str(config_path))
        _fsync_file(config_path)

        if save_optimizer and optimizer is not None:
            opt_path = tmp_dir / "optimizer.pt"
            torch.save(optimizer.state_dict(), opt_path)
            _fsync_file(opt_path)

        if save_optimizer and scheduler is not None:
            sched_path = tmp_dir / "scheduler.pt"
            torch.save(scheduler.state_dict(), sched_path)
            _fsync_file(sched_path)

        if save_optimizer:
            rng_path = tmp_dir / "rng_state.pt"
            torch.save(_capture_rng_state(train_sampler), rng_path)
            _fsync_file(rng_path)

        state_path = tmp_dir / "trainer_state.json"
        state_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        _fsync_file(state_path)

        _fsync_dir(tmp_dir)

        if backup_dir.exists():
            shutil.rmtree(backup_dir)

        if target_dir.exists():
            os.replace(target_dir, backup_dir)
            try:
                os.replace(tmp_dir, target_dir)
            except Exception:
                os.replace(backup_dir, target_dir)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            os.replace(tmp_dir, target_dir)

        _fsync_dir(parent)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def load_model_weights(ckpt_dir: Path, model: OmniDecisionForDecision) -> None:
    """Load only ``model.safetensors`` weights from ``ckpt_dir`` into ``model``."""
    weights_path = Path(ckpt_dir) / "model.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint weights not found: {weights_path}")
    state_dict = safetensors_load_file(str(weights_path), device="cpu")
    model.load_state_dict(state_dict, strict=True)


def load_checkpoint_if_exists(
    output_dir: Path,
    model: OmniDecisionForDecision,
    optimizer: Any,
    scheduler: Any,
    resume: str = "auto",
    *,
    train_sampler: Any = None,
) -> dict[str, Any] | None:
    """Restore training state from ``latest/`` (ignoring ``latest.tmp/``) or an explicit path."""
    mode = (resume or "").strip()
    if mode.lower() in {"", "none", "false"}:
        return None

    if mode.lower() == "auto":
        ckpt_dir = Path(output_dir) / "latest"
        if not ((ckpt_dir / "model.safetensors").exists() and (ckpt_dir / "trainer_state.json").exists()):
            return None
    else:
        ckpt_dir = Path(mode)
        if not ((ckpt_dir / "model.safetensors").exists() and (ckpt_dir / "trainer_state.json").exists()):
            raise FileNotFoundError(f"Resume checkpoint incomplete or missing: {ckpt_dir}")

    load_model_weights(ckpt_dir, model)

    opt_path = ckpt_dir / "optimizer.pt"
    if optimizer is not None and opt_path.exists():
        optimizer.load_state_dict(torch.load(opt_path, map_location="cpu", weights_only=False))

    sched_path = ckpt_dir / "scheduler.pt"
    if scheduler is not None and sched_path.exists():
        scheduler.load_state_dict(torch.load(sched_path, map_location="cpu", weights_only=False))

    rng_path = ckpt_dir / "rng_state.pt"
    if rng_path.exists():
        _restore_rng_state(
            torch.load(rng_path, map_location="cpu", weights_only=False),
            sampler=train_sampler,
        )

    return json.loads((ckpt_dir / "trainer_state.json").read_text(encoding="utf-8"))


def _is_no_decay(name: str, param: torch.Tensor) -> bool:
    lname = name.lower()
    return name.endswith(".bias") or "norm" in lname or param.ndim < 2


def build_optimizer_and_scheduler(
    model: OmniDecisionForDecision,
    cfg: TrainConfig,
) -> tuple[AdamW, LambdaLR]:
    """Build AdamW with separate encoder/head LRs and warmup + cosine decay schedule."""
    enc_decay: list[torch.Tensor] = []
    enc_no_decay: list[torch.Tensor] = []
    head_decay: list[torch.Tensor] = []
    head_no_decay: list[torch.Tensor] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_encoder = name.startswith("encoder.")
        no_decay = _is_no_decay(name, param)
        if is_encoder:
            (enc_no_decay if no_decay else enc_decay).append(param)
        else:
            (head_no_decay if no_decay else head_decay).append(param)

    param_groups: list[dict[str, Any]] = []
    if enc_decay:
        param_groups.append(
            {"params": enc_decay, "lr": cfg.lr_backbone, "weight_decay": cfg.weight_decay}
        )
    if enc_no_decay:
        param_groups.append(
            {"params": enc_no_decay, "lr": cfg.lr_backbone, "weight_decay": 0.0}
        )
    if head_decay:
        param_groups.append(
            {"params": head_decay, "lr": cfg.lr_head, "weight_decay": cfg.weight_decay}
        )
    if head_no_decay:
        param_groups.append(
            {"params": head_no_decay, "lr": cfg.lr_head, "weight_decay": 0.0}
        )

    if not param_groups:
        raise ValueError("Model has no trainable parameters.")

    optimizer = AdamW(param_groups, betas=cfg.betas, weight_decay=cfg.weight_decay)

    max_steps = max(1, int(cfg.max_steps))
    warmup_steps = round(max_steps * float(cfg.warmup_ratio))
    min_lr_ratio = float(cfg.min_lr_ratio)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(1, max_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler


def _count_active_questions(batch: dict[str, Any]) -> int:
    option_mask = batch["option_attention_mask_q"].bool()
    has_valid_opt = option_mask.any(dim=-1)
    qtype = batch["question_type_ids"]
    has_soft = batch["has_soft_targets"].bool()
    has_hard_label = batch["target_labels"] >= 0

    is_cls_type = (qtype == _BOOLEAN_ID) | (qtype == _CHOICE_ID)
    is_score = qtype == _SCORE_ID
    is_ml_type = qtype == _MULTI_LABEL_ID

    soft_cls = has_valid_opt & is_cls_type & has_soft
    hard_cls = has_valid_opt & is_cls_type & ~has_soft & has_hard_label
    ord_mask = has_valid_opt & is_score & (has_soft | has_hard_label)
    ml_mask = has_valid_opt & is_ml_type
    return int((soft_cls | hard_cls | ord_mask | ml_mask).sum().item())


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        k: v.to(device=device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def _batch_token_count(batch: dict[str, Any]) -> int:
    state_toks = int(batch["state_attention_mask"].sum().item())
    opt_toks = int(batch["option_attention_mask"].sum().item())
    return state_toks + opt_toks


def _forward_and_loss(
    model: OmniDecisionForDecision,
    batch: dict[str, Any],
    device: torch.device,
    use_bf16: bool,
) -> dict[str, torch.Tensor]:
    moved = _move_batch_to_device(batch, device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        out = model(
            state_input_ids=moved["state_input_ids"],
            state_attention_mask=moved["state_attention_mask"],
            option_input_ids=moved["option_input_ids"],
            option_attention_mask=moved["option_attention_mask"],
            question_option_indices=moved["question_option_indices"],
            option_attention_mask_q=moved["option_attention_mask_q"],
            question_state_index=moved["question_state_index"],
            question_type_ids=moved["question_type_ids"],
            ordinal_positions=moved["ordinal_positions"],
        )
    return compute_decision_loss(
        logits=out["logits"],
        option_mask=moved["option_attention_mask_q"],
        question_type_ids=moved["question_type_ids"],
        target_labels=moved["target_labels"],
        target_probs=moved["target_probs"],
        has_soft_targets=moved["has_soft_targets"],
        target_multi_label=moved["target_multi_label"],
    )


def evaluate_calibration_split(
    model: OmniDecisionForDecision,
    tokenizer: Any,
    cal_examples: list[DecisionExample],
    max_state_length: int,
    max_option_length: int,
    max_tokens_per_microbatch: int,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, Any]:
    """Evaluate raw uncalibrated loss macro-averaged across datasets on the ``cal`` split."""
    was_training = model.training
    model.eval()

    by_dataset: dict[str, list[DecisionExample]] = defaultdict(list)
    for ex in cal_examples:
        by_dataset[ex.dataset_id].append(ex)

    per_dataset_loss: dict[str, float] = {}
    with torch.no_grad():
        for ds_id in sorted(by_dataset):
            microbatches = split_into_token_budget_microbatches(
                examples=by_dataset[ds_id],
                tokenizer=tokenizer,
                max_state_length=max_state_length,
                max_option_length=max_option_length,
                max_tokens_per_microbatch=max_tokens_per_microbatch,
            )
            loss_sum = 0.0
            q_sum = 0.0
            for mb in microbatches:
                batch = collate_decision_batch(
                    examples=mb,
                    tokenizer=tokenizer,
                    max_state_length=max_state_length,
                    max_option_length=max_option_length,
                    shuffle_options=False,
                )
                loss_out = _forward_and_loss(model, batch, device=device, use_bf16=use_bf16)
                n_q = float(loss_out["num_questions"].item())
                if n_q > 0.0:
                    loss_sum += float(loss_out["loss"].item()) * n_q
                    q_sum += n_q
            if q_sum > 0.0:
                per_dataset_loss[ds_id] = loss_sum / q_sum

    if was_training:
        model.train()

    if not per_dataset_loss:
        raise ValueError("Calibration split produced zero active questions.")

    macro_loss = sum(per_dataset_loss.values()) / len(per_dataset_loss)
    return {
        "cal_loss_macro": float(macro_loss),
        "per_dataset_loss": per_dataset_loss,
    }


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _format_eta(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "?"
    total = round(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()


def _configure_gradient_checkpointing(model: OmniDecisionForDecision, enabled: bool) -> None:
    if enabled:
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable()
        elif hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
    else:
        is_ckpt = (
            getattr(model, "is_activation_checkpointing", False)
            if hasattr(model, "is_activation_checkpointing")
            else getattr(model, "is_gradient_checkpointing", False)
        )
        if is_ckpt:
            if hasattr(model, "activation_checkpointing_disable"):
                model.activation_checkpointing_disable()
            elif hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()


def run_training(
    cfg: TrainConfig,
    model: OmniDecisionForDecision,
    tokenizer: Any,
    train_sampler: Any,
    cal_examples: list[DecisionExample] | None = None,
    resume: str = "auto",
    device: str | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run token-budgeted training with live logging, cal selection, and atomic checkpoints."""
    resolved_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_bf16 = cfg.precision.lower() == "bf16"
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_stale_tmp_dirs(output_dir)

    _set_seed(cfg.seed)
    model.to(resolved_device)
    _configure_gradient_checkpointing(model, cfg.gradient_checkpointing)

    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)
    loaded_state = load_checkpoint_if_exists(
        output_dir=output_dir,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        resume=resume,
        train_sampler=train_sampler,
    )

    if loaded_state is None and cfg.init_from_checkpoint:
        load_model_weights(Path(cfg.init_from_checkpoint), model)
        model.to(resolved_device)

    start_step = int(loaded_state.get("step", 0)) if loaded_state is not None else 0
    raw_best = loaded_state.get("best_cal_loss") if loaded_state is not None else None
    best_cal_loss = float(raw_best) if raw_best is not None else float("inf")

    if smoke:
        target_steps = min(cfg.max_steps, start_step + _SMOKE_MAX_STEPS)
    else:
        target_steps = int(cfg.max_steps)

    if resolved_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_device)

    metrics_path = output_dir / "metrics.jsonl"
    shuffle_rng = random.Random(cfg.seed + start_step)
    model.train()

    step_times: list[float] = []
    last_loss = float("nan")
    last_cal_metrics: dict[str, Any] | None = None
    final_step = start_step

    for step in range(start_step + 1, target_steps + 1):
        t0 = time.perf_counter()
        examples = train_sampler.sample_batch(cfg.effective_batch_size)
        raw_microbatches = split_into_token_budget_microbatches(
            examples=examples,
            tokenizer=tokenizer,
            max_state_length=cfg.max_state_length,
            max_option_length=cfg.max_option_length,
            max_tokens_per_microbatch=cfg.max_tokens_per_microbatch,
        )

        collated_mbs: list[tuple[dict[str, Any], int]] = []
        total_step_questions = 0
        for mb in raw_microbatches:
            batch = collate_decision_batch(
                examples=mb,
                tokenizer=tokenizer,
                max_state_length=cfg.max_state_length,
                max_option_length=cfg.max_option_length,
                shuffle_options=True,
                rng=shuffle_rng,
            )
            n_q = _count_active_questions(batch)
            if n_q > 0:
                collated_mbs.append((batch, n_q))
                total_step_questions += n_q

        if total_step_questions == 0:
            raise RuntimeError(f"Step {step} sampled zero active questions.")

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_tokens = 0
        for batch, n_q in collated_mbs:
            loss_out = _forward_and_loss(
                model=model,
                batch=batch,
                device=resolved_device,
                use_bf16=use_bf16,
            )
            mb_loss = loss_out["loss"]
            if not torch.isfinite(mb_loss):
                raise RuntimeError(f"Non-finite loss detected at step {step}: {mb_loss.item()}")
            weight = float(n_q) / float(total_step_questions)
            (mb_loss * weight).backward()
            step_loss += float(mb_loss.item()) * weight
            step_tokens += _batch_token_count(batch)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad_norm detected at step {step}: {grad_norm}")

        lr_backbone = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

        dt = max(time.perf_counter() - t0, 1e-6)
        step_times.append(dt)
        avg_dt = sum(step_times) / len(step_times)
        tok_per_s = step_tokens / dt
        vram_gb = (
            torch.cuda.max_memory_allocated(resolved_device) / (1024**3)
            if resolved_device.type == "cuda"
            else 0.0
        )
        eta_sec = avg_dt * (target_steps - step)
        last_loss = step_loss
        final_step = step

        print(
            f"stage={cfg.stage} step={step}/{target_steps} loss={step_loss:.4f} "
            f"lr={lr_backbone:.2e} grad_norm={grad_norm:.3f} tok/s={tok_per_s:.0f} "
            f"vram_gb={vram_gb:.2f} eta={_format_eta(eta_sec)}",
            flush=True,
        )
        _append_jsonl(
            metrics_path,
            {
                "event": "train",
                "stage": cfg.stage,
                "step": step,
                "loss": step_loss,
                "lr": lr_backbone,
                "grad_norm": grad_norm,
                "tok_per_s": tok_per_s,
                "vram_gb": vram_gb,
                "num_microbatches": len(collated_mbs),
                "num_questions": total_step_questions,
                "step_sec": dt,
            },
        )

        should_eval = cal_examples and (step % cfg.eval_every == 0 or step == target_steps)
        if should_eval:
            last_cal_metrics = evaluate_calibration_split(
                model=model,
                tokenizer=tokenizer,
                cal_examples=cal_examples,
                max_state_length=cfg.max_state_length,
                max_option_length=cfg.max_option_length,
                max_tokens_per_microbatch=cfg.max_tokens_per_microbatch,
                device=resolved_device,
                use_bf16=use_bf16,
            )
            cal_macro = last_cal_metrics["cal_loss_macro"]
            print(
                f"stage={cfg.stage} step={step} cal_loss_macro={cal_macro:.4f} "
                f"datasets={len(last_cal_metrics['per_dataset_loss'])}",
                flush=True,
            )
            _append_jsonl(
                metrics_path,
                {
                    "event": "eval",
                    "stage": cfg.stage,
                    "step": step,
                    "cal_loss_macro": cal_macro,
                    "per_dataset_loss": last_cal_metrics["per_dataset_loss"],
                },
            )
            if cal_macro < best_cal_loss:
                best_cal_loss = cal_macro
                best_state = {
                    "stage": cfg.stage,
                    "step": step,
                    "best_cal_loss": best_cal_loss,
                    "last_loss": step_loss,
                }
                save_atomic_checkpoint(
                    output_dir / "best",
                    model,
                    None,
                    None,
                    best_state,
                    save_optimizer=False,
                    train_sampler=train_sampler,
                )

        should_save = step % cfg.save_every == 0 or step == target_steps
        if should_save:
            ckpt_state = {
                "stage": cfg.stage,
                "step": step,
                "best_cal_loss": best_cal_loss if math.isfinite(best_cal_loss) else None,
                "last_loss": step_loss,
            }
            save_atomic_checkpoint(
                output_dir / "latest",
                model,
                optimizer,
                scheduler,
                ckpt_state,
                save_optimizer=True,
                train_sampler=train_sampler,
            )

    avg_sec_per_step = (sum(step_times) / len(step_times)) if step_times else 0.0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(resolved_device) / (1024**3)
        if resolved_device.type == "cuda"
        else 0.0
    )
    projected_cu_cost = (avg_sec_per_step * float(cfg.max_steps) / 3600.0) * _REF_CU_PER_HOUR

    if smoke or final_step == target_steps:
        cu_msg = (
            f"projected_cu_cost={projected_cu_cost:.1f} "
            f"(avg_sec/step={avg_sec_per_step:.3f}, max_steps={cfg.max_steps}, "
            f"peak_vram_gb={peak_vram_gb:.2f})"
        )
        if projected_cu_cost > _CU_CEILING_WARNING:
            cu_msg += f" WARNING: exceeds {_CU_CEILING_WARNING:.0f} CU ceiling!"
        print(f"stage={cfg.stage} summary {cu_msg}", flush=True)

    return {
        "stage": cfg.stage,
        "final_step": final_step,
        "last_loss": last_loss,
        "best_cal_loss": best_cal_loss if math.isfinite(best_cal_loss) else None,
        "cal_metrics": last_cal_metrics,
        "metrics_path": str(metrics_path),
        "latest_dir": str(output_dir / "latest"),
        "best_dir": str(output_dir / "best"),
        "avg_sec_per_step": avg_sec_per_step,
        "peak_vram_gb": peak_vram_gb,
        "projected_cu_cost": projected_cu_cost,
    }


def _build_synthetic_smoke_bundle() -> tuple[OmniDecisionForDecision, Any, Any, list[DecisionExample]]:
    """Build a tiny self-contained CPU smoke bundle when ``backbone_name_or_path`` is null."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import ModernBertConfig, PreTrainedTokenizerFast

    special = ["[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]"]
    vocab = {tok: i for i, tok in enumerate(special)}
    for word in (
        "State",
        "boolean",
        "choice",
        "score",
        "multi_label",
        "Option",
        "Rubric",
        "Label",
        "Q",
        "true",
        "false",
        "yes",
        "no",
        "billing",
        "technical",
        "refund",
        "error",
        "low",
        "medium",
        "high",
    ):
        vocab.setdefault(word, len(vocab))
    idx = 0
    while len(vocab) < 256:
        vocab.setdefault(f"tok_{idx}", len(vocab))
        idx += 1

    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        unk_token="[UNK]",
        mask_token="[MASK]",
    )

    bb_kwargs: dict[str, Any] = {
        "vocab_size": 256,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 128,
        "max_position_embeddings": 256,
        "pad_token_id": 0,
        "cls_token_id": 1,
        "sep_token_id": 2,
        "unk_token_id": 3,
        "mask_token_id": 4,
    }
    if "reference_compile" in ModernBertConfig().to_dict():
        bb_kwargs["reference_compile"] = False
    model_cfg = OmniDecisionConfig(
        backbone_name_or_path=None,
        backbone_config=ModernBertConfig(**bb_kwargs).to_dict(),
        head_num_layers=2,
        head_num_heads=4,
        head_ffn_dim=128,
        head_dropout=0.0,
        max_state_length=64,
        max_option_length=32,
    )
    model = OmniDecisionForDecision(model_cfg)

    b_keys, b_texts = format_option_texts("boolean", "refund?", {"false": "no", "true": "yes"})
    c_keys, c_texts = format_option_texts(
        "choice", "route?", {"billing": "refund", "technical": "error"}
    )
    examples = [
        DecisionExample(
            example_id=f"smoke_{i}",
            dataset_id="smoke_ds",
            state="refund error billing technical",
            questions=[
                QuestionSpec(
                    key="is_refund",
                    qtype="boolean",
                    requested_type="boolean",
                    instructions="refund?",
                    option_keys=b_keys,
                    option_texts=b_texts,
                    ordinal_positions=[0.0, 0.0],
                    target_label=i % 2,
                ),
                QuestionSpec(
                    key="route",
                    qtype="choice",
                    requested_type="choice",
                    instructions="route?",
                    option_keys=c_keys,
                    option_texts=c_texts,
                    ordinal_positions=[0.0, 0.0],
                    target_label=i % 2,
                ),
            ],
        )
        for i in range(8)
    ]

    class _CyclicSampler:
        def __init__(self, items: list[DecisionExample]) -> None:
            self._items = items
            self._idx = 0

        def sample_batch(self, batch_size: int) -> list[DecisionExample]:
            batch = [self._items[(self._idx + j) % len(self._items)] for j in range(batch_size)]
            self._idx += batch_size
            return batch

    return model, tokenizer, _CyclicSampler(examples), examples[:4]


def _load_hf_pools_and_cal(
    cfg: TrainConfig,
    smoke: bool = False,
) -> tuple[DatasetMixtureSampler, list[DecisionExample]]:
    from datasets import load_dataset

    registry = load_dataset_registry(cfg.datasets_config)
    weight_key = f"stage{cfg.stage}_weight"
    train_pools: dict[str, list[dict[str, Any]]] = {}
    label_names_by_ds: dict[str, list[str]] = {}
    cal_examples: list[DecisionExample] = []

    max_train_rows = 64 if smoke else None
    max_cal_rows = 8 if smoke else 200
    rng = random.Random(cfg.seed)

    for ds_id, ds_cfg in registry["datasets"].items():
        if not ds_cfg.get("enabled", True) or ds_cfg.get("eval_only", False):
            continue
        if float(ds_cfg.get(weight_key, 0.0)) <= 0.0:
            continue

        repo_id = ds_cfg["repo_id"]
        sub_configs = ds_cfg.get("configs") or [ds_cfg.get("config", "default")]
        splits_map = ds_cfg["splits"]
        hash_cfg = ds_cfg.get("hash_split") or {}
        hash_splits = set(hash_cfg.get("splits", []))
        hash_scheme = hash_cfg.get("scheme")
        hash_id_col = hash_cfg.get("id_column")

        rows_train: list[dict[str, Any]] = []
        rows_cal: list[dict[str, Any]] = []

        for sub_cfg in sub_configs:
            train_split = splits_map["train"]
            ds_train = load_dataset(repo_id, sub_cfg, split=train_split)
            lnames = _extract_feature_label_names(getattr(ds_train, "features", None), ds_id)
            if lnames is not None:
                label_names_by_ds[ds_id] = lnames

            for idx, row in enumerate(ds_train):
                if train_split == splits_map.get("cal") and "train" in hash_splits and hash_scheme:
                    rid = row.get(hash_id_col) if hash_id_col else idx
                    if assign_hash_split(ds_id, rid if rid is not None else idx, hash_scheme) != "train":
                        continue
                row_copy = dict(row)
                row_copy.setdefault("_subset", sub_cfg)
                rows_train.append(row_copy)
                if max_train_rows is not None and len(rows_train) >= max_train_rows:
                    break

            cal_split = splits_map.get("cal")
            if cal_split:
                per_cfg_cal_limit = max(1, max_cal_rows // len(sub_configs))
                ds_cal = load_dataset(repo_id, sub_cfg, split=cal_split)
                added_cal = 0
                for idx, row in enumerate(ds_cal):
                    if added_cal >= per_cfg_cal_limit:
                        break
                    if "cal" in hash_splits and hash_scheme:
                        rid = row.get(hash_id_col) if hash_id_col else idx
                        if (
                            assign_hash_split(
                                ds_id, rid if rid is not None else idx, hash_scheme
                            )
                            != "cal"
                        ):
                            continue
                    row_copy = dict(row)
                    row_copy.setdefault("_subset", sub_cfg)
                    rows_cal.append(row_copy)
                    added_cal += 1

        if rows_train:
            train_pools[ds_id] = rows_train

        adapter = ADAPTER_REGISTRY[ds_id]
        for idx, row in enumerate(rows_cal):
            meta: dict[str, Any] = {
                "row_idx": idx,
                "max_train_options": cfg.max_train_options,
                "stage": cfg.stage,
            }
            if "_subset" in row:
                meta["subset"] = row["_subset"]
            if ds_id in label_names_by_ds:
                meta["label_names"] = label_names_by_ds[ds_id]
            ex = adapter(row, "cal", rng, meta)
            if ex is not None:
                cal_examples.append(ex)

    sampler = DatasetMixtureSampler(
        registry=registry,
        pools=train_pools,
        stage=cfg.stage,
        max_train_options=cfg.max_train_options,
        seed=cfg.seed,
        label_names_by_dataset=label_names_by_ds,
    )
    return sampler, cal_examples


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``omni-decision-train``."""
    parser = argparse.ArgumentParser(
        prog="omni-decision-train",
        description="Train OmniDecision with token-budgeted bf16 microbatches and atomic checkpoints.",
    )
    parser.add_argument("--config", required=True, help="Path to stage YAML config.")
    parser.add_argument("--resume", default="auto", help="Resume mode: auto, none, or ckpt path.")
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps.")
    parser.add_argument(
        "--init-from",
        default=None,
        help="Override init_from_checkpoint (loads model weights only).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a 5-step smoke gate and log projected CU cost.",
    )
    args = parser.parse_args(argv)

    cfg = TrainConfig.from_yaml(args.config)
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.init_from is not None:
        cfg.init_from_checkpoint = args.init_from

    if cfg.backbone_name_or_path is None:
        model, tokenizer, train_sampler, cal_examples = _build_synthetic_smoke_bundle()
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name_or_path)
        model_cfg = OmniDecisionConfig(
            backbone_name_or_path=cfg.backbone_name_or_path,
            head_dropout=cfg.head_dropout,
            max_state_length=cfg.max_state_length,
            max_option_length=cfg.max_option_length,
        )
        model = OmniDecisionForDecision.from_pretrained_backbone(
            cfg.backbone_name_or_path,
            config=model_cfg,
        )
        train_sampler, cal_examples = _load_hf_pools_and_cal(cfg, smoke=args.smoke)

    run_training(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        train_sampler=train_sampler,
        cal_examples=cal_examples,
        resume=args.resume,
        smoke=args.smoke,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
