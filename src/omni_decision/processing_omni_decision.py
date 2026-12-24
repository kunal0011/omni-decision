"""Unified request processing, option-first templates, and deduplicated collation."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any

import torch

from .configuration_omni_decision import QUESTION_TYPE_TO_ID

DEFAULT_BOOLEAN_CRITERIA: dict[str, str] = {
    "false": "No / proposition is false.",
    "true": "Yes / proposition is true.",
}

_CANONICAL_TYPES: frozenset[str] = frozenset({"boolean", "choice", "score", "multi_label"})
_TYPE_ALIASES: dict[str, str] = {
    "noul": "boolean",
    "routing": "choice",
}
_UNORDERED_TYPES: frozenset[str] = frozenset({"choice", "multi_label"})
_QUESTION_SEPARATOR = " | Q: "


def canonicalize_state(state: str | dict[str, Any] | list[Any]) -> str:
    """Serialize ``state`` deterministically and prefix with ``State:\\n``."""
    if isinstance(state, str):
        body = state.strip()
    elif isinstance(state, (dict, list)):
        body = json.dumps(state, sort_keys=True, ensure_ascii=False, separators=(", ", ": "))
    else:
        raise TypeError(f"Unsupported state type: {type(state).__name__}")
    return f"State:\n{body}"


def normalize_question_type(qtype: str) -> str:
    """Normalize type aliases (``noul`` -> ``boolean``, ``routing`` -> ``choice``)."""
    raw = qtype.strip().lower()
    normalized = _TYPE_ALIASES.get(raw, raw)
    if normalized not in _CANONICAL_TYPES:
        raise ValueError(
            f"Unsupported question type {qtype!r}; expected one of "
            f"{sorted(_CANONICAL_TYPES | set(_TYPE_ALIASES))}."
        )
    return normalized


def format_option_texts(
    qtype: str,
    instructions: str,
    criteria: dict[str, str] | list[str] | None,
) -> tuple[list[str], list[str]]:
    """Format canonical option keys and option-first texts per Spec §4.4."""
    norm_type = normalize_question_type(qtype)
    inst = instructions.strip()

    if norm_type == "boolean":
        if criteria is None:
            false_desc = DEFAULT_BOOLEAN_CRITERIA["false"]
            true_desc = DEFAULT_BOOLEAN_CRITERIA["true"]
        elif isinstance(criteria, dict):
            false_desc = str(criteria.get("false", DEFAULT_BOOLEAN_CRITERIA["false"])).strip()
            true_desc = str(criteria.get("true", DEFAULT_BOOLEAN_CRITERIA["true"])).strip()
        elif isinstance(criteria, list):
            if len(criteria) != 2:
                raise ValueError(
                    f"Boolean list criteria must have exactly 2 items, got {len(criteria)}."
                )
            false_desc = str(criteria[0]).strip()
            true_desc = str(criteria[1]).strip()
        else:
            raise TypeError(f"Unsupported criteria type for boolean: {type(criteria).__name__}")
        keys = ["false", "true"]
        texts = [
            f"boolean | Option: false — {false_desc} | Q: {inst}",
            f"boolean | Option: true — {true_desc} | Q: {inst}",
        ]
        return keys, texts

    if not criteria:
        raise ValueError(f"Non-empty criteria required for question type {norm_type!r}.")

    if norm_type == "score":
        if isinstance(criteria, list):
            keys = [str(k) for k in range(len(criteria))]
            descs = [str(item).strip() for item in criteria]
        elif isinstance(criteria, dict):
            keys = [str(k) for k in criteria]
            descs = [str(v).strip() for v in criteria.values()]
        else:
            raise TypeError(f"Unsupported criteria type for score: {type(criteria).__name__}")
        denom = len(keys) - 1
        texts = [
            f"score {k}/{denom} | Rubric: {desc} | Q: {inst}" for k, desc in enumerate(descs)
        ]
        return keys, texts

    if isinstance(criteria, dict):
        pairs = [(str(k), str(v).strip()) for k, v in criteria.items()]
    elif isinstance(criteria, list):
        pairs = [(str(item), str(item).strip()) for item in criteria]
    else:
        raise TypeError(f"Unsupported criteria type for {norm_type}: {type(criteria).__name__}")

    keys = [k for k, _ in pairs]
    if norm_type == "choice":
        texts = [f"choice | Option: {k} — {desc} | Q: {inst}" for k, desc in pairs]
    else:
        texts = [f"multi_label | Label: {k} — {desc} | Q: {inst}" for k, desc in pairs]
    return keys, texts


def option_cache_key(text: str) -> str:
    """Return the SHA-256 hex digest cache key for a canonical option text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokenize_option_protected(
    tokenizer: Any,
    option_texts: list[str],
    max_length: int,
    min_option_ratio: float = 0.6,
) -> dict[str, torch.Tensor]:
    """Tokenize option texts while protecting the option/rubric span before ``' | Q: '``.

    Preserves the full prefix + option/rubric span (capped only at ``max_length`` minus special
    tokens) and fills remaining token budget with the ``' | Q: {instructions}'`` tail.
    """
    if max_length <= 0:
        raise ValueError(f"max_length must be positive, got {max_length}.")
    if not (0.0 < min_option_ratio <= 1.0):
        raise ValueError(f"min_option_ratio must be in (0, 1], got {min_option_ratio}.")

    if not option_texts:
        return {
            "input_ids": torch.empty((0, 0), dtype=torch.long),
            "attention_mask": torch.empty((0, 0), dtype=torch.long),
        }

    cls_id = getattr(tokenizer, "cls_token_id", None)
    if cls_id is None:
        cls_id = getattr(tokenizer, "bos_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    if sep_id is None:
        sep_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = 0

    prefix_specials = [int(cls_id)] if cls_id is not None else []
    suffix_specials = [int(sep_id)] if sep_id is not None else []
    inner_budget = max(0, max_length - len(prefix_specials) - len(suffix_specials))

    # Reserve at least min_option_ratio of the inner budget for the option/rubric span;
    # in practice we keep up to the full inner_budget for option tokens when needed and
    # give only the remaining tokens to the instructions segment.
    _ = min_option_ratio
    sequences: list[list[int]] = []
    for text in option_texts:
        if _QUESTION_SEPARATOR in text:
            opt_part, q_part = text.rsplit(_QUESTION_SEPARATOR, 1)
            opt_ids = tokenizer.encode(opt_part, add_special_tokens=False)
            q_ids = tokenizer.encode(_QUESTION_SEPARATOR + q_part, add_special_tokens=False)
        else:
            opt_ids = tokenizer.encode(text, add_special_tokens=False)
            q_ids = []

        opt_keep = min(len(opt_ids), inner_budget)
        q_keep = min(len(q_ids), inner_budget - opt_keep)
        seq = prefix_specials + opt_ids[:opt_keep] + q_ids[:q_keep] + suffix_specials
        sequences.append(seq[:max_length])

    batch_len = max(len(seq) for seq in sequences)
    input_ids = torch.full((len(sequences), batch_len), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), batch_len), dtype=torch.long)
    for row, seq in enumerate(sequences):
        if seq:
            input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row, : len(seq)] = 1

    return {"input_ids": input_ids, "attention_mask": attention_mask}


@dataclass
class QuestionSpec:
    """Structured question specification for collation and training."""

    key: str
    qtype: str
    requested_type: str
    instructions: str
    option_keys: list[str]
    option_texts: list[str]
    ordinal_positions: list[float]
    target_label: int | None = None
    target_probs: list[float] | None = None
    target_multi_label: list[float] | None = None


@dataclass
class DecisionExample:
    """Single state paired with one or more typed decision questions."""

    example_id: str
    dataset_id: str
    state: str | dict[str, Any] | list[Any]
    questions: list[QuestionSpec]


def collate_decision_batch(
    examples: list[DecisionExample],
    tokenizer: Any,
    max_state_length: int,
    max_option_length: int,
    shuffle_options: bool = False,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Collate decision examples with per-microbatch unique-option deduplication."""
    if not examples:
        raise ValueError("Cannot collate an empty batch of DecisionExample objects.")

    shuffler: Any = rng if rng is not None else random
    state_texts = [canonicalize_state(ex.state) for ex in examples]
    state_enc = tokenizer(
        state_texts,
        truncation=True,
        max_length=max_state_length,
        padding=True,
        return_tensors="pt",
    )
    state_input_ids = state_enc["input_ids"].to(dtype=torch.long)
    state_attention_mask = state_enc["attention_mask"].to(dtype=torch.long)

    unique_option_texts: list[str] = []
    cache_key_to_idx: dict[str, int] = {}

    q_option_indices_list: list[list[int]] = []
    q_state_index_list: list[int] = []
    q_type_ids_list: list[int] = []
    q_ordinal_list: list[list[float]] = []
    q_target_labels: list[int] = []
    q_target_probs: list[list[float] | None] = []
    q_target_multi: list[list[float] | None] = []
    question_meta: list[dict[str, Any]] = []

    for state_idx, ex in enumerate(examples):
        for q in ex.questions:
            norm_type = normalize_question_type(q.qtype)
            n_opts = len(q.option_keys)
            if n_opts == 0:
                raise ValueError(f"Question {q.key!r} in example {ex.example_id!r} has no options.")
            if len(q.option_texts) != n_opts or len(q.ordinal_positions) != n_opts:
                raise ValueError(
                    f"Question {q.key!r} in example {ex.example_id!r} has mismatched "
                    "option_keys/option_texts/ordinal_positions lengths."
                )

            opt_keys = list(q.option_keys)
            opt_texts = list(q.option_texts)
            ord_pos = [float(x) for x in q.ordinal_positions]
            target_label = q.target_label
            target_probs = [float(x) for x in q.target_probs] if q.target_probs is not None else None
            target_multi = (
                [float(x) for x in q.target_multi_label]
                if q.target_multi_label is not None
                else None
            )

            if target_probs is not None and len(target_probs) != n_opts:
                raise ValueError(f"target_probs length mismatch for question {q.key!r}.")
            if target_multi is not None and len(target_multi) != n_opts:
                raise ValueError(f"target_multi_label length mismatch for question {q.key!r}.")
            if target_label is not None and not (0 <= target_label < n_opts):
                raise ValueError(f"target_label {target_label} out of range for {q.key!r}.")

            if shuffle_options and norm_type in _UNORDERED_TYPES and n_opts > 1:
                perm = list(range(n_opts))
                shuffler.shuffle(perm)
                opt_keys = [opt_keys[i] for i in perm]
                opt_texts = [opt_texts[i] for i in perm]
                ord_pos = [ord_pos[i] for i in perm]
                if target_label is not None:
                    inv = {old_i: new_i for new_i, old_i in enumerate(perm)}
                    target_label = inv[target_label]
                if target_probs is not None:
                    target_probs = [target_probs[i] for i in perm]
                if target_multi is not None:
                    target_multi = [target_multi[i] for i in perm]

            slot_indices: list[int] = []
            for text in opt_texts:
                ckey = option_cache_key(text)
                idx = cache_key_to_idx.get(ckey)
                if idx is None:
                    idx = len(unique_option_texts)
                    cache_key_to_idx[ckey] = idx
                    unique_option_texts.append(text)
                slot_indices.append(idx)

            q_option_indices_list.append(slot_indices)
            q_state_index_list.append(state_idx)
            q_type_ids_list.append(QUESTION_TYPE_TO_ID[norm_type])
            q_ordinal_list.append(ord_pos)
            q_target_labels.append(int(target_label) if target_label is not None else -100)
            q_target_probs.append(target_probs)
            q_target_multi.append(target_multi)
            question_meta.append(
                {
                    "example_id": ex.example_id,
                    "dataset_id": ex.dataset_id,
                    "question_key": q.key,
                    "qtype": norm_type,
                    "requested_type": q.requested_type,
                    "option_keys": opt_keys,
                    "option_texts": opt_texts,
                    "state_index": state_idx,
                }
            )

    q_count = len(q_option_indices_list)
    if q_count == 0:
        raise ValueError("Batch contains zero questions across all examples.")
    c_max = max(len(row) for row in q_option_indices_list)

    option_enc = tokenize_option_protected(
        tokenizer=tokenizer,
        option_texts=unique_option_texts,
        max_length=max_option_length,
    )

    question_option_indices = torch.full((q_count, c_max), -1, dtype=torch.long)
    option_attention_mask_q = torch.zeros((q_count, c_max), dtype=torch.long)
    ordinal_positions = torch.zeros((q_count, c_max), dtype=torch.float32)
    target_probs_t = torch.zeros((q_count, c_max), dtype=torch.float32)
    has_soft_targets = torch.zeros((q_count,), dtype=torch.bool)
    target_multi_t = torch.zeros((q_count, c_max), dtype=torch.float32)
    target_multi_mask = torch.zeros((q_count, c_max), dtype=torch.bool)

    for i in range(q_count):
        slots = q_option_indices_list[i]
        n_opts = len(slots)
        question_option_indices[i, :n_opts] = torch.tensor(slots, dtype=torch.long)
        option_attention_mask_q[i, :n_opts] = 1
        ordinal_positions[i, :n_opts] = torch.tensor(q_ordinal_list[i], dtype=torch.float32)
        if q_target_probs[i] is not None:
            target_probs_t[i, :n_opts] = torch.tensor(q_target_probs[i], dtype=torch.float32)
            has_soft_targets[i] = True
        if q_target_multi[i] is not None:
            target_multi_t[i, :n_opts] = torch.tensor(q_target_multi[i], dtype=torch.float32)
            target_multi_mask[i, :n_opts] = True

    return {
        "state_input_ids": state_input_ids,
        "state_attention_mask": state_attention_mask,
        "option_input_ids": option_enc["input_ids"],
        "option_attention_mask": option_enc["attention_mask"],
        "question_option_indices": question_option_indices,
        "option_attention_mask_q": option_attention_mask_q,
        "question_state_index": torch.tensor(q_state_index_list, dtype=torch.long),
        "question_type_ids": torch.tensor(q_type_ids_list, dtype=torch.long),
        "ordinal_positions": ordinal_positions,
        "target_labels": torch.tensor(q_target_labels, dtype=torch.long),
        "target_probs": target_probs_t,
        "has_soft_targets": has_soft_targets,
        "target_multi_label": target_multi_t,
        "target_multi_mask": target_multi_mask,
        "question_meta": question_meta,
    }
