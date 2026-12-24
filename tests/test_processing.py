from __future__ import annotations

import random

import pytest
import torch
from transformers import PreTrainedTokenizerFast

from omni_decision.configuration_omni_decision import QUESTION_TYPE_TO_ID
from omni_decision.modeling_omni_decision import OmniDecisionForDecision
from omni_decision.processing_omni_decision import (
    DEFAULT_BOOLEAN_CRITERIA,
    DecisionExample,
    QuestionSpec,
    canonicalize_state,
    collate_decision_batch,
    format_option_texts,
    normalize_question_type,
    option_cache_key,
    tokenize_option_protected,
)


def test_canonicalize_state_deterministic_json() -> None:
    d1 = {"z": 1, "a": {"second": True, "first": [3, 2, 1]}, "m": "hello"}
    d2 = {"m": "hello", "a": {"first": [3, 2, 1], "second": True}, "z": 1}

    s1 = canonicalize_state(d1)
    s2 = canonicalize_state(d2)

    assert s1.startswith("State:\n")
    assert s1 == s2
    assert s1.encode("utf-8") == s2.encode("utf-8")
    assert s1 == 'State:\n{"a": {"first": [3, 2, 1], "second": true}, "m": "hello", "z": 1}'

    assert canonicalize_state("  ticket body  ") == "State:\nticket body"
    assert canonicalize_state([{"b": 2, "a": 1}]) == 'State:\n[{"a": 1, "b": 2}]'


def test_format_option_texts_all_primitives_and_aliases() -> None:
    assert normalize_question_type("noul") == "boolean"
    assert normalize_question_type("boolean") == "boolean"
    assert normalize_question_type("routing") == "choice"
    assert normalize_question_type("choice") == "choice"
    assert normalize_question_type("score") == "score"
    assert normalize_question_type("multi_label") == "multi_label"
    with pytest.raises(ValueError):
        normalize_question_type("unknown_type")

    # boolean / noul with default criteria
    keys, texts = format_option_texts("noul", "Is this urgent?", None)
    assert keys == ["false", "true"]
    assert texts == [
        f"boolean | Option: false — {DEFAULT_BOOLEAN_CRITERIA['false']} | Q: Is this urgent?",
        f"boolean | Option: true — {DEFAULT_BOOLEAN_CRITERIA['true']} | Q: Is this urgent?",
    ]

    # boolean with custom criteria
    b_keys, b_texts = format_option_texts(
        "boolean", "Escalate?", {"false": "No escalation.", "true": "Needs human."}
    )
    assert b_keys == ["false", "true"]
    assert b_texts == [
        "boolean | Option: false — No escalation. | Q: Escalate?",
        "boolean | Option: true — Needs human. | Q: Escalate?",
    ]

    # routing / choice alias
    c_keys, c_texts = format_option_texts(
        "routing",
        "Which queue?",
        {"billing": "Payment issues.", "technical": "Bugs."},
    )
    assert c_keys == ["billing", "technical"]
    assert c_texts == [
        "choice | Option: billing — Payment issues. | Q: Which queue?",
        "choice | Option: technical — Bugs. | Q: Which queue?",
    ]

    # score 0..4
    rubrics = ["None", "Low", "Medium", "High", "Critical"]
    s_keys, s_texts = format_option_texts("score", "How severe?", rubrics)
    assert s_keys == ["0", "1", "2", "3", "4"]
    assert s_texts == [
        "score 0/4 | Rubric: None | Q: How severe?",
        "score 1/4 | Rubric: Low | Q: How severe?",
        "score 2/4 | Rubric: Medium | Q: How severe?",
        "score 3/4 | Rubric: High | Q: How severe?",
        "score 4/4 | Rubric: Critical | Q: How severe?",
    ]

    # multi_label
    m_keys, m_texts = format_option_texts(
        "multi_label",
        "Which tags apply?",
        {"refund": "Refund requested.", "error": "System error."},
    )
    assert m_keys == ["refund", "error"]
    assert m_texts == [
        "multi_label | Label: refund — Refund requested. | Q: Which tags apply?",
        "multi_label | Label: error — System error. | Q: Which tags apply?",
    ]


def test_long_instructions_preserve_option_and_rubric_span(
    tiny_tokenizer: PreTrainedTokenizerFast,
) -> None:
    long_instructions = " ".join(["customer ticket help error"] * 75)  # 300 words
    option_texts = [
        f"choice | Option: billing — refund charge order | Q: {long_instructions}",
        f"choice | Option: technical — error ticket help | Q: {long_instructions}",
    ]

    encoded = tokenize_option_protected(tiny_tokenizer, option_texts, max_length=32)
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    assert input_ids.shape == (2, 32)
    assert attention_mask.shape == (2, 32)
    assert input_ids.dtype == torch.long
    assert attention_mask.dtype == torch.long

    billing_id = tiny_tokenizer.convert_tokens_to_ids("billing")
    technical_id = tiny_tokenizer.convert_tokens_to_ids("technical")
    assert billing_id != tiny_tokenizer.unk_token_id
    assert technical_id != tiny_tokenizer.unk_token_id

    assert not torch.equal(input_ids[0], input_ids[1])
    assert billing_id in input_ids[0].tolist()
    assert technical_id in input_ids[1].tolist()

    # Also verify option-span priority when the option/rubric span itself fills >60% of budget
    long_rubric_a = "billing " + " ".join(["refund charge"] * 10)  # 21 tokens
    long_rubric_b = "technical " + " ".join(["error ticket"] * 10)  # 21 tokens
    score_texts = [
        f"score 0/4 | Rubric: {long_rubric_a} | Q: {long_instructions}",
        f"score 4/4 | Rubric: {long_rubric_b} | Q: {long_instructions}",
    ]
    score_enc = tokenize_option_protected(
        tiny_tokenizer, score_texts, max_length=32, min_option_ratio=0.6
    )
    assert score_enc["input_ids"].shape == (2, 32)
    assert not torch.equal(score_enc["input_ids"][0], score_enc["input_ids"][1])
    assert billing_id in score_enc["input_ids"][0].tolist()
    assert technical_id in score_enc["input_ids"][1].tolist()


def test_option_cache_key_is_sha256_hex() -> None:
    text = "boolean | Option: true — yes | Q: test"
    key = option_cache_key(text)
    assert len(key) == 64
    assert all(ch in "0123456789abcdef" for ch in key)
    assert key == option_cache_key(text)
    assert key != option_cache_key(text + " ")


def test_collate_deduplicates_options_and_shuffles_only_unordered(
    tiny_tokenizer: PreTrainedTokenizerFast,
    tiny_model: OmniDecisionForDecision,
) -> None:
    bool_keys, bool_texts = format_option_texts("boolean", "urgent", None)
    choice_keys, choice_texts = format_option_texts(
        "routing",
        "ticket queue",
        {"billing": "refund charge", "technical": "error help", "general": "hello world"},
    )
    score_keys, score_texts = format_option_texts(
        "score",
        "ticket severity",
        ["low", "medium", "high", "urgent", "error"],
    )
    ml_keys, ml_texts = format_option_texts(
        "multi_label",
        "ticket tags",
        {"billing": "refund", "technical": "error", "general": "help"},
    )

    ex1 = DecisionExample(
        example_id="e1",
        dataset_id="d1",
        state={"ticket": "refund error"},
        questions=[
            QuestionSpec(
                key="is_urgent_1",
                qtype="boolean",
                requested_type="noul",
                instructions="urgent",
                option_keys=bool_keys,
                option_texts=bool_texts,
                ordinal_positions=[0.0, 0.0],
                target_label=1,
                target_probs=[0.2, 0.8],
            ),
            QuestionSpec(
                key="queue_1",
                qtype="choice",
                requested_type="routing",
                instructions="ticket queue",
                option_keys=choice_keys,
                option_texts=choice_texts,
                ordinal_positions=[0.0, 0.0, 0.0],
                target_label=0,
                target_probs=[0.7, 0.2, 0.1],
            ),
            QuestionSpec(
                key="severity",
                qtype="score",
                requested_type="score",
                instructions="ticket severity",
                option_keys=score_keys,
                option_texts=score_texts,
                ordinal_positions=[0.0, 0.25, 0.5, 0.75, 1.0],
                target_label=3,
            ),
        ],
    )
    ex2 = DecisionExample(
        example_id="e2",
        dataset_id="d1",
        state="customer charge refund",
        questions=[
            # Shares exact option texts with ex1's boolean question -> deduplicated!
            QuestionSpec(
                key="is_urgent_2",
                qtype="boolean",
                requested_type="boolean",
                instructions="urgent",
                option_keys=bool_keys,
                option_texts=bool_texts,
                ordinal_positions=[0.0, 0.0],
                target_label=0,
            ),
            QuestionSpec(
                key="tags",
                qtype="multi_label",
                requested_type="multi_label",
                instructions="ticket tags",
                option_keys=ml_keys,
                option_texts=ml_texts,
                ordinal_positions=[0.0, 0.0, 0.0],
                target_multi_label=[1.0, 0.0, 1.0],
            ),
        ],
    )

    total_option_slots = sum(len(q.option_texts) for ex in (ex1, ex2) for q in ex.questions)

    # First check unshuffled deduplication and shapes
    batch_plain = collate_decision_batch(
        [ex1, ex2],
        tiny_tokenizer,
        max_state_length=64,
        max_option_length=32,
        shuffle_options=False,
    )
    assert batch_plain["option_input_ids"].shape[0] < total_option_slots
    assert batch_plain["option_input_ids"].shape[0] == total_option_slots - 2
    assert batch_plain["state_input_ids"].shape[0] == 2
    assert batch_plain["question_state_index"].tolist() == [0, 0, 0, 1, 1]
    assert batch_plain["question_type_ids"].tolist() == [
        QUESTION_TYPE_TO_ID["boolean"],
        QUESTION_TYPE_TO_ID["choice"],
        QUESTION_TYPE_TO_ID["score"],
        QUESTION_TYPE_TO_ID["boolean"],
        QUESTION_TYPE_TO_ID["multi_label"],
    ]
    assert torch.allclose(
        batch_plain["ordinal_positions"][2],
        torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]),
    )
    assert batch_plain["has_soft_targets"].tolist() == [True, True, False, False, False]
    assert batch_plain["target_labels"].tolist() == [1, 0, 3, 0, -100]
    assert batch_plain["target_multi_mask"][4, :3].all()
    assert not batch_plain["target_multi_mask"][4, 3:].any()
    assert not batch_plain["target_multi_mask"][:4].any()

    # Verify compatibility with OmniDecisionForDecision.forward
    with torch.no_grad():
        out = tiny_model(
            state_input_ids=batch_plain["state_input_ids"],
            state_attention_mask=batch_plain["state_attention_mask"],
            option_input_ids=batch_plain["option_input_ids"],
            option_attention_mask=batch_plain["option_attention_mask"],
            question_option_indices=batch_plain["question_option_indices"],
            option_attention_mask_q=batch_plain["option_attention_mask_q"],
            question_state_index=batch_plain["question_state_index"],
            question_type_ids=batch_plain["question_type_ids"],
            ordinal_positions=batch_plain["ordinal_positions"],
        )
    assert out["logits"].shape == (5, 5)

    # Check shuffling: run seeds until both choice and multi_label change order
    saw_choice_shuffled = False
    saw_ml_shuffled = False
    for seed in range(20):
        batch_shuf = collate_decision_batch(
            [ex1, ex2],
            tiny_tokenizer,
            max_state_length=64,
            max_option_length=32,
            shuffle_options=True,
            rng=random.Random(seed),
        )
        meta = batch_shuf["question_meta"]
        # boolean and score must ALWAYS remain in canonical order
        assert meta[0]["option_keys"] == ["false", "true"]
        assert meta[3]["option_keys"] == ["false", "true"]
        assert meta[2]["option_keys"] == ["0", "1", "2", "3", "4"]
        assert torch.allclose(
            batch_shuf["ordinal_positions"][2],
            torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]),
        )

        # choice remapping consistency
        c_order = meta[1]["option_keys"]
        if c_order != choice_keys:
            saw_choice_shuffled = True
        new_label = int(batch_shuf["target_labels"][1].item())
        assert c_order[new_label] == "billing"
        expected_probs = {"billing": 0.7, "technical": 0.2, "general": 0.1}
        for i, key in enumerate(c_order):
            assert pytest.approx(expected_probs[key]) == float(
                batch_shuf["target_probs"][1, i].item()
            )

        # multi_label remapping consistency
        ml_order = meta[4]["option_keys"]
        if ml_order != ml_keys:
            saw_ml_shuffled = True
        expected_ml = {"billing": 1.0, "technical": 0.0, "general": 1.0}
        for i, key in enumerate(ml_order):
            assert pytest.approx(expected_ml[key]) == float(
                batch_shuf["target_multi_label"][4, i].item()
            )

    assert saw_choice_shuffled
    assert saw_ml_shuffled
