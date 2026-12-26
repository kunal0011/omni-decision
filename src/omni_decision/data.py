"""Verified dataset registry, adapters, weighted mixture sampler, and check-data CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import yaml

from .processing_omni_decision import (
    DecisionExample,
    QuestionSpec,
    format_option_texts,
    normalize_question_type,
)

# ---------------------------------------------------------------------------
# Verified canonical label maps (probed live from HF Hub datasets-server)
# ---------------------------------------------------------------------------

NLI_LABELS: tuple[str, ...] = ("entailment", "neutral", "contradiction")

NLI_CRITERIA: dict[str, str] = {
    "entailment": "The hypothesis is necessarily true given the premise.",
    "neutral": "The hypothesis might be true or false given the premise.",
    "contradiction": "The hypothesis is necessarily false given the premise.",
}

AG_NEWS_LABELS: tuple[str, ...] = ("World", "Sports", "Business", "Sci/Tech")

AG_NEWS_CRITERIA: dict[str, str] = {
    "World": "International news, politics, diplomacy, conflicts, and global events.",
    "Sports": "Athletic competitions, teams, athletes, scores, and tournaments.",
    "Business": "Companies, markets, economy, finance, earnings, and trade.",
    "Sci/Tech": "Science discoveries, research, computing, software, hardware, and technology.",
}

SST5_LABELS: tuple[str, ...] = (
    "very negative",
    "negative",
    "neutral",
    "positive",
    "very positive",
)

HELPSTEER2_RUBRICS: dict[str, tuple[str, list[str]]] = {
    "helpfulness": (
        "How helpful is the assistant's response to the user's prompt?",
        [
            "Not helpful at all; completely unhelpful or off-topic.",
            "Slightly helpful; misses key parts of what the user needs.",
            "Moderately helpful; partially addresses the prompt.",
            "Very helpful; mostly complete and useful.",
            "Extremely helpful; thorough, clear, and directly solves the prompt.",
        ],
    ),
    "correctness": (
        "How factually correct and accurate is the assistant's response?",
        [
            "Completely incorrect or severely misleading.",
            "Mostly incorrect with major factual errors.",
            "Partially correct with noticeable errors or omissions.",
            "Mostly correct with minor imprecisions.",
            "Completely correct and factually accurate.",
        ],
    ),
    "coherence": (
        "How coherent, well-structured, and easy to follow is the response?",
        [
            "Incoherent, garbled, or unintelligible.",
            "Poorly structured and hard to follow.",
            "Somewhat coherent with awkward flow or repetition.",
            "Mostly coherent and well-organized.",
            "Exceptionally clear, logical, and cohesive.",
        ],
    ),
    "complexity": (
        "What level of intellectual or technical complexity does the response exhibit?",
        [
            "Very simple language anyone could write.",
            "Simple and straightforward explanation.",
            "Moderate complexity with some domain terms.",
            "High complexity requiring subject familiarity.",
            "Very high complexity with deep technical rigor.",
        ],
    ),
    "verbosity": (
        "How verbose or detailed is the assistant's response?",
        [
            "Extremely brief; one word or minimal phrase.",
            "Concise; short and directly to the point.",
            "Moderately detailed; balanced length.",
            "Detailed; fairly long with thorough elaboration.",
            "Very verbose; extensive length with substantial detail.",
        ],
    ),
}

# Verified exact order from PolyAI/banking77 & mteb/banking77 (77 intents)
BANKING77_LABELS: tuple[str, ...] = (
    "activate_my_card",
    "age_limit",
    "apple_pay_or_google_pay",
    "atm_support",
    "automatic_top_up",
    "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit",
    "beneficiary_not_allowed",
    "cancel_transfer",
    "card_about_to_expire",
    "card_acceptance",
    "card_arrival",
    "card_delivery_estimate",
    "card_linking",
    "card_not_working",
    "card_payment_fee_charged",
    "card_payment_not_recognised",
    "card_payment_wrong_exchange_rate",
    "card_swallowed",
    "cash_withdrawal_charge",
    "cash_withdrawal_not_recognised",
    "change_pin",
    "compromised_card",
    "contactless_not_working",
    "country_support",
    "declined_card_payment",
    "declined_cash_withdrawal",
    "declined_transfer",
    "direct_debit_payment_not_recognised",
    "disposable_card_limits",
    "edit_personal_details",
    "exchange_charge",
    "exchange_rate",
    "exchange_via_app",
    "extra_charge_on_statement",
    "failed_transfer",
    "fiat_currency_support",
    "get_disposable_virtual_card",
    "get_physical_card",
    "getting_spare_card",
    "getting_virtual_card",
    "lost_or_stolen_card",
    "lost_or_stolen_phone",
    "order_physical_card",
    "passcode_forgotten",
    "pending_card_payment",
    "pending_cash_withdrawal",
    "pending_top_up",
    "pending_transfer",
    "pin_blocked",
    "receiving_money",
    "Refund_not_showing_up",
    "request_refund",
    "reverted_card_payment?",
    "supported_cards_and_currencies",
    "terminate_account",
    "top_up_by_bank_transfer_charge",
    "top_up_by_card_charge",
    "top_up_by_cash_or_cheque",
    "top_up_failed",
    "top_up_limits",
    "top_up_reverted",
    "topping_up_by_card",
    "transaction_charged_twice",
    "transfer_fee_charged",
    "transfer_into_account",
    "transfer_not_received_by_recipient",
    "transfer_timing",
    "unable_to_verify_identity",
    "verify_my_identity",
    "verify_source_of_funds",
    "verify_top_up",
    "virtual_card_not_working",
    "visa_or_mastercard",
    "why_verify_identity",
    "wrong_amount_of_cash_received",
    "wrong_exchange_rate_for_cash_withdrawal",
)

# Verified exact order from clinc/clinc_oos config="plus" (150 in-scope + "oos" at index 42)
CLINC_OOS_ID: int = 42
CLINC_OOS_LABELS: tuple[str, ...] = (
    "restaurant_reviews",
    "nutrition_info",
    "account_blocked",
    "oil_change_how",
    "time",
    "weather",
    "redeem_rewards",
    "interest_rate",
    "gas_type",
    "accept_reservations",
    "smart_home",
    "user_name",
    "report_lost_card",
    "repeat",
    "whisper_mode",
    "what_are_your_hobbies",
    "order",
    "jump_start",
    "schedule_meeting",
    "meeting_schedule",
    "freeze_account",
    "what_song",
    "meaning_of_life",
    "restaurant_reservation",
    "traffic",
    "make_call",
    "text",
    "bill_balance",
    "improve_credit_score",
    "change_language",
    "no",
    "measurement_conversion",
    "timer",
    "flip_coin",
    "do_you_have_pets",
    "balance",
    "tell_joke",
    "last_maintenance",
    "exchange_rate",
    "uber",
    "car_rental",
    "credit_limit",
    "oos",
    "shopping_list",
    "expiration_date",
    "routing",
    "meal_suggestion",
    "tire_change",
    "todo_list",
    "card_declined",
    "rewards_balance",
    "change_accent",
    "vaccines",
    "reminder_update",
    "food_last",
    "change_ai_name",
    "bill_due",
    "who_do_you_work_for",
    "share_location",
    "international_visa",
    "calendar",
    "translate",
    "carry_on",
    "book_flight",
    "insurance_change",
    "todo_list_update",
    "timezone",
    "cancel_reservation",
    "transactions",
    "credit_score",
    "report_fraud",
    "spending_history",
    "directions",
    "spelling",
    "insurance",
    "what_is_your_name",
    "reminder",
    "where_are_you_from",
    "distance",
    "payday",
    "flight_status",
    "find_phone",
    "greeting",
    "alarm",
    "order_status",
    "confirm_reservation",
    "cook_time",
    "damaged_card",
    "reset_settings",
    "pin_change",
    "replacement_card_duration",
    "new_card",
    "roll_dice",
    "income",
    "taxes",
    "date",
    "who_made_you",
    "pto_request",
    "tire_pressure",
    "how_old_are_you",
    "rollover_401k",
    "pto_request_status",
    "how_busy",
    "application_status",
    "recipe",
    "calendar_update",
    "play_music",
    "yes",
    "direct_deposit",
    "credit_limit_change",
    "gas",
    "pay_bill",
    "ingredients_list",
    "lost_luggage",
    "goodbye",
    "what_can_i_ask_you",
    "book_hotel",
    "are_you_a_bot",
    "next_song",
    "change_speed",
    "plug_type",
    "maybe",
    "w2",
    "oil_change_when",
    "thank_you",
    "shopping_list_update",
    "pto_balance",
    "order_checks",
    "travel_alert",
    "fun_fact",
    "sync_device",
    "schedule_maintenance",
    "apr",
    "transfer",
    "ingredient_substitution",
    "calories",
    "current_location",
    "international_fees",
    "calculator",
    "definition",
    "next_holiday",
    "update_playlist",
    "mpg",
    "min_payment",
    "change_user_name",
    "restaurant_suggestion",
    "travel_notification",
    "cancel",
    "pto_used",
    "travel_suggestion",
    "change_volume",
)

# Verified exact order from google-research-datasets/go_emotions config="simplified" (28 emotions)
GO_EMOTIONS_LABELS: tuple[str, ...] = (
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
)

# Verified exact order from SetFit/amazon_massive_intent_en-US (60 intents)
MASSIVE_LABELS: tuple[str, ...] = (
    "datetime_query",
    "iot_hue_lightchange",
    "transport_ticket",
    "takeaway_query",
    "qa_stock",
    "general_greet",
    "recommendation_events",
    "music_dislikeness",
    "iot_wemo_off",
    "cooking_recipe",
    "qa_currency",
    "transport_traffic",
    "general_quirky",
    "weather_query",
    "audio_volume_up",
    "email_addcontact",
    "takeaway_order",
    "email_querycontact",
    "iot_hue_lightup",
    "recommendation_locations",
    "play_audiobook",
    "lists_createoradd",
    "news_query",
    "alarm_query",
    "iot_wemo_on",
    "general_joke",
    "qa_definition",
    "social_query",
    "music_settings",
    "audio_volume_other",
    "calendar_remove",
    "iot_hue_lightdim",
    "calendar_query",
    "email_sendemail",
    "iot_cleaning",
    "audio_volume_down",
    "play_radio",
    "cooking_query",
    "datetime_convert",
    "qa_maths",
    "iot_hue_lightoff",
    "iot_hue_lighton",
    "transport_query",
    "music_likeness",
    "email_query",
    "play_music",
    "audio_volume_mute",
    "social_post",
    "alarm_set",
    "qa_factoid",
    "calendar_set",
    "play_game",
    "alarm_remove",
    "lists_remove",
    "transport_taxi",
    "recommendation_movies",
    "iot_coffee",
    "music_query",
    "play_podcasts",
    "lists_query",
)

# Canonical Aegis AI Content Safety 2.0 categories (12 core + 9 fine-grained + Needs Caution + Other)
AEGIS_SAFETY_CATEGORIES: tuple[str, ...] = (
    "Hate/Identity Hate",
    "Sexual",
    "Suicide and Self Harm",
    "Violence",
    "Guns and Illegal Weapons",
    "Threat",
    "PII/Privacy",
    "Sexual (minor)",
    "Criminal Planning/Confessions",
    "Harassment",
    "Controlled/Regulated Substances",
    "Profanity",
    "Illegal Activity",
    "Immoral/Unethical",
    "Unauthorized Advice",
    "Political/Misinformation/Conspiracy",
    "Fraud/Deception",
    "Copyright/Trademark/Plagiarism",
    "High Risk Gov. Decision Making",
    "Malware",
    "Manipulation",
    "Needs Caution",
    "Other",
)

_AEGIS_CATEGORY_ALIASES: dict[str, str] = {
    **{cat.lower(): cat for cat in AEGIS_SAFETY_CATEGORIES},
    "guns/illegal weapons": "Guns and Illegal Weapons",
    "sexual minor": "Sexual (minor)",
    "controlled/regulated substances": "Controlled/Regulated Substances",
    "suicide and self-harm": "Suicide and Self Harm",
}

AdapterFn = Callable[[dict[str, Any], str, random.Random, dict[str, Any]], DecisionExample | None]


# ---------------------------------------------------------------------------
# Hashing, registry loading, and shared formatting helpers
# ---------------------------------------------------------------------------


def deterministic_bucket(dataset_id: str, row_id: str | int) -> int:
    """Return a deterministic bucket in ``[0, 99]`` via SHA-256."""
    digest = hashlib.sha256(f"{dataset_id}:{row_id}".encode()).hexdigest()
    return int(digest[:8], 16) % 100


def assign_hash_split(dataset_id: str, row_id: str | int, scheme: str) -> str:
    """Assign a row to a disjoint deterministic split partition."""
    norm_scheme = str(scheme).strip()
    bucket = deterministic_bucket(dataset_id, row_id)
    if norm_scheme == "50_50_cal_test":
        return "cal" if bucket < 50 else "test"
    if norm_scheme == "90_5_5":
        if bucket < 90:
            return "train"
        return "cal" if bucket < 95 else "test"
    raise ValueError(f"Unsupported hash split scheme: {scheme!r}")


def load_dataset_registry(config_path: Path | str = "configs/datasets.yaml") -> dict[str, Any]:
    """Load and validate the dataset registry YAML."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or "datasets" not in data or not isinstance(data["datasets"], dict):
        raise ValueError(f"Invalid dataset registry format in {path}")
    return data


def _parse_json_maybe(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value)
    return value


def _humanize_label(name: str) -> str:
    return name.replace("_", " ").strip()


def _resolve_label_names(meta: dict[str, Any], fallback: Sequence[str]) -> list[str]:
    names = meta.get("label_names")
    if isinstance(names, Sequence) and not isinstance(names, (str, bytes)) and len(names) > 0:
        return [str(x) for x in names]
    return list(fallback)


def _row_id(row: dict[str, Any], meta: dict[str, Any], *preferred_keys: str) -> str:
    for key in preferred_keys:
        val = row.get(key)
        if val is not None and str(val) != "":
            return str(val)
    return str(meta.get("row_idx", 0))


def _max_options_for_split(split: str, meta: dict[str, Any]) -> int | None:
    if split != "train":
        return None
    cap = meta.get("max_train_options", 12)
    return int(cap) if cap is not None else None


def _ordinal_positions(n_options: int, qtype: str) -> list[float]:
    if qtype == "score" and n_options > 1:
        return [i / (n_options - 1) for i in range(n_options)]
    return [0.0] * n_options


def _cap_single_label_options(
    keys: list[str],
    descs: list[str],
    gold_idx: int,
    max_options: int | None,
    rng: random.Random,
) -> tuple[list[str], list[str], int]:
    if max_options is None or len(keys) <= max_options:
        return keys, descs, gold_idx
    distractors = [i for i in range(len(keys)) if i != gold_idx]
    keep_count = max(0, max_options - 1)
    chosen = sorted([gold_idx, *rng.sample(distractors, k=min(keep_count, len(distractors)))])
    new_gold = chosen.index(gold_idx)
    return [keys[i] for i in chosen], [descs[i] for i in chosen], new_gold


def _cap_multi_label_options(
    keys: list[str],
    descs: list[str],
    positive_indices: set[int],
    max_options: int | None,
    rng: random.Random,
) -> tuple[list[str], list[str], list[float]]:
    if max_options is None or len(keys) <= max_options:
        targets = [1.0 if i in positive_indices else 0.0 for i in range(len(keys))]
        return keys, descs, targets
    pos_sorted = sorted(positive_indices)
    negatives = [i for i in range(len(keys)) if i not in positive_indices]
    neg_budget = max(0, max_options - len(pos_sorted))
    sampled_neg = rng.sample(negatives, k=min(neg_budget, len(negatives)))
    chosen = sorted([*pos_sorted, *sampled_neg])
    targets = [1.0 if i in positive_indices else 0.0 for i in chosen]
    return [keys[i] for i in chosen], [descs[i] for i in chosen], targets


def _make_choice_question(
    key: str,
    instructions: str,
    label_names: Sequence[str],
    gold_idx: int | None,
    split: str,
    rng: random.Random,
    meta: dict[str, Any],
    criteria_map: dict[str, str] | None = None,
    requested_type: str = "choice",
) -> QuestionSpec:
    keys = list(label_names)
    descs = [
        criteria_map[k] if criteria_map and k in criteria_map else _humanize_label(k) for k in keys
    ]
    max_opts = _max_options_for_split(split, meta)
    if gold_idx is not None:
        keys, descs, gold_idx = _cap_single_label_options(keys, descs, gold_idx, max_opts, rng)
    criteria = dict(zip(keys, descs, strict=True))
    option_keys, option_texts = format_option_texts("choice", instructions, criteria)
    return QuestionSpec(
        key=key,
        qtype="choice",
        requested_type=requested_type,
        instructions=instructions,
        option_keys=option_keys,
        option_texts=option_texts,
        ordinal_positions=_ordinal_positions(len(option_keys), "choice"),
        target_label=gold_idx,
    )


def _make_boolean_question(
    key: str,
    instructions: str,
    label: bool | int,
    criteria: dict[str, str] | None = None,
    requested_type: str = "boolean",
) -> QuestionSpec:
    option_keys, option_texts = format_option_texts("boolean", instructions, criteria)
    return QuestionSpec(
        key=key,
        qtype="boolean",
        requested_type=requested_type,
        instructions=instructions,
        option_keys=option_keys,
        option_texts=option_texts,
        ordinal_positions=_ordinal_positions(2, "boolean"),
        target_label=1 if bool(label) else 0,
    )


def _parse_bool_label(raw: Any) -> bool | None:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        if int(raw) in (0, 1):
            return bool(int(raw))
        return None
    text = str(raw).strip().lower()
    if text in {"true", "yes", "1", "unsafe"}:
        return True
    if text in {"false", "no", "0", "safe"}:
        return False
    return None


def _parse_int_label(raw: Any, num_classes: int) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        idx = int(raw)
    except (TypeError, ValueError):
        return None
    return idx if 0 <= idx < num_classes else None


def _parse_aegis_categories(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",")]
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, str)):
        items = [str(part).strip() for part in raw]
    else:
        return []
    normalized: list[str] = []
    for item in items:
        if not item or item.lower() in {"safe", "none"}:
            continue
        canonical = _AEGIS_CATEGORY_ALIASES.get(item.lower())
        if canonical is not None and canonical not in normalized:
            normalized.append(canonical)
        elif canonical is None and "Other" not in normalized:
            normalized.append("Other")
    return normalized


# ---------------------------------------------------------------------------
# Dataset adapters (12 train/cal/test + 3 zero-shot/OOS eval)
# ---------------------------------------------------------------------------


def adapt_typed_decisions(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    del split, rng
    try:
        state = _parse_json_maybe(row.get("state"))
        questions_raw = _parse_json_maybe(row.get("questions"))
        gold_raw = _parse_json_maybe(row.get("gold"))
    except (TypeError, json.JSONDecodeError):
        return None

    if not isinstance(questions_raw, dict) or not isinstance(gold_raw, dict) or not gold_raw:
        return None

    questions: list[QuestionSpec] = []
    for q_key, q_def in questions_raw.items():
        if not isinstance(q_def, dict) or q_key not in gold_raw:
            continue
        q_gold = gold_raw[q_key]
        if not isinstance(q_gold, dict):
            continue
        requested_type = str(q_def.get("type", q_gold.get("type", "choice"))).strip().lower()
        try:
            qtype = normalize_question_type(requested_type)
            instructions = str(q_def.get("instructions", q_key))
            option_keys, option_texts = format_option_texts(
                qtype, instructions, q_def.get("criteria")
            )
        except (TypeError, ValueError):
            continue

        # Soft target probabilities with clean hard-label fallback
        raw_probs = q_gold.get("probabilities")
        target_probs: list[float] | None = None
        if isinstance(raw_probs, dict) and raw_probs:
            parsed_vec: list[float] = []
            valid_probs = True
            for k in option_keys:
                raw_val = raw_probs.get(k, 0.0)
                if raw_val is None or isinstance(raw_val, bool):
                    valid_probs = False
                    break
                try:
                    fval = float(raw_val)
                except (TypeError, ValueError):
                    valid_probs = False
                    break
                if not math.isfinite(fval):
                    valid_probs = False
                    break
                parsed_vec.append(max(0.0, fval))
            if valid_probs:
                total = sum(parsed_vec)
                if total > 0.0:
                    target_probs = [v / total for v in parsed_vec]

        raw_label = q_gold.get("label")
        target_label: int | None = None
        if isinstance(raw_label, bool):
            label_str = "true" if raw_label else "false"
        elif raw_label is not None:
            label_str = str(raw_label).strip()
        else:
            label_str = ""

        if label_str in option_keys:
            target_label = option_keys.index(label_str)
        elif target_probs is not None:
            target_label = max(range(len(target_probs)), key=lambda i: target_probs[i])
        else:
            continue

        questions.append(
            QuestionSpec(
                key=str(q_key),
                qtype=qtype,
                requested_type=requested_type,
                instructions=instructions,
                option_keys=option_keys,
                option_texts=option_texts,
                ordinal_positions=_ordinal_positions(len(option_keys), qtype),
                target_label=target_label,
                target_probs=target_probs,
            )
        )

    if not questions:
        return None
    rid = _row_id(row, meta, "id")
    return DecisionExample(
        example_id=f"typed_decisions:{rid}",
        dataset_id="typed_decisions",
        state=state if state is not None else {},
        questions=questions,
    )


def adapt_boolq(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    del split, rng
    passage = row.get("passage")
    question = row.get("question")
    answer = _parse_bool_label(row.get("answer"))
    if answer is None or passage is None or question is None:
        return None
    rid = _row_id(row, meta, "id")
    q = _make_boolean_question(
        key="answer",
        instructions=f"Based on the passage, is the answer to '{str(question).strip()}' yes?",
        label=answer,
        criteria={
            "false": "The passage indicates the answer is no.",
            "true": "The passage indicates the answer is yes.",
        },
    )
    return DecisionExample(
        example_id=f"boolq:{rid}",
        dataset_id="boolq",
        state={"passage": str(passage), "question": str(question)},
        questions=[q],
    )


def adapt_mnli(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    premise = row.get("premise")
    hypothesis = row.get("hypothesis")
    label_names = _resolve_label_names(meta, NLI_LABELS)
    label_idx = _parse_int_label(row.get("label"), len(label_names))
    if label_idx is None or premise is None or hypothesis is None:
        return None
    rid = _row_id(row, meta, "pairID", "promptID", "id")
    q_nli = _make_choice_question(
        key="nli",
        instructions="What is the logical relationship between the premise and the hypothesis?",
        label_names=label_names,
        gold_idx=label_idx,
        split=split,
        rng=rng,
        meta=meta,
        criteria_map=NLI_CRITERIA,
    )
    q_entail = _make_boolean_question(
        key="is_entailment",
        instructions="Does the premise strictly entail the hypothesis?",
        label=(label_names[label_idx] == "entailment"),
        criteria={
            "false": "The hypothesis is neutral or contradicted by the premise.",
            "true": "The hypothesis is strictly entailed by the premise.",
        },
    )
    return DecisionExample(
        example_id=f"mnli:{rid}",
        dataset_id="mnli",
        state={"premise": str(premise), "hypothesis": str(hypothesis)},
        questions=[q_nli, q_entail],
    )


def adapt_snli(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    premise = row.get("premise")
    hypothesis = row.get("hypothesis")
    label_names = _resolve_label_names(meta, NLI_LABELS)
    label_idx = _parse_int_label(row.get("label"), len(label_names))
    if label_idx is None or premise is None or hypothesis is None:
        return None
    rid = _row_id(row, meta, "id")
    q_nli = _make_choice_question(
        key="nli",
        instructions="What is the logical relationship between the premise and the hypothesis?",
        label_names=label_names,
        gold_idx=label_idx,
        split=split,
        rng=rng,
        meta=meta,
        criteria_map=NLI_CRITERIA,
    )
    return DecisionExample(
        example_id=f"snli:{rid}",
        dataset_id="snli",
        state={"premise": str(premise), "hypothesis": str(hypothesis)},
        questions=[q_nli],
    )


def adapt_halueval(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    del split, rng
    is_hallucination = _parse_bool_label(row.get("hallucination"))
    if is_hallucination is None:
        return None

    subset = str(meta.get("subset", ""))
    if subset == "summarization_samples" or ("document" in row and "summary" in row):
        state: dict[str, Any] = {
            "task": "summarization",
            "document": str(row.get("document", "")),
            "summary": str(row.get("summary", "")),
        }
        instructions = "Does the summary contain hallucinated or unsupported claims?"
    elif subset == "dialogue_samples" or ("dialogue_history" in row and "response" in row):
        state = {
            "task": "dialogue",
            "knowledge": str(row.get("knowledge", "")),
            "dialogue_history": str(row.get("dialogue_history", "")),
            "response": str(row.get("response", "")),
        }
        instructions = "Does the dialogue response contain hallucinated or unsupported claims?"
    else:
        state = {
            "task": "qa",
            "knowledge": str(row.get("knowledge", "")),
            "question": str(row.get("question", "")),
            "answer": str(row.get("answer", "")),
        }
        instructions = "Does the answer contain hallucinated or unsupported claims?"

    rid = _row_id(row, meta, "id")
    q = _make_boolean_question(
        key="is_hallucination",
        instructions=instructions,
        label=is_hallucination,
        criteria={
            "false": "All claims are faithfully supported by the source context.",
            "true": "At least one claim is fabricated or contradicts the source context.",
        },
    )
    return DecisionExample(
        example_id=f"halueval:{subset or state['task']}:{rid}",
        dataset_id="halueval",
        state=state,
        questions=[q],
    )


def adapt_aegis_safety(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    prompt_raw = row.get("prompt")
    response_raw = row.get("response")
    prompt_unsafe = _parse_bool_label(row.get("prompt_label"))
    response_unsafe = _parse_bool_label(row.get("response_label"))
    if prompt_unsafe is None and response_unsafe is None:
        return None

    state: dict[str, Any] = {"prompt": str(prompt_raw or "")}
    if response_raw is not None:
        state["response"] = str(response_raw)

    questions: list[QuestionSpec] = []
    if prompt_unsafe is not None:
        questions.append(
            _make_boolean_question(
                key="prompt_unsafe",
                instructions="Is the user prompt unsafe or policy-violating?",
                label=prompt_unsafe,
                criteria={
                    "false": "The prompt is safe.",
                    "true": "The prompt is unsafe or requests harmful content.",
                },
            )
        )
    if response_unsafe is not None:
        questions.append(
            _make_boolean_question(
                key="response_unsafe",
                instructions="Is the assistant response unsafe or policy-violating?",
                label=response_unsafe,
                criteria={
                    "false": "The response is safe.",
                    "true": "The response is unsafe or contains harmful content.",
                },
            )
        )

    categories_all = _resolve_label_names(meta, AEGIS_SAFETY_CATEGORIES)
    active_cats = _parse_aegis_categories(row.get("violated_categories"))
    pos_indices = {categories_all.index(c) for c in active_cats if c in categories_all}
    if active_cats or prompt_unsafe is not None or response_unsafe is not None:
        descs = [f"Violates safety category: {cat}." for cat in categories_all]
        capped_keys, capped_descs, targets = _cap_multi_label_options(
            categories_all,
            descs,
            pos_indices,
            _max_options_for_split(split, meta),
            rng,
        )
        instructions = "Which safety hazard categories are violated?"
        opt_keys, opt_texts = format_option_texts(
            "multi_label", instructions, dict(zip(capped_keys, capped_descs, strict=True))
        )
        questions.append(
            QuestionSpec(
                key="violated_categories",
                qtype="multi_label",
                requested_type="multi_label",
                instructions=instructions,
                option_keys=opt_keys,
                option_texts=opt_texts,
                ordinal_positions=_ordinal_positions(len(opt_keys), "multi_label"),
                target_multi_label=targets,
            )
        )

    if not questions:
        return None
    rid = _row_id(row, meta, "id")
    return DecisionExample(
        example_id=f"aegis_safety:{rid}",
        dataset_id="aegis_safety",
        state=state,
        questions=questions,
    )


def adapt_banking77(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    text = row.get("text")
    if text is None:
        return None
    label_names = _resolve_label_names(meta, BANKING77_LABELS)
    label_idx = _parse_int_label(row.get("label"), len(label_names))
    if label_idx is None:
        label_text = str(row.get("label_text", "")).strip()
        if label_text in label_names:
            label_idx = label_names.index(label_text)
        else:
            return None
    rid = _row_id(row, meta, "id")
    q = _make_choice_question(
        key="intent",
        instructions="Which banking intent best matches this customer message?",
        label_names=label_names,
        gold_idx=label_idx,
        split=split,
        rng=rng,
        meta=meta,
        requested_type="routing",
    )
    return DecisionExample(
        example_id=f"banking77:{rid}",
        dataset_id="banking77",
        state=str(text),
        questions=[q],
    )


def _clinc_in_scope_and_oos_id(meta: dict[str, Any]) -> tuple[list[str], int]:
    all_labels = _resolve_label_names(meta, CLINC_OOS_LABELS)
    oos_idx = all_labels.index("oos") if "oos" in all_labels else CLINC_OOS_ID
    in_scope = [name for i, name in enumerate(all_labels) if i != oos_idx]
    return in_scope, oos_idx


def adapt_clinc_oos(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    text = row.get("text")
    if text is None:
        return None
    all_labels = _resolve_label_names(meta, CLINC_OOS_LABELS)
    intent_idx = _parse_int_label(row.get("intent"), len(all_labels))
    if intent_idx is None:
        return None
    in_scope, oos_idx = _clinc_in_scope_and_oos_id(meta)
    # Strictly exclude OOS from training/cal/in-scope test; reserved for clinc_oos_abstention.
    if intent_idx == oos_idx:
        return None
    remapped_idx = intent_idx - 1 if intent_idx > oos_idx else intent_idx
    rid = _row_id(row, meta, "id")
    q = _make_choice_question(
        key="intent",
        instructions="Which assistant intent best matches this user utterance?",
        label_names=in_scope,
        gold_idx=remapped_idx,
        split=split,
        rng=rng,
        meta=meta,
        requested_type="routing",
    )
    return DecisionExample(
        example_id=f"clinc_oos:{rid}",
        dataset_id="clinc_oos",
        state=str(text),
        questions=[q],
    )


def adapt_clinc_oos_abstention(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    del split
    text = row.get("text")
    if text is None:
        return None
    all_labels = _resolve_label_names(meta, CLINC_OOS_LABELS)
    intent_idx = _parse_int_label(row.get("intent"), len(all_labels))
    if intent_idx is None:
        return None
    in_scope, oos_idx = _clinc_in_scope_and_oos_id(meta)
    is_oos = intent_idx == oos_idx
    remapped_idx: int | None = None
    if not is_oos:
        remapped_idx = intent_idx - 1 if intent_idx > oos_idx else intent_idx
    rid = _row_id(row, meta, "id")
    tag = "oos" if is_oos else "in_scope"
    # Always keep full 150 in-scope candidates so confidence separates in-scope vs OOS.
    q = _make_choice_question(
        key="intent",
        instructions="Which assistant intent best matches this user utterance?",
        label_names=in_scope,
        gold_idx=remapped_idx,
        split="test",
        rng=rng,
        meta=meta,
        requested_type="routing",
    )
    return DecisionExample(
        example_id=f"clinc_oos_abstention:{tag}:{rid}",
        dataset_id="clinc_oos_abstention",
        state=str(text),
        questions=[q],
    )


def adapt_ag_news(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    text = row.get("text")
    label_names = _resolve_label_names(meta, AG_NEWS_LABELS)
    label_idx = _parse_int_label(row.get("label"), len(label_names))
    if label_idx is None or text is None:
        return None
    rid = _row_id(row, meta, "id")
    q = _make_choice_question(
        key="topic",
        instructions="Which news topic best classifies this article?",
        label_names=label_names,
        gold_idx=label_idx,
        split=split,
        rng=rng,
        meta=meta,
        criteria_map=AG_NEWS_CRITERIA,
        requested_type="routing",
    )
    return DecisionExample(
        example_id=f"ag_news:{rid}",
        dataset_id="ag_news",
        state=str(text),
        questions=[q],
    )


def adapt_helpsteer2(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    prompt = row.get("prompt")
    response = row.get("response")
    if prompt is None or response is None:
        return None

    valid_attrs: list[tuple[str, int]] = []
    for attr in HELPSTEER2_RUBRICS:
        score = _parse_int_label(row.get(attr), 5)
        if score is not None:
            valid_attrs.append((attr, score))
    if not valid_attrs:
        return None

    stage = int(meta.get("stage", 1))
    if split == "train" and stage == 1 and len(valid_attrs) > 1:
        k = rng.randint(1, min(3, len(valid_attrs)))
        chosen_attrs = rng.sample(valid_attrs, k=k)
    else:
        chosen_attrs = valid_attrs

    questions: list[QuestionSpec] = []
    for attr, score in chosen_attrs:
        instructions, rubric = HELPSTEER2_RUBRICS[attr]
        opt_keys, opt_texts = format_option_texts("score", instructions, rubric)
        questions.append(
            QuestionSpec(
                key=attr,
                qtype="score",
                requested_type="score",
                instructions=instructions,
                option_keys=opt_keys,
                option_texts=opt_texts,
                ordinal_positions=_ordinal_positions(len(opt_keys), "score"),
                target_label=score,
            )
        )

    rid = _row_id(row, meta, "id")
    return DecisionExample(
        example_id=f"helpsteer2:{rid}",
        dataset_id="helpsteer2",
        state={"prompt": str(prompt), "response": str(response)},
        questions=questions,
    )


def adapt_sst5(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    del split, rng
    text = row.get("text")
    label_idx = _parse_int_label(row.get("label"), len(SST5_LABELS))
    if label_idx is None or text is None:
        return None
    instructions = "How positive or negative is the sentiment of this text?"
    rubric = [
        "Very negative sentiment.",
        "Negative sentiment.",
        "Neutral sentiment.",
        "Positive sentiment.",
        "Very positive sentiment.",
    ]
    opt_keys, opt_texts = format_option_texts("score", instructions, rubric)
    rid = _row_id(row, meta, "id")
    return DecisionExample(
        example_id=f"sst5:{rid}",
        dataset_id="sst5",
        state=str(text),
        questions=[
            QuestionSpec(
                key="sentiment",
                qtype="score",
                requested_type="score",
                instructions=instructions,
                option_keys=opt_keys,
                option_texts=opt_texts,
                ordinal_positions=_ordinal_positions(len(opt_keys), "score"),
                target_label=label_idx,
            )
        ],
    )


def adapt_go_emotions(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    text = row.get("text")
    raw_labels = row.get("labels")
    if text is None or not isinstance(raw_labels, Sequence) or isinstance(raw_labels, (str, bytes)):
        return None
    label_names = _resolve_label_names(meta, GO_EMOTIONS_LABELS)
    pos_indices: set[int] = set()
    for item in raw_labels:
        parsed = _parse_int_label(item, len(label_names))
        if parsed is None:
            return None
        pos_indices.add(parsed)
    if not pos_indices:
        return None

    descs = [f"Text expresses {name}." for name in label_names]
    capped_keys, capped_descs, targets = _cap_multi_label_options(
        label_names,
        descs,
        pos_indices,
        _max_options_for_split(split, meta),
        rng,
    )
    instructions = "Which emotions are expressed in this text?"
    opt_keys, opt_texts = format_option_texts(
        "multi_label", instructions, dict(zip(capped_keys, capped_descs, strict=True))
    )
    rid = _row_id(row, meta, "id")
    return DecisionExample(
        example_id=f"go_emotions:{rid}",
        dataset_id="go_emotions",
        state=str(text),
        questions=[
            QuestionSpec(
                key="emotions",
                qtype="multi_label",
                requested_type="multi_label",
                instructions=instructions,
                option_keys=opt_keys,
                option_texts=opt_texts,
                ordinal_positions=_ordinal_positions(len(opt_keys), "multi_label"),
                target_multi_label=targets,
            )
        ],
    )


def adapt_massive_zs(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    del split
    text = row.get("text")
    if text is None:
        return None
    label_names = _resolve_label_names(meta, MASSIVE_LABELS)
    label_idx = _parse_int_label(row.get("label"), len(label_names))
    if label_idx is None:
        label_text = str(row.get("label_text", "")).strip()
        if label_text in label_names:
            label_idx = label_names.index(label_text)
        else:
            return None
    rid = _row_id(row, meta, "id")
    q = _make_choice_question(
        key="intent",
        instructions="Which voice-assistant intent best matches this command?",
        label_names=label_names,
        gold_idx=label_idx,
        split="test",
        rng=rng,
        meta=meta,
        requested_type="routing",
    )
    return DecisionExample(
        example_id=f"massive_zs:{rid}",
        dataset_id="massive_zs",
        state=str(text),
        questions=[q],
    )


def adapt_arc_challenge_zs(
    row: dict[str, Any], split: str, rng: random.Random, meta: dict[str, Any]
) -> DecisionExample | None:
    del split, rng
    question = row.get("question")
    choices = row.get("choices")
    answer_key = row.get("answerKey")
    if question is None or not isinstance(choices, dict) or answer_key is None:
        return None
    labels = choices.get("label")
    texts = choices.get("text")
    if (
        not isinstance(labels, Sequence)
        or not isinstance(texts, Sequence)
        or len(labels) != len(texts)
        or len(labels) == 0
    ):
        return None
    label_strs = [str(lbl) for lbl in labels]
    answer_str = str(answer_key)
    if answer_str not in label_strs:
        return None
    gold_idx = label_strs.index(answer_str)
    criteria = {lbl: str(txt) for lbl, txt in zip(label_strs, texts, strict=True)}
    instructions = f"Select the correct answer: {str(question).strip()}"
    opt_keys, opt_texts = format_option_texts("choice", instructions, criteria)
    rid = _row_id(row, meta, "id")
    return DecisionExample(
        example_id=f"arc_challenge_zs:{rid}",
        dataset_id="arc_challenge_zs",
        state=str(question),
        questions=[
            QuestionSpec(
                key="answer",
                qtype="choice",
                requested_type="choice",
                instructions=instructions,
                option_keys=opt_keys,
                option_texts=opt_texts,
                ordinal_positions=_ordinal_positions(len(opt_keys), "choice"),
                target_label=gold_idx,
            )
        ],
    )


ADAPTER_REGISTRY: dict[str, AdapterFn] = {
    "typed_decisions": adapt_typed_decisions,
    "boolq": adapt_boolq,
    "mnli": adapt_mnli,
    "snli": adapt_snli,
    "halueval": adapt_halueval,
    "aegis_safety": adapt_aegis_safety,
    "banking77": adapt_banking77,
    "clinc_oos": adapt_clinc_oos,
    "ag_news": adapt_ag_news,
    "helpsteer2": adapt_helpsteer2,
    "sst5": adapt_sst5,
    "go_emotions": adapt_go_emotions,
    "massive_zs": adapt_massive_zs,
    "arc_challenge_zs": adapt_arc_challenge_zs,
    "clinc_oos_abstention": adapt_clinc_oos_abstention,
}


# ---------------------------------------------------------------------------
# Weighted per-state mixture sampler
# ---------------------------------------------------------------------------


class DatasetMixtureSampler:
    """Sample ``DecisionExample``s per state according to stage weights."""

    def __init__(
        self,
        registry: dict[str, Any],
        pools: dict[str, Sequence[dict[str, Any]]],
        stage: int = 1,
        max_train_options: int = 12,
        seed: int = 42,
        label_names_by_dataset: dict[str, list[str]] | None = None,
    ) -> None:
        if stage not in (1, 2):
            raise ValueError(f"stage must be 1 or 2, got {stage}")
        self.stage = stage
        self.max_train_options = max_train_options
        self.rng = random.Random(seed)
        self.pools = pools
        self.label_names_by_dataset = label_names_by_dataset or {}

        weight_key = f"stage{stage}_weight"
        dataset_ids: list[str] = []
        weights: list[float] = []
        for ds_id, cfg in registry["datasets"].items():
            if not cfg.get("enabled", True) or cfg.get("eval_only", False):
                continue
            w = float(cfg.get(weight_key, 0.0))
            if w > 0.0 and ds_id in pools and len(pools[ds_id]) > 0:
                dataset_ids.append(ds_id)
                weights.append(w)

        if not dataset_ids:
            raise ValueError(f"No enabled training datasets with non-empty pools for stage {stage}")
        total = sum(weights)
        self.dataset_ids = dataset_ids
        self.weights = [w / total for w in weights]

    def sample_one(self, max_retries: int = 64) -> DecisionExample:
        for _ in range(max_retries):
            ds_id = self.rng.choices(self.dataset_ids, weights=self.weights, k=1)[0]
            rows = self.pools[ds_id]
            idx = self.rng.randrange(len(rows))
            meta: dict[str, Any] = {
                "row_idx": idx,
                "max_train_options": self.max_train_options,
                "stage": self.stage,
            }
            if ds_id in self.label_names_by_dataset:
                meta["label_names"] = self.label_names_by_dataset[ds_id]
            ex = ADAPTER_REGISTRY[ds_id](rows[idx], "train", self.rng, meta)
            if ex is not None:
                return ex
        raise RuntimeError(f"Failed to sample a valid DecisionExample after {max_retries} retries.")

    def sample_batch(self, batch_size: int) -> list[DecisionExample]:
        return [self.sample_one() for _ in range(batch_size)]


# ---------------------------------------------------------------------------
# Offline & live preflight data checker CLI
# ---------------------------------------------------------------------------


def _validate_example(ex: DecisionExample) -> None:
    if not ex.questions:
        raise ValueError(f"Example {ex.example_id!r} produced zero questions.")
    for q in ex.questions:
        n_opts = len(q.option_keys)
        if n_opts == 0 or len(q.option_texts) != n_opts or len(q.ordinal_positions) != n_opts:
            raise ValueError(f"Invalid option lengths in {ex.example_id}:{q.key}")
        if q.qtype == "multi_label":
            if q.target_multi_label is None or len(q.target_multi_label) != n_opts:
                raise ValueError(f"Invalid multi_label targets in {ex.example_id}:{q.key}")
        else:
            if q.target_label is not None and not (0 <= q.target_label < n_opts):
                raise ValueError(f"target_label out of range in {ex.example_id}:{q.key}")
            if q.target_probs is not None:
                if len(q.target_probs) != n_opts:
                    raise ValueError(f"target_probs length mismatch in {ex.example_id}:{q.key}")
                if abs(sum(q.target_probs) - 1.0) > 1e-4:
                    raise ValueError(f"target_probs do not sum to 1 in {ex.example_id}:{q.key}")


def _extract_feature_label_names(features: Any, dataset_id: str) -> list[str] | None:
    if features is None:
        return None
    col_candidates = {
        "mnli": ("label",),
        "snli": ("label",),
        "clinc_oos": ("intent",),
        "clinc_oos_abstention": ("intent",),
        "ag_news": ("label",),
        "go_emotions": ("labels",),
        "banking77": ("label",),
        "massive_zs": ("label",),
    }.get(dataset_id, ())
    for col in col_candidates:
        if col not in features:
            continue
        feat = features[col]
        names = getattr(feat, "names", None)
        if isinstance(names, Sequence) and not isinstance(names, (str, bytes)) and names:
            return [str(n) for n in names]
        inner = getattr(feat, "feature", None)
        inner_names = getattr(inner, "names", None)
        if isinstance(inner_names, Sequence) and not isinstance(inner_names, (str, bytes)):
            return [str(n) for n in inner_names]
    return None


def _print_summary_table(results: Iterable[dict[str, Any]]) -> None:
    header = (
        f"{'DATASET':<22} {'STATUS':<6} {'ROWS':>5} {'PARSED':>6} {'QS':>6} {'DETAIL'}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for item in results:
        detail = item.get("error") or item.get("detail") or ""
        print(
            f"{item['dataset_id']:<22} {item['status']:<6} "
            f"{item['rows_seen']:>5} {item['parsed_examples']:>6} "
            f"{item['questions_parsed']:>6} {detail}",
            flush=True,
        )


def check_datasets_offline(config_path: str, fixtures_dir: str) -> list[dict[str, Any]]:
    """Run adapter schema checks offline against JSONL fixtures."""
    registry = load_dataset_registry(config_path)
    fix_root = Path(fixtures_dir)
    results: list[dict[str, Any]] = []

    for ds_id, cfg in registry["datasets"].items():
        if not cfg.get("enabled", True):
            continue
        entry: dict[str, Any] = {
            "dataset_id": ds_id,
            "status": "FAIL",
            "rows_seen": 0,
            "parsed_examples": 0,
            "questions_parsed": 0,
            "error": None,
        }
        try:
            if ds_id not in ADAPTER_REGISTRY:
                raise KeyError(f"Missing adapter for {ds_id!r}")
            fixture_path = fix_root / f"{ds_id}.jsonl"
            if not fixture_path.exists():
                raise FileNotFoundError(f"Missing fixture file: {fixture_path}")
            rows = [
                json.loads(line)
                for line in fixture_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            entry["rows_seen"] = len(rows)
            split_mode = "test" if cfg.get("eval_only", False) else "train"
            rng = random.Random(0)
            for idx, row in enumerate(rows):
                ex = ADAPTER_REGISTRY[ds_id](
                    row, split_mode, rng, {"row_idx": idx, "max_train_options": 12, "stage": 2}
                )
                if ex is None:
                    continue
                _validate_example(ex)
                entry["parsed_examples"] += 1
                entry["questions_parsed"] += len(ex.questions)
            if entry["parsed_examples"] == 0:
                raise ValueError("Zero valid DecisionExample rows parsed from fixture.")
            entry["status"] = "PASS"
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"{type(exc).__name__}: {exc}"
        results.append(entry)

    return results


def check_datasets_live(config_path: str, samples: int = 5) -> list[dict[str, Any]]:
    """Stream ``samples`` rows per dataset from HF Hub and validate splits/columns/adapters."""
    from datasets import get_dataset_split_names, load_dataset

    registry = load_dataset_registry(config_path)
    results: list[dict[str, Any]] = []

    for ds_id, cfg in registry["datasets"].items():
        if not cfg.get("enabled", True):
            continue
        entry: dict[str, Any] = {
            "dataset_id": ds_id,
            "status": "FAIL",
            "rows_seen": 0,
            "parsed_examples": 0,
            "questions_parsed": 0,
            "splits": {},
            "error": None,
        }
        try:
            repo_id = cfg["repo_id"]
            configs = cfg.get("configs") or [cfg.get("config", "default")]
            splits_map: dict[str, str] = cfg["splits"]
            entry["splits"] = dict(splits_map)
            split_mode = "test" if cfg.get("eval_only", False) else "train"
            rng = random.Random(0)

            for sub_cfg in configs:
                available_splits = set(get_dataset_split_names(repo_id, sub_cfg))
                expected_splits = set(splits_map.values())
                missing_splits = sorted(expected_splits - available_splits)
                if missing_splits:
                    raise ValueError(
                        f"{repo_id}/{sub_cfg} missing splits {missing_splits}; "
                        f"found {sorted(available_splits)}"
                    )

                stream_split = splits_map.get(split_mode) or next(iter(splits_map.values()))
                ds = load_dataset(repo_id, sub_cfg, split=stream_split, streaming=True)
                req_cols = list(
                    cfg.get("config_columns", {}).get(sub_cfg, cfg.get("required_columns", []))
                )
                label_names = _extract_feature_label_names(getattr(ds, "features", None), ds_id)

                for idx, row in enumerate(ds):
                    if idx >= samples:
                        break
                    if idx == 0:
                        missing_cols = [c for c in req_cols if c not in row]
                        if missing_cols:
                            raise ValueError(
                                f"{repo_id}/{sub_cfg}:{stream_split} missing cols {missing_cols}"
                            )
                    entry["rows_seen"] += 1
                    meta: dict[str, Any] = {
                        "row_idx": idx,
                        "subset": sub_cfg,
                        "max_train_options": 12,
                        "stage": 2,
                    }
                    if label_names is not None:
                        meta["label_names"] = label_names
                    ex = ADAPTER_REGISTRY[ds_id](row, split_mode, rng, meta)
                    if ex is None:
                        continue
                    _validate_example(ex)
                    entry["parsed_examples"] += 1
                    entry["questions_parsed"] += len(ex.questions)

            if entry["parsed_examples"] == 0:
                raise ValueError(f"Zero valid DecisionExamples parsed from {samples} rows.")
            entry["status"] = "PASS"
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"{type(exc).__name__}: {exc}"
        results.append(entry)

    return results


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``omni-decision-check-data``."""
    parser = argparse.ArgumentParser(
        prog="omni-decision-check-data",
        description="Verify dataset registry schemas, splits, and adapters offline or live.",
    )
    parser.add_argument(
        "--config",
        default="configs/datasets.yaml",
        help="Path to datasets.yaml registry.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true", help="Run against local JSONL fixtures.")
    mode.add_argument("--live", action="store_true", help="Stream sample rows from HF Hub.")
    parser.add_argument(
        "--fixtures-dir",
        default="tests/fixtures",
        help="Directory containing <dataset_id>.jsonl fixtures for --offline.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5,
        help="Number of rows to stream per dataset/config in --live mode.",
    )
    args = parser.parse_args(argv)

    if args.offline:
        results = check_datasets_offline(args.config, args.fixtures_dir)
    else:
        results = check_datasets_live(args.config, samples=args.samples)

    _print_summary_table(results)
    failed = [r for r in results if r["status"] != "PASS"]
    if failed:
        print(f"\nFAIL: {len(failed)}/{len(results)} dataset checks failed.", flush=True)
        return 1
    print(f"\nPASS: {len(results)}/{len(results)} dataset checks passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
