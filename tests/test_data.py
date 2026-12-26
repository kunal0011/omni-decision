"""Tests for dataset registry, adapters, weighted mixture, and check-data CLI."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from omni_decision.data import (
    ADAPTER_REGISTRY,
    AG_NEWS_LABELS,
    BANKING77_LABELS,
    CLINC_OOS_ID,
    CLINC_OOS_LABELS,
    GO_EMOTIONS_LABELS,
    MASSIVE_LABELS,
    DatasetMixtureSampler,
    assign_hash_split,
    check_datasets_offline,
    deterministic_bucket,
    load_dataset_registry,
    main,
)
from omni_decision.processing_omni_decision import DecisionExample

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "datasets.yaml"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_fixture_rows(dataset_id: str) -> list[dict]:
    path = FIXTURES_DIR / f"{dataset_id}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_registry_weights_sum_to_one() -> None:
    registry = load_dataset_registry(CONFIG_PATH)
    datasets = registry["datasets"]
    assert len(datasets) == 15

    s1_total = sum(float(cfg["stage1_weight"]) for cfg in datasets.values())
    s2_total = sum(float(cfg["stage2_weight"]) for cfg in datasets.values())
    assert abs(s1_total - 1.0) < 1e-6, f"Stage 1 weights sum to {s1_total}"
    assert abs(s2_total - 1.0) < 1e-6, f"Stage 2 weights sum to {s2_total}"

    assert datasets["typed_decisions"]["stage1_weight"] == pytest.approx(0.015)
    assert datasets["typed_decisions"]["stage2_weight"] == pytest.approx(0.06)

    for zs_id in ("massive_zs", "arc_challenge_zs", "clinc_oos_abstention"):
        assert datasets[zs_id]["eval_only"] is True
        assert datasets[zs_id]["stage1_weight"] == 0.0
        assert datasets[zs_id]["stage2_weight"] == 0.0

    # Canonical label map sizes match verified HF schemas
    assert len(BANKING77_LABELS) == 77
    assert len(CLINC_OOS_LABELS) == 151
    assert CLINC_OOS_LABELS[CLINC_OOS_ID] == "oos"
    assert len(GO_EMOTIONS_LABELS) == 28
    assert len(AG_NEWS_LABELS) == 4
    assert len(MASSIVE_LABELS) == 60
    assert set(datasets.keys()) == set(ADAPTER_REGISTRY.keys())


def test_deterministic_bucket_stable_and_zero_overlap() -> None:
    # Deterministic across repeated calls
    b1 = deterministic_bucket("typed_decisions", "tr_agent_0001")
    b2 = deterministic_bucket("typed_decisions", "tr_agent_0001")
    assert b1 == b2
    assert 0 <= b1 < 100

    # 50/50 cal/test partition is disjoint
    cal_ids, test_ids = set(), set()
    for i in range(500):
        split = assign_hash_split("boolq", i, "50_50_cal_test")
        assert split in {"cal", "test"}
        (cal_ids if split == "cal" else test_ids).add(i)
    assert cal_ids.isdisjoint(test_ids)
    assert len(cal_ids) > 150 and len(test_ids) > 150

    # 90/5/5 train/cal/test partition is disjoint
    parts: dict[str, set[int]] = {"train": set(), "cal": set(), "test": set()}
    for i in range(1000):
        split = assign_hash_split("halueval", i, "90_5_5")
        assert split in parts
        parts[split].add(i)
    assert parts["train"].isdisjoint(parts["cal"])
    assert parts["train"].isdisjoint(parts["test"])
    assert parts["cal"].isdisjoint(parts["test"])
    assert len(parts["train"]) > 800
    assert len(parts["cal"]) > 20 and len(parts["test"]) > 20


def test_adapters_handle_missing_labels_and_soft_target_fallback() -> None:
    rng = random.Random(42)

    # SNLI label == -1 returns None
    snli_rows = _load_fixture_rows("snli")
    assert ADAPTER_REGISTRY["snli"](snli_rows[-1], "train", rng, {"row_idx": 99}) is None
    valid_snli = ADAPTER_REGISTRY["snli"](snli_rows[0], "train", rng, {"row_idx": 0})
    assert isinstance(valid_snli, DecisionExample)
    assert valid_snli.questions[0].target_label == 0

    # Aegis null-only row skips cleanly; partial row keeps valid prompt_unsafe question
    aegis_rows = _load_fixture_rows("aegis_safety")
    assert ADAPTER_REGISTRY["aegis_safety"](aegis_rows[3], "train", rng, {"row_idx": 3}) is None
    partial = ADAPTER_REGISTRY["aegis_safety"](aegis_rows[4], "train", rng, {"row_idx": 4})
    assert partial is not None
    q_keys = [q.key for q in partial.questions]
    assert "prompt_unsafe" in q_keys
    assert "response_unsafe" not in q_keys

    # Aegis comma-separated and list violated_categories both parse into multi_label
    csv_ex = ADAPTER_REGISTRY["aegis_safety"](aegis_rows[1], "cal", rng, {"row_idx": 1})
    list_ex = ADAPTER_REGISTRY["aegis_safety"](aegis_rows[2], "cal", rng, {"row_idx": 2})
    assert csv_ex is not None and list_ex is not None
    csv_ml = next(q for q in csv_ex.questions if q.qtype == "multi_label")
    list_ml = next(q for q in list_ex.questions if q.qtype == "multi_label")
    assert sum(csv_ml.target_multi_label or []) == 2.0
    assert sum(list_ml.target_multi_label or []) == 2.0

    # typed_decisions: row with probabilities preserves soft targets; missing falls back to hard
    td_rows = _load_fixture_rows("typed_decisions")
    soft_ex = ADAPTER_REGISTRY["typed_decisions"](td_rows[0], "train", rng, {"row_idx": 0})
    assert soft_ex is not None
    action_q = next(q for q in soft_ex.questions if q.key == "action")
    assert action_q.target_probs is not None
    assert sum(action_q.target_probs) == pytest.approx(1.0)
    assert action_q.target_label == action_q.option_keys.index("continue")
    noul_q = next(q for q in soft_ex.questions if q.key == "needs_review")
    assert noul_q.qtype == "boolean"
    assert noul_q.requested_type == "noul"
    assert noul_q.target_probs is not None

    hard_ex = ADAPTER_REGISTRY["typed_decisions"](td_rows[1], "train", rng, {"row_idx": 1})
    assert hard_ex is not None
    for q in hard_ex.questions:
        assert q.target_probs is None
        assert q.target_label is not None

    # typed_decisions with null probability value falls back cleanly to hard target_label
    null_prob_row = {
        "id": "td_null_prob",
        "state": {"msg": "test"},
        "questions": {
            "route": {
                "type": "choice",
                "instructions": "pick route",
                "criteria": {"a": "opt a", "b": "opt b"},
            }
        },
        "gold": {
            "route": {
                "type": "choice",
                "label": "a",
                "probabilities": {"a": 0.5, "b": None},
            }
        },
    }
    null_prob_ex = ADAPTER_REGISTRY["typed_decisions"](null_prob_row, "train", rng, {"row_idx": 0})
    assert null_prob_ex is not None
    assert null_prob_ex.questions[0].target_probs is None
    assert null_prob_ex.questions[0].target_label == null_prob_ex.questions[0].option_keys.index("a")

    # typed_decisions with empty gold skips cleanly
    assert ADAPTER_REGISTRY["typed_decisions"](td_rows[2], "train", rng, {"row_idx": 2}) is None

    # clinc_oos strictly excludes oos; clinc_oos_abstention retains oos with target_label=None
    clinc_rows = _load_fixture_rows("clinc_oos")
    assert ADAPTER_REGISTRY["clinc_oos"](clinc_rows[3], "train", rng, {"row_idx": 3}) is None
    clinc_abs_rows = _load_fixture_rows("clinc_oos_abstention")
    oos_ex = ADAPTER_REGISTRY["clinc_oos_abstention"](
        clinc_abs_rows[2], "test", rng, {"row_idx": 2}
    )
    assert oos_ex is not None
    assert len(oos_ex.questions[0].option_keys) == 150
    assert "oos" not in oos_ex.questions[0].option_keys
    assert oos_ex.questions[0].target_label is None


def test_banking77_and_go_emotions_option_capping_preserves_gold() -> None:
    rng = random.Random(123)

    b77_row = _load_fixture_rows("banking77")[2]  # Refund_not_showing_up (label 51)
    train_b77 = ADAPTER_REGISTRY["banking77"](
        b77_row, "train", rng, {"row_idx": 0, "max_train_options": 12}
    )
    eval_b77 = ADAPTER_REGISTRY["banking77"](
        b77_row, "test", rng, {"row_idx": 0, "max_train_options": 12}
    )
    assert train_b77 is not None and eval_b77 is not None
    tq = train_b77.questions[0]
    eq = eval_b77.questions[0]
    assert len(tq.option_keys) == 12
    assert tq.target_label is not None
    assert tq.option_keys[tq.target_label] == "Refund_not_showing_up"
    assert len(eq.option_keys) == 77
    assert eq.option_keys[eq.target_label] == "Refund_not_showing_up"

    ge_row = _load_fixture_rows("go_emotions")[2]  # labels [13, 18, 26]
    train_ge = ADAPTER_REGISTRY["go_emotions"](
        ge_row, "train", rng, {"row_idx": 0, "max_train_options": 12}
    )
    eval_ge = ADAPTER_REGISTRY["go_emotions"](
        ge_row, "cal", rng, {"row_idx": 0, "max_train_options": 12}
    )
    assert train_ge is not None and eval_ge is not None
    gtq = train_ge.questions[0]
    geq = eval_ge.questions[0]
    assert len(gtq.option_keys) == 12
    assert gtq.target_multi_label is not None
    train_pos = {
        k for k, v in zip(gtq.option_keys, gtq.target_multi_label, strict=True) if v == 1.0
    }
    expected_pos = {GO_EMOTIONS_LABELS[i] for i in ge_row["labels"]}
    assert train_pos == expected_pos
    assert len(geq.option_keys) == 28
    assert geq.target_multi_label is not None
    assert sum(geq.target_multi_label) == 3.0


def test_helpsteer2_stage_question_counts_and_mixture_sampler() -> None:
    hs_row = _load_fixture_rows("helpsteer2")[0]
    rng = random.Random(7)
    for _ in range(20):
        s1_ex = ADAPTER_REGISTRY["helpsteer2"](hs_row, "train", rng, {"row_idx": 0, "stage": 1})
        assert s1_ex is not None
        assert 1 <= len(s1_ex.questions) <= 3
    s2_ex = ADAPTER_REGISTRY["helpsteer2"](hs_row, "train", rng, {"row_idx": 0, "stage": 2})
    assert s2_ex is not None
    assert len(s2_ex.questions) == 5

    # Build lightweight in-memory pools from fixtures for DatasetMixtureSampler
    registry = load_dataset_registry(CONFIG_PATH)
    pools = {
        ds_id: _load_fixture_rows(ds_id)
        for ds_id, cfg in registry["datasets"].items()
        if not cfg["eval_only"]
    }
    sampler = DatasetMixtureSampler(
        registry=registry,
        pools=pools,
        stage=1,
        max_train_options=12,
        seed=42,
    )
    examples = sampler.sample_batch(32)
    assert len(examples) == 32
    assert all(isinstance(ex, DecisionExample) for ex in examples)
    assert all(ex.dataset_id not in {"massive_zs", "arc_challenge_zs", "clinc_oos_abstention"} for ex in examples)


def test_check_data_offline_cli_passes() -> None:
    results = check_datasets_offline(str(CONFIG_PATH), str(FIXTURES_DIR))
    assert len(results) == 15
    assert all(r["status"] == "PASS" for r in results)
    assert all(r["parsed_examples"] >= 1 for r in results)

    exit_code = main(
        [
            "--offline",
            "--config",
            str(CONFIG_PATH),
            "--fixtures-dir",
            str(FIXTURES_DIR),
        ]
    )
    assert exit_code == 0


def test_registry_hash_split_schemes_parse_as_strings() -> None:
    registry = load_dataset_registry(CONFIG_PATH)
    for ds_id, cfg in registry["datasets"].items():
        hs = cfg.get("hash_split")
        if hs:
            scheme = hs["scheme"]
            assert isinstance(scheme, str), f"{ds_id} hash_split.scheme parsed as {type(scheme)}"
            assert assign_hash_split(ds_id, 0, scheme) in {"train", "cal", "test"}
