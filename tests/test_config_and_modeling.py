from __future__ import annotations

import json

import pytest
import torch
from transformers import AutoModel, ModernBertModel

from omni_decision.configuration_omni_decision import (
    QUESTION_TYPE_TO_ID,
    OmniDecisionConfig,
)
from omni_decision.modeling_omni_decision import OmniDecisionForDecision


def test_config_roundtrip_and_auto_map(tiny_config: OmniDecisionConfig) -> None:
    assert tiny_config.model_type == "omni_decision"
    assert tiny_config.head_ffn_act == "gelu"
    assert "AutoConfig" in tiny_config.auto_map
    assert "AutoModel" in tiny_config.auto_map
    assert QUESTION_TYPE_TO_ID == {
        "boolean": 0,
        "noul": 0,
        "choice": 1,
        "routing": 1,
        "score": 2,
        "multi_label": 3,
    }

    raw_dict = tiny_config.to_dict()
    assert "auto_map" in raw_dict
    assert "AutoConfig" in raw_dict["auto_map"]
    assert "AutoModel" in raw_dict["auto_map"]

    raw = json.dumps(raw_dict)
    reloaded = OmniDecisionConfig.from_dict(json.loads(raw))
    assert reloaded.model_type == "omni_decision"
    assert reloaded.auto_map == raw_dict["auto_map"]
    assert "AutoConfig" in reloaded.auto_map
    assert "AutoModel" in reloaded.auto_map
    assert reloaded.head_num_layers == tiny_config.head_num_layers
    assert reloaded.head_num_heads == tiny_config.head_num_heads
    assert reloaded.head_ffn_dim == tiny_config.head_ffn_dim
    assert reloaded.head_ffn_act == "gelu"
    assert reloaded.logit_clamp_value == -1e9
    assert reloaded.backbone_config["hidden_size"] == 64
    assert reloaded.backbone_config["num_hidden_layers"] == 2


def test_shared_state_and_option_dedup_forward(
    tiny_model: OmniDecisionForDecision,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int]] = []
    orig_forward = tiny_model.encoder.forward

    def spy_forward(input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs):
        calls.append(tuple(input_ids.shape))
        return orig_forward(input_ids=input_ids, attention_mask=attention_mask, **kwargs)

    monkeypatch.setattr(tiny_model.encoder, "forward", spy_forward)

    # 2 unique states (len 10), 5 unique options (len 6), 3 questions
    state_input_ids = torch.randint(5, 100, (2, 10))
    state_attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    option_input_ids = torch.randint(5, 100, (5, 6))
    option_attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0, 0],
        ],
        dtype=torch.long,
    )
    # Q0: options [0, 1] (pad 2), Q1: [2, 3, 4], Q2: [0, 4] (pad 1)
    question_option_indices = torch.tensor(
        [
            [0, 1, -1],
            [2, 3, 4],
            [0, 4, -1],
        ],
        dtype=torch.long,
    )
    option_attention_mask_q = torch.tensor(
        [
            [1, 1, 0],
            [1, 1, 1],
            [1, 1, 0],
        ],
        dtype=torch.long,
    )
    question_state_index = torch.tensor([0, 0, 1], dtype=torch.long)
    question_type_ids = torch.tensor([0, 1, 2], dtype=torch.long)
    ordinal_positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )

    with torch.no_grad():
        out = tiny_model(
            state_input_ids=state_input_ids,
            state_attention_mask=state_attention_mask,
            option_input_ids=option_input_ids,
            option_attention_mask=option_attention_mask,
            question_option_indices=question_option_indices,
            option_attention_mask_q=option_attention_mask_q,
            question_state_index=question_state_index,
            question_type_ids=question_type_ids,
            ordinal_positions=ordinal_positions,
        )

    assert "logits" in out
    logits = out["logits"]
    assert logits.shape == (3, 3)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits[option_attention_mask_q.bool()]).all()
    assert (logits[~option_attention_mask_q.bool()] == -1e9).all()
    # Encoder called once for 2 states and once for 5 unique options
    assert calls == [(2, 10), (5, 6)]


def test_multimodal_hook_prepends_prefix_tokens(
    tiny_model: OmniDecisionForDecision,
    tiny_config: OmniDecisionConfig,
) -> None:
    state_input_ids = torch.randint(5, 100, (2, 8))
    state_attention_mask = torch.ones((2, 8), dtype=torch.long)

    with torch.no_grad():
        h_plain, m_plain = tiny_model.encode_states(state_input_ids, state_attention_mask)
        assert h_plain.shape == (2, 8, 64)
        assert m_plain.shape == (2, 8)

        ext = torch.randn(2, tiny_config.external_embedding_dim)
        h_mm, m_mm = tiny_model.encode_states(
            state_input_ids, state_attention_mask, state_embedding=ext
        )
        k = tiny_config.num_external_prefix_tokens
        assert h_mm.shape == (2, 8 + k, 64)
        assert m_mm.shape == (2, 8 + k)
        assert (m_mm[:, :k] == 1).all()
        assert torch.equal(m_mm[:, k:], state_attention_mask)


def test_from_pretrained_backbone_rejects_missing_and_unexpected_encoder_keys(
    tiny_config: OmniDecisionConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tiny_encoder = ModernBertModel(tiny_config.get_backbone_config())

    def make_loader(missing_keys: list[str], unexpected_keys: list[str]):
        def _fake_from_pretrained(*args, **kwargs):
            assert kwargs.get("output_loading_info") is True
            return tiny_encoder, {
                "missing_keys": missing_keys,
                "unexpected_keys": unexpected_keys,
            }

        return _fake_from_pretrained

    monkeypatch.setattr(AutoModel, "from_pretrained", make_loader(["layers.0.weight"], []))
    with pytest.raises(RuntimeError, match="missing"):
        OmniDecisionForDecision.from_pretrained_backbone("fake/model", config=tiny_config)

    monkeypatch.setattr(AutoModel, "from_pretrained", make_loader([], ["encoder.extra"]))
    with pytest.raises(RuntimeError, match="unexpected"):
        OmniDecisionForDecision.from_pretrained_backbone("fake/model", config=tiny_config)

    monkeypatch.setattr(
        AutoModel,
        "from_pretrained",
        make_loader([], ["head.dense.weight", "decoder.bias"]),
    )
    model = OmniDecisionForDecision.from_pretrained_backbone("fake/model", config=tiny_config)
    assert isinstance(model, OmniDecisionForDecision)
    assert model.encoder is tiny_encoder
