from __future__ import annotations

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import ModernBertConfig, PreTrainedTokenizerFast

from omni_decision.configuration_omni_decision import OmniDecisionConfig
from omni_decision.modeling_omni_decision import OmniDecisionForDecision


@pytest.fixture()
def tiny_config() -> OmniDecisionConfig:
    bb_kwargs = {
        "vocab_size": 1024,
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
    backbone_config = ModernBertConfig(**bb_kwargs)
    return OmniDecisionConfig(
        backbone_name_or_path=None,
        backbone_config=backbone_config.to_dict(),
        head_num_layers=2,
        head_num_heads=4,
        head_ffn_dim=128,
        head_ffn_act="gelu",
        head_dropout=0.0,
        num_question_types=4,
        external_embedding_dim=64,
        num_external_prefix_tokens=2,
        max_state_length=64,
        max_option_length=32,
        multi_label_threshold=0.5,
        abstain_threshold=0.5,
        logit_clamp_value=-1e9,
    )


@pytest.fixture()
def tiny_model(tiny_config: OmniDecisionConfig) -> OmniDecisionForDecision:
    model = OmniDecisionForDecision(tiny_config)
    model.eval()
    return model


@pytest.fixture()
def tiny_tokenizer() -> PreTrainedTokenizerFast:
    special = ["[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]"]
    vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(special)}
    common_words = [
        "State",
        "boolean",
        "choice",
        "routing",
        "score",
        "multi_label",
        "Option",
        "Rubric",
        "Label",
        "Q",
        "true",
        "false",
        "billing",
        "technical",
        "general",
        "yes",
        "no",
        "low",
        "medium",
        "high",
        "urgent",
        "refund",
        "charge",
        "order",
        "ticket",
        "customer",
        "help",
        "error",
        "hello",
        "world",
        "test",
    ]
    for word in common_words:
        if word not in vocab:
            vocab[word] = len(vocab)
    idx = 0
    while len(vocab) < 1024:
        tok = f"tok_{idx}"
        if tok not in vocab:
            vocab[tok] = len(vocab)
        idx += 1

    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        unk_token="[UNK]",
        mask_token="[MASK]",
    )
