"""Configuration for OmniDecision models."""

from __future__ import annotations

from typing import Any, ClassVar

from transformers import ModernBertConfig, PretrainedConfig

QUESTION_TYPE_TO_ID: dict[str, int] = {
    "boolean": 0,
    "noul": 0,
    "choice": 1,
    "routing": 1,
    "score": 2,
    "multi_label": 3,
}


class OmniDecisionConfig(PretrainedConfig):
    """Configuration class for :class:`OmniDecisionForDecision`."""

    model_type = "omni_decision"
    DEFAULT_AUTO_MAP: ClassVar[dict[str, str]] = {
        "AutoConfig": "configuration_omni_decision.OmniDecisionConfig",
        "AutoModel": "modeling_omni_decision.OmniDecisionForDecision",
    }

    def __init__(
        self,
        backbone_name_or_path: str | None = "answerdotai/ModernBERT-large",
        backbone_config: dict[str, Any] | ModernBertConfig | None = None,
        head_num_layers: int = 2,
        head_num_heads: int = 16,
        head_ffn_dim: int = 2624,
        head_ffn_act: str = "gelu",
        head_dropout: float = 0.1,
        num_question_types: int = 4,
        external_embedding_dim: int = 1024,
        num_external_prefix_tokens: int = 4,
        max_state_length: int = 2048,
        max_option_length: int = 128,
        multi_label_threshold: float = 0.5,
        abstain_threshold: float = 0.5,
        logit_clamp_value: float = -1e9,
        auto_map: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.auto_map = dict(auto_map) if auto_map is not None else dict(self.DEFAULT_AUTO_MAP)
        self.backbone_name_or_path = backbone_name_or_path
        if backbone_config is None:
            self.backbone_config: dict[str, Any] | None = None
        elif isinstance(backbone_config, PretrainedConfig):
            self.backbone_config = backbone_config.to_dict()
        else:
            self.backbone_config = dict(backbone_config)

        self.head_num_layers = head_num_layers
        self.head_num_heads = head_num_heads
        self.head_ffn_dim = head_ffn_dim
        self.head_ffn_act = head_ffn_act
        self.head_dropout = head_dropout
        self.num_question_types = num_question_types
        self.external_embedding_dim = external_embedding_dim
        self.num_external_prefix_tokens = num_external_prefix_tokens
        self.max_state_length = max_state_length
        self.max_option_length = max_option_length
        self.multi_label_threshold = multi_label_threshold
        self.abstain_threshold = abstain_threshold
        self.logit_clamp_value = logit_clamp_value

    def get_backbone_config(self) -> ModernBertConfig:
        """Return a :class:`ModernBertConfig` instance for the backbone encoder."""
        if self.backbone_config is not None:
            cfg = dict(self.backbone_config)
            return ModernBertConfig(**cfg)
        return ModernBertConfig(
            hidden_size=1024,
            num_hidden_layers=28,
            num_attention_heads=16,
            intermediate_size=2624,
            max_position_embeddings=8192,
        )

    @property
    def hidden_size(self) -> int:
        if self.backbone_config is not None and "hidden_size" in self.backbone_config:
            return int(self.backbone_config["hidden_size"])
        return int(self.get_backbone_config().hidden_size)
