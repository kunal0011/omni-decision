"""Modeling code for OmniDecision (shared-state cross-attention decision encoder)."""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, ModernBertModel, PreTrainedModel

from .configuration_omni_decision import QUESTION_TYPE_TO_ID, OmniDecisionConfig

logger = logging.getLogger(__name__)

_ALLOWED_UNEXPECTED_PREFIXES: tuple[str, ...] = ("head.", "decoder.", "lm_head.")


class OptionAttentionPooler(nn.Module):
    """Learned-query attention pooler with a linear scalar gate and LayerNorm."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.pool_query = nn.Parameter(torch.empty(hidden_size))
        self.gate = nn.Linear(hidden_size, 1)
        self.norm = nn.LayerNorm(hidden_size)
        nn.init.normal_(self.pool_query, mean=0.0, std=0.02)

    def forward(
        self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Pool token representations ``[N, L, d]`` using ``attention_mask`` ``[N, L]``."""
        scores = (last_hidden_state * self.pool_query).sum(dim=-1) + self.gate(
            last_hidden_state
        ).squeeze(-1)
        scores_fp32 = scores.float()
        mask = attention_mask.bool()
        scores_fp32 = scores_fp32.masked_fill(~mask, -1e9)
        weights = F.softmax(scores_fp32, dim=-1).to(last_hidden_state.dtype)
        # Zero out positions where mask is False (safety if a row is fully padded).
        weights = weights * mask.to(last_hidden_state.dtype)
        pooled = torch.bmm(weights.unsqueeze(1), last_hidden_state).squeeze(1)
        return self.norm(pooled)


class _ExplicitMultiHeadAttention(nn.Module):
    """Explicit scaled-dot-product multi-head attention for clean ONNX export."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})."
            )
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute attention from ``query`` ``[B, T_q, d]`` to ``key_value`` ``[B, T_k, d]``.

        ``key_mask`` has shape ``[B, T_k]`` with ``1`` for valid positions and ``0`` for pad.
        """
        bsz, q_len, _ = query.shape
        k_len = key_value.shape[1]

        q = self.q_proj(query).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).view(bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).view(bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)).float() * self.scale
        mask = key_mask.bool().unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T_k]
        attn_scores = attn_scores.masked_fill(~mask, -1e9)
        attn_probs = F.softmax(attn_scores, dim=-1).to(v.dtype)
        # Zero out masked positions (safety if a row is fully padded).
        attn_probs = attn_probs * mask.to(attn_probs.dtype)
        attn_probs = self.attn_dropout(attn_probs)

        context = torch.matmul(attn_probs, v)
        context = context.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        return self.out_proj(context)


def _build_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "gelu":
        return nn.GELU()
    if key == "relu":
        return nn.ReLU()
    if key == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported head_ffn_act: {name!r}")


class DecisionBlock(nn.Module):
    """Pre-Norm Cross-Attention + Option Self-Attention + FFN block."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        ffn_dim: int,
        ffn_act: str = "gelu",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.cross_q_norm = nn.LayerNorm(hidden_size)
        self.cross_kv_norm = nn.LayerNorm(hidden_size)
        self.cross_attn = _ExplicitMultiHeadAttention(hidden_size, num_heads, dropout=dropout)

        self.self_norm = nn.LayerNorm(hidden_size)
        self.self_attn = _ExplicitMultiHeadAttention(hidden_size, num_heads, dropout=dropout)

        self.ffn_norm = nn.LayerNorm(hidden_size)
        self.ffn_fc1 = nn.Linear(hidden_size, ffn_dim)
        self.ffn_act = _build_activation(ffn_act)
        self.ffn_fc2 = nn.Linear(ffn_dim, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        options: torch.Tensor,
        state_hidden: torch.Tensor,
        state_attention_mask: torch.Tensor,
        option_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        cross_out = self.cross_attn(
            query=self.cross_q_norm(options),
            key_value=self.cross_kv_norm(state_hidden),
            key_mask=state_attention_mask,
        )
        options = options + self.dropout(cross_out)

        self_q = self.self_norm(options)
        self_out = self.self_attn(
            query=self_q,
            key_value=self_q,
            key_mask=option_attention_mask,
        )
        options = options + self.dropout(self_out)

        ffn_out = self.ffn_fc2(self.ffn_act(self.ffn_fc1(self.ffn_norm(options))))
        options = options + self.dropout(ffn_out)
        return options


class DecisionHead(nn.Module):
    """Lightweight cross-attention head scoring arbitrary sets of options against state."""

    def __init__(self, config: OmniDecisionConfig) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.logit_clamp_value = float(config.logit_clamp_value)
        self.score_type_id = QUESTION_TYPE_TO_ID["score"]

        self.type_embedding = nn.Embedding(config.num_question_types, hidden_size)
        self.ordinal_proj = nn.Linear(1, hidden_size)
        self.layers = nn.ModuleList(
            [
                DecisionBlock(
                    hidden_size=hidden_size,
                    num_heads=config.head_num_heads,
                    ffn_dim=config.head_ffn_dim,
                    ffn_act=config.head_ffn_act,
                    dropout=config.head_dropout,
                )
                for _ in range(config.head_num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_size)
        self.scorer = nn.Linear(hidden_size, 1)
        self.type_bias = nn.Embedding(config.num_question_types, 1)

    def forward(
        self,
        state_hidden: torch.Tensor,
        state_attention_mask: torch.Tensor,
        option_embeddings: torch.Tensor,
        option_attention_mask: torch.Tensor,
        question_type_ids: torch.Tensor,
        ordinal_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Return float32 logits ``[Q_b, C_max]`` with pad slots set to ``logit_clamp_value``."""
        q = option_embeddings + self.type_embedding(question_type_ids).unsqueeze(1)
        is_score = (question_type_ids == self.score_type_id).to(q.dtype).unsqueeze(1).unsqueeze(2)
        ord_emb = self.ordinal_proj(ordinal_positions.to(q.dtype).unsqueeze(-1))
        q = q + ord_emb * is_score

        for layer in self.layers:
            q = layer(
                options=q,
                state_hidden=state_hidden,
                state_attention_mask=state_attention_mask,
                option_attention_mask=option_attention_mask,
            )

        raw_logits = self.scorer(self.final_norm(q)).squeeze(-1)
        raw_logits = raw_logits + self.type_bias(question_type_ids).squeeze(-1).unsqueeze(1)
        logits_fp32 = raw_logits.float()
        return logits_fp32.masked_fill(~option_attention_mask.bool(), self.logit_clamp_value)


class _ExternalPrefixProjector(nn.Module):
    """Projects optional external state embeddings into prefix tokens."""

    def __init__(self, external_dim: int, hidden_size: int, num_prefix_tokens: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_prefix_tokens = num_prefix_tokens
        self.proj = nn.Linear(external_dim, num_prefix_tokens * hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, state_embedding: torch.Tensor) -> torch.Tensor:
        bsz = state_embedding.shape[0]
        tokens = self.proj(state_embedding).view(bsz, self.num_prefix_tokens, self.hidden_size)
        return self.norm(tokens)


class OmniDecisionForDecision(PreTrainedModel):
    """Shared-state cross-attention decision model built on ModernBERT."""

    config_class = OmniDecisionConfig
    base_model_prefix = "encoder"
    supports_gradient_checkpointing = True

    def __init__(self, config: OmniDecisionConfig) -> None:
        super().__init__(config)
        self.config = config
        backbone_cfg = config.get_backbone_config()
        self.encoder = ModernBertModel(backbone_cfg)
        hidden_size = backbone_cfg.hidden_size

        self.external_proj = _ExternalPrefixProjector(
            external_dim=config.external_embedding_dim,
            hidden_size=hidden_size,
            num_prefix_tokens=config.num_external_prefix_tokens,
        )
        self.option_pooler = OptionAttentionPooler(hidden_size)
        self.decision_head = DecisionHead(config)
        self.post_init()

    def _set_gradient_checkpointing(
        self, enable: bool = True, gradient_checkpointing_func=None
    ) -> None:
        if hasattr(self.encoder, "gradient_checkpointing_enable") and enable:
            self.encoder.gradient_checkpointing_enable()
        elif hasattr(self.encoder, "gradient_checkpointing_disable") and not enable:
            self.encoder.gradient_checkpointing_disable()

    def encode_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        state_embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode unique states and optionally prepend projected multimodal prefix tokens."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask
        if state_embedding is not None:
            prefix = self.external_proj(state_embedding.to(hidden.dtype))
            hidden = torch.cat([prefix, hidden], dim=1)
            prefix_mask = torch.ones(
                (mask.shape[0], prefix.shape[1]),
                dtype=mask.dtype,
                device=mask.device,
            )
            mask = torch.cat([prefix_mask, mask], dim=1)
        return hidden, mask

    def encode_options(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode unique option texts and attention-pool them to ``[N_opt, d]``."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.option_pooler(hidden, attention_mask)

    def score_questions(
        self,
        state_hidden: torch.Tensor,
        state_attention_mask: torch.Tensor,
        option_embeddings: torch.Tensor,
        option_attention_mask: torch.Tensor,
        question_type_ids: torch.Tensor,
        ordinal_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Score gathered question options against gathered state hidden states."""
        return self.decision_head(
            state_hidden=state_hidden,
            state_attention_mask=state_attention_mask,
            option_embeddings=option_embeddings,
            option_attention_mask=option_attention_mask,
            question_type_ids=question_type_ids,
            ordinal_positions=ordinal_positions,
        )

    def forward(
        self,
        state_input_ids: torch.Tensor,
        state_attention_mask: torch.Tensor,
        option_input_ids: torch.Tensor,
        option_attention_mask: torch.Tensor,
        question_option_indices: torch.Tensor,
        option_attention_mask_q: torch.Tensor,
        question_state_index: torch.Tensor,
        question_type_ids: torch.Tensor,
        ordinal_positions: torch.Tensor,
        state_embedding: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode unique states and unique options once, gather per question, and score."""
        unique_state_hidden, unique_state_mask = self.encode_states(
            input_ids=state_input_ids,
            attention_mask=state_attention_mask,
            state_embedding=state_embedding,
        )
        unique_option_emb = self.encode_options(
            input_ids=option_input_ids,
            attention_mask=option_attention_mask,
        )

        state_hidden_q = unique_state_hidden.index_select(0, question_state_index)
        state_mask_q = unique_state_mask.index_select(0, question_state_index)

        safe_opt_indices = question_option_indices.clamp(min=0)
        q_count, c_max = safe_opt_indices.shape
        option_emb_q = unique_option_emb.index_select(0, safe_opt_indices.view(-1)).view(
            q_count, c_max, -1
        )

        logits = self.score_questions(
            state_hidden=state_hidden_q,
            state_attention_mask=state_mask_q,
            option_embeddings=option_emb_q,
            option_attention_mask=option_attention_mask_q,
            question_type_ids=question_type_ids,
            ordinal_positions=ordinal_positions,
        )
        return {"logits": logits}

    @classmethod
    def from_pretrained_backbone(
        cls,
        backbone_name_or_path: str,
        config: OmniDecisionConfig | None = None,
        torch_dtype: torch.dtype | None = None,
    ) -> OmniDecisionForDecision:
        """Load a pretrained encoder strictly, rejecting missing or unexpected encoder keys."""
        load_kwargs: dict[str, Any] = {"output_loading_info": True}
        if torch_dtype is not None:
            load_kwargs["torch_dtype"] = torch_dtype

        encoder, loading_info = AutoModel.from_pretrained(backbone_name_or_path, **load_kwargs)
        missing_keys = list(loading_info.get("missing_keys", []))
        unexpected_keys = list(loading_info.get("unexpected_keys", []))

        if missing_keys:
            raise RuntimeError(
                f"Backbone {backbone_name_or_path!r} has missing keys: {missing_keys}"
            )

        disallowed_unexpected = [
            key for key in unexpected_keys if not key.startswith(_ALLOWED_UNEXPECTED_PREFIXES)
        ]
        if disallowed_unexpected:
            raise RuntimeError(
                f"Backbone {backbone_name_or_path!r} has unexpected encoder keys: "
                f"{disallowed_unexpected}"
            )

        if config is None:
            config = OmniDecisionConfig(
                backbone_name_or_path=backbone_name_or_path,
                backbone_config=encoder.config.to_dict(),
            )
        else:
            config = OmniDecisionConfig(**config.to_dict())
            config.backbone_name_or_path = backbone_name_or_path
            config.backbone_config = encoder.config.to_dict()

        model = cls(config)
        model.encoder = encoder
        if torch_dtype is not None:
            model.external_proj.to(dtype=torch_dtype)
            model.option_pooler.to(dtype=torch_dtype)
            model.decision_head.to(dtype=torch_dtype)

        enc_params = sum(p.numel() for p in model.encoder.parameters())
        head_params = (
            sum(p.numel() for p in model.external_proj.parameters())
            + sum(p.numel() for p in model.option_pooler.parameters())
            + sum(p.numel() for p in model.decision_head.parameters())
        )
        logger.info(
            "Loaded backbone %s (encoder_params=%d, head_params=%d, ignored_unexpected=%s)",
            backbone_name_or_path,
            enc_params,
            head_params,
            unexpected_keys,
        )
        return model
