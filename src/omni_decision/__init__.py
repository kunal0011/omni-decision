"""OmniDecision: non-autoregressive System 1 Decision Model."""

from __future__ import annotations

__all__ = [
    "QUESTION_TYPE_TO_ID",
    "OmniDecisionConfig",
    "OmniDecisionForDecision",
]

__version__ = "0.1.0"


def __getattr__(name: str):
    if name in {"QUESTION_TYPE_TO_ID", "OmniDecisionConfig"}:
        from . import configuration_omni_decision as cfg

        return getattr(cfg, name)
    if name == "OmniDecisionForDecision":
        from .modeling_omni_decision import OmniDecisionForDecision

        return OmniDecisionForDecision
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
