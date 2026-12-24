"""Pydantic v2 request and response schemas for the OmniDecision API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

QuestionType = Literal["boolean", "noul", "choice", "routing", "score", "multi_label"]
RouteMode = Literal["threshold", "conformal"]

_ALLOWED_CONFORMAL_ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.20)
_ALLOWED_BOOLEAN_KEYS: frozenset[str] = frozenset({"false", "true"})


class QuestionInput(BaseModel):
    """Single typed decision question attached to a state."""

    type: QuestionType
    instructions: str
    criteria: dict[str, str] | list[str] | None = None

    @model_validator(mode="after")
    def _validate_criteria(self) -> QuestionInput:
        qtype = self.type
        criteria = self.criteria

        if qtype in {"boolean", "noul"}:
            if criteria is not None:
                if not isinstance(criteria, dict):
                    raise ValueError(
                        f"Question type {qtype!r} expects criteria to be a dict with optional "
                        "'false'/'true' keys or null."
                    )
                unknown = set(criteria.keys()) - _ALLOWED_BOOLEAN_KEYS
                if unknown:
                    raise ValueError(
                        f"Question type {qtype!r} only accepts 'false'/'true' criteria keys; "
                        f"got unexpected keys: {sorted(unknown)}."
                    )
        elif qtype in {"choice", "routing"}:
            if not isinstance(criteria, dict) or len(criteria) < 2:
                raise ValueError(
                    f"Question type {qtype!r} requires a criteria dict with at least 2 options."
                )
        elif qtype == "score":
            if not isinstance(criteria, list) or len(criteria) < 2:
                raise ValueError(
                    "Question type 'score' requires a criteria list with at least 2 rubric strings."
                )
        elif qtype == "multi_label" and (not isinstance(criteria, dict) or len(criteria) < 1):
            raise ValueError(
                "Question type 'multi_label' requires a criteria dict with at least 1 label."
            )

        return self


class DecideRequest(BaseModel):
    """Single-state, multi-question decision request (JEV/Laya compatible)."""

    state: str | dict[str, Any] | list[Any]
    questions: dict[str, QuestionInput] = Field(..., min_length=1, max_length=64)
    abstain_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    conformal_alpha: float = Field(default=0.10)
    route_mode: RouteMode = "threshold"
    multi_label_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("conformal_alpha")
    @classmethod
    def _validate_conformal_alpha(cls, value: float) -> float:
        if isinstance(value, bool) or value not in _ALLOWED_CONFORMAL_ALPHAS:
            raise ValueError(
                f"conformal_alpha must be one of {_ALLOWED_CONFORMAL_ALPHAS}, got {value!r}."
            )
        return float(value)


class DecisionOutput(BaseModel):
    """Decoded calibrated decision payload for one question."""

    type: str
    decision: bool | str | list[str]
    noul: float | None = None
    expected_score: float | None = None
    normalized_score: float | None = None
    probabilities: dict[str, float]
    confidence: float
    prediction_set: list[str] | None = None
    abstain: bool
    route: Literal["auto", "review"]
    temperature: float


class DecideResponse(BaseModel):
    """Response payload for ``POST /v1/decide``."""

    model: str
    latency_ms: float
    decisions: dict[str, DecisionOutput]


class BatchDecideRequest(BaseModel):
    """Batch request containing 1..32 independent decision requests."""

    requests: list[DecideRequest] = Field(..., min_length=1, max_length=32)


class BatchDecideResponse(BaseModel):
    """Response payload for ``POST /v1/decide/batch``."""

    responses: list[DecideResponse]


class HealthResponse(BaseModel):
    """Health and option-cache telemetry payload for ``GET /health``."""

    status: str
    backend: str
    precision: str
    providers: list[str]
    model_id: str
    option_cache_size: int
    option_cache_hits: int = 0
    option_cache_misses: int = 0
