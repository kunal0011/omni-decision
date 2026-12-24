"""FastAPI application factory with Prometheus text exposition."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from typing import Any

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

from ..runtime import DEFAULT_MODEL_ID, DecisionEngine
from .schemas import (
    BatchDecideRequest,
    BatchDecideResponse,
    DecideRequest,
    DecideResponse,
    HealthResponse,
)

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
LATENCY_BUCKETS_MS: tuple[float, ...] = (
    1.0,
    2.5,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
)


class _MetricsCollector:
    """Thread-safe in-process Prometheus 0.0.4 metrics collector."""

    def __init__(self, latency_buckets_ms: Sequence[float] = LATENCY_BUCKETS_MS) -> None:
        self._lock = threading.Lock()
        self._buckets = tuple(float(b) for b in latency_buckets_ms)
        self._bucket_counts = [0] * len(self._buckets)
        self._latency_sum_ms = 0.0
        self._latency_count = 0
        self._requests_total = 0
        self._abstentions_total = 0

    def record(
        self,
        *,
        num_requests: int,
        latency_ms: float,
        num_abstentions: int,
    ) -> None:
        with self._lock:
            self._requests_total += num_requests
            self._abstentions_total += num_abstentions
            self._latency_sum_ms += latency_ms
            self._latency_count += 1
            for idx, bound in enumerate(self._buckets):
                if latency_ms <= bound:
                    self._bucket_counts[idx] += 1

    def render(self, *, cache_hits: int, cache_misses: int) -> str:
        with self._lock:
            requests_total = self._requests_total
            abstentions_total = self._abstentions_total
            latency_sum = self._latency_sum_ms
            latency_count = self._latency_count
            bucket_counts = list(self._bucket_counts)

        lines = [
            "# HELP omni_decision_requests_total Total decision requests processed.",
            "# TYPE omni_decision_requests_total counter",
            f"omni_decision_requests_total {requests_total}",
            "# HELP omni_decision_latency_ms Decision endpoint latency in milliseconds.",
            "# TYPE omni_decision_latency_ms histogram",
        ]
        for bound, count in zip(self._buckets, bucket_counts):
            lines.append(f'omni_decision_latency_ms_bucket{{le="{bound}"}} {count}')
        lines.extend(
            [
                f'omni_decision_latency_ms_bucket{{le="+Inf"}} {latency_count}',
                f"omni_decision_latency_ms_sum {latency_sum:.6f}",
                f"omni_decision_latency_ms_count {latency_count}",
                "# HELP omni_decision_option_cache_hits_total Option embedding LRU cache hits.",
                "# TYPE omni_decision_option_cache_hits_total counter",
                f"omni_decision_option_cache_hits_total {cache_hits}",
                "# HELP omni_decision_option_cache_misses_total Option embedding LRU cache misses.",
                "# TYPE omni_decision_option_cache_misses_total counter",
                f"omni_decision_option_cache_misses_total {cache_misses}",
                "# HELP omni_decision_abstentions_total Total question decisions routed to review.",
                "# TYPE omni_decision_abstentions_total counter",
                f"omni_decision_abstentions_total {abstentions_total}",
            ]
        )
        return "\n".join(lines) + "\n"


def _count_abstentions(decisions: dict[str, Any]) -> int:
    return sum(1 for item in decisions.values() if item.get("abstain"))


def create_app(engine: DecisionEngine, model_id: str = DEFAULT_MODEL_ID) -> FastAPI:
    """Create a FastAPI application serving ``engine`` over HTTP."""
    app = FastAPI(title="OmniDecision API", version="0.1.0")
    metrics = _MetricsCollector()

    app.state.engine = engine
    app.state.model_id = model_id
    app.state.metrics = metrics

    @app.post(
        "/v1/decide",
        response_model=DecideResponse,
        response_model_exclude_unset=True,
    )
    def decide(req: DecideRequest) -> DecideResponse:
        questions = {k: v.model_dump() for k, v in req.questions.items()}
        t0 = time.perf_counter()
        result = engine.decide(
            state=req.state,
            questions=questions,
            abstain_threshold=req.abstain_threshold,
            conformal_alpha=req.conformal_alpha,
            route_mode=req.route_mode,
            multi_label_threshold=req.multi_label_threshold,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics.record(
            num_requests=1,
            latency_ms=elapsed_ms,
            num_abstentions=_count_abstentions(result["decisions"]),
        )
        return DecideResponse.model_validate(result)

    @app.post(
        "/v1/decide/batch",
        response_model=BatchDecideResponse,
        response_model_exclude_unset=True,
    )
    def decide_batch(batch_req: BatchDecideRequest) -> BatchDecideResponse:
        payloads = [
            {
                "state": req.state,
                "questions": {k: v.model_dump() for k, v in req.questions.items()},
                "abstain_threshold": req.abstain_threshold,
                "conformal_alpha": req.conformal_alpha,
                "route_mode": req.route_mode,
                "multi_label_threshold": req.multi_label_threshold,
            }
            for req in batch_req.requests
        ]
        t0 = time.perf_counter()
        results = engine.decide_batch(payloads)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        abstentions = sum(_count_abstentions(item["decisions"]) for item in results)
        metrics.record(
            num_requests=len(results),
            latency_ms=elapsed_ms,
            num_abstentions=abstentions,
        )
        return BatchDecideResponse(
            responses=[DecideResponse.model_validate(item) for item in results]
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        info = dict(engine.health())
        info["model_id"] = model_id
        return HealthResponse.model_validate(info)

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> PlainTextResponse:
        info = engine.health()
        body = metrics.render(
            cache_hits=int(info.get("option_cache_hits", 0)),
            cache_misses=int(info.get("option_cache_misses", 0)),
        )
        return PlainTextResponse(content=body, media_type=PROMETHEUS_CONTENT_TYPE)

    return app
