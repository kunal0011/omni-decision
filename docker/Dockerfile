FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install .

FROM python:3.11-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMNI_DECISION_BACKEND=onnx \
    OMNI_DECISION_PRECISION=int8 \
    OMNI_DECISION_HOST=0.0.0.0 \
    OMNI_DECISION_PORT=8000 \
    OMNI_DECISION_MODEL_DIR=/models/omni-decision-v1

COPY --from=builder /opt/venv /opt/venv

RUN groupadd --system appuser \
    && useradd --system --gid appuser --home-dir /app --create-home appuser \
    && mkdir -p /models \
    && chown -R appuser:appuser /app /models

WORKDIR /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('OMNI_DECISION_PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3).read()"

ENTRYPOINT ["omni-decision-serve"]
