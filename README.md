# OmniDecision

**Non-autoregressive System 1 Decision Model & Production ONNX Runtime API** built on `answerdotai/ModernBERT-large`.

OmniDecision evaluates an arbitrary application `state` (plain text or structured JSON) against `1..N` typed questions in a **single shared-state forward pass**, returning mathematically calibrated probabilities, discrete decisions, split conformal prediction sets, and abstention/routing signals.

- **Model (Hugging Face Hub):** [`kunal0011/omni-decision-v1`](https://huggingface.co/kunal0011/omni-decision-v1) (private until all release gates pass)
- **Repository:** `https://github.com/kunal0011/omni-decision.git`
- **License:** [Apache-2.0](LICENSE)

---

## Key Features

- **Amortized multi-question inference:** Encodes `state` once per request and scores all questions and candidate options in parallel via a 2-layer cross-attention + option-to-option self-attention `DecisionHead`.
- **Four typed primitives (with aliases):**
  - `boolean` (alias: `noul`) — calibrated `P(true)` / `P(false)` and discrete boolean decision
  - `choice` (alias: `routing`) — calibrated distribution over **arbitrary** candidate sets (`2` to `150+` options, no fixed slot cap)
  - `score` — ordinal rubric levels `0..C-1` plus `expected_score` and `normalized_score`
  - `multi_label` — independent calibrated sigmoid probabilities per label with configurable threshold
- **Honest probabilities & abstention:** Trained with proper scoring rules (KL on empirical soft distributions, Brier-regularized CE/BCE, squared EMD / Ranked Probability Score for ordinals), then calibrated on held-out `cal` splits with bucketed temperature scaling and split conformal prediction (`LAC`).
- **3-graph shared-backbone ONNX bundle (zero backbone duplication):**
  - `backbone_encoder.onnx` (shared by both states and options)
  - `option_pooler.onnx` (tiny learned-query attention pooler, kept in FP32)
  - `decision_head.onnx` (cross-attention + option self-attention + FP32 masked logits)
  - Exported in FP32, FP16 (GPU), and INT8 dynamic-quantized (CPU) with LRU option-embedding caching.
- **Production API & Docker:** FastAPI + Pydantic v2 service exposing `POST /v1/decide`, `POST /v1/decide/batch`, `GET /health`, and `GET /metrics` (Prometheus text exposition).

---

## Architecture

| Component | Details |
|---|---|
| Backbone | `answerdotai/ModernBERT-large` (Apache-2.0, 395M params, `hidden_size=1024`, `max_position_embeddings=8192`) |
| Option Encoder | Shared backbone + option-first protected templates (60% budget reserved for option/rubric span) + learned-query `OptionAttentionPooler` |
| Decision Head | 2 Pre-Norm Decision Blocks (`CrossMHA` → `SelfMHA` over options → `GELU` FFN), type & ordinal embeddings, FP32-safe `-1e9` masking (~25M params) |
| Multimodal Hook | Optional `external_proj` prefix projector (`external_embedding_dim=1024`, `num_external_prefix_tokens=4`), bypassed cleanly in text-only forward & ONNX graphs |
| Training Curriculum | Stage 1: `8,000` steps (`max_state_length=1024`, `lr=2e-5/2e-4`) → Stage 2: `1,500` steps (`max_state_length=2048`, `lr=5e-6/5e-5`), `bf16` + token-budgeted microbatching (`16,384` tokens) + per-microbatch option deduplication |

Full design details live in [`docs/superpowers/specs/2026-12-24-omni-decision-v1-design.md`](docs/superpowers/specs/2026-12-24-omni-decision-v1-design.md).

---

## Release Gates & Benchmark Targets

Model artifacts are evaluated automatically by `omni-decision-eval` against Spec §9.2 release gates. Overall accuracy and ECE are **macro-averaged across single-label datasets**. Trained v1 checkpoint metrics will populate `eval_report.json` on Hugging Face Hub after running the Colab Ultra notebooks. If any mandatory gate fails, `publish_to_hf_hub` keeps the HF Hub repository **private** (`gates_passed: false`).

| Gate Key | Metric | Threshold | Baseline / Notes |
|---|---|---|---|
| `overall_macro_accuracy` | Macro-avg in-domain accuracy (single-label) | `>= 0.80` | Mandatory |
| `typed_decisions_accuracy` | `typed-decisions` held-out accuracy | `>= 0.72` | Mandatory |
| `overall_macro_ece` | Macro-avg calibrated ECE (15 bins) | `<= 0.04` | Mandatory |
| `typed_decisions_ece` | `typed-decisions` calibrated ECE | `<= 0.05` | Mandatory |
| `boolean_auroc` | Boolean AUROC (`boolq`, `halueval`, `aegis_safety`) | `>= 0.88` | Mandatory |
| `helpsteer2_mae` | `HelpSteer2` expected-value MAE (0–4 scale) | `<= 0.85` | Mandatory |
| `selective_acc_50` | Selective accuracy @ 50% coverage | `>= 0.92` | Mandatory |
| `onnx_fp32_max_abs_diff` | ONNX FP32 vs PyTorch FP32 max logit abs diff | `<= 1e-4` | Mandatory |
| `onnx_int8_top1_agreement` | ONNX INT8 vs PyTorch top-1 agreement | `>= 0.985` | Mandatory |
| `onnx_int8_ece_delta` | ONNX INT8 calibrated ECE delta vs PyTorch | `<= 0.015` | Mandatory |
| `gpu_fp16_p50_ms` | GPU FP16 ORT p50 (256 tok, cached options, 1 Q) | `<= 20.0 ms` | Colab A100 / H100 / L4 |
| `cpu_int8_p50_ms` | CPU INT8 ORT p50 (256 tok, cached options, 1 Q) | `<= 60.0 ms` | ≥8-core AVX-512/VNNI or Apple M-series |

Additional zero-shot & OOD evaluations (never trained on):
- `massive_zs` (`SetFit/amazon_massive_intent_en-US`, 60-intent routing)
- `arc_challenge_zs` (`allenai/ai2_arc`, 4-way science reasoning)
- `clinc_oos_abstention` (`clinc/clinc_oos`, in-scope vs out-of-scope abstention AUROC)

---

## Installation

```bash
git clone https://github.com/kunal0011/omni-decision.git
cd omni-decision
pip install -e ".[dev]"
```

For GPU FP16 ONNX export (`convert_onnx_fp16`), also install `onnxconverter-common`:

```bash
pip install onnxconverter-common
```

---

## Quickstart

### 1. Hugging Face `AutoModel` (`trust_remote_code=True`)

```python
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

repo_id = "kunal0011/omni-decision-v1"
config = AutoConfig.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True).eval()
tokenizer = AutoTokenizer.from_pretrained(repo_id)

from omni_decision.processing_omni_decision import (
    DecisionExample,
    QuestionSpec,
    collate_decision_batch,
    format_option_texts,
)

keys, texts = format_option_texts(
    "routing",
    "Which team should handle this ticket?",
    {
        "billing": "Payment, duplicate charge, or refund issues.",
        "technical": "Bugs or outages.",
        "general": "Account or general inquiries.",
    },
)
example = DecisionExample(
    example_id="demo_1",
    dataset_id="demo",
    state={"subject": "Refund request", "body": "Charged twice for order #9912."},
    questions=[
        QuestionSpec(
            key="queue",
            qtype="choice",
            requested_type="routing",
            instructions="Which team should handle this ticket?",
            option_keys=keys,
            option_texts=texts,
            ordinal_positions=[0.0] * len(keys),
        )
    ],
)
batch = collate_decision_batch([example], tokenizer, max_state_length=2048, max_option_length=128)
model_input_keys = (
    "state_input_ids",
    "state_attention_mask",
    "option_input_ids",
    "option_attention_mask",
    "question_option_indices",
    "option_attention_mask_q",
    "question_state_index",
    "question_type_ids",
    "ordinal_positions",
    "state_embedding",
)
model_inputs = {k: v for k, v in batch.items() if k in model_input_keys}
with torch.no_grad():
    logits = model(**model_inputs)["logits"]
print(logits)
```

### 2. Modular ONNX Runtime (`OnnxDecisionEngine`)

```python
from transformers import AutoTokenizer
from omni_decision.runtime import OnnxDecisionEngine

model_dir = "./hf_staged"  # or downloaded snapshot of kunal0011/omni-decision-v1
engine = OnnxDecisionEngine(
    onnx_dir=f"{model_dir}/onnx/int8",  # or onnx/fp16 on CUDA, onnx/fp32
    tokenizer=AutoTokenizer.from_pretrained(model_dir),
    calibration=f"{model_dir}/calibration.json",
    precision="int8",
)

result = engine.decide(
    state={"subject": "Refund request", "body": "Charged twice for order #9912."},
    questions={
        "needs_escalation": {
            "type": "boolean",
            "instructions": "Does this ticket require urgent human escalation?",
            "criteria": {
                "false": "Standard automated resolution is fine.",
                "true": "Requires human billing review.",
            },
        },
        "queue": {
            "type": "routing",
            "instructions": "Which team should handle this ticket?",
            "criteria": {
                "billing": "Payment, duplicate charge, or refund issues.",
                "technical": "Bugs or outages.",
                "general": "Account or general inquiries.",
            },
        },
        "severity": {
            "type": "score",
            "instructions": "How severe is the customer impact?",
            "criteria": ["None", "Low", "Medium", "High", "Critical"],
        },
    },
    abstain_threshold=0.5,
    conformal_alpha=0.10,
    route_mode="threshold",
)
print(result["decisions"])
```

### 3. FastAPI Decision API (`omni-decision-serve`)

```bash
omni-decision-serve \
  --model-dir ./hf_staged \
  --backend onnx \
  --precision int8 \
  --host 0.0.0.0 \
  --port 8000
```

Query `POST /v1/decide`:

```bash
curl -s http://localhost:8000/v1/decide \
  -H "Content-Type: application/json" \
  -d '{
    "state": {"subject": "Refund request", "body": "Charged twice for order #9912."},
    "questions": {
      "needs_escalation": {
        "type": "boolean",
        "instructions": "Does this ticket require urgent human escalation?"
      },
      "queue": {
        "type": "routing",
        "instructions": "Which team should handle this ticket?",
        "criteria": {
          "billing": "Payment, duplicate charge, or refund issues.",
          "technical": "Bugs or outages.",
          "general": "Account or general inquiries."
        }
      }
    }
  }' | python -m json.tool
```

Endpoints:
- `POST /v1/decide` — evaluate one `state` against `1..64` typed `questions`
- `POST /v1/decide/batch` — evaluate `1..32` requests sharing a batched state pass
- `GET /health` — runtime backend, precision, active ORT providers, and cache size
- `GET /metrics` — Prometheus metrics (`omni_decision_requests_total`, latency histogram, cache hits/misses, abstentions)

### 4. Docker

```bash
docker build -f docker/Dockerfile -t omni-decision-api .
docker run --rm -p 8000:8000 \
  -v "$(pwd)/hf_staged:/models/omni-decision-v1:ro" \
  -e OMNI_DECISION_BACKEND=onnx \
  -e OMNI_DECISION_PRECISION=int8 \
  omni-decision-api
```

---

## Colab Ultra Training Notebooks

Two self-contained notebooks run the full pipeline on Colab A100 (40GB / 80GB) or H100 within ~60–130 compute units (hard stop if projected CU cost exceeds `250`):

| Notebook | Purpose |
|---|---|
| [`notebooks/01_preflight_and_train.ipynb`](notebooks/01_preflight_and_train.ipynb) | Clean public clone, Google Drive mount, GPU VRAM check, `omni-decision-check-data --live --samples 5`, strict `from_pretrained_backbone` key check, 5-step smoke dry run + CU cost gate, Stage 1 (`8,000` steps) → Stage 2 (`1,500` steps) with `--resume auto`. |
| [`notebooks/02_calibrate_eval_publish.ipynb`](notebooks/02_calibrate_eval_publish.ipynb) | Installs `onnxconverter-common`, mounts Drive, fits `calibration.json` strictly on `cal` splits, evaluates in-domain + zero-shot (`massive_zs`, `arc_challenge_zs`) + `clinc_oos_abstention`, exports 3-graph ONNX FP32/FP16/INT8, runs parity + FP16 `LayerNorm`/`Softmax` safety checks + latency benchmarks, runs `omni-decision-eval`, and publishes to `kunal0011/omni-decision-v1` using Colab Secret `HF_TOKEN` (private by default). |

Open directly in Google Colab:
- [01_preflight_and_train.ipynb](https://colab.research.google.com/github/kunal0011/omni-decision/blob/main/notebooks/01_preflight_and_train.ipynb)
- [02_calibrate_eval_publish.ipynb](https://colab.research.google.com/github/kunal0011/omni-decision/blob/main/notebooks/02_calibrate_eval_publish.ipynb)

---

## CLI Reference

| Command | Description |
|---|---|
| `omni-decision-check-data --offline` / `--live --samples 5` | Validate all 15 dataset adapters against local JSONL fixtures or live HF Hub streams. |
| `omni-decision-train --config configs/stage1_a100.yaml --resume auto` | Run token-budgeted `bf16` training with live flushed logs and atomic checkpoints (`--smoke`, `--init-from`, `--max-steps`, `--output-dir`). |
| `omni-decision-eval --predictions ... --calibration ... --onnx-parity ... --latency ...` | Compute calibrated metrics, macro averages, zero-shot/OOS stats, and Spec §9.2 release gates. |
| `omni-decision-export --model-dir ... --output-dir ... --calibration ... --eval-report ...` | Export 3-graph ONNX FP32/FP16/INT8, package HF Hub manifest, and optionally `--publish` (`--make-public-if-passed`). |
| `omni-decision-serve --model-dir ... --backend onnx --precision int8` | Launch the FastAPI Decision API via Uvicorn (configurable via `OMNI_DECISION_*` env vars). |

---

## Dataset Mixture

Configured in [`configs/datasets.yaml`](configs/datasets.yaml) (all ungated, Parquet-backed):

- **In-domain (12):** `typed_decisions` (soft KL), `boolq`, `mnli`, `snli`, `halueval`, `aegis_safety`, `banking77` (77 intents), `clinc_oos` (150 in-scope intents), `ag_news`, `helpsteer2` (0–4 multi-Q rubrics), `sst5`, `go_emotions` (28 emotions).
- **Strictly held-out zero-shot & OOS eval (3):** `massive_zs`, `arc_challenge_zs`, `clinc_oos_abstention`.

Per-dataset `stage1_weight` / `stage2_weight` control **per-state sampling probability only**; per-question loss weight is always uniform `1.0`.

---

## Development & Verification

```bash
pytest -v
ruff check src tests
omni-decision-check-data --offline --config configs/datasets.yaml --fixtures-dir tests/fixtures
```

All tests run fast on CPU using tiny synthetic `ModernBertConfig` models and offline fixtures (no multi-GB downloads).

---

## License

Copyright 2026 Kunal Kumar. Licensed under the [Apache License, Version 2.0](LICENSE).
