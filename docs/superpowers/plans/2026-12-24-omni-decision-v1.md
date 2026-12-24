# OmniDecision v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, evaluate, ONNX-export, package, and ship **OmniDecision v1** (`kunal0011/omni-decision-v1` / `kunal0011/omni-decision`) — an Apache-2.0, non-autoregressive System 1 Decision Model on `answerdotai/ModernBERT-large`, complete with a preflight-verified streaming data pipeline, Colab Ultra A100/H100 training notebooks, bucketed temperature + split conformal calibration, a 3-graph shared-backbone ONNX Runtime engine, and a production FastAPI Decision API.

**Architecture:** `OmniDecisionForDecision` encodes each `state` once through a shared `ModernBERT-large` backbone (with an optional `state_embedding` prefix projection hook for `kunal0011/omni-embed-v1`), encodes each question's options with the **same** backbone weights + a learned query attention pooler, and scores all options in parallel via a 2-layer Pre-Norm `DecisionHead` (cross-attention over state, option-to-option self-attention, GELU FFN, scalar scorer). Training uses strictly proper scoring losses with sampling-only dataset weights, token-budgeted dynamic microbatching, and per-microbatch option deduplication; serving exports a single shared `backbone_encoder.onnx` + FP32 `option_pooler.onnx` + `decision_head.onnx` wrapped by `OnnxDecisionEngine` and FastAPI.

**Tech Stack:** Python `>= 3.11`, PyTorch, Hugging Face `transformers`, `datasets`, `safetensors`, `huggingface-hub`, `onnx`, `onnxruntime`, `numpy`, `scipy`, `pyyaml`, `tqdm`, `fastapi`, `pydantic>=2`, `uvicorn`, `pytest`, `httpx`, `ruff`, Docker.

**Spec:** [docs/superpowers/specs/2026-12-24-omni-decision-v1-design.md](../specs/2026-12-24-omni-decision-v1-design.md)

---

## Global Constraints

- **Python & License:** `requires-python = ">=3.11"`, Apache-2.0 license, package root `src/omni_decision/`.
- **Backbone & Loading:** Default `answerdotai/ModernBERT-large` (`hidden_size=1024`, `num_hidden_layers=28`, `num_attention_heads=16`, `max_position_embeddings=8192`). `from_pretrained_backbone` must assert `len(missing_keys) == 0` and allow only MLM decoder keys (`head.*`, `decoder.*`, `lm_head.*`) in `unexpected_keys`.
- **Head Activation & Masking:** `head_ffn_act="gelu"` (not SwiGLU) for universal fast ONNX INT8 support. All loss calculations and padding masks run in `float32`, clamping invalid option logits to `-1e9`.
- **Loss & Weighting:** Uniform unit loss weight (`1.0`) per question. Per-dataset `weight` values in `configs/datasets.yaml` control **per-state sampling probability only**.
- **ONNX Contract (Zero Backbone Duplication):** Export opset 17 graphs `backbone_encoder.onnx`, `option_pooler.onnx` (always kept FP32 even in `int8/`), and `decision_head.onnx` (`logits` output always `float32`).
- **Curriculum & Budget:** Stage 1 = `8,000` steps (`max_state_length=1024`), Stage 2 = `1,500` steps (`max_state_length=2048`), `max_option_length=96`, `max_train_options=12`, effective batch `64` states, `max_tokens_per_microbatch=16384`. Hard CU ceiling `250` CUs — keep end-to-end gradients and scale `max_steps` down if projected higher.
- **Test Hygiene:** Zero multi-GB downloads in `pytest` — all tests use tiny synthetic `ModernBertConfig` (`hidden_size=64`, `num_hidden_layers=2`, `num_attention_heads=4`, `intermediate_size=128`, `vocab_size=1024`, `max_position_embeddings=256`) and committed JSONL fixtures.
- **Linting:** `ruff check` with `line-length = 100`, `target-version = "py311"`.
- **Secrets & Publishing:** Never embed tokens/PATs in URLs, git config, notebooks, or logs. Use `HF_TOKEN` from environment / Colab Secrets. Failed release gates still upload **privately** with `"gates_passed": false` and block flipping repo visibility to public.
- **Canonical Console Scripts:** `omni-decision-check-data`, `omni-decision-train`, `omni-decision-eval`, `omni-decision-export`, `omni-decision-serve`.

---

## Review Focus

1. **Long `instructions` truncating candidate option keys/rubrics:** With `max_option_length=96` (train) / `128` (serve), naive right-truncation destroys the option label. Option-first formatting must protect `>= 60%` of `max_option_length` for the prefix + option/rubric span and tail-truncate only `Q: {instructions}`. *(Pinned in Task 2: `test_long_instructions_preserve_option_and_rubric_span`.)*
2. **Empty conformal prediction sets & small calibration buckets:** On extreme OOD inputs every option can exceed `q_hat`; `prediction_set` must fall back to `[argmax_key]`. Buckets with `< 50` calibration samples must fall back to parent primitive temperature, then `1.0`. *(Pinned in Task 4: `test_conformal_set_never_empty_and_small_bucket_fallback`.)*
3. **Dirty/partial Hugging Face dataset rows:** Real streams contain `snli` rows with `label == -1`, `aegis_safety` rows with null labels, and occasional `typed_decisions` rows missing `probabilities` dicts. Adapters must filter invalid rows cleanly and fall back to hard-label CE/Brier when `probabilities` is absent. *(Pinned in Task 5: `test_adapters_handle_missing_labels_and_soft_target_fallback`.)*
4. **Interrupted checkpoints & microbatch token overflow:** Crashes mid-write must not corrupt `latest/`, and large multi-question states must split into microbatches respecting `max_tokens_per_microbatch`. *(Pinned in Task 6: `test_atomic_checkpoint_and_resume_recovery`, `test_token_budget_splits_large_microbatches`.)*
5. **Large multi-question requests, concurrent cache access & API validation:** Requests with `> 16` questions must chunk `decision_head.onnx` calls cleanly without memory blowup, concurrent threads must share the LRU option cache safely, and the API must reject `< 2` choices or `> 64` questions while accepting `noul`/`routing` aliases. *(Pinned in Task 9: `test_onnx_engine_chunks_large_question_batches_and_caches_options`, Task 10: `test_api_validation_and_aliases`.)*

---

## File Structure

| Path | Responsibility |
|---|---|
| `pyproject.toml`, `.gitignore`, `LICENSE` | Package metadata, dependencies, 5 console scripts, ruff/pytest config, Apache-2.0 license |
| `src/omni_decision/__init__.py` | Public package exports (`OmniDecisionConfig`, `OmniDecisionForDecision`, etc.) |
| `src/omni_decision/configuration_omni_decision.py` | `OmniDecisionConfig` (`PretrainedConfig`, `model_type="omni_decision"`, `auto_map`) |
| `src/omni_decision/modeling_omni_decision.py` | `OptionAttentionPooler`, `DecisionBlock`, `DecisionHead`, `OmniDecisionForDecision` (strict loader + optional multimodal hook) |
| `src/omni_decision/processing_omni_decision.py` | State/option canonicalization, option-first templates, budget-protected tokenization, deduplicated microbatch collation |
| `src/omni_decision/losses.py` | Float32 strictly proper multi-task losses (soft KL+Brier, hard CE+Brier, ordinal CE/KL+squared EMD, multi-label BCE+MSE) |
| `src/omni_decision/calibration.py` | Per-bucket L-BFGS temperature scaling, split conformal `LAC` quantiles, `abstain`/`route`, `calibration.json` I/O |
| `configs/datasets.yaml` | Verified 12 train + 3 zero-shot eval dataset registry with sampling-only S1/S2 weights |
| `src/omni_decision/data.py` | Deterministic hash splits, 12+3 HF adapters, `DecisionExample` schema, weighted mixture sampler, `omni-decision-check-data` CLI |
| `configs/smoke_cpu.yaml`, `stage1_a100.yaml`, `stage2_a100.yaml` | Training hyperparameters for CPU smoke test, Stage 1 (`8,000` steps), Stage 2 (`1,500` steps) |
| `src/omni_decision/trainer.py` | Token-budgeted `bf16` trainer, live `flush=True` + JSONL logging, atomic checkpoints, `best/` raw cal-loss selection, `omni-decision-train` |
| `src/omni_decision/evaluation.py` | Accuracy/Macro-F1/AUROC/Brier/MAE/QWK/ECE/MCE/NLL/selective/conformal/OOS metrics, latency benchmark, release gates, `omni-decision-eval` |
| `src/omni_decision/export_and_publish.py` | 3-graph ONNX opset-17 export (FP32/FP16/INT8), numerical parity verification, HF Hub packager & private-on-fail upload, `omni-decision-export` |
| `src/omni_decision/runtime.py` | Thread-safe `OnnxDecisionEngine` (LRU option cache, 16-Q chunking) and `PyTorchDecisionEngine` fallback |
| `src/omni_decision/api/{__init__,schemas,app,server}.py` | Pydantic v2 JEV/Laya schemas, FastAPI app (`/v1/decide`, `/v1/decide/batch`, `/health`, `/metrics`), `omni-decision-serve` CLI |
| `docker/Dockerfile` | Multi-stage non-root Python 3.11-slim image with `/health` check |
| `notebooks/01_preflight_and_train.ipynb`, `02_calibrate_eval_publish.ipynb` | Colab Ultra A100/H100 training and calibrate/eval/export/publish notebooks |
| `README.md` | Quickstart, architecture summary, API usage, release gates, Apache-2.0 license |
| `tests/` | Fast synthetic CPU TDD test suite + tiny offline JSONL fixtures (`tests/fixtures/*.jsonl`) |

---

### Task 1: Project Scaffolding, `OmniDecisionConfig` & `OmniDecisionForDecision`

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `LICENSE`, `src/omni_decision/__init__.py`
- Create: `src/omni_decision/configuration_omni_decision.py`
- Create: `src/omni_decision/modeling_omni_decision.py`
- Create: `tests/conftest.py`, `tests/test_config_and_modeling.py`

**Interfaces:**
- Consumes: `transformers` (`PretrainedConfig`, `PreTrainedModel`, `AutoModel`, `ModernBertConfig`, `ModernBertModel`), `torch.nn`
- Produces:
  - `QUESTION_TYPE_TO_ID: dict[str, int] = {"boolean": 0, "noul": 0, "choice": 1, "routing": 1, "score": 2, "multi_label": 3}`
  - `OmniDecisionConfig(PretrainedConfig)` with `model_type = "omni_decision"`, `auto_map`, and all fields from Spec §4.1 (`backbone_name_or_path`, `backbone_config`, `head_num_layers`, `head_num_heads`, `head_ffn_dim`, `head_ffn_act="gelu"`, `head_dropout`, `num_question_types=4`, `external_embedding_dim=1024`, `num_external_prefix_tokens=4`, `max_state_length=2048`, `max_option_length=128`, `multi_label_threshold=0.5`, `abstain_threshold=0.5`, `logit_clamp_value=-1e9`).
  - `OptionAttentionPooler(hidden_size: int)` with `forward(last_hidden_state: Tensor, attention_mask: Tensor) -> Tensor` (`[N, L, d], [N, L] -> [N, d]`)
  - `DecisionHead(config: OmniDecisionConfig)` with `forward(state_hidden: Tensor, state_attention_mask: Tensor, option_embeddings: Tensor, option_attention_mask: Tensor, question_type_ids: Tensor, ordinal_positions: Tensor) -> Tensor` returning `float32` logits `[Q_b, C_max]` with pad positions set to `config.logit_clamp_value`.
  - `OmniDecisionForDecision(PreTrainedModel)` with:
    - `encode_states(input_ids: Tensor, attention_mask: Tensor, state_embedding: Tensor | None = None) -> tuple[Tensor, Tensor]`
    - `encode_options(input_ids: Tensor, attention_mask: Tensor) -> Tensor`
    - `score_questions(state_hidden: Tensor, state_attention_mask: Tensor, option_embeddings: Tensor, option_attention_mask: Tensor, question_type_ids: Tensor, ordinal_positions: Tensor) -> Tensor`
    - `forward(state_input_ids, state_attention_mask, option_input_ids, option_attention_mask, question_option_indices, option_attention_mask_q, question_state_index, question_type_ids, ordinal_positions, state_embedding=None) -> dict[str, Tensor]` (returns `{"logits": Tensor}` where `state_input_ids` is encoded **once** per unique state and gathered by `question_state_index`, and unique options are encoded once and gathered by `question_option_indices`).
    - `@classmethod def from_pretrained_backbone(cls, backbone_name_or_path: str, config: OmniDecisionConfig | None = None, torch_dtype=None) -> "OmniDecisionForDecision"`
  - Shared pytest fixtures in `tests/conftest.py`: `tiny_config() -> OmniDecisionConfig`, `tiny_model(tiny_config) -> OmniDecisionForDecision`, `tiny_tokenizer()` (in-memory `PreTrainedTokenizerFast` with `WordLevel` vocab of size 1024, zero network downloads).

- [ ] **Step 1: Create project scaffolding (`pyproject.toml`, `.gitignore`, `LICENSE`, `src/omni_decision/__init__.py`)**
  - Mirror `kunal0011/omni-embed` conventions: setuptools `src/` layout, `requires-python = ">=3.11"`, dependencies (`torch`, `transformers`, `datasets`, `safetensors`, `huggingface-hub`, `onnx`, `onnxruntime`, `numpy`, `scipy`, `pyyaml`, `tqdm`, `fastapi`, `pydantic>=2`, `uvicorn`), optional `dev = ["pytest", "httpx", "ruff"]`, all 5 `[project.scripts]`, `[tool.pytest.ini_options] testpaths = ["tests"]`, `[tool.ruff] line-length = 100 target-version = "py311"`.
  - `.gitignore`: ignore `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `*.egg-info/`, `dist/`, `build/`, `runs/`, `checkpoints/`, `*.onnx`, `*.safetensors`, `.env`, `.DS_Store`.
  - `LICENSE`: standard Apache-2.0 text.
  - Install package in editable dev mode: `uv pip install -e ".[dev]"` (or verify existing env).

- [ ] **Step 2: Write failing tests in `tests/conftest.py` and `tests/test_config_and_modeling.py`**
  - `test_config_roundtrip_and_auto_map`: verify `model_type == "omni_decision"`, `head_ffn_act == "gelu"`, `auto_map` has `AutoConfig` and `AutoModel`, JSON `to_dict()` / `from_dict()` round-trip preserves nested `backbone_config`.
  - `test_shared_state_and_option_dedup_forward`: pass 2 unique states and 5 unique options across 3 questions (`question_state_index = [0, 0, 1]`); assert `logits.shape == (3, C_max)`, `logits.dtype == torch.float32`, masked positions equal `-1e9`, and monkeypatching `encoder.forward` confirms it is called **once** for states (`batch=2`) and **once** for unique options (`batch=5`).
  - `test_multimodal_hook_prepends_prefix_tokens`: pass `state_embedding` `[2, d_ext]`; assert `encode_states` returns `L_s + num_external_prefix_tokens` sequence length and mask has leading ones; verify `state_embedding=None` leaves `L_s` unchanged.
  - `test_from_pretrained_backbone_rejects_missing_and_unexpected_encoder_keys`: monkeypatch `AutoModel.from_pretrained` to return `(tiny_encoder, loading_info)`; verify `missing_keys=["layers.0.weight"]` raises `RuntimeError`, `unexpected_keys=["encoder.extra"]` raises `RuntimeError`, and `unexpected_keys=["head.dense.weight", "decoder.bias"]` succeeds with zero missing keys.

- [ ] **Step 3: Run pytest to verify failure**
  - Run: `pytest tests/test_config_and_modeling.py -v`
  - Expected: `FAIL` with `ModuleNotFoundError` for `configuration_omni_decision` / `modeling_omni_decision`.

- [ ] **Step 4: Implement `configuration_omni_decision.py` and `modeling_omni_decision.py`**
  - Use explicit scaled-dot-product Pre-Norm attention blocks in `DecisionBlock` (clean `matmul` + `softmax` + `reshape`, avoiding fused `nn.MultiheadAttention` ONNX export quirks) with `GELU` FFN.
  - In `OmniDecisionForDecision.forward`, gather `state_hidden` using `question_state_index` and gather `option_embeddings` using `question_option_indices.clamp(min=0)`, then mask padding with `option_attention_mask_q`.
  - In `from_pretrained_backbone`, enforce `output_loading_info=True`, zero missing keys, and allowlist only `("head.", "decoder.", "lm_head.")` unexpected prefixes.

- [ ] **Step 5: Run pytest & ruff to verify pass**
  - Run: `pytest tests/test_config_and_modeling.py -v && ruff check src tests`
  - Expected: all tests `PASS`, ruff `0` errors.

- [ ] **Step 6: Commit**
  - `git add pyproject.toml .gitignore LICENSE src/omni_decision/__init__.py src/omni_decision/configuration_omni_decision.py src/omni_decision/modeling_omni_decision.py tests/conftest.py tests/test_config_and_modeling.py`
  - `git commit -m "feat: scaffold package and implement OmniDecisionConfig and model"`

---

### Task 2: Unified Request Processor, Option-First Templates & Deduplicated Collation

**Files:**
- Create: `src/omni_decision/processing_omni_decision.py`
- Create: `tests/test_processing.py`

**Interfaces:**
- Consumes: `QUESTION_TYPE_TO_ID` from `configuration_omni_decision.py`, HF tokenizer
- Produces:
  - `DEFAULT_BOOLEAN_CRITERIA = {"false": "No / proposition is false.", "true": "Yes / proposition is true."}`
  - `canonicalize_state(state: str | dict | list) -> str` (prefixes with `"State:\n"`, sorted-key deterministic JSON for dicts/lists)
  - `normalize_question_type(qtype: str) -> str` (`"noul" -> "boolean"`, `"routing" -> "choice"`, validates in `{"boolean", "choice", "score", "multi_label"}`)
  - `format_option_texts(qtype: str, instructions: str, criteria: dict[str, str] | list[str] | None) -> tuple[list[str], list[str]]` returning `(option_keys, option_texts)` using exact option-first templates from Spec §4.4:
    - `boolean`: `"boolean | Option: {false|true} — {desc} | Q: {instructions}"`
    - `choice`: `"choice | Option: {key} — {desc} | Q: {instructions}"`
    - `score`: `"score {k}/{C-1} | Rubric: {rubric_text} | Q: {instructions}"`
    - `multi_label`: `"multi_label | Label: {key} — {desc} | Q: {instructions}"`
  - `tokenize_option_protected(tokenizer, option_texts: list[str], max_length: int, min_option_ratio: float = 0.6) -> dict[str, Tensor]` (protects at least `60%` of `max_length` for the prefix + option/rubric span before `" | Q: "` and tail-truncates only `instructions`)
  - `option_cache_key(text: str) -> str` (SHA-256 hex digest)
  - `QuestionSpec` dataclass (`key`, `qtype`, `requested_type`, `instructions`, `option_keys`, `option_texts`, `ordinal_positions`, `target_label: int | None`, `target_probs: list[float] | None`, `target_multi_label: list[float] | None`)
  - `DecisionExample` dataclass (`example_id`, `dataset_id`, `state: str | dict | list`, `questions: list[QuestionSpec]`)
  - `collate_decision_batch(examples: list[DecisionExample], tokenizer, max_state_length: int, max_option_length: int, shuffle_options: bool = False, rng: random.Random | None = None) -> dict[str, Any]` producing all model input tensors (with per-microbatch unique-option deduplication via `question_option_indices`), target tensors (`target_labels`, `target_probs`, `has_soft_targets`, `target_multi_label`, `target_multi_mask`), and metadata (`question_meta`).

- [ ] **Step 1: Write failing tests in `tests/test_processing.py`**
  - `test_canonicalize_state_deterministic_json`: dicts with different insertion orders produce byte-identical `"State:\n..."` strings.
  - `test_format_option_texts_all_primitives_and_aliases`: check `noul`, `boolean` (default criteria), `routing`, `choice`, `score` (`0..4` normalized positions `[0.0, 0.25, 0.5, 0.75, 1.0]`), and `multi_label`.
  - `test_long_instructions_preserve_option_and_rubric_span` *(Review Focus #1)*: pass 300-word `instructions` with `max_length=32`; assert two options with distinct keys (`"billing"` vs `"technical"`) tokenize to **different** `input_ids` and contain the option key tokens.
  - `test_collate_deduplicates_options_and_shuffles_only_unordered`: two questions sharing identical option text yield `option_input_ids.shape[0] < total_option_slots`; shuffling changes `choice`/`multi_label` option order (remapping target indices/probs consistently) while leaving `boolean` (`false`, `true`) and `score` (`0..C-1`) in canonical order.

- [ ] **Step 2: Run pytest to verify failure**
  - Run: `pytest tests/test_processing.py -v`
  - Expected: `FAIL` with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/omni_decision/processing_omni_decision.py`**
  - Implement budget-protected option tokenization cleanly by splitting on the last `" | Q: "`, encoding the option span (capped at `max_length - 2` if longer, leaving room for specials) and filling the remaining token budget (at most `40%` when option span is long, or remaining tokens up to `max_length`) with `" | Q: {instructions}"`.
  - Build `unique_options` table inside `collate_decision_batch` using `option_cache_key` so identical option texts share one row in `option_input_ids`.

- [ ] **Step 4: Run pytest & ruff to verify pass**
  - Run: `pytest tests/test_processing.py -v && ruff check src tests`
  - Expected: `PASS`, `0` lint errors.

- [ ] **Step 5: Commit**
  - `git add src/omni_decision/processing_omni_decision.py tests/test_processing.py`
  - `git commit -m "feat: add option-first processor and deduplicated batch collator"`

---

### Task 3: Multi-Task Proper-Scoring Calibrated Losses

**Files:**
- Create: `src/omni_decision/losses.py`
- Create: `tests/test_losses.py`

**Interfaces:**
- Consumes: `QUESTION_TYPE_TO_ID` from `configuration_omni_decision.py`
- Produces:
  - `compute_decision_loss(logits: Tensor, option_mask: Tensor, question_type_ids: Tensor, target_labels: Tensor | None = None, target_probs: Tensor | None = None, has_soft_targets: Tensor | None = None, target_multi_label: Tensor | None = None) -> dict[str, Tensor]`
  - Returns dict with scalar `float32` tensors: `"loss"`, `"loss_soft"`, `"loss_cls"`, `"loss_ord"`, `"loss_ml"`, and `"num_questions"`.
  - Exact formulas from Spec §5:
    - Unit `1.0` weight per question (averaged across all valid questions in the batch).
    - Soft-target KL (`-sum(target * (log_softmax(z) - log(clamp(target, 1e-12))))`) + `0.5 * Brier(p, target)`.
    - Hard-label `boolean`/`choice`/`routing`: `CE(z, y) + 0.5 * Brier(p, one_hot(y))`.
    - Ordinal `score` (hard or soft): `CE_or_KL(z, target) + 1.0 * mean((CDF_p[:-1] - CDF_y[:-1])^2)`.
    - `multi_label`: `masked_mean(BCEWithLogits(z, y)) + 0.5 * masked_mean((sigmoid(z) - y)^2)`.

- [ ] **Step 1: Write failing tests in `tests/test_losses.py`**
  - `test_soft_kl_brier_zero_at_exact_target_distribution`: exact match yields `loss < 1e-6` and ignores masked padding slots.
  - `test_hard_cls_ce_plus_brier_and_bf16_upcast`: verify `bf16` input logits produce `float32` loss matching manual `CE + 0.5 * Brier` within `1e-5`.
  - `test_ordinal_emd_penalizes_distant_errors_more_than_adjacent`: for gold level `0` on a 5-level rubric, predicting confident level `4` incurs strictly higher loss than predicting confident level `1`.
  - `test_multi_label_masked_bce_plus_mse`: verify masked options have zero gradient and exact match with manual formula.
  - `test_mixed_batch_uniform_unit_question_weight`: batch mixing all 4 primitives produces finite loss equal to mean of individual per-question losses.

- [ ] **Step 2: Run pytest to verify failure**
  - Run: `pytest tests/test_losses.py -v`
  - Expected: `FAIL` with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/omni_decision/losses.py`**
  - Mask padding slots using `option_mask` before `log_softmax` / `softmax` (`-1e9` in `float32`) and multiply final per-option terms by `option_mask.float()` so `NaN`/`Inf` cannot leak from padded positions.

- [ ] **Step 4: Run pytest & ruff to verify pass**
  - Run: `pytest tests/test_losses.py -v && ruff check src tests`
  - Expected: `PASS`, `0` lint errors.

- [ ] **Step 5: Commit**
  - `git add src/omni_decision/losses.py tests/test_losses.py`
  - `git commit -m "feat: add proper-scoring multi-task calibrated losses"`

---

### Task 4: Post-Hoc Bucketed Temperature Scaling, Split Conformal Prediction & Abstention

**Files:**
- Create: `src/omni_decision/calibration.py`
- Create: `tests/test_calibration.py`

**Interfaces:**
- Consumes: `numpy`, `scipy.optimize.minimize` (L-BFGS-B)
- Produces:
  - `CONFORMAL_ALPHAS = (0.05, 0.10, 0.20)`
  - `MIN_BUCKET_SAMPLES = 50`
  - `get_calibration_bucket(qtype: str, num_options: int) -> str` returning one of `"boolean:2"`, `"choice:2"`, `"choice:3-5"`, `"choice:6-10"`, `"choice:11+"`, `"score:2-5"`, `"score:6+"`, `"multi_label"`.
  - `CalibrationRecord` dataclass (`qtype`, `num_options`, `logits: list[float]`, `target_label: int | None = None`, `target_probs: list[float] | None = None`, `target_multi_label: list[float] | None = None`)
  - `CalibrationArtifact` dataclass with:
    - `temperatures: dict[str, float]` (clamped `[0.1, 10.0]`)
    - `parent_temperatures: dict[str, float]` (`boolean`, `choice`, `score`, `multi_label`)
    - `conformal_q_hats: dict[str, dict[str, float]]` (bucket -> `{"0.05": q, "0.10": q, "0.20": q}`)
    - `bucket_counts: dict[str, int]`
    - `temperature_for(qtype: str, num_options: int) -> float`
    - `q_hat_for(qtype: str, num_options: int, alpha: float = 0.10) -> float | None`
    - `save(path: Path | str) -> None` and `@classmethod load(cls, path: Path | str) -> "CalibrationArtifact"`
    - `@classmethod identity(cls) -> "CalibrationArtifact"` (all `T=1.0`, no conformal cutoffs)
  - `fit_calibration(records: list[CalibrationRecord], min_bucket_samples: int = 50, alphas: tuple[float, ...] = CONFORMAL_ALPHAS) -> CalibrationArtifact`
  - `decode_decision(qtype: str, requested_type: str, option_keys: list[str], raw_logits: np.ndarray, calibration: CalibrationArtifact, abstain_threshold: float = 0.5, conformal_alpha: float = 0.10, route_mode: str = "threshold", multi_label_threshold: float = 0.5) -> dict[str, Any]` returning exact Spec §4.6 / §10.2 dictionary (`type`, `decision`, `probabilities`, `confidence`, `prediction_set`, `abstain`, `route`, `temperature`, plus `noul` for boolean and `expected_score`/`normalized_score` for score).

- [ ] **Step 1: Write failing tests in `tests/test_calibration.py`**
  - `test_temperature_scaling_reduces_nll_on_overconfident_logits`: synthetic 300-row overconfident `choice:3-5` set yields `T > 1.2` and lower post-calibration NLL.
  - `test_conformal_set_never_empty_and_small_bucket_fallback` *(Review Focus #2)*: bucket with 10 samples falls back to parent primitive temperature (or `1.0` if parent also `< 50`); extreme OOD uniform-low logits still return non-empty `[argmax_key]` `prediction_set`.
  - `test_calibration_json_roundtrip`: `save()` then `load()` preserves temperatures, `q_hat` values, and counts identically.
  - `test_decode_decision_all_primitives_and_routing_modes`: verify `boolean` (`noul`), `routing` (echoed type), `score` (`expected_score`, `normalized_score`), `multi_label` (`prediction_set is None`, min binary margin confidence), `route_mode="threshold"` vs `route_mode="conformal"`.

- [ ] **Step 2: Run pytest to verify failure**
  - Run: `pytest tests/test_calibration.py -v`
  - Expected: `FAIL` with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/omni_decision/calibration.py`**
  - Use `scipy.optimize.minimize(..., method="L-BFGS-B", bounds=[(math.log(0.1), math.log(10.0))])` for `log_T`.
  - Use `np.quantile(scores, min(1.0, math.ceil((n + 1) * (1 - alpha)) / n), method="higher")` for split conformal `LAC` quantiles.

- [ ] **Step 4: Run pytest & ruff to verify pass**
  - Run: `pytest tests/test_calibration.py -v && ruff check src tests`
  - Expected: `PASS`, `0` lint errors.

- [ ] **Step 5: Commit**
  - `git add src/omni_decision/calibration.py tests/test_calibration.py`
  - `git commit -m "feat: add bucketed temperature scaling and split conformal calibration"`

---

### Task 5: Verified Dataset Registry, Adapters, Weighted Mixture & `omni-decision-check-data`

**Files:**
- Create: `configs/datasets.yaml`
- Create: `src/omni_decision/data.py`
- Create: `tests/fixtures/*.jsonl` (minimal 3–5 row synthetic fixture per dataset ID in `configs/datasets.yaml`)
- Create: `tests/test_data.py`

**Interfaces:**
- Consumes: `DecisionExample`, `QuestionSpec`, `format_option_texts` from `processing_omni_decision.py`
- Produces:
  - `deterministic_bucket(dataset_id: str, row_id: str | int) -> int` (`sha256` mod `100`)
  - `load_dataset_registry(config_path: Path | str = "configs/datasets.yaml") -> dict[str, Any]`
  - `ADAPTER_REGISTRY: dict[str, Callable[[dict[str, Any], str, random.Random, dict[str, Any]], DecisionExample | None]]` covering all 12 train/cal/test datasets (`typed_decisions`, `boolq`, `mnli`, `snli`, `halueval`, `aegis_safety`, `banking77`, `clinc_oos`, `ag_news`, `helpsteer2`, `sst5`, `go_emotions`) and 3 zero-shot/OOS eval datasets (`massive_zs`, `arc_challenge_zs`, `clinc_oos_abstention`).
  - `DatasetMixtureSampler`: samples `DecisionExample`s per-state according to stage-specific sampling probabilities (`stage1_weight` / `stage2_weight`, summing to `1.00`), enforces `max_train_options=12` (keeping gold + sampled distractors in train; full sets in eval), and handles `helpsteer2` 1–3 Q/state in Stage 1 vs all 5 Q/state in Stage 2.
  - `check_datasets_offline(config_path: str, fixtures_dir: str) -> list[dict[str, Any]]`
  - `check_datasets_live(config_path: str, samples: int = 5) -> list[dict[str, Any]]` (streams with `datasets.load_dataset(..., streaming=True)`)
  - `main()` CLI entrypoint for `omni-decision-check-data` supporting `--config`, `--offline`, `--live`, `--fixtures-dir`, `--samples`. Exits non-zero on any failure.

- [ ] **Step 1: Create `configs/datasets.yaml` and synthetic `tests/fixtures/*.jsonl`**
  - Record exact verified HF repo IDs, configs, splits, columns, licenses, primitive types, and exact S1/S2 weights from Spec §7.1–7.2 (S1 sums to `1.000`, S2 sums to `1.000`).
  - For `typed_decisions`, `boolq`, `banking77`, `ag_news`, `helpsteer2`, specify deterministic hash splits matching Spec §7.1; for `halueval`, 90/5/5 hash split across `qa_samples`, `dialogue_samples`, `summarization_samples`; for `clinc_oos`, reserve `oos` class strictly for `clinc_oos_abstention` eval.
  - Create tiny JSONL fixtures covering normal rows plus dirty edge rows (`snli` `label=-1`, `aegis_safety` null labels, `typed_decisions` missing `probabilities`).

- [ ] **Step 2: Write failing tests in `tests/test_data.py`**
  - `test_registry_weights_sum_to_one`: assert `abs(sum(s1) - 1.0) < 1e-6` and `abs(sum(s2) - 1.0) < 1e-6`, `typed_decisions` is `0.015 / 0.06`, and zero-shot eval datasets have `0.0` train weight.
  - `test_deterministic_bucket_stable_and_zero_overlap`: same ID always hashes to same bucket; train/cal/test partitions are disjoint.
  - `test_adapters_handle_missing_labels_and_soft_target_fallback` *(Review Focus #3)*: verify `snli` `label == -1` returns `None`, `aegis_safety` null labels skip cleanly, `typed_decisions` row with `probabilities` preserves soft target while row missing `probabilities` falls back to hard `target_label`.
  - `test_banking77_and_go_emotions_option_capping_preserves_gold`: train mode caps to `<= 12` options while retaining all positive/gold labels; eval mode keeps all 77 / 28 options.
  - `test_check_data_offline_cli_passes`: invoking `check_datasets_offline("configs/datasets.yaml", "tests/fixtures")` passes all 15 configured dataset entries.

- [ ] **Step 3: Run pytest to verify failure**
  - Run: `pytest tests/test_data.py -v`
  - Expected: `FAIL` with `ModuleNotFoundError`.

- [ ] **Step 4: Implement `src/omni_decision/data.py`**
  - Include canonical label maps for `banking77` (77 intents), `clinc_oos` (150 in-scope intents + OOS id), `ag_news` (4 topics), `go_emotions` (28 emotions), `mnli`/`snli` (3 NLI classes), `sst5` (5 sentiment levels), `helpsteer2` (5 0–4 rubrics), and `aegis_safety` categories (reading dynamic label strings or HF feature `names` when available in live mode).
  - In `check_datasets_live`, validate exact split names, required columns, non-empty parsed `DecisionExample`s, valid label indices, and print a clean summary table with `flush=True`.

- [ ] **Step 5: Run pytest, CLI check & ruff to verify pass**
  - Run: `pytest tests/test_data.py -v && omni-decision-check-data --offline --config configs/datasets.yaml --fixtures-dir tests/fixtures && ruff check src tests`
  - Expected: all tests `PASS`, CLI exit code `0`, ruff `0` errors.

- [ ] **Step 6: Commit**
  - `git add configs/datasets.yaml src/omni_decision/data.py tests/fixtures tests/test_data.py`
  - `git commit -m "feat: add verified dataset registry, adapters, and check-data CLI"`

---

### Task 6: Training Configs, `bf16` Trainer, Token-Budgeted Batching & Atomic Checkpointing

**Files:**
- Create: `configs/smoke_cpu.yaml`, `configs/stage1_a100.yaml`, `configs/stage2_a100.yaml`
- Create: `src/omni_decision/trainer.py`
- Create: `tests/test_trainer.py`

**Interfaces:**
- Consumes: `OmniDecisionConfig`, `OmniDecisionForDecision`, `collate_decision_batch`, `compute_decision_loss`, `DatasetMixtureSampler`
- Produces:
  - `TrainConfig` dataclass loaded from YAML (`stage`, `output_dir`, `datasets_config`, `backbone_name_or_path`, `init_from_checkpoint`, `max_steps`, `effective_batch_size=64`, `max_tokens_per_microbatch=16384`, `max_state_length`, `max_option_length=96`, `max_train_options=12`, `lr_backbone`, `lr_head`, `weight_decay=0.01`, `betas=(0.9, 0.98)`, `warmup_ratio=0.05`, `min_lr_ratio`, `grad_clip=1.0`, `head_dropout=0.1`, `precision="bf16"`, `gradient_checkpointing=True`, `save_every=500`, `eval_every=500`, `seed=42`).
  - `split_into_token_budget_microbatches(examples: list[DecisionExample], tokenizer, max_state_length: int, max_option_length: int, max_tokens_per_microbatch: int) -> list[list[DecisionExample]]`
  - `save_atomic_checkpoint(ckpt_dir: Path, model: OmniDecisionForDecision, optimizer, scheduler, state: dict[str, Any]) -> None` (writes `<ckpt_dir>.tmp/` with `model.safetensors`, `config.json`, `optimizer.pt`, `scheduler.pt`, `trainer_state.json`, `rng_state.pt`, fsyncs, then `os.replace` into `ckpt_dir`)
  - `load_checkpoint_if_exists(output_dir: Path, model, optimizer, scheduler, resume: str = "auto") -> dict[str, Any] | None` (recovers cleanly from `latest/`, ignoring any stale `latest.tmp/`)
  - `run_training(cfg: TrainConfig, model: OmniDecisionForDecision, tokenizer, train_sampler, cal_examples: list[DecisionExample] | None = None, resume: str = "auto", device: str | None = None) -> dict[str, Any]` (live `flush=True` per-step line + `<output_dir>/metrics.jsonl`, `best/` selected by raw uncalibrated macro-averaged cal loss, 5-step smoke mode logs projected CU cost)
  - `main()` CLI entrypoint for `omni-decision-train` (`--config`, `--resume`, `--output-dir`, `--max-steps`, `--init-from`, `--smoke`).

- [ ] **Step 1: Create `configs/smoke_cpu.yaml`, `configs/stage1_a100.yaml`, `configs/stage2_a100.yaml`**
  - `stage1_a100.yaml`: `max_steps: 8000`, `max_state_length: 1024`, `max_option_length: 96`, `max_train_options: 12`, `effective_batch_size: 64`, `max_tokens_per_microbatch: 16384`, `lr_backbone: 2.0e-5`, `lr_head: 2.0e-4`, `warmup_ratio: 0.05`, `min_lr_ratio: 0.1`, `save_every: 500`, `eval_every: 500`, `precision: bf16`.
  - `stage2_a100.yaml`: `max_steps: 1500`, `max_state_length: 2048`, `max_option_length: 96`, `max_train_options: 12`, `effective_batch_size: 64`, `max_tokens_per_microbatch: 16384`, `lr_backbone: 5.0e-6`, `lr_head: 5.0e-5`, `warmup_ratio: 0.05`, `min_lr_ratio: 0.0`, `save_every: 500`, `eval_every: 500`, `precision: bf16`.
  - `smoke_cpu.yaml`: tiny config (`max_steps: 2`, `effective_batch_size: 4`, `max_state_length: 64`, `max_option_length: 32`, `precision: fp32`, `gradient_checkpointing: false`).

- [ ] **Step 2: Write failing tests in `tests/test_trainer.py`**
  - `test_token_budget_splits_large_microbatches` *(Review Focus #4)*: 6 examples whose combined state + deduplicated option tokens exceed `max_tokens_per_microbatch` are split into `>= 2` non-empty microbatches with every example preserved exactly once; a single oversized example still returns as a 1-element microbatch without infinite loop.
  - `test_atomic_checkpoint_and_resume_recovery` *(Review Focus #4)*: save checkpoint at step 2, plant a corrupt `latest.tmp/` directory, resume with `resume="auto"`, confirm trainer loads step 2, ignores `latest.tmp/`, finishes at step 4, writes `metrics.jsonl` and `best/` based on raw cal loss.
  - `test_trainer_end_to_end_cpu_smoke_updates_both_encoder_and_head`: run 2 steps on `tiny_model` with synthetic examples; assert finite loss, non-zero gradients on both encoder and `decision_head` parameters, and parameter weights changed.

- [ ] **Step 3: Run pytest to verify failure**
  - Run: `pytest tests/test_trainer.py -v`
  - Expected: `FAIL` with `ModuleNotFoundError`.

- [ ] **Step 4: Implement `src/omni_decision/trainer.py`**
  - Separate optimizer param groups for encoder (`lr_backbone`) vs pooler/head (`lr_head`), excluding bias/LayerNorm from `weight_decay`.
  - Handle Windows/POSIX atomic swap safely (`shutil.rmtree` old backup + `os.replace` tmp -> target; remove leftover `*.tmp` on start).
  - Scale microbatch losses by `microbatch_questions / total_step_questions` during gradient accumulation so effective step gradient matches exact uniform unit per-question mean.

- [ ] **Step 5: Run pytest & ruff to verify pass**
  - Run: `pytest tests/test_trainer.py -v && ruff check src tests`
  - Expected: `PASS`, `0` lint errors.

- [ ] **Step 6: Commit**
  - `git add configs/smoke_cpu.yaml configs/stage1_a100.yaml configs/stage2_a100.yaml src/omni_decision/trainer.py tests/test_trainer.py`
  - `git commit -m "feat: add token-budgeted bf16 trainer and atomic checkpointing"`

---

### Task 7: Evaluation Suite, Latency Benchmarking & Release Gates

**Files:**
- Create: `src/omni_decision/evaluation.py`
- Create: `tests/test_evaluation.py`

**Interfaces:**
- Consumes: `CalibrationArtifact`, `CalibrationRecord`, `decode_decision` from `calibration.py`, `DecisionExample` from `data.py`
- Produces:
  - `RELEASE_GATES: dict[str, float]` matching Spec §9.2 verbatim (`overall_macro_accuracy >= 0.80`, `typed_decisions_accuracy >= 0.72`, `overall_macro_ece <= 0.04`, `typed_decisions_ece <= 0.05`, `boolean_auroc >= 0.88`, `helpsteer2_mae <= 0.85`, `selective_acc_50 >= 0.92`, `onnx_fp32_max_abs_diff <= 1e-4`, `onnx_int8_top1_agreement >= 0.985`, `onnx_int8_ece_delta <= 0.015`, `gpu_fp16_p50_ms <= 20.0`, `cpu_int8_p50_ms <= 60.0`).
  - `compute_ece_mce(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> tuple[float, float]`
  - `compute_auroc(scores: np.ndarray, binary_labels: np.ndarray) -> float`
  - `compute_qwk(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> float`
  - `compute_selective_accuracy(confidences: np.ndarray, correct: np.ndarray, coverage: float) -> float`
  - `evaluate_predictions(records: list[dict[str, Any]], calibration: CalibrationArtifact) -> dict[str, Any]` (per-dataset metrics + **macro-averaged** and micro-averaged overall single-label accuracy & ECE, boolean AUROC, ordinal MAE/QWK, multi-label macro/micro F1 & BCE, conformal empirical coverage vs `1 - alpha`, selective accuracy @ 50% & 80%)
  - `check_release_gates(report: dict[str, Any], require_latency_gates: bool = False) -> dict[str, Any]` returning `{"gates_passed": bool, "checks": {name: {"value": ..., "threshold": ..., "op": ..., "passed": bool}}}`
  - `benchmark_latency(predict_fn: Callable[[], Any], warmup: int = 5, iterations: int = 30) -> dict[str, float]` returning `{"p50_ms": ..., "p95_ms": ..., "p99_ms": ...}`
  - `main()` CLI entrypoint for `omni-decision-eval`.

- [ ] **Step 1: Write failing tests in `tests/test_evaluation.py`**
  - `test_ece_mce_auroc_qwk_and_selective_accuracy_exact`: verify known small analytical arrays against exact hand-calculated values.
  - `test_evaluate_predictions_uses_macro_average_not_dominated_by_large_dataset`: 1,000 perfect `snli` predictions + 100 wrong `typed_decisions` predictions must yield macro accuracy `0.50` (not `0.909`).
  - `test_check_release_gates_pass_and_fail_paths`: verify exact boundary checks for all Spec §9.2 thresholds and `gates_passed: False` when any required gate misses.
  - `test_benchmark_latency_returns_ordered_percentiles`: assert `p50_ms <= p95_ms <= p99_ms` and all `>= 0.0`.

- [ ] **Step 2: Run pytest to verify failure**
  - Run: `pytest tests/test_evaluation.py -v`
  - Expected: `FAIL` with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/omni_decision/evaluation.py`**
  - Implement all metrics cleanly with `numpy` (zero heavy extra deps like `scikit-learn` required). Support `clinc_oos_abstention` AUROC when OOS records are present.
  - Include hardware SKU metadata (`platform`, `cpu_count`, `gpu_name`) in latency reports so 2-vCPU Colab Xeon runs are clearly marked informational for the CPU INT8 gate.

- [ ] **Step 4: Run pytest & ruff to verify pass**
  - Run: `pytest tests/test_evaluation.py -v && ruff check src tests`
  - Expected: `PASS`, `0` lint errors.

- [ ] **Step 5: Commit**
  - `git add src/omni_decision/evaluation.py tests/test_evaluation.py`
  - `git commit -m "feat: add evaluation metrics, macro aggregation, and release gates"`

---

### Task 8: 3-Graph Modular ONNX Export, Parity Verification & HF Hub Packager

**Files:**
- Create: `src/omni_decision/export_and_publish.py`
- Create: `tests/test_onnx_export.py`

**Interfaces:**
- Consumes: `OmniDecisionConfig`, `OmniDecisionForDecision`, `CalibrationArtifact`, `RELEASE_GATES`
- Produces:
  - Thin `nn.Module` wrappers: `_BackboneWrapper`, `_OptionPoolerWrapper`, `_DecisionHeadWrapper` matching exact Spec §4.7 tensor names and dynamic axes (`opset_version=17`).
  - `export_onnx_fp32(model: OmniDecisionForDecision, output_dir: Path, opset: int = 17) -> dict[str, Path]` (writes `backbone_encoder.onnx`, `option_pooler.onnx`, `decision_head.onnx` + runs `onnx.checker.check_model`)
  - `quantize_onnx_int8(fp32_dir: Path, int8_dir: Path) -> dict[str, Path]` (dynamic `QInt8` quantization for `backbone_encoder.onnx` and `decision_head.onnx`; **copies FP32 `option_pooler.onnx` unchanged** per Spec §4.7/9.3)
  - `convert_onnx_fp16(fp32_dir: Path, fp16_dir: Path) -> dict[str, Path]` (optional via `onnxconverter-common` when installed; keeps `decision_head.onnx` `logits` output in `float32`)
  - `verify_onnx_parity(model: OmniDecisionForDecision, onnx_dir: Path, batch: dict[str, Tensor], atol: float = 1e-4) -> dict[str, float]` returning `{"max_abs_diff": ..., "top1_agreement": ...}`
  - `package_hf_repo(model_dir: Path, onnx_root: Path, eval_report: dict[str, Any], calibration: CalibrationArtifact, output_dir: Path) -> Path` (assembles exact Spec §9.3 manifest + copies `configuration_omni_decision.py`, `modeling_omni_decision.py`, `processing_omni_decision.py` + generates Apache-2.0 `README.md` model card)
  - `publish_to_hf_hub(staged_dir: Path, repo_id: str = "kunal0011/omni-decision-v1", make_public_if_passed: bool = False, token: str | None = None) -> dict[str, Any]` (reads `HF_TOKEN` env if `token is None`; **always uploads privately when `gates_passed` is `False`**, refusing to flip public unless `eval_report["gates_passed"] is True`)
  - `main()` CLI entrypoint for `omni-decision-export`.

- [ ] **Step 1: Write failing tests in `tests/test_onnx_export.py`**
  - `test_export_three_graphs_exact_io_names_and_dynamic_axes`: export `tiny_model` FP32 to `tmp_path`; verify all 3 files exist, pass `onnx.checker.check_model`, and have exact Spec §4.7 input/output tensor names (`last_hidden_state`, `option_embeddings`, `logits`).
  - `test_fp32_and_int8_onnx_parity_against_pytorch`: run `verify_onnx_parity` on FP32 (`max_abs_diff <= 1e-4`) and on INT8 (`option_pooler.onnx` byte-identical to FP32 copy, valid logits, `top1_agreement` reported). Also verify dynamic shapes work with a second batch of different `(num_questions, state_len, max_options)`.
  - `test_package_hf_manifest_and_private_on_fail_publish`: mock `HfApi`; verify manifest contains every file from Spec §9.3 and calling `publish_to_hf_hub(..., make_public_if_passed=True)` with `gates_passed=False` keeps `private=True` (never flips public).

- [ ] **Step 2: Run pytest to verify failure**
  - Run: `pytest tests/test_onnx_export.py -v`
  - Expected: `FAIL` with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/omni_decision/export_and_publish.py`**
  - Call `torch.onnx.export(..., dynamo=False)` (or compat fallback) with `do_constant_folding=True`, `opset_version=17`, and exact `dynamic_axes` dicts matching Spec §4.7.
  - Ensure `decision_head.onnx` always casts final `logits` to `torch.float32`.

- [ ] **Step 4: Run pytest & ruff to verify pass**
  - Run: `pytest tests/test_onnx_export.py -v && ruff check src tests`
  - Expected: `PASS`, `0` lint errors.

- [ ] **Step 5: Commit**
  - `git add src/omni_decision/export_and_publish.py tests/test_onnx_export.py`
  - `git commit -m "feat: add 3-graph shared-backbone ONNX export and HF publisher"`

---

### Task 9: Shared-State Inference Engines (`OnnxDecisionEngine` & `PyTorchDecisionEngine`)

**Files:**
- Create: `src/omni_decision/runtime.py`
- Create: `tests/test_runtime.py`

**Interfaces:**
- Consumes: `canonicalize_state`, `format_option_texts`, `tokenize_option_protected`, `option_cache_key`, `normalize_question_type` from `processing_omni_decision.py`; `CalibrationArtifact`, `decode_decision` from `calibration.py`; `OmniDecisionForDecision` from `modeling_omni_decision.py`
- Produces:
  - `OptionEmbeddingCache`: thread-safe (`threading.RLock`) `OrderedDict` LRU cache (`max_entries=4096`) tracking `hits`, `misses`, `size`, `get_many(keys)`, `put_many(items)`.
  - `DecisionEngine(Protocol)`: `decide(state, questions, abstain_threshold=0.5, conformal_alpha=0.10, route_mode="threshold", multi_label_threshold=0.5) -> dict[str, Any]`, `decide_batch(requests: list[dict[str, Any]]) -> list[dict[str, Any]]`, `health() -> dict[str, Any]`.
  - `OnnxDecisionEngine`: loads `backbone_encoder.onnx`, `option_pooler.onnx`, `decision_head.onnx`, tokenizer, and `calibration.json` with configurable `providers` (`["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]` filtered to available providers), `precision`, `head_chunk_size=16`, and `OptionEmbeddingCache`.
  - `PyTorchDecisionEngine`: same interface backed by `OmniDecisionForDecision` (used for debugging / pre-ONNX eval).

- [ ] **Step 1: Write failing tests in `tests/test_runtime.py`**
  - `test_onnx_engine_matches_pytorch_engine_on_all_primitives`: export `tiny_model` FP32 to `tmp_path`; verify `OnnxDecisionEngine.decide` and `PyTorchDecisionEngine.decide` agree on `boolean`, `choice`/`routing`, `score`, and `multi_label` probabilities within `1e-4`.
  - `test_onnx_engine_chunks_large_question_batches_and_caches_options` *(Review Focus #5)*: pass 20 questions (`> head_chunk_size=16`) in one request; assert all 20 decisions returned, then re-run identical request across 4 concurrent threads and assert `cache_hits` increases with zero race errors and `cache_size <= max_entries`.
  - `test_decide_batch_shares_batched_state_encoder`: pass 3 requests with different states; assert 3 outputs matching individual `decide()` calls within `1e-4`.

- [ ] **Step 2: Run pytest to verify failure**
  - Run: `pytest tests/test_runtime.py -v`
  - Expected: `FAIL` with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/omni_decision/runtime.py`**
  - Broadcast `state_hidden` / `state_attention_mask` per chunk of `<= head_chunk_size` (16) questions in NumPy before invoking `decision_head.onnx`.
  - When `backbone_encoder.onnx` runs on options (cache misses), encode all missed unique options in one batched call to `backbone_encoder.onnx` -> `option_pooler.onnx` and store them under their SHA-256 `option_cache_key`.

- [ ] **Step 4: Run pytest & ruff to verify pass**
  - Run: `pytest tests/test_runtime.py -v && ruff check src tests`
  - Expected: `PASS`, `0` lint errors.

- [ ] **Step 5: Commit**
  - `git add src/omni_decision/runtime.py tests/test_runtime.py`
  - `git commit -m "feat: add ONNX and PyTorch shared-state inference engines with LRU cache"`

---

### Task 10: Production FastAPI Decision API, `omni-decision-serve` & Dockerfile

**Files:**
- Create: `src/omni_decision/api/__init__.py`
- Create: `src/omni_decision/api/schemas.py`
- Create: `src/omni_decision/api/app.py`
- Create: `src/omni_decision/api/server.py`
- Create: `docker/Dockerfile`
- Create: `tests/test_api.py`

**Interfaces:**
- Consumes: `DecisionEngine`, `OnnxDecisionEngine`, `PyTorchDecisionEngine` from `runtime.py`
- Produces:
  - Pydantic v2 schemas in `schemas.py`: `QuestionInput`, `DecideRequest` (`1..64` questions, `abstain_threshold` `[0, 1]` default `0.5`, `conformal_alpha` in `{0.05, 0.10, 0.20}` default `0.10`, `route_mode` in `{"threshold", "conformal"}` default `"threshold"`, `multi_label_threshold` `[0, 1]` default `0.5`), `DecisionOutput`, `DecideResponse`, `BatchDecideRequest` (`1..32` requests), `BatchDecideResponse`, `HealthResponse`.
  - `create_app(engine: DecisionEngine, model_id: str = "kunal0011/omni-decision-v1") -> FastAPI` exposing:
    - `POST /v1/decide`
    - `POST /v1/decide/batch`
    - `GET /health` (`status`, `backend`, `precision`, `providers`, `model_id`, `option_cache_size`)
    - `GET /metrics` (lightweight Prometheus text exposition with `omni_decision_requests_total`, `omni_decision_latency_ms` histogram buckets, `omni_decision_option_cache_hits_total`, `omni_decision_option_cache_misses_total`, `omni_decision_abstentions_total`).
  - `main()` CLI entrypoint in `server.py` for `omni-decision-serve` (`--model-dir`, `--backend onnx|pytorch`, `--precision fp32|fp16|int8`, `--host 0.0.0.0`, `--port 8000`) plus `OMNI_DECISION_*` env var defaults.
  - `docker/Dockerfile`: multi-stage Python 3.11-slim build, non-root `appuser`, `HEALTHCHECK` hitting `GET /health`, `ENTRYPOINT ["omni-decision-serve"]`.

- [ ] **Step 1: Write failing tests in `tests/test_api.py`**
  - `test_api_decide_full_contract_and_metrics`: use FastAPI `TestClient` with `OnnxDecisionEngine` backed by exported `tiny_model`; send Spec §10.2 4-question payload (`boolean`, `routing`, `score`, `multi_label`); assert `200`, all response keys/types match Spec §10.2, `GET /health` returns cache stats, and `GET /metrics` exposes all 5 Prometheus metric names.
  - `test_api_batch_decide`: send 2 requests to `POST /v1/decide/batch`; assert `200` and length 2.
  - `test_api_validation_and_aliases` *(Review Focus #5)*: assert `422` for 0 questions, 65 questions, 33 batch items, or `choice` with `< 2` options; assert `200` for `noul` and `routing` aliases and verify `route_mode="conformal"` accepted.

- [ ] **Step 2: Run pytest to verify failure**
  - Run: `pytest tests/test_api.py -v`
  - Expected: `FAIL` with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `schemas.py`, `app.py`, `server.py`, `__init__.py`, and `docker/Dockerfile`**
  - Validate per-question constraints via Pydantic v2 `@model_validator`: `choice`/`routing` require dict with `>= 2` keys; `score` requires list with `>= 2` rubric strings; `multi_label` requires dict with `>= 1` key; `boolean`/`noul` accepts optional `criteria` dict with `"false"`/`"true"` keys.
  - Use a thread-safe in-process metrics collector emitting clean Prometheus `0.0.4` text format (no extra dependency needed).

- [ ] **Step 4: Run pytest & ruff to verify pass**
  - Run: `pytest tests/test_api.py -v && ruff check src tests`
  - Expected: `PASS`, `0` lint errors.

- [ ] **Step 5: Commit**
  - `git add src/omni_decision/api docker/Dockerfile tests/test_api.py`
  - `git commit -m "feat: add FastAPI Decision API, omni-decision-serve CLI, and Dockerfile"`

---

### Task 11: Colab Ultra Notebooks, `README.md`, Hygiene Tests & Public GitHub Repo

**Files:**
- Create: `notebooks/01_preflight_and_train.ipynb`
- Create: `notebooks/02_calibrate_eval_publish.ipynb`
- Create: `README.md`
- Create: `tests/test_notebooks.py`

**Interfaces:**
- Consumes: All 5 console scripts (`omni-decision-check-data`, `omni-decision-train`, `omni-decision-eval`, `omni-decision-export`, `omni-decision-serve`), `configs/datasets.yaml`, `configs/stage1_a100.yaml`, `configs/stage2_a100.yaml`
- Produces:
  - Self-contained Colab Ultra notebooks:
    - `01_preflight_and_train.ipynb`: clean public `git clone https://github.com/kunal0011/omni-decision.git`, install deps, mount Google Drive, verify GPU VRAM (`A100-40GB`/`80GB`/`H100`), run `omni-decision-check-data --live --samples 5`, assert `0` missing keys in `from_pretrained_backbone`, run 5-step smoke dry run printing projected CU cost (stop if `> 250` CUs), run Stage 1 (`8,000` steps, `--resume auto`) then Stage 2 (`1,500` steps, `--init-from ... --resume auto`).
    - `02_calibrate_eval_publish.ipynb`: mount Drive, load final checkpoint, run calibration fit on `cal` splits (saving `calibration.json`), evaluate PyTorch + zero-shot (`massive_zs`, `arc_challenge_zs`) + `clinc_oos_abstention`, export 3-graph ONNX FP32/FP16/INT8 + ORT parity + GPU latency benchmarks, check all release gates, read `HF_TOKEN` from Colab Secrets (`google.colab.userdata`), upload to `kunal0011/omni-decision-v1` (private unless user explicitly approves flipping public after all gates pass).
  - Comprehensive `README.md` covering architecture, benchmarks/gates table, quickstart (`AutoModel` + `trust_remote_code=True`, `OnnxDecisionEngine`, FastAPI/Docker), Colab training links, and Apache-2.0 license.
  - `tests/test_notebooks.py`: validates JSON schema, valid Python syntax (`ast.parse`) of code cells, zero hardcoded tokens/PATs (`hf_`, `ghp_`, `github_pat_`), and clean clone URL.

- [ ] **Step 1: Write failing test in `tests/test_notebooks.py`**
  - `test_notebooks_valid_json_syntax_and_no_secrets`: load both `.ipynb` files, assert nbformat >= 4, `ast.parse` every non-magic Python code cell, assert no regex matches for `hf_[A-Za-z0-9]{10,}`, `ghp_[A-Za-z0-9]{10,}`, or `github_pat_`, and assert `01_preflight_and_train.ipynb` calls `omni-decision-check-data --live` before `omni-decision-train`.

- [ ] **Step 2: Run pytest to verify failure**
  - Run: `pytest tests/test_notebooks.py -v`
  - Expected: `FAIL` with `FileNotFoundError`.

- [ ] **Step 3: Create `notebooks/01_preflight_and_train.ipynb`, `notebooks/02_calibrate_eval_publish.ipynb`, and `README.md`**
  - Use clean HTTPS URL `https://github.com/kunal0011/omni-decision.git` with zero embedded credentials.

- [ ] **Step 4: Run full test suite & ruff check**
  - Run: `pytest -v && ruff check src tests`
  - Expected: 100% of tests `PASS`, ruff `0` errors across the entire repo.

- [ ] **Step 5: Commit**
  - `git add notebooks README.md tests/test_notebooks.py`
  - `git commit -m "docs: add Colab Ultra notebooks, README, and notebook hygiene tests"`

- [ ] **Step 6: Create public GitHub repo `kunal0011/omni-decision` and push `main` (only after final whole-branch code review passes)**
  - Run: `gh repo create kunal0011/omni-decision --public --source=. --remote=origin --push --description "OmniDecision: non-autoregressive System 1 Decision Model & FastAPI ONNX Runtime API"`
  - Verify: `gh repo view kunal0011/omni-decision --json name,url,isPrivate`

---

## Self-Review Checklist (Passed)

1. **Spec coverage:** §1–3 (motivation/approach) → README/spec; §4.1–4.6 (architecture & hook) → Tasks 1–2; §4.7 (3-graph shared-backbone ONNX) → Tasks 8–9; §5 (proper losses) → Task 3; §6 (temperature + conformal + abstention) → Task 4; §7 (12+3 datasets + check-data) → Task 5; §8 (Stage 1 `8,000` / Stage 2 `1,500`, token budget, atomic ckpts, notebooks) → Tasks 6 & 11; §9 (eval, macro gates, private-on-fail HF publish) → Tasks 7–8; §10 (FastAPI, Pydantic v2, `/metrics`, Dockerfile) → Task 10.
2. **Step scan:** Every step specifies an exact command, exact test names/assertions, or exact signatures/values — no TBDs and no bloated code transcripts.
3. **Type consistency:** `DecisionExample`, `QuestionSpec`, `CalibrationArtifact`, `CalibrationRecord`, `OmniDecisionConfig`, `OmniDecisionForDecision`, `OptionEmbeddingCache`, `OnnxDecisionEngine`, `PyTorchDecisionEngine`, and exact ONNX tensor names (`last_hidden_state`, `option_embeddings`, `logits`) match across every `Consumes:`/`Produces:` block.
4. **Review Focus:** All 5 failure modes are listed in `## Review Focus` and pinned to explicit tests in Tasks 2, 4, 5, 6, 9, and 10.
5. **Proportion:** Concise task specifications sized proportionally to the design doc.
