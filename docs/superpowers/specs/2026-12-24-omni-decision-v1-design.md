# OmniDecision v1 Design Specification

- **Model Target:** `kunal0011/omni-decision-v1` (Hugging Face Hub, Apache 2.0, private during training, public after release gates pass)
- **Repository Target:** `kunal0011/omni-decision` (GitHub, Apache 2.0, public for clean Colab cloning without PATs)
- **Selected Approach:** **Approach A2 — Shared-State Cross-Attention Decision Encoder on `answerdotai/ModernBERT-large`**
- **Status:** Draft for user approval (builder check complete)
- **Date:** 2026-12-24

---

## 1. Intent & Motivation

Modern agentic workflows, routing pipelines, guardrails, and observability systems need fast, deterministic, **calibrated typed decisions** over rich application state — not slow autoregressive prose that must be parsed and checked for hallucinations.

**OmniDecision** is an open-source, Apache-2.0, non-autoregressive **System 1 Decision Model** and **Production Decision API** inspired by [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya) (ModernBERT-large + calibrated scoring + conformal abstention) and [`autotrust/JEV-9B`](https://huggingface.co/autotrust/JEV-9B) (typed `state` + `questions` API contract with `noul`/`boolean`, `choice`, and `score` primitives).

In a **single shared-state forward pass**, OmniDecision evaluates an arbitrary `state` (plain text or structured JSON) against `1..N` typed questions across four primitives:

- `boolean` (alias: `noul`) — calibrated `P(true)` / `P(false)` and discrete boolean decision
- `choice` / `routing` — calibrated distribution over **arbitrary** candidate sets (`2` to `150+` options)
- `score` — calibrated distribution over ordinal rubric levels `0..C-1` plus expected value and normalized score
- `multi_label` — independent calibrated sigmoid probabilities per label with configurable threshold

Every answer additionally reports **uncertainty and routing signals**: confidence, split conformal `prediction_set` (at configurable `alpha`, default `0.10`), `abstain` boolean, and `route` (`"auto"` | `"review"`).

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Amortized multi-question inference:** Encode `state` once and score all `N` questions / candidate options in parallel via a lightweight 2-layer cross-attention decision head (`10` questions costs ~1.2× of `1` question rather than 10×).
2. **Dynamic, unbounded choice/routing cardinality:** Support `2`-way boolean, `4`-way choice, `77`-way Banking77, `150`-way CLINC-150, and custom runtime label sets without retraining or fixed 16-slot limits.
3. **Mathematically honest probabilities:** Proper-scoring multi-task training (KL on empirical soft distributions, Brier-regularized CE/BCE, squared EMD / Ranked Probability Score for ordinals) followed by held-out per-bucket temperature scaling and split conformal calibration.
4. **Modular ONNX Runtime serving (single shared backbone):** Export a 3-graph ONNX bundle with **zero backbone duplication** (`backbone_encoder.onnx`, tiny `option_pooler.onnx`, and `decision_head.onnx`) in FP32, FP16 (GPU), and INT8 dynamic-quantized (CPU) variants with verified numerical parity and LRU option-embedding caching.
5. **Production Decision API:** FastAPI + Pydantic v2 service exposing `POST /v1/decide`, `POST /v1/decide/batch`, `GET /health`, and `GET /metrics`, packaged with a multi-stage `Dockerfile` and `omni-decision-serve` CLI.
6. **Reproducible Colab Ultra training:** Two self-contained notebooks (`01_preflight_and_train.ipynb`, `02_calibrate_eval_publish.ipynb`) targeting A100 40GB/80GB or H100 80GB within ~55–90 compute units (well inside the 100–250 CU budget), with atomic Google Drive checkpointing and automatic resume.
7. **Preflight data verification:** `omni-decision-check-data` CLI supporting `--offline` (fast synthetic unit tests) and `--live` (streaming 5 rows per dataset to validate splits, columns, and decoding before GPU training starts).
8. **Standard HF Hub compatibility:** `AutoConfig` / `AutoModel` with `auto_map` and `trust_remote_code=True`, clean `model.safetensors`, `calibration.json`, `onnx/`, `eval_report.json`, and Apache-2.0 model card.

### Non-Goals (v1)
- No autoregressive System 2 text generation or chain-of-thought reasoning.
- No online/continual test-time weight updates.
- No active multimodal alignment training in v1 (we include an optional zero-overhead `state_embedding` projection hook ready for `kunal0011/omni-embed-v1` in v1.1+, disabled/bypassed in default text-only ONNX graphs).
- No non-commercial (`CC-BY-NC`) or gated datasets.
- No multilingual checkpoint in v1 (architecture is backbone-swappable to `jhu-clsp/mmBERT-base` for a future `omni-decision-multilingual`).

### Anti-Goals (Failure Modes to Prevent)
- **No secrets in git, URLs, notebooks, or logs** — use `HF_TOKEN` from Colab Secrets and clean HTTPS URLs (or temporary `GIT_ASKPASS` only if ever pushing privately).
- **No silent missing backbone keys** — `from_pretrained_backbone` must assert `len(missing_keys) == 0` for all encoder weights.
- **No multi-GB downloads in `pytest`** — all unit/integration tests use tiny synthetic `ModernBertConfig` models and offline fixtures.
- **No training run without passing live preflight** — `01_preflight_and_train.ipynb` halts if `omni-decision-check-data --live` or the 5-step dry run fails.
- **No calibration leakage into test metrics** — calibration temperature and conformal quantiles are fit strictly on held-out calibration splits disjoint from test splits.

---

## 3. Approaches Considered & Selection

Live verification against Hugging Face Hub (2026-12-24) ruled out `google/embeddinggemma-300m` (manual gate, non-Apache Gemma license), `microsoft/deberta-v3-large` (512-token context cap, slow disentangled attention without FlashAttention), and non-commercial/gated datasets (`allenai/wildguardmix`, `Salesforce/xlam-function-calling-60k`, `facebook/anli`, `PKU-Alignment/BeaverTails`, `PatronusAI/HaluBench`).

| Approach | Backbone | Params | Context | Strengths | Trade-offs | Decision |
|---|---|---:|---:|---|---|---|
| **A1** | `answerdotai/ModernBERT-base` (Apache 2.0) | 149M + ~15M head | 8,192 | Fastest CPU/GPU ONNX (<15 ms), ~30–60 CUs | Lower reasoning/zero-shot ceiling than Large | Considered |
| **A2** | `answerdotai/ModernBERT-large` (Apache 2.0) | 395M + ~25M head | 8,192 | Matches Laya's accuracy ceiling, amortized multi-Q, unbounded cardinality, proven ONNX/INT8, multimodal hook | ~55–90 CUs; ~15–20 ms GPU FP16 / ~35–60 ms CPU INT8 (cached options) | **Selected** |
| **B** | `jhu-clsp/mmBERT-base` (MIT) | 307M + ~15M head | 8,192 | 100+ languages out of the box | 256k vocab inflates memory (~310 MB INT8); lower English peak | Deferred to future multilingual release |
| **C** | Concatenated JEV-style 24-slot head (`ModernBERT-large` or `Qwen3-Embedding-0.6B`) | 395M–600M | 8,192–32,768 | Simplest single-graph ONNX export | Re-encodes `state` per question (linear blowup); hard-capped at 16 choices; `0.6B` heavy for CPU | Rejected |

**Why A2 wins:** It delivers Laya-class English accuracy and JEV-class structured API ergonomics while amortizing `state` encoding across multi-question payloads, supporting arbitrary label cardinalities (including 77-way Banking77 and 150-way CLINC), exporting cleanly to modular ONNX/INT8, and keeping the architecture ready for `kunal0011/omni-embed-v1` multimodal state vectors.

---

## 4. Model Architecture

### 4.1 Configuration (`OmniDecisionConfig`)

Subclasses `transformers.PretrainedConfig` with `model_type = "omni_decision"` and `auto_map` entries for `AutoConfig` and `AutoModel`.

| Field | Production Default (`ModernBERT-large`) | Tiny Test Default |
|---|---|---|
| `backbone_name_or_path` | `"answerdotai/ModernBERT-large"` | `None` (in-memory `ModernBertConfig`) |
| `backbone_config` | `ModernBertConfig` (`hidden_size=1024`, `num_hidden_layers=28`, `num_attention_heads=16`, `max_position_embeddings=8192`) | `hidden_size=64`, `num_hidden_layers=2`, `num_attention_heads=4`, `intermediate_size=128`, `vocab_size=1024`, `max_position_embeddings=256` |
| `head_num_layers` | `2` | `2` |
| `head_num_heads` | `16` | `4` |
| `head_ffn_dim` | `2624` (SwiGLU / GELU; default `gelu` for clean ONNX) | `128` |
| `head_dropout` | `0.1` | `0.0` |
| `num_question_types` | `4` (`boolean=0`, `choice=1`, `score=2`, `multi_label=3`; `routing` maps to `choice=1`, `noul` maps to `boolean=0`) | `4` |
| `external_embedding_dim` | `1024` (matches `omni-embed-v1`) | `64` |
| `num_external_prefix_tokens` | `4` | `2` |
| `max_state_length` | `2048` (Stage 1 trains at `1024`, Stage 2 at `2048`; runtime supports up to `8192`) | `64` |
| `max_option_length` | `128` (Stage 1/2 train at `96`) | `32` |
| `multi_label_threshold` | `0.5` | `0.5` |
| `abstain_threshold` | `0.5` (configurable per request) | `0.5` |
| `logit_clamp_value` | `-1e9` (fp32 masking before softmax) | `-1e9` |

*(Builder note: `head_ffn_act="gelu"` is chosen as a design call over SwiGLU because `GELU` has universal, fast operator coverage across ONNX Runtime CPU/GPU/CoreML INT8 quantization.)*

### 4.2 Strict Backbone Weight Loading

`OmniDecisionForDecision.from_pretrained_backbone(backbone_name_or_path, config=...)`:
- Loads `AutoModel.from_pretrained(backbone_name_or_path, torch_dtype=...)` using `output_loading_info=True`.
- Asserts `len(loading_info["missing_keys"]) == 0`.
- Allows only MLM decoder head keys (prefixes matching `head.*`, `decoder.*`, `lm_head.*`) in `loading_info["unexpected_keys"]`; fails loudly on any unexpected encoder key.
- Re-runs a quick shape/dtype assertion and logs total encoder vs decision-head parameter counts.
- Supports `gradient_checkpointing_enable()` on the encoder during training.

### 4.3 Shared-State Encoder & Optional Multimodal Hook

1. **State Canonicalization (`processing_omni_decision.py`):**
   - If `state` is a string, strip outer whitespace and pass through unchanged.
   - If `state` is a `dict`/`list`, serialize deterministically via `json.dumps(state, sort_keys=True, ensure_ascii=False, separators=(", ", ": "))`.
   - Prefix with `State:\n` and tokenize with truncation to `max_state_length`.
2. **State Forward Pass:**
   - `H_s = encoder(state_input_ids, attention_mask=state_attention_mask).last_hidden_state` → `[B, L_s, d]`
   - `M_s = state_attention_mask` → `[B, L_s]` (`1` valid, `0` pad)
3. **Optional Multimodal Hook (`omni-embed-v1` ready):**
   - `external_proj`: `Linear(external_embedding_dim, num_external_prefix_tokens * d) -> LayerNorm(d)`.
   - When `state_embedding: Tensor | None` (`[B, d_ext]`) is provided in PyTorch forward, it is projected and reshaped to `[B, K, d]` (`K = num_external_prefix_tokens`), prepended to `H_s`, and `K` ones are prepended to `M_s`.
   - When `state_embedding is None`, the projection is completely skipped (zero compute overhead, excluded from the default text-only ONNX graphs).

### 4.4 Shared Option / Query Encoder

Using the **same `ModernBERT` backbone weights** (keeps total parameter count compact and preserves semantic alignment between `state` and option descriptions):

1. **Deterministic Option Text Templates (option-first so truncation never hides the option):**
   - `boolean` (`noul`):
     - Option `0` (`false`): `"boolean | Option: false — {criteria_false_or_default} | Q: {instructions}"`
     - Option `1` (`true`): `"boolean | Option: true — {criteria_true_or_default} | Q: {instructions}"`
   - `choice` / `routing`:
     - Option `c`: `"choice | Option: {key} — {description} | Q: {instructions}"`
   - `score`:
     - Option `k` (`0..C-1`): `"score {k}/{C-1} | Rubric: {rubric_text} | Q: {instructions}"`
   - `multi_label`:
     - Option `c`: `"multi_label | Label: {key} — {description} | Q: {instructions}"`
   *(Default description when criteria text is omitted for `boolean`: `"No / proposition is false."` and `"Yes / proposition is true."`. Tokenization reserves at least 60% of `max_option_length` for the prefix + option/rubric span and tail-truncates only `Q: {instructions}` if needed.)*
2. **Attention Pooling (Learned Query Pooler):**
   - Single learned vector `pool_query` (`[d]`) + linear scalar gate over non-padded option tokens → masked softmax weights → weighted sum `q` `[N_opt_total, d]`, followed by `LayerNorm(d)`.
   - During serving, each canonical option string is hashed (`SHA-256`) and cached in an LRU cache so repeated schemas skip `option_encoder` completely.

### 4.5 `DecisionHead` (~25M params at `d=1024`)

Inputs for a batch of `Q_b` questions (each padded to `C_max` candidate options within the question batch):
- `H_s`: `[Q_b, L_s, d]` (gathered from unique state memory `[B_state, L_s, d]` via `state_index` `[Q_b]` so a state with `10` questions is encoded **only once**!)
- `M_s`: `[Q_b, L_s]` (`1` valid, `0` pad)
- `Q`: `[Q_b, C_max, d]` (pooled option embeddings)
- `M_opt`: `[Q_b, C_max]` (`1` valid, `0` pad)
- `question_type_ids`: `[Q_b]` (`int64` in `{0, 1, 2, 3}`)
- `ordinal_positions`: `[Q_b, C_max]` (`float32` normalized `k / max(C - 1, 1)` for `score`, `0.0` otherwise)

Computation:
1. Add `type_embedding(question_type_ids).unsqueeze(1)` + `ordinal_proj(ordinal_positions.unsqueeze(-1)) * is_score_mask` to `Q`.
2. Repeat **`head_num_layers = 2`** Pre-Norm Decision Blocks:
   - **Cross-Attention:** `Q = Q + Drop(CrossMHA(LN(Q), LN(H_s), LN(H_s), key_padding_mask=~M_s))`
   - **Option-to-Option Self-Attention:** `Q = Q + Drop(SelfMHA(LN(Q), LN(Q), LN(Q), key_padding_mask=~M_opt))` — lets candidate options compare against each other before scoring (critical for hard-negative disambiguation and ordinal monotonicity).
   - **FFN:** `Q = Q + Drop(W_2(GELU(W_1(LN(Q)))))`
3. **Scalar Scorer:** `raw_logits = scorer(LN(Q)).squeeze(-1) + type_bias(question_type_ids).unsqueeze(1)` → `[Q_b, C_max]`.
4. **Padding Mask (FP32-safe):** Convert `raw_logits` to `float32`, fill `~M_opt` positions with `-1e9`.

*Note on `multi_label`:* Option-to-option self-attention allows correlated labels (e.g., `go_emotions`) to share context while each output logit is still trained/evaluated via independent sigmoid.

### 4.6 Primitive Probability & Output Mapping

Given calibrated logits `z_i = raw_logit_i / T_bucket` for valid options `i = 0..C-1`:

| Primitive | Probability Mapping | Discrete Decision | Extra Fields |
|---|---|---|---|
| `boolean` / `noul` | 2-way `softmax([z_0, z_1])` | `true` if `p_true >= 0.5` else `false` | `noul` (= `p_true`), `probabilities: {"false": p_0, "true": p_1}` |
| `choice` / `routing` | C-way `softmax(z)` | `option_keys[argmax(p)]` | `probabilities: {key: p_i}` |
| `score` | C-way `softmax(z)` | `str(argmax(p))` | `expected_score = sum(k * p_k)`, `normalized_score = expected_score / max(C-1, 1)`, `probabilities: {"0": p_0, ...}` |
| `multi_label` | independent `sigmoid(z_i)` | `[key for key, p_i in probs if p_i >= threshold]` | `probabilities: {key: p_i}` |

*Confidence definition:*
- For `boolean`, `choice`/`routing`, `score`: `max(probabilities.values())`.
- For `multi_label`: `min(max(p_i, 1 - p_i))` across labels (lowest binary margin — the most uncertain label governs abstention).

### 4.7 3-Graph Modular ONNX Runtime Contract (Zero Backbone Duplication)

Because `state` and `option` encoding share the exact same `ModernBERT-large` weights, exporting **one** `backbone_encoder.onnx` + the tiny `option_pooler.onnx` (~1M params) + `decision_head.onnx` halves disk size (~3 GB total instead of ~6 GB), halves serving RAM/VRAM (~400 MB INT8 CPU / ~800 MB FP16 GPU), and halves cold-start load time. Export opset 17 in FP32, FP16 GPU, and INT8 dynamic-quantized CPU variants:

1. **`backbone_encoder.onnx`** (shared by both states and options)
   - Inputs: `input_ids` (`int64`, `[batch, seq_len]`), `attention_mask` (`int64`, `[batch, seq_len]`)
   - Outputs: `last_hidden_state` (`float32`/`float16`, `[batch, seq_len, hidden_size]`)
   - Dynamic axes: `batch`, `seq_len`
2. **`option_pooler.onnx`** (learned query attention pooler + `LayerNorm`)
   - Inputs: `last_hidden_state` (`float32`/`float16`, `[num_options, opt_len, hidden_size]`), `attention_mask` (`int64`, `[num_options, opt_len]`)
   - Outputs: `option_embeddings` (`float32`/`float16`, `[num_options, hidden_size]`)
   - Dynamic axes: `num_options`, `opt_len`
3. **`decision_head.onnx`**
   - Inputs:
     - `state_hidden` (`float32`/`float16`, `[num_questions, state_len, hidden_size]`)
     - `state_attention_mask` (`int64`, `[num_questions, state_len]`)
     - `option_embeddings` (`float32`/`float16`, `[num_questions, max_options, hidden_size]`)
     - `option_attention_mask` (`int64`, `[num_questions, max_options]`)
     - `question_type_ids` (`int64`, `[num_questions]`)
     - `ordinal_positions` (`float32`/`float16`, `[num_questions, max_options]`)
   - Outputs:
     - `logits` (`float32`, `[num_questions, max_options]`)
   - Dynamic axes: `num_questions`, `state_len`, `max_options`

*Memory-optimization note (builder call):* Inside `OnnxDecisionEngine`, when a single `state` has `Q` questions, `state_hidden` is broadcast/repeated along batch axis 0 in NumPy before calling `decision_head.onnx`. For typical `Q <= 16` and `L_s <= 1024`, that copy is <64 MB and avoids complex gather ops inside ONNX graph optimization; if `Q * L_s` is large, questions can be chunked in sub-batches of `16`.

*ONNX INT8 note:* Dynamic weight quantization (`quantize_dynamic(..., weight_type=QuantType.QInt8)`) is applied to `MatMul`/`Gemm` ops in `backbone_encoder.onnx` and `decision_head.onnx` (`option_pooler.onnx` stays FP32 because it is tiny and sensitivity-critical). `logits` output of `decision_head.onnx` is always cast to `float32` so temperature scaling and softmax are numerically stable.

---

## 5. Multi-Task Calibrated Loss Design (`losses.py`)

All losses are computed in **`float32`** with valid-option masking and **uniform unit weight (`1.0`) per question** (averaged across all questions in the effective batch). Per-dataset `weight` values in `configs/datasets.yaml` control **per-state sampling probability only** — they do NOT multiply the loss, preventing gradient skew across datasets.

1. **Soft-target distributions (`typed-decisions` empirical `gold[q]["probabilities"]`):**
   - `L_soft = KL(target_probs || softmax(z))` (implemented via `-sum(target * (log_softmax(z) - log(clamp(target, 1e-12))))` for numerical stability)
   - Combined with `0.5 * Brier(p, target_probs)` (`sum((p - target)^2)`).
   - *Fallback:* If any individual row lacks a `probabilities` dict, fall back cleanly to hard-label CE + Brier using `gold[q]["label"]`.
2. **Hard-label `boolean` / `choice` / `routing`:**
   - `L_cls = CE(z, y) + 0.5 * Brier(softmax(z), one_hot(y))`
   - No naive label smoothing on calibration-sensitive targets (Brier regularization is a strictly proper scoring rule that discourages overconfidence without biasing the Bayes-optimal probability).
3. **Ordinal `score` (hard integer label or soft distribution):**
   - `p = softmax(z)`, `CDF_p = cumsum(p)[:-1]`, `CDF_y = cumsum(target_dist)[:-1]`
   - `L_ord = CE_or_KL(z, target) + 1.0 * mean((CDF_p - CDF_y)^2)` (Squared Earth Mover's Distance / Ranked Probability Score — strictly proper ordinal scoring rule).
4. **Multi-label (`multi_label`):**
   - `L_ml = masked_mean(BCEWithLogits(z, y)) + 0.5 * masked_mean((sigmoid(z) - y)^2)`

---

## 6. Post-Hoc Calibration, Conformal Sets & Abstention (`calibration.py`)

Fit **strictly on the held-out calibration split** (never train, never test) and persisted to `calibration.json`:

### 6.1 Bucketed Temperature Scaling
Optimize a single positive scalar temperature `T > 0` (parameterized as `T = exp(log_T)`, clamped to `[0.1, 10.0]`) via `L-BFGS` minimizing NLL (or KL for soft targets) per bucket:

- `boolean:2`
- `choice:2`
- `choice:3-5`
- `choice:6-10`
- `choice:11+`
- `score:2-5`
- `score:6+`
- `multi_label` (single shared scalar `T` minimizing BCE)

Buckets with fewer than `50` calibration questions fall back to the parent primitive temperature (`boolean`, `choice`, `score`, `multi_label`), then to `1.0`.

### 6.2 Split Conformal Prediction (`LAC`)
For every single-label bucket (`boolean:*`, `choice:*`, `score:*`):
- Nonconformity score on calibration example `i`: `s_i = 1.0 - p_cal(y_i | x_i)`
- For each `alpha in [0.05, 0.10, 0.20]`, store the finite-sample conformal quantile:
  `q_hat = quantile(scores, ceil((n + 1) * (1 - alpha)) / n, method="higher")`
- At inference time, `prediction_set = [k for k, p_k in probs if (1.0 - p_k) <= q_hat]`. If empty (rare extreme OOD input), return `[argmax_key]` so `prediction_set` is always non-empty.
- For `multi_label`, `prediction_set` is omitted (`null`) and abstention uses the minimum per-label binary margin confidence.

### 6.3 Abstention & Routing Policy
Given request `abstain_threshold` (default `0.5`) and `conformal_alpha` (default `0.10`):
- `abstain = (confidence < abstain_threshold) or (conformal_gate and len(prediction_set) > 1)` (where `conformal_gate` defaults to `false` when the user passes an explicit threshold, or `true` when `route_mode="conformal"`).
- `route = "review" if abstain else "auto"`.

---

## 7. Verified Dataset Mixture & Preflight Checker

All datasets below were **probed live against HF Hub and `datasets-server.huggingface.co` on 2026-12-24** (ungated, Parquet-backed, commercial-safe licenses).

### 7.1 In-Domain Training, Calibration & Test Corpora

Train row counts below were verified live via `datasets-server.huggingface.co/info` on 2026-12-24. **`S1 / S2 Weight`** denotes **per-state sampling probability only** (sums to `1.00` per stage; loss weight is unit `1.0` per question), sized so no small dataset over-cycles.

| ID | HF Repo | Config | Splits Used (Train / Cal / Test) | Verified Train Rows | Verified Columns | License | Primitive(s) | S1 / S2 Weight | Notes |
|---|---|---|---|---:|---|---|---|---:|---|
| `typed_decisions` | `LocalLLaMA/typed-decisions` | `all` | `train` / `test[:50%]` / `test[50%:]` (hash) | 1,200 | `id, workflow, state, questions, gold, label_agreement, n_questions` | Apache 2.0 | `choice`, `noul`, `score` (soft KL!) | `0.015` / `0.06` | ~6.4 ep S1 + ~4.8 ep S2; uses `gold[q]["probabilities"]` |
| `boolq` | `google/boolq` | `default` | `train` / `validation` hash 50/50 | 9,427 | `question, answer, passage` | CC-BY-SA-3.0 | `boolean` | `0.06` / `0.04` | Passage verification |
| `mnli` | `nyu-mll/multi_nli` | `default` | `train` / `validation_matched` / `validation_mismatched` | 392,702 | `premise, hypothesis, label` | MIT/CC-BY | `choice` (3-way) + derived `boolean` entailment | `0.17` / `0.06` | Strict entailment/neutral/contradiction |
| `snli` | `stanfordnlp/snli` | `plain_text` | `train` / `validation` / `test` | 550,152 | `premise, hypothesis, label` (filter `label != -1`) | CC-BY-SA-4.0 | `choice` (3-way) | `0.10` / `0.03` | Short-text NLI |
| `halueval` | `pminervini/HaluEval` | `qa_samples`, `dialogue_samples`, `summarization_samples` | `data` split deterministically 90/5/5 by row hash | 27,000 | `knowledge`/`document`, `question`/`dialogue_history`, `answer`/`response`/`summary`, `hallucination` | Apache 2.0 | `boolean` | `0.10` / `0.16` | RAG/dialogue/summary hallucination detection |
| `aegis_safety` | `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` | `default` | `train` / `validation` / `test` | 30,007 | `prompt, response, prompt_label, response_label, violated_categories` | CC-BY-4.0 | `boolean` + `multi_label` | `0.11` / `0.16` | Prompt & response safety guardrails (skip null labels) |
| `banking77` | `mteb/banking77` | `default` | `train` / `test` hash 50/50 | 9,993 | `text, label, label_text` | MIT | `choice`/`routing` (77 intents) | `0.06` / `0.06` | Train: gold + up to 11 distractors; eval: all 77 |
| `clinc_oos` | `clinc/clinc_oos` | `plus` | `train` (in-scope) / `validation` (in-scope) / `test` (in-scope + OOS held out!) | ~15,000 | `text, intent` | CC-BY-3.0 | `choice`/`routing` (150 intents) + OOS abstention eval | `0.07` / `0.05` | Train: gold + up to 11 distractors; `oos` strictly eval-only |
| `ag_news` | `fancyzhx/ag_news` | `default` | `train` / `test` hash 50/50 | 120,000 | `text, label` | Unknown (*confirm in approval*) | `choice` (4-way) | `0.05` / `0.02` | Topic routing |
| `helpsteer2` | `nvidia/HelpSteer2` | `default` | `train` / `validation` hash 50/50 | 20,324 | `prompt, response, helpfulness, correctness, coherence, complexity, verbosity` | CC-BY-4.0 | `score` (0–4, multi-Q bundled per state) | `0.13` / `0.24` | S1 samples 1–3 Q/state; S2 uses all 5 Q/state |
| `sst5` | `SetFit/sst5` | `default` | `train` / `validation` / `test` | 8,544 | `text, label, label_text` | Public (Stanford SST) | `score` (0–4) | `0.045` / `0.04` | Sentiment ordinal rubric |
| `go_emotions` | `google-research-datasets/go_emotions` | `simplified` | `train` / `validation` / `test` | 43,410 | `text, labels, id` | Apache 2.0 | `multi_label` (28 emotions) | `0.09` / `0.08` | Train: positives + sampled negatives (≤12 total); eval: all 28 |

*Deterministic split helper:* Row hashes use `int(hashlib.sha256(f"{dataset_id}:{row_id_or_idx}".encode()).hexdigest()[:8], 16) % 100`. That guarantees zero overlap between train, calibration, and test across runs and machines.

*Note on `typed-decisions`:* Because `LocalLLaMA/typed-decisions` ships `train` (1,200 multi-question records ≈ 6,000 questions) and `test` (400 records ≈ 2,000 questions), splitting `test` 50/50 by record ID (`hash % 2`) gives ~200 calibration records (~1,000 questions) and ~200 held-out test records (~1,000 questions) with zero shared states. `gold[q]` was verified live to contain per-option `probabilities` dicts for `choice`, `noul`, and `score`.

*Option-order randomization:* During training, `choice`/`routing` and `multi_label` option order is randomly shuffled per example so the decision head never memorizes positional bias. `boolean` and `score` keep canonical order (`false`/`true` and `0..C-1`).

### 7.2 Strictly Held-Out Zero-Shot Evaluation Corpora (Never Trained On)

| ID | HF Repo | Config / Split | Primitive | Purpose |
|---|---|---|---|---|
| `massive_zs` | `SetFit/amazon_massive_intent_en-US` | `default` / `test` | `choice` (60 intents) | Zero-shot intent routing accuracy & ECE |
| `arc_challenge_zs` | `allenai/ai2_arc` | `ARC-Challenge` / `test` | `choice` (4-way) | Zero-shot reasoning choice accuracy & ECE |
| `clinc_oos_abstention` | `clinc/clinc_oos` | `plus` / `test` (`intent == oos_id`) vs in-scope | `choice` (150 intents) | Out-of-distribution abstention AUROC (confidence separates in-scope vs OOS) |

### 7.3 Preflight Data Checker (`omni-decision-check-data`)

- Configured via `configs/datasets.yaml`.
- `--offline`: runs adapter schema parsing and canonicalization against committed tiny synthetic JSONL fixtures (used in `pytest`).
- `--live`: streams `N` rows (default `5`) from every enabled HF dataset using `datasets.load_dataset(..., streaming=True)`, verifies exact split names, required columns, non-empty parsed `DecisionExample` outputs, valid label ranges, and prints a formatted summary table. Exits non-zero on any failure.

---

## 8. Training Curriculum, Compute Budget & Checkpointing

### 8.1 Two-Stage Training Plan

| Parameter | Stage 1 (Generalist Foundation) | Stage 2 (Long-Context & Structured Multi-Q Polish) |
|---|---|---|
| Steps | `8,000` optimizer steps (`512k` state draws) | `1,500` optimizer steps (`96k` state draws) |
| `max_state_length` | `1024` | `2048` |
| `max_option_length` | `96` | `96` |
| `max_train_options` | `12` (choice/routing/multi_label sampled w/ gold) | `12` (eval uses full option sets) |
| Batching | Effective `64` states/step; **token-budgeted microbatches** (`max_tokens_per_microbatch=16384` across states + deduplicated unique options) | Effective `64` states/step; `max_tokens_per_microbatch=16384` |
| Optimizer | `AdamW` (`betas=(0.9, 0.98)`, `weight_decay=0.01`) | `AdamW` |
| LR (backbone / head) | `2e-5` / `2e-4` | `5e-6` / `5e-5` |
| Schedule | Linear warmup `5%`, cosine decay to `10%` peak | Linear warmup `5%`, cosine decay to `0` |
| Precision | `bf16` autocast, `float32` loss & masking | `bf16` autocast, `float32` loss & masking |
| Regularization | `grad_clip=1.0`, `head_dropout=0.1` | `grad_clip=1.0`, `head_dropout=0.1` |
| Gradient checkpointing | Enabled on encoder | Enabled on encoder |
| Mixture focus | Balanced 12-dataset weights in Section 7.1 (`typed_decisions=0.015`) | Structured multi-Q focus in Section 7.1 (`typed_decisions=0.06`, `helpsteer2=0.24`, `aegis_safety=0.16`, `halueval=0.16`) |

*Per-microbatch option deduplication:* Identical option strings shared across questions in a microbatch are tokenized and encoded **once** through `ModernBERT-large` and gathered back to their question slots, eliminating redundant option passes while keeping **100% end-to-end gradients** into both encoder and decision head.

*Note on Stage 1→2 transition:* Stage 2 initializes directly from Stage 1's `best` (or `stage1_final`) checkpoint weights with a fresh optimizer and LR schedule.

### 8.2 Colab Ultra Compute Estimate & Priority Policy

- With `8,000 + 1,500 = 9,500` steps, `max_train_options=12`, per-microbatch option deduplication, and `bf16` + `SDPA`/FlashAttention on **A100 80GB / H100 80GB** (preferred when available; A100 40GB works via dynamic token-budgeting), projected budget is **~60–130 CUs** (~4–8 hours depending on GPU SKU and state/option length distribution).
- **Hard-constraint priority policy:** During the 5-step smoke gate, `01_preflight_and_train.ipynb` measures exact seconds/step, peak VRAM, and projects total CUs. We **always keep end-to-end gradients** (never silently freeze the option encoder); if projected CUs exceed the **250 CU ceiling**, reduce `max_steps` (e.g., Stage 1 `6,000`, Stage 2 `1,200`) rather than silently overspending compute.

### 8.3 Reliability, Logging & Resumability

- **Mandatory Pre-Train Gates in `01_preflight_and_train.ipynb`:**
  1. `omni-decision-check-data --live --samples 5` passes 100%.
  2. `from_pretrained_backbone` verifies `0` missing encoder keys.
  3. 5-step smoke dry run validates loss finiteness, gradient flow to both encoder & head, VRAM headroom, and prints projected CU cost.
- **Live Logging:** Every step prints a single `flush=True` stdout line (`stage`, `step`, `loss`, `lr`, `grad_norm`, `tok/s`, `vram_gb`, `eta`) AND appends JSONL metrics to `<output_dir>/metrics.jsonl`.
- **Atomic Checkpointing & `best/` Selection:** Every `500` steps (and at stage end), write to `<ckpt_dir>.tmp/` (`model.safetensors`, `optimizer.pt`, `scheduler.pt`, `trainer_state.json`, `rng_state.pt`), `fsync`, then `os.replace` into `latest/`. Checkpoint `best/` is selected using **raw uncalibrated validation loss on the `cal` split** (macro-averaged across datasets, with per-dataset losses also logged; test splits are **never** touched during training or checkpoint selection). Post-hoc temperature scaling and conformal quantiles are fit once at the end on `cal`. Supports `--resume auto` for seamless recovery after Colab preemptions.

### 8.4 Notebooks

1. `notebooks/01_preflight_and_train.ipynb` — Clones clean public `kunal0011/omni-decision`, installs deps, mounts Google Drive, runs `omni-decision-check-data --live`, checks `0` missing keys, runs Stage 1 then Stage 2 with `--resume auto`, saves checkpoints to Drive.
2. `notebooks/02_calibrate_eval_publish.ipynb` — Loads final checkpoint from Drive, fits `calibration.json` on calibration splits, runs full in-domain + zero-shot + OOS abstention + latency evaluation, exports FP32/FP16/INT8 3-graph ONNX bundle + ORT parity check, checks all release gates, and uploads to `kunal0011/omni-decision-v1` (reading `HF_TOKEN` from Colab Secrets; stays private until user explicitly flips visibility).

---

## 9. Evaluation, ONNX Export, Release Gates & Publishing

### 9.1 Evaluation Suite (`evaluation.py`)

Evaluates both PyTorch (`bf16`/`fp32`) and ONNX Runtime (`fp32`, `fp16` GPU, `int8` CPU):

- **Classification:** Accuracy, Macro-F1
- **Boolean / Verification:** AUROC, Brier Score
- **Ordinal (`HelpSteer2`, `SST-5`, `typed-decisions` scores):** Expected-value MAE, Quadratic Weighted Kappa (QWK)
- **Calibration:** 15-bin ECE, MCE, NLL, Brier Score (raw vs post-hoc calibrated)
- **Selective Prediction & Abstention:** Accuracy @ 50% and 80% coverage; `clinc_oos` in-scope vs OOS AUROC; conformal empirical coverage vs `1 - alpha`
- **Multi-Label (`go_emotions`, `aegis_safety`):** Macro-F1, micro-F1, mean BCE
- **Latency:** Warmed-up p50 / p95 / p99 (ms) for:
  - 256-tok state, 1 question (cached options & uncached options)
  - 256-tok state, 10 questions (cached options)
  - 1024-tok state, 1 question (cached options)

### 9.2 Release Gates (Automated Pass/Fail in `eval_report.json`)

**Aggregation rule:** "Overall" accuracy and ECE are **macro-averaged across single-label datasets** (so `snli`+`mnli` cannot mask smaller benchmarks like `typed-decisions`). Micro-averages are also logged for transparency.

**Latency hardware baselines:** GPU FP16 ORT is gated on **Colab A100 / H100 / L4**. CPU INT8 ORT is gated on **≥8-core AVX-512/VNNI or Apple M-series CPU** (2-vCPU Colab Xeon latency is recorded as informational only).

**Upload-on-fail policy:** If any gate fails, `export_and_publish.py` **still uploads privately** to `kunal0011/omni-decision-v1` with `"gates_passed": false` in `eval_report.json` for inspection, and **blocks flipping repo visibility to public** until all mandatory gates pass.

| Gate | Threshold |
|---|---|
| Overall macro-avg in-domain accuracy (single-label) | `>= 0.80` |
| `typed-decisions` held-out accuracy | `>= 0.72` |
| Overall macro-avg calibrated ECE (15 bins) | `<= 0.04` |
| `typed-decisions` calibrated ECE | `<= 0.05` |
| Boolean AUROC (`boolq`, `halueval`, `aegis_safety`) | `>= 0.88` |
| `HelpSteer2` expected-value MAE (0–4 scale) | `<= 0.85` |
| Selective accuracy @ 50% coverage | `>= 0.92` |
| ONNX FP32 vs PyTorch FP32 max logit abs diff | `<= 1e-4` |
| ONNX INT8 vs PyTorch top-1 agreement | `>= 98.5%` |
| ONNX INT8 calibrated ECE delta vs PyTorch | `<= 0.015` |
| GPU FP16 ORT p50 latency (A100/H100/L4, 256 tok, cached options, 1 Q) | `<= 20 ms` |
| CPU INT8 ORT p50 latency (≥8-core AVX-512 or Apple M-series, 256 tok, cached options, 1 Q) | `<= 60 ms` |

### 9.3 HF Hub Artifact Manifest (`kunal0011/omni-decision-v1`)

```text
config.json                      # includes auto_map for AutoConfig/AutoModel
configuration_omni_decision.py
modeling_omni_decision.py
processing_omni_decision.py
calibration.json                 # bucketed T + conformal q_hat quantiles
model.safetensors                # full bf16 weights (~840 MB)
tokenizer.json
tokenizer_config.json
special_tokens_map.json
eval_report.json
onnx/
  fp32/backbone_encoder.onnx
  fp32/option_pooler.onnx
  fp32/decision_head.onnx
  fp16/backbone_encoder.onnx     # generated on CUDA/GPU export
  fp16/option_pooler.onnx
  fp16/decision_head.onnx
  int8/backbone_encoder.onnx
  int8/option_pooler.onnx        # FP32 copy for tiny pooler precision
  int8/decision_head.onnx
README.md                        # Apache-2.0 model card with metrics, API & quickstart
```

---

## 10. Production Decision API (`src/omni_decision/api/`)

### 10.1 Endpoints

- `POST /v1/decide` — Evaluate one `state` against `1..64` typed `questions`.
- `POST /v1/decide/batch` — Evaluate `1..32` independent decision requests sharing a batched state encoder pass.
- `GET /health` — Returns `{status, backend, precision, providers, model_id, option_cache_size}`.
- `GET /metrics` — Prometheus text exposition (`omni_decision_requests_total`, `omni_decision_latency_ms` histogram, `omni_decision_option_cache_hits_total`, `omni_decision_option_cache_misses_total`, `omni_decision_abstentions_total`).

### 10.2 Request & Response Schema (Pydantic v2, JEV/Laya Compatible)

**Request (`POST /v1/decide`):**
```json
{
  "state": { "subject": "Refund request", "body": "Charged twice for order #9912." },
  "questions": {
    "needs_escalation": {
      "type": "boolean",
      "instructions": "Does this ticket require urgent human escalation?",
      "criteria": {
        "false": "Standard automated resolution is fine.",
        "true": "Requires human billing review."
      }
    },
    "queue": {
      "type": "routing",
      "instructions": "Which team should handle this ticket?",
      "criteria": {
        "billing": "Payment, duplicate charge, or refund issues.",
        "technical": "Bugs or outages.",
        "general": "Account or general inquiries."
      }
    },
    "severity": {
      "type": "score",
      "instructions": "How severe is the customer impact?",
      "criteria": ["None", "Low", "Medium", "High", "Critical"]
    },
    "tags": {
      "type": "multi_label",
      "instructions": "Which tags apply?",
      "criteria": {
        "duplicate_charge": "Customer reports double billing.",
        "churn_risk": "Customer threatens to cancel.",
        "security": "Potential fraud or unauthorized access."
      }
    }
  },
  "abstain_threshold": 0.5,
  "conformal_alpha": 0.1,
  "route_mode": "threshold",
  "multi_label_threshold": 0.5
}
```
*(Type aliases: `"noul"` normalizes to `"boolean"`; `"routing"` normalizes to `"choice"` while echoing the requested type in output metadata if desired.)*

**Response:**
```json
{
  "model": "kunal0011/omni-decision-v1",
  "latency_ms": 11.4,
  "decisions": {
    "needs_escalation": {
      "type": "boolean",
      "decision": true,
      "noul": 0.87,
      "probabilities": { "false": 0.13, "true": 0.87 },
      "confidence": 0.87,
      "prediction_set": ["true"],
      "abstain": false,
      "route": "auto",
      "temperature": 1.18
    },
    "queue": {
      "type": "routing",
      "decision": "billing",
      "probabilities": { "billing": 0.94, "technical": 0.04, "general": 0.02 },
      "confidence": 0.94,
      "prediction_set": ["billing"],
      "abstain": false,
      "route": "auto",
      "temperature": 1.12
    },
    "severity": {
      "type": "score",
      "decision": "3",
      "expected_score": 2.74,
      "normalized_score": 0.685,
      "probabilities": { "0": 0.01, "1": 0.05, "2": 0.25, "3": 0.57, "4": 0.12 },
      "confidence": 0.57,
      "prediction_set": ["2", "3"],
      "abstain": false,
      "route": "auto",
      "temperature": 1.09
    },
    "tags": {
      "type": "multi_label",
      "decision": ["duplicate_charge"],
      "probabilities": { "duplicate_charge": 0.96, "churn_risk": 0.14, "security": 0.03 },
      "confidence": 0.86,
      "prediction_set": null,
      "abstain": false,
      "route": "auto",
      "temperature": 1.04
    }
  }
}
```

### 10.3 Inference Engine & Deployment

- `OnnxDecisionEngine` (`src/omni_decision/runtime.py`): loads the 3 ONNX graphs + tokenizer + `calibration.json`, maintains a thread-safe `OrderedDict` LRU cache of option embeddings (default `max_entries=4096`), supports configurable execution provider order (`CUDAExecutionProvider`, `CoreMLExecutionProvider`, `CPUExecutionProvider`).
- Optional `PyTorchDecisionEngine` fallback for local debugging / before ONNX export.
- CLI: `omni-decision-serve --model-dir ... --backend onnx --precision int8 --host 0.0.0.0 --port 8000`.
- `docker/Dockerfile`: multi-stage Python 3.11-slim image, non-root user, `/health` `HEALTHCHECK`, configurable `OMNI_DECISION_*` environment variables.

---

## 11. Repository Structure, Quality & Verification

```text
omni-decision/
├── pyproject.toml
├── .gitignore
├── README.md
├── LICENSE                                  # Apache-2.0
├── configs/
│   ├── datasets.yaml                        # all 12 train + 3 zero-shot eval datasets
│   ├── smoke_cpu.yaml                       # tiny synthetic config for CPU smoke/CI
│   ├── stage1_a100.yaml                     # Stage 1 (12k steps, max_state_len=1024)
│   └── stage2_a100.yaml                     # Stage 2 (2.5k steps, max_state_len=2048)
├── src/omni_decision/
│   ├── __init__.py
│   ├── configuration_omni_decision.py
│   ├── modeling_omni_decision.py
│   ├── processing_omni_decision.py
│   ├── losses.py
│   ├── calibration.py
│   ├── data.py                              # streaming loaders, adapters, omni-decision-check-data
│   ├── trainer.py                           # bf16 trainer, live flush logs, atomic checkpoints
│   ├── evaluation.py                        # metrics, zero-shot, OOS, latency, release gates
│   ├── export_and_publish.py                # 3-graph ONNX FP32/FP16/INT8 + parity + HF publish
│   ├── runtime.py                           # OnnxDecisionEngine (LRU cache) + PyTorchDecisionEngine
│   └── api/
│       ├── __init__.py
│       ├── schemas.py                       # Pydantic v2 JEV/Laya schemas
│       ├── app.py                           # FastAPI app, /v1/decide, /v1/decide/batch, /health, /metrics
│       └── server.py                        # omni-decision-serve CLI
├── docker/
│   └── Dockerfile
├── notebooks/
│   ├── 01_preflight_and_train.ipynb
│   └── 02_calibrate_eval_publish.ipynb
├── tests/
│   ├── fixtures/                            # tiny synthetic JSONL fixtures for --offline checks
│   ├── test_config_and_modeling.py
│   ├── test_processing.py
│   ├── test_losses.py
│   ├── test_calibration.py
│   ├── test_data.py
│   ├── test_trainer.py
│   ├── test_evaluation.py
│   ├── test_onnx_export.py
│   ├── test_runtime.py
│   └── test_api.py
└── docs/superpowers/
    ├── specs/
    │   └── 2026-12-24-omni-decision-v1-design.md
    └── plans/                               # created after spec approval
```

**Console Scripts (`[project.scripts]`):**
- `omni-decision-check-data = "omni_decision.data:main"`
- `omni-decision-train = "omni_decision.trainer:main"`
- `omni-decision-eval = "omni_decision.evaluation:main"`
- `omni-decision-export = "omni_decision.export_and_publish:main"`
- `omni-decision-serve = "omni_decision.api.server:main"`

**Engineering Discipline:**
- Strict TDD: write failing fast CPU unit tests (tiny synthetic `ModernBertConfig`) before implementing each module.
- Lint cleanly with `ruff check` (`line-length = 100`, `target-version = "py311"`).
- Subagent-driven development using `Gemini Helium (High)` for implementers, strict per-task code review, and a final whole-branch review before merging to `main`.

---

## 12. Design Calls & Items Deferred to Builder

### Minor Design Calls Made in This Spec (Including Builder Check Fixes)
- **Single shared `backbone_encoder.onnx` + `option_pooler.onnx` + `decision_head.onnx`** instead of duplicate `state_encoder`/`option_encoder` graphs (halves repo size, RAM/VRAM, and cold start).
- **Option-first template ordering** with 60% budget protected for the option/rubric span so long instructions never truncate candidate labels.
- **Sampling-only dataset weights** (unit `1.0` per-question loss weight) + verified row-count sizing (`8,000 + 1,500` steps, `typed_decisions` at `0.015 / 0.06` ≈ 11 epochs total instead of ~213 epochs).
- **Token-budgeted microbatching (`max_tokens_per_microbatch=16384`) + `max_train_options=12` + per-microbatch option deduplication** preserving full end-to-end gradients; CU ceiling takes priority if smoke projection exceeds 250 CUs.
- **Checkpoint `best/` selection** uses raw uncalibrated macro-averaged validation loss on `cal` (test splits untouched until final reporting).
- **Release gates:** macro-averaged overall accuracy/ECE, explicit GPU (`A100/H100/L4`) and CPU (`≥8-core AVX-512/Apple M-series`) latency baselines, private upload allowed on gate fail (`gates_passed: false`) while blocking public visibility.
- `head_ffn_act="gelu"` instead of SwiGLU for universal fast ONNX Runtime INT8 support.
- `abstain_threshold` default `0.5`, `conformal_alpha` default `0.10`, `route_mode="threshold"` default (`"conformal"` opt-in per request).
- `decision_head.onnx` uses NumPy broadcast/repeat of `state_hidden` (chunked at 16 questions) rather than a custom ONNX `Gather` node to maximize ORT fusion stability.
- `typed-decisions` `test` split (400 records) is partitioned 50/50 by deterministic record-ID hash into calibration (200) and final test (200) because the repo ships only `train` and `test`.
- **Open user confirmation item:** `ag_news` (license `unknown`, 5% S1 / 2% S2) and `CC-BY-SA` datasets (`boolq`, `snli`) — confirm keeping the verified 12-dataset mixture vs. restricting strictly to Apache/MIT/CC-BY-4.0.

### Explicitly Left to the Implementation Plan / Builder
- Exact PyTorch `nn.MultiheadAttention` vs explicit scaled-dot-product attention module layout (whichever passes `onnx.checker.check_model` and FP32 parity `<= 1e-4` cleanly on `torch.onnx.export`).
- Exact `prometheus_client` vs lightweight manual Prometheus text formatter in `/metrics` (minimal dependency footprint preferred).
- Exact Dockerfile base image tag pinning and Python `uv` / `pip` install layering.
- Exact HF dataset row-to-template phrasing variations for `mnli`, `halueval`, `aegis_safety`, and `helpsteer2` (as long as all template outputs remain deterministic and tested in `test_data.py`).
