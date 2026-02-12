# Data Sources & Fields Plan

Goal: Build a static website helping users choose open models from HuggingFace
that run within 128GB VRAM (including KV cache for context). We collect publicly
available benchmark data only — no self-run evaluations.

## 128GB VRAM Budget — What's In Scope?

| Quantization | Max Params (short ctx) | Max Params (128k ctx) |
| ------------ | ---------------------- | --------------------- |
| FP16 / BF16  | ~53B                   | ~40B                  |
| Q8           | ~106B                  | ~80B                  |
| Q4           | ~187B                  | ~120B                 |

Covers: Nemotron 3 Nano 30B, Llama 3.x 70B, Qwen3-Next 80B, Mixtral 8x22B,
DeepSeek-V3 (Q4), Command R+ 104B, and all models ≤34B at any quantization. The
listed models are just the most well-known examples. We will focus on the mostly
used models based on download data from Huggingface.

---

## Sources

### 1. HuggingFace Hub API — Model Metadata

- **URL:** `https://huggingface.co/api/models/{repo_id}`
- **Access:** REST API + `huggingface_hub` Python library
- **Format:** JSON / Python objects
- **Rate limits:** Generous, auth token recommended for higher throughput

Provides:

| Data                            | API Field / Method                                                                      |
| ------------------------------- | --------------------------------------------------------------------------------------- |
| Model ID, author, name          | `model_info().id`, `.author`                                                            |
| Parameter count                 | `model_info().safetensors['total']`                                                     |
| Architecture                    | `config['architectures']`                                                               |
| Context length                  | `config['max_position_embeddings']`                                                     |
| Hidden size, layers, KV heads   | `config['hidden_size']`, `config['num_hidden_layers']`, `config['num_key_value_heads']` |
| MoE config                      | `config['num_local_experts']`, `config['num_experts_per_tok']`                          |
| Vocab size                      | `config['vocab_size']`                                                                  |
| License                         | `card_data['license']`                                                                  |
| Base model                      | `card_data['base_model']`                                                               |
| Tags (vision, tools, languages) | `model_info().tags`                                                                     |
| Pipeline task                   | `model_info().pipeline_tag`                                                             |
| Downloads (30d + all time)      | `model_info().downloads`, `.downloads_all_time`                                         |
| Likes                           | `model_info().likes`                                                                    |
| Files in repo                   | `model_info().siblings` (detect GGUF/GPTQ/AWQ quants)                                   |
| Creation date                   | `model_info().created_at`                                                               |

**Notes:**

- Use `expand=["config"]` parameter to get `config.json` in one call.
- Safetensors metadata gives exact param counts by dtype.
- Siblings list lets us detect available quantization formats by filename
  patterns.

### 2. Open LLM Leaderboard v2 (Archived)

- **URL:**
  `https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard`
- **Access:** `load_dataset("open-llm-leaderboard/contents")` — direct download,
  no scraping
- **Format:** Parquet (via HF Datasets), 4580+ model rows, 48 columns
- **Status:** Archived in 2025 by OpenEvals. No new evaluations, but data
  remains accessible.

Benchmarks included (all run via Eleuther LM Evaluation Harness):

| Benchmark                | Tests                                                       | Metric                      |
| ------------------------ | ----------------------------------------------------------- | --------------------------- |
| **IFEval**               | Instruction following (formatting compliance)               | Strict accuracy, 0-shot     |
| **BBH** (Big Bench Hard) | 23 tasks: arithmetic, reasoning, language, world knowledge  | Normalized accuracy, 3-shot |
| **MATH Level 5**         | Hardest high-school competition math                        | Exact match, 4-shot         |
| **GPQA**                 | Graduate-level science QA (physics, bio, chem)              | Normalized accuracy, 0-shot |
| **MuSR**                 | Multistep soft reasoning (murder mysteries, spatial, teams) | Normalized accuracy, 0-shot |
| **MMLU-PRO**             | 12k graduate questions, 10 choices, 14 subjects             | Accuracy, 5-shot            |

Key columns: `fullname`, `Architecture`, `#Params (B)`, `Type`, `Precision`,
`Hub_License`, `MoE`, `Average`, `IFEval`, `BBH`, `MATH_Lvl_5`, `GPQA`, `MUSR`,
`MMLU-PRO`

**Limitation:** Archived — newer models (2025+) won't appear here. Still
valuable as a baseline for models released before archival.

### 3. LMArena (Chatbot Arena) — Human Preference Scores

- **URL:** `https://lmarena.ai/`, leaderboard at `https://arena.ai/leaderboard`
- **Access options:**
  - CSV: `github.com/fboulnois/llm-leaderboard-csv` (428+ auto-generated
    releases)
  - HF datasets: `lmarena-ai/arena-human-preference-55k` (55k conversations with
    votes)
  - Arena-Hard-Auto: `github.com/lmarena/arena-hard-auto` (automated
    approximation)
- **Format:** CSV, Parquet

Based on 6M+ blind pairwise votes, Bradley-Terry model → Elo-like Arena Score.

Available category scores:

| Category              | Description                      |
| --------------------- | -------------------------------- |
| Overall               | General ranking                  |
| Hard Prompts          | Complex, challenging queries     |
| Coding                | Programming tasks                |
| Math                  | Mathematical reasoning           |
| Creative Writing      | Story, poetry, creative text     |
| Instruction Following | Precise instruction adherence    |
| Longer Query          | Extended input handling          |
| Multi-turn            | Conversation over multiple turns |
| Style Control         | Controlling output style         |

**Note:** No official REST API. The CSV scraper project is the most reliable
programmatic source. We should cache and version-stamp the data.

### 4. Artificial Analysis — Quality + Speed + Price

- **URL:** `https://artificialanalysis.ai/leaderboards/models`
- **HF Space:**
  `https://huggingface.co/spaces/ArtificialAnalysis/LLM-Performance-Leaderboard`
- **Access:** HuggingFace Space dataset (CC-BY-4.0 license)
- **Format:** Dataset on HF

Provides:

| Data               | Description                                                    |
| ------------------ | -------------------------------------------------------------- |
| Quality Index v4.0 | Composite of 10 evaluations (GPQA Diamond, HLE, IFBench, etc.) |
| Speed (tokens/sec) | Output throughput across providers                             |
| Latency (TTFT)     | Time to first token                                            |
| Pricing            | Per-token costs across providers                               |
| Context window     | Supported context lengths                                      |

**Value:** Only source that combines quality with practical deployment metrics.
Useful for "which model gives best quality per dollar" comparisons.

### 5. LiveBench — Contamination-Resistant Benchmarks

- **URL:** `https://livebench.ai/`
- **Access:** GitHub (`github.com/LiveBench/LiveBench`), HF datasets, Kaggle
- **Format:** JSON

Monthly-updated questions from recent sources (arXiv, news, IMDb) to resist
training data contamination. Objective ground-truth scoring.

Categories:

| Category              | What It Tests                         |
| --------------------- | ------------------------------------- |
| Math                  | Mathematical problem-solving          |
| Coding                | Programming tasks                     |
| Reasoning             | Logical and analytical reasoning      |
| Language              | Language understanding and generation |
| Instruction Following | Precision in following instructions   |
| Data Analysis         | Working with structured data          |

**Value:** Most contamination-resistant general benchmark. Monthly updates mean
newer models get tested. Top models score below 70%, so not saturated.

### 6. EvalPlus — Code Correctness

- **URL:** `https://evalplus.github.io/leaderboard.html`
- **Access:** Leaderboard website, GitHub
- **Format:** JSON / website

| Benchmark  | Description                                       |
| ---------- | ------------------------------------------------- |
| HumanEval+ | 164 tasks, 80x more tests than original HumanEval |
| MBPP+      | 378 tasks, 35x more tests than original MBPP      |

**Value:** Gold standard for Python code correctness. Widely reported.

### 7. BigCodeBench — Library-Level Coding

- **URL:** `https://bigcode-bench.github.io/`
- **HF Space:** `https://huggingface.co/spaces/bigcode/bigcodebench-leaderboard`
- **Access:** HF Space dataset
- **Format:** JSON / HF dataset

1,140 tasks requiring function calls from 139 libraries across 7 domains.
Variants: Complete, Instruct, Hard. Human baseline 97%, best model ~61%.

**Value:** Tests practical coding (using real libraries), not just algorithms.

### 8. LiveCodeBench — Contest Coding

- **URL:** `https://livecodebench.github.io/`
- **Leaderboard data:**
  `https://livecodebench.github.io/performances_generation.json` (~4.3 MB, no
  auth)
- **Format:** JSON — 3 keys: `models` (28 entries with name, release date, HF
  link), `performances` (29,540 per-problem × per-model results), `date_marks`
  (monthly boundaries)
- **Per-result fields:** `model`, `question_id`, `difficulty` (easy/medium/hard),
  `pass@1` (0-100%), `platform` (leetcode/codeforces/atcoder)
- **Aggregation:** Website computes averages client-side; we do the same

1,055 problems from LeetCode, AtCoder, CodeForces. Time-stamped to allow testing
only on problems released after a model's training cutoff.

**Limitations:** Only covers code generation task (not execution/self-repair).
Only 28 models evaluated. New models added via GitHub PR, not automatic.

**Value:** Strong contamination resistance for coding evaluation. Granular
per-problem data allows filtering by difficulty and date range.

### 9. SWE-bench Verified — Real-World Bug Fixing

- **URL:** `https://www.swebench.com/`
- **Access:** HF datasets, Scale AI leaderboard
- **Format:** JSON / HF dataset / web

Models must navigate real GitHub codebases and produce working patches. Top
scores: ~80% (Claude Opus 4.5, Dec 2025).

**Value:** Most realistic measure of "can this model actually help me code?"

### 10. Aider Polyglot — Multi-Language AI Coding

- **URL:** `https://aider.chat/docs/leaderboards/`
- **Access:** Website, GitHub (`github.com/Aider-AI/aider`)
- **Format:** Markdown tables on website

225 Exercism exercises across C++, Go, Java, JavaScript, Python, Rust. Tests
practical edit-apply workflow (not just generation).

**Value:** Tests the actual AI-assisted coding workflow users care about.

### 11. Supplementary / Aggregator Sources

| Source                  | URL                                        | Value                                              |
| ----------------------- | ------------------------------------------ | -------------------------------------------------- |
| **llm-stats.com**       | `https://llm-stats.com`                    | Aggregates dozens of benchmarks in one place       |
| **Scale AI SEAL**       | `https://scale.com/leaderboard`            | Expert-driven evals, SWE-bench Pro, HLE            |
| **HLE**                 | `https://agi.safe.ai/`                     | Frontier difficulty (top models ~37%)              |
| **MMLU-Pro standalone** | `huggingface.co/spaces/TIGER-Lab/MMLU-Pro` | Dedicated leaderboard if Open LLM LB data is stale |

---

## Proposed Data Fields

### Model Identity

| Field              | Type   | Source           | Example                                  |
| ------------------ | ------ | ---------------- | ---------------------------------------- |
| `id`               | string | HF API           | `meta-llama/Llama-3.1-70B-Instruct`      |
| `name`             | string | derived          | `Llama 3.1 70B Instruct`                 |
| `organization`     | string | HF API           | `Meta`                                   |
| `family`           | string | HF card / manual | `Llama 3.1`                              |
| `base_model`       | string | HF card_data     | `meta-llama/Llama-3.1-70B`               |
| `release_date`     | date   | HF API           | `2024-07-23`                             |
| `license`          | string | HF card_data     | `llama3.1`                               |
| `license_category` | enum   | derived          | `permissive` / `restricted` / `copyleft` |

### Architecture

| Field            | Type   | Source           | Example            |
| ---------------- | ------ | ---------------- | ------------------ |
| `parameters_b`   | float  | HF safetensors   | `70.55`            |
| `architecture`   | string | HF config        | `LlamaForCausalLM` |
| `is_moe`         | bool   | HF config / card | `false`            |
| `num_experts`    | int?   | HF config        | `null`             |
| `active_experts` | int?   | HF config        | `null`             |
| `context_length` | int    | HF config        | `131072`           |
| `num_layers`     | int    | HF config        | `80`               |
| `hidden_size`    | int    | HF config        | `8192`             |
| `num_kv_heads`   | int    | HF config        | `8`                |
| `vocab_size`     | int    | HF config        | `128256`           |

### Capabilities (from tags / card)

| Field                    | Type     | Source             |
| ------------------------ | -------- | ------------------ |
| `supports_vision`        | bool     | HF tags            |
| `supports_tool_calling`  | bool     | HF tags / card     |
| `supports_system_prompt` | bool     | HF card            |
| `languages`              | string[] | HF card_data       |
| `is_chat_model`          | bool     | HF tags / pipeline |
| `is_reasoning_model`     | bool     | HF tags / card     |

### VRAM Estimates (Calculated)

All derived from architecture fields using:

```
weight_mem = params × bytes_per_quant
kv_per_token = 2 × num_layers × (hidden_size / num_heads × num_kv_heads) × bytes_per_kv
kv_cache = kv_per_token × context_length
total = (weight_mem + kv_cache) × 1.2 overhead
```

| Field                      | Type   | Example                                     |
| -------------------------- | ------ | ------------------------------------------- |
| `vram_fp16_gb`             | float  | `169.3`                                     |
| `vram_q8_gb`               | float  | `84.7`                                      |
| `vram_q6_gb`               | float  | `66.0`                                      |
| `vram_q4_gb`               | float  | `48.3`                                      |
| `fits_128gb`               | object | `{"fp16": false, "q8": true, "q4": true}`   |
| `max_context_at_128gb`     | object | `{"fp16": null, "q8": 98304, "q4": 131072}` |
| `kv_cache_per_token_bytes` | float  | `1310.0`                                    |

### Benchmark Scores — General

| Field                         | Type   | Source              | Scale           |
| ----------------------------- | ------ | ------------------- | --------------- |
| `arena_overall`               | int?   | LMArena             | Elo (~800-1600) |
| `arena_hard_prompts`          | int?   | LMArena             | Elo             |
| `arena_coding`                | int?   | LMArena             | Elo             |
| `arena_math`                  | int?   | LMArena             | Elo             |
| `arena_creative_writing`      | int?   | LMArena             | Elo             |
| `arena_instruction_following` | int?   | LMArena             | Elo             |
| `mmlu_pro`                    | float? | Open LLM LB         | 0-100           |
| `gpqa`                        | float? | Open LLM LB         | 0-100           |
| `ifeval`                      | float? | Open LLM LB         | 0-100           |
| `bbh`                         | float? | Open LLM LB         | 0-100           |
| `musr`                        | float? | Open LLM LB         | 0-100           |
| `math_lvl5`                   | float? | Open LLM LB         | 0-100           |
| `quality_index`               | float? | Artificial Analysis | composite       |

### Benchmark Scores — Coding

| Field                   | Type   | Source        | Scale |
| ----------------------- | ------ | ------------- | ----- |
| `humaneval_plus`        | float? | EvalPlus      | 0-100 |
| `mbpp_plus`             | float? | EvalPlus      | 0-100 |
| `bigcodebench_complete` | float? | BigCodeBench  | 0-100 |
| `livecodebench`         | float? | LiveCodeBench | 0-100 |
| `swe_bench_verified`    | float? | SWE-bench     | 0-100 |
| `aider_polyglot`        | float? | Aider         | 0-100 |

### Benchmark Scores — LiveBench (contamination-resistant)

| Field                             | Type   | Source    | Scale |
| --------------------------------- | ------ | --------- | ----- |
| `livebench_overall`               | float? | LiveBench | 0-100 |
| `livebench_math`                  | float? | LiveBench | 0-100 |
| `livebench_coding`                | float? | LiveBench | 0-100 |
| `livebench_reasoning`             | float? | LiveBench | 0-100 |
| `livebench_language`              | float? | LiveBench | 0-100 |
| `livebench_data_analysis`         | float? | LiveBench | 0-100 |
| `livebench_instruction_following` | float? | LiveBench | 0-100 |

### Popularity & Practical

| Field                     | Type     | Source           |
| ------------------------- | -------- | ---------------- |
| `downloads_30d`           | int      | HF API           |
| `likes`                   | int      | HF API           |
| `available_quant_formats` | string[] | HF siblings scan |
| `has_gguf`                | bool     | derived          |
| `has_gptq`                | bool     | derived          |
| `has_awq`                 | bool     | derived          |
| `trending_score`          | float    | HF API           |

---

## Data Collection Strategy

### Step 1: Build a curated model list

Rather than crawling all of HuggingFace, maintain a curated list of model
families to track. Starting set:

- Llama 3.x (8B, 70B, 405B-q4)
- Qwen 3 (7B, 14B, 32B, 72B, 80B, ...)
- Mistral / Mixtral (7B, 8x7B, 8x22B, Large)
- DeepSeek-V3, DeepSeek-R1
- Command R / R+
- Gemma 3 (2B, 9B, 27B)
- Phi-3 / Phi-4 (mini, medium)
- Yi 1.5 (6B, 9B, 34B)
- StarCoder2 / CodeLlama (code-specific)
- InternLM 2.5
- DBRX
- Falcon 2 (11B)
- GLM (if available for VRAM requirements)
- Any new notable releases

Filter: only include instruct/chat variants (the models users actually deploy).
We also want to include vision-language models. We focus on recent releases in
the first run, publication date not older than a year. Whenever we add new
models the old ones can stay.

### Step 2: Fetch from each source

```
for each model in curated_list:
    1. HF API → metadata, architecture, config, tags, popularity
    2. Match against Open LLM Leaderboard dataset by model ID
    3. Match against LMArena CSV by model name (fuzzy match needed)
    4. Match against Artificial Analysis dataset
    5. Match against LiveBench results
    6. Match against EvalPlus, BigCodeBench, LiveCodeBench leaderboards
    7. Match against SWE-bench, Aider results
    8. Calculate VRAM estimates from architecture
```

We will only keep the latest score.

### Step 3: Name matching challenge

The hardest part is matching model names across sources. Each leaderboard uses
slightly different naming. Strategy:

- Use HuggingFace model ID as canonical identifier
- Build a mapping table: `{"chatbot-arena-name": "hf-model-id", ...}`
- Some manual curation will be needed, especially for LMArena names
- Normalize: strip "instruct", "chat", version suffixes for fuzzy matching

### Step 4: Output

Single `data/models.json` file containing an array of model objects with all
fields above. Null for missing benchmark data. This becomes the data source for
the static website.
