# मराठी LLM Fine-Tuning — Marathi Language Model

Fine-tuning and evaluating Marathi language models under a **4 GB VRAM budget** (RTX 3050 Ti Laptop GPU) using **QLoRA + Unsloth**.

Marathi is spoken by over 83 million people but remains under-represented in open-weights LLMs. This repository implements a reproducible evaluation harness and audited Marathi instruction data pipeline to benchmark QLoRA adapters under a strict 4 GB VRAM budget.

### Project Status

- **Done**:
  - Reproducible evaluation harness (`MILU-Marathi`, `Flores-IN`, held-out `BPC`, script purity / lang-ID / repetition / EOS checks) and matched-format 4-way pilot `v0` benchmark.
  - Data pipeline audit, Devanagari word-tokenization fix, widened decontamination index, and `pipeline_version: 2.2` dataset rebuild at `max_seq_len = 768` (`Alpaca-mr`, `IndicAlign`, `SandLogic`, `Aya-mr`, and `50/50 SandLogic+Alpaca` mix).
  - Sequence-length study (`512`–`2048` cap probes & `IndicAlign` 6k paired comparison), `Qwen2.5-1.5B` (`cap=768`) control retraining, and tokenizer fertility/coverage profiling across 5 candidate architectures.
  - Dataset screening (`Alpaca-mr`, `IndicAlign`, `SandLogic`, `Aya-mr`, and `50/50 SandLogic+Alpaca` mix) on `Qwen2.5-1.5B`.
- **In Progress / Planned**:
  - Multi-architecture model screening on `Alpaca-mr` at `max_seq_len = 768` (`Qwen3-1.7B`, `Gemma-3-1B`, `Llama-3.2-1B`, `Sarvam-1` vs. `Qwen2.5-1.5B` control) — *In Progress* (configs ready in [`configs/models/`](configs/models/) and [`scripts/run_model_screening.py`](scripts/run_model_screening.py)).
  - Final full-scale training, held-out test evaluation using the newer AI4Bharat `Indic-LLM-Eval-Suite` (`MILU-1.5`, `Indic-IFEval-1.5`, `Indic-Bias`, plus `Flores-IN` test & `XQuAD-IN`), and GGUF export — *Implemented in harness; evaluation runs Planned*.

---

## Benchmark Results (Base vs. Pilot v0 Adapter)

All four runs were executed from commit `1cd6b0f` with greedy decoding (`max_new_tokens=256`, 4-bit NF4 base weights). Neither format pairing is fully fair on its own (`alpaca_v0` is native to `v0` and off-template for `base`; `chat` is the reverse), so the most conservative headline compares each model in its best prompt format:

| Metric | Base (best format) | v0 (best format) | Δ |
|---|---|---|---|
| **MILU-Marathi val acc (%)** | 27.16 *(chat)* | **35.06** *(alpaca)* | **+7.90 pp** |
| **Flores en→mr chrF++** | 10.59 *(alpaca)* | **14.44** *(alpaca)* | **+3.85** |
| **Flores mr→en chrF++** | 25.47 *(chat)* | **29.69** *(chat)* | **+4.22** |
| **Held-out Marathi BPC** *(lower is better)* | 2.858 | **2.194** | **−0.664** |

### Full 2×2 Matrix (All Four Runs)

| Metric | Base (chat) | Base (alpaca) | v0 (alpaca) | v0 (chat) |
|---|---|---|---|---|
| **MILU-Marathi val acc (%)** | 27.16 [24.20, 30.37] | 26.54 [23.58, 29.63] | **35.06** [31.85, 38.40] | 33.33 [30.12, 36.54] |
| **MILU predicted-letter spread (A/B/C/D %)** | 98.5 / 0.1 / 0.7 / 0.6 | 99.5 / 0.1 / 0.1 / 0.2 | 48.9 / 38.4 / 7.5 / 5.2 | 58.0 / 33.2 / 5.3 / 3.5 |
| **Flores en→mr chrF++** | 9.45 [9.16, 9.73] | 10.59 [10.42, 10.76] | **14.44** [14.05, 14.84] | 14.39 [13.98, 14.78] |
| **Flores mr→en chrF++** | 25.47 [24.71, 26.15] | 12.48 [12.11, 12.85] | 29.33 [28.34, 30.29] | **29.69** [28.71, 30.70] |
| **Held-out Marathi BPC** *(lower is better)* | 2.858 | 2.858 | **2.194** | **2.194** |

*Footnotes:*
- BPC does not depend on prompt format, so the duplicate columns are expected.
- Runs used batch size 4 (`base_chat` was resumed mid-run after changing batch size, so its `metrics.json` still records batch size 2); repeated runs differ by about ±1 MILU question and ±0.1–0.4 chrF++, which is small against the gaps.

*Summary of findings:*
- **MILU-Marathi**: Letter bias reduced (`99.5%` A → `48.9%` A / `38.4%` B under `alpaca_v0`; `98.5%` A → `58.0%` A / `33.2%` B under `chat`), lifting zero-shot validation accuracy by `+7.90` pp on the best-of-format comparison (`27.16%` → `35.06%`). Base puts only `4%` (`alpaca`) to `17%` (`chat`) of its probability mass on the letters A–D (vs. `29%`–`47%` for v0), so its near-chance score reflects an answer-format failure as much as missing knowledge.
- **Flores-IN & BPC**: Gains on Flores and BPC, with 95% bootstrap CIs (`+3.85` en→mr chrF++ and `+4.22` mr→en chrF++ on best-of-format). `Base (alpaca)` drops to `12.48` on mr→en because it breaks off its native template (`0.0%` EOS rate), so the `chat` figure (`+4.22`) is reported rather than the alpaca gap. Flores and matched-format MILU intervals do not overlap (for MILU under `chat`, the intervals nearly touch: `[24.20, 30.37]` vs. `[30.12, 36.54]`). Held-out Marathi BPC improves from `2.858` to `2.194` (`−0.664`; token-level perplexity `7.87` → `4.87`, BOS `<|endoftext|>`).
- **Generation stats on translation outputs**: Devanagari script purity rises from `91.9%` (`Base chat`) / `93.8%` (`Base alpaca`) to `100.0%` (`v0`), 4-gram repetition drops from `55.7%` / `64.8%` to `29.9%` (`v0 alpaca`) / `27.5%` (`v0 chat`), and EOS termination rate rises from `36.6%` (`Base chat`) / `0.0%` (`Base alpaca`) to `67.7%` (`v0 alpaca`) / `69.2%` (`v0 chat`), though roughly one-third of v0 translations still hit the 256-token cap.

### Evaluation Notes & Caveats

> v0 is a pilot QLoRA adapter (`Qwen2.5-1.5B-Instruct`, trained on Alpaca-Marathi, ~52k machine-translated examples, template matched to training data). Evaluation is zero-shot with greedy decoding: MILU (810 validation questions, next-token scoring over A–D), Flores-IN translation (chrF++, 997 sentences per direction), and held-out Marathi BPC. Intervals are bootstrap 95% CIs. MILU scores are close to chance and strongly affected by option-letter bias, so the predicted-letter distribution is reported alongside accuracy. Generation-quality statistics (script purity, repetition, EOS rate) were measured on translation outputs only. Contamination checks found no overlap detected between the training data and Flores or MILU.

Full per-run outputs are saved in [`results/runs/`](results/runs/):
- [`results/runs/base_chat/metrics.json`](results/runs/base_chat/metrics.json)
- [`results/runs/base_alpaca/metrics.json`](results/runs/base_alpaca/metrics.json)
- [`results/runs/v0_alpaca/metrics.json`](results/runs/v0_alpaca/metrics.json)
- [`results/runs/v0_chat/metrics.json`](results/runs/v0_chat/metrics.json)

---

## Data Pipeline Audit & Fix

> While auditing the data pipeline I found that word tokenization used `\w+`, which splits Devanagari words at vowel signs, so the "8-word" overlap check actually matched ~3-word spans and rejected 11,378 rows (~22%) as false benchmark contamination. I fixed tokenization (shared [`text.py`](src/marathi_llm/data/text.py) helper excluding danda punctuation `।`/`॥`), widened the decontamination index to MILU val/test, Flores, XQuAD-IN, IndicIFEval, and native prompts, and enforced sequence length bounds. Re-auditing the v0 training data with the fixed matcher found 1 overlapping row out of 52,002 (an IndicIFEval riddle prompt at n=8, no overlap detected with Flores or MILU). Regression tests cover the tokenizer bug and prompt-template parity. The initial 512-token cleaned build (30,509 pool after filtering 51,973 ingested rows) is archived in [`data/processed/archive_cap512/`](data/processed/archive_cap512/); the active pipeline uses `pipeline_version: 2.2` with `max_seq_len = 768` and the chat-template counter (44,644 clean pool for Alpaca-mr; built into [`data/processed/alpaca_mr_12k.jsonl`](data/processed/alpaca_mr_12k.jsonl)).

Audit artifacts:
- [`results/audit_v0_contamination.json`](results/audit_v0_contamination.json)
- [`data/processed/alpaca_mr.stats.json`](data/processed/alpaca_mr.stats.json)

---

## Initial Leakage Audit (Why the Harness Was Rebuilt)

The original v0 report claimed **+10.44 chrF++** on 10 hand-picked prompts. An audit revealed that **four of them were in the training data**:
- Prompts 1 and 2 were **Rows 0 and 1** of the training split (100% exact match).
- Prompt 3 was a **near-match** in train (Row 10004: `"पाण्याचे महत्त्व सांगणारी काही वाक्ये लिहा"`).
- Prompt 4 was **contained in a training instruction** (Row 37982: `"एका प्रश्नाचे उत्तर द्या - भारताची राजधानी कोणती आहे?"`).

The largest gains (`+33.07` and `+25.06`) came directly from those memorized rows. The **4 contaminated prompts averaged +19.73 chrF++**, whereas the **6 unseen prompts averaged +4.25** (under the original protocol: sampling at temperature 0.7, one sample per prompt, scored against hand-written references). Furthermore, at least three of the ten reference answers traced directly to training responses.

For the full methodology and individual prompt matches, see [`docs/legacy/leakage_audit.md`](docs/legacy/leakage_audit.md). The original v0 documentation is preserved in [`docs/legacy/v0_baseline.md`](docs/legacy/v0_baseline.md).

---

## Hardware Profile (RTX 3050 Ti Laptop GPU)

A 100-step training profile of the baseline QLoRA configuration (batch size 1, gradient accumulation 8, `max_seq_len=512`) measured:

- **Peak VRAM Allocated**: **1.38 GB** (1.45 GB reserved, ~36% of 4 GB capacity)
- **Throughput**: **0.249 steps/s** (~1.99 samples/s)
- **Thermals & Power**: 59 °C at the end of a 100-step profile; 33.2 W measured power draw
- **Full 12k Run Estimate**: ~100.5 minutes (~1.67 hours)

Detailed telemetry is logged in [`results/hw_profile.json`](results/hw_profile.json).

---

## Sequence-Length Study & Rebuild (`max_seq_len = 768`)

Before screening models and data sources, we conducted a sequence-length study to avoid truncating long conversational rows:
- **Length Census**: Under the chat template, `cap=512` rejected 53% of IndicAlign and 71% of SandLogic.
- **Worst-Case Memory Probes**: Tested 100 worst-case steps (`batch=2 × accum=4`) on the RTX 3050 Ti Laptop GPU (4 GB VRAM) across sequence caps `{512, 768, 1024, 1536, 2048}`. Peak reserved VRAM grew by only ~40–100 MB per step (`1.42 GB` at 512 → `1.70 GB` at 2048) with zero OOMs.
- **Paired Mini-Experiment (`IndicAlign` 6k, `cap=768` vs `cap=512`)**: Paired item-level evaluation showed held-out Marathi BPC improved significantly (`2.3245 → 2.2879`, paired 95% CI `[−0.0408, −0.0323]`), Flores mr→en gained `+3.09` chrF++ (`[+0.76, +5.23]`), and MILU had zero regressions.
- **Pre-Registered Decision**: **Adopted `max_seq_len = 768`**. All four datasets were rebuilt under `pipeline_version: "2.2"` using chat-template length counting and uniform sampling for IndicAlign.

### Baseline Control Retraining (`Qwen2.5-1.5B` at `cap=768`)

The `Qwen2.5-1.5B` baseline control was retrained from scratch at `max_seq_len = 768` (12k Alpaca-mr, 1,500 steps, response-only loss, `batch=2 × accum=4`, seed 0) and fully evaluated on dev (`n=810` MILU, full `n=997` Flores, `n=997` BPC):

| Metric | Base (Zero-shot `chat`) | Control (`cap=512`) | **Control (`cap=768`)** | Δ vs Base | Δ vs Control 512 |
|---|---:|---:|---:|---:|---:|
| **MILU dev acc (%)** *(n=810)* | 27.16 `[24.20, 30.37]` | 28.64 `[25.68, 31.98]` | **29.14** `[25.93, 32.22]` | +1.98 pp | +0.49 pp |
| **Flores en→mr chrF++** *(n=997)* | 9.45 `[9.16, 9.73]` | 10.70 `[10.40, 11.03]` | **11.20** `[10.86, 11.56]` | **+1.75** | **+0.50** |
| **Flores mr→en chrF++** *(n=997)* | 25.47 `[24.71, 26.15]` | 28.26 `[27.48, 29.09]` | **28.86** `[27.91, 29.78]` | **+3.38** | **+0.60** |
| **Held-out Marathi BPC** *(n=997)* | 2.8584 | 2.2342 | **2.1724** | **-0.6859** | **-0.0618** |
| 4-gram Repetition (%) | 55.67 | 60.48 | **55.37** | **-0.30 pp** | **-5.12 pp** |
| EOS Completion Rate (%) | 36.61 | 37.11 | **42.43** | **+5.82 pp** | **+5.32 pp** |

---

## Dataset Source Screening (`Qwen2.5-1.5B` at `max_seq_len = 768`)

Each source was trained for 1 epoch (seed 0, response-only loss) on `Qwen2.5-1.5B-Instruct` at `cap=768` and evaluated on MILU dev (`n=810`), Flores-IN dev (`n=200` screening subset), and held-out Marathi BPC (`n=997`):

| Metric | Alpaca-mr (12k) | IndicAlign (12k) | SandLogic (12k) | Aya-mr (1.2k) | 50/50 SandLogic+Alpaca (12k) |
|---|---:|---:|---:|---:|---:|
| **Examples / Steps** | 12,000 / 1,500 | 12,000 / 1,500 | 12,000 / 1,500 | 1,203 / 151 | 12,000 / 1,500 |
| **Total Train Tokens** | 3.89M | 3.85M | 4.99M | 0.23M | 4.42M |
| **MILU dev acc (%)** *(n=810)* | 29.14 `[25.93, 32.22]` | 28.77 `[25.43, 31.98]` | 30.12 `[27.16, 33.33]` | 28.77 `[25.80, 31.85]` | **31.60** `[28.64, 34.82]` |
| **Flores en→mr chrF++** *(n=200)* | **11.60** `[10.83, 12.43]` | 11.12 `[10.52, 11.74]` | 10.69 `[9.97, 11.39]` | 7.62 `[7.10, 8.15]` | 11.58 `[10.76, 12.36]` |
| **Flores mr→en chrF++** *(n=200)* | 27.18 `[25.19, 29.31]` | 23.32 `[21.29, 25.54]` | **29.67** `[27.51, 31.79]` | 22.98 `[21.37, 24.70]` | 26.97 `[24.73, 29.12]` |
| **Held-out Marathi BPC** *(n=997)* | 2.1724 | 2.1860 | 2.1721 | 2.6156 | **2.1550** |
| Devanagari Script Purity (%) | **100.00** | **100.00** | 84.39 | 99.38 | 99.92 |
| Marathi Lang-ID (%) | **96.39** | 93.50 | 84.50 | 96.00 | 95.00 |
| English Leak Ratio (%) | **0.00** | **0.00** | 15.61 | 0.62 | 0.08 |
| 4-gram Repetition (%) | **55.37** | 77.00 | 58.50 | 86.50 | 59.50 |
| Clean EOS Rate (%) | **42.43** | 16.50 | 33.00 | 13.50 | 35.00 |

*Key takeaways:*
- **SandLogic** boosted MILU (`30.12%`) and mr→en (`29.67`), but introduced a `15.61%` English leak on Marathi generation.
- **50/50 SandLogic+Alpaca** achieved the highest MILU accuracy (`31.60%`) and lowest held-out BPC (`2.1550`) among the `cap=768` runs while reducing English leakage from `15.61%` down to `0.08%` (`99.92%` script purity).
- Full per-run summaries and tables are saved in [`results/summary.md`](results/summary.md) and [`results/tables/dataset_screening.md`](results/tables/dataset_screening.md).

---

## Tokenizer Fertility & Candidate Model Coverage *(Model Screening In Progress)*

To prepare for multi-architecture screening, we profiled Marathi tokenizer fertility ([`results/fertility.json`](results/fertility.json)) and `cap=768` sequence retention across 2,000 samples per dataset ([`results/length_census/screening_tokenizer_coverage.json`](results/length_census/screening_tokenizer_coverage.json)):

- **Tokenizer Fertility** (combined Flores + Alpaca-mr): `Qwen2.5-1.5B` and `Qwen3-1.7B` require **6.60 tokens/word** (`0.95` tok/char), `Llama-3.2-1B` requires **3.92 tokens/word** (`0.57` tok/char), `Gemma-3-1B` requires **1.97 tokens/word** (`0.28` tok/char), and `Sarvam-1` requires only **1.77 tokens/word** (`0.26` tok/char).
- **Retention at `max_seq_len = 768`** (`Alpaca-mr` / `IndicAlign` / `SandLogic` / `Aya-mr` kept %):
  - `Qwen2.5-1.5B` *(control, done)*: `94.3%` / `59.6%` / `47.6%` / `88.8%`
  - `Qwen3-1.7B`: `94.8%` / `60.0%` / `48.7%` / `88.9%`
  - `Gemma-3-1B`: `100.0%` / `90.5%` / `98.8%` / `97.6%`
  - `Llama-3.2-1B`: `99.0%` / `72.0%` / `67.6%` / `90.5%`
  - `Sarvam-1`: `100.0%` / `91.2%` / `99.6%` / `98.0%`

---

## Repository Structure

```
marathi-llm/
├── configs/             # Model, data, and training YAML configs
├── data/
│   ├── processed/       # Cleaned 768-token datasets & stats (pipeline_version 2.2)
│   │   └── archive_cap512/ # Archived 512-token datasets
│   ├── splits/          # Committed split manifests (alpaca_mr_test_ids.json, etc.)
│   └── eval/            # Evaluation benchmarks (Flores, MILU, native prompts, BPC responses)
├── docs/                # EVAL.md, DATA_CARD.md, replication docs
│   └── legacy/          # Original v0 notes and leakage audit
├── results/
│   ├── figures/         # Summary metric plots
│   ├── runs/            # Evaluation run outputs (active runs + archive/)
│   ├── tables/          # Markdown tables generated by make_tables.py
│   ├── audit_v0_contamination.json
│   └── hw_profile.json  # VRAM, throughput, and thermal profile
├── scripts/             # Audit, profiling, screening, and helper scripts
├── src/marathi_llm/     # Package source (data/, eval/, train.py, generate.py, aggregate.py, progress.py)
├── tests/               # Unit and regression tests (tokenizer, template parity, data pipeline)
└── requirements.lock    # Pinned dependency lockfile
```

---

## Setup & Reproduction

### 1. Environment Setup

```bash
# In bash/zsh:
source .venv/bin/activate

# In fish:
source .venv/bin/activate.fish
```

### 2. Run Test Suite

```bash
.venv/bin/pytest
```

### 3. Reproduce the 4-Way Evaluation

```bash
.venv/bin/python -m marathi_llm.eval.runner --run-id base_chat   --prompt-format chat      --skip-ifeval
.venv/bin/python -m marathi_llm.eval.runner --run-id base_alpaca --prompt-format alpaca_v0 --skip-ifeval
.venv/bin/python -m marathi_llm.eval.runner --run-id v0_alpaca   --prompt-format alpaca_v0 --skip-ifeval --adapter DragonLegend/marathi-qwen2.5-lora
.venv/bin/python -m marathi_llm.eval.runner --run-id v0_chat     --prompt-format chat      --skip-ifeval --adapter DragonLegend/marathi-qwen2.5-lora
```

### 4. Rebuild Alpaca-mr Dataset & Run Contamination Audit

```bash
.venv/bin/python -m marathi_llm.data.build --config configs/data/alpaca_mr.yaml
.venv/bin/python scripts/audit_v0_contamination.py
```

### 5. Newer AI4Bharat Eval Suites (Final Held-Out Testing)

For final held-out testing, AI4Bharat's **`Indic-LLM-Eval-Suite`** offers updated, human-validated replacements for our dev-screening benchmarks—specifically **`MILU-1.5`** ([`ai4bharat/MILU-1.5`](https://huggingface.co/datasets/ai4bharat/MILU-1.5), 8 domains / 41 subjects, 728 Marathi validation and 6,652 Marathi test items after removing 354 defective rows and repairing 63 in place) and **`Indic-IFEval-1.5`** (`AI4Bharat/IndicIFEval` commit `c8afd8ee6d`, fixing constrained-response options, non-ASCII `LetterFrequencyChecker`, and adding `mr_roman` splits), along with **`Indic-Bias`** ([`ai4bharat/Indic-Bias`](https://huggingface.co/datasets/ai4bharat/Indic-Bias), gated on Hugging Face) for social-bias/fairness checks across 85 Indian identity groups.

```bash
# Refresh IndicIFEval to the pinned Indic-IFEval-1.5 commit and apply verification patch
bash scripts/setup_ifeval.sh

# Run full final held-out suite (MILU-1.5 test + Flores test + BPC + Indic-IFEval-1.5 + Indic-Bias)
.venv/bin/python -m marathi_llm.eval.runner --run-id final_eval --eval-suite final --adapter <adapter_path>

# Or run individual final benchmarks standalone:
.venv/bin/python -m marathi_llm.eval.milu --dataset ai4bharat/MILU-1.5 --split test
.venv/bin/python -m marathi_llm.eval.ifeval --include-roman
.venv/bin/python -m marathi_llm.eval.indic_bias --limit 200
```
