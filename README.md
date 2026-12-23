# मराठी LLM Fine-Tuning — Marathi Language Model

Fine-tuning and evaluating small Marathi LLMs on a **4 GB VRAM budget** (RTX 3050 Ti Laptop GPU) using **QLoRA + Unsloth**.

Marathi is spoken by 83M+ people but remains under-represented in open-weights LLMs. This repository provides a clean, contamination-audited Marathi instruction dataset pipeline and a reproducible evaluation harness.

---

## Project Roadmap & Status

- [x] **Pilot (`v0`) & Eval Harness**: Built reproducible benchmarks (`MILU-Marathi`, `Flores-IN`, `BPC`, script purity) and audited/fixed data leakage in the initial `v0` adapter.
- [x] **Sequence-Length Study**: Determined `max_seq_len = 768` fits comfortably in 4 GB VRAM without truncating long examples.
- [x] **Dataset Screening (`Stage B`)**: Compared 4 Marathi datasets (`S0`–`S3`) and a 50/50 mix on `Qwen2.5-1.5B-Instruct`.
- [ ] **Model Screening (`Stage A`)**: Compare `Sarvam-1`, `Gemma-3-1B-it`, `Llama-3.2-1B-Instruct`, and `Qwen3-1.7B` against the `Qwen2.5-1.5B-Instruct` control (`configs/models/`, `scripts/run_stage_a.py`), including tokenizer fertility (`1.77` vs. `6.60` tokens/Marathi word for `Sarvam-1` vs. `Qwen2.5-1.5B-Instruct`).
- [ ] **Final Training & Held-Out Eval**: Full-scale training on the winning model/dataset mix and final held-out test evaluation (`IndicIFEval` / `Indic-IFEval-1.5`, `MILU-1.5`, `XQuAD-IN`).
- [ ] **GGUF Export & Quantization Benchmark**: Export the winning model to GGUF (`Q4_K_M`, `Q8_0`, `FP16`) via `export_gguf.py` and benchmark accuracy drop vs. latency (`tok/s`) vs. VRAM/RAM on CPU and 4 GB GPU.
- [ ] **Deployment & CI**: Ship a quantized demo via Docker + FastAPI + GitHub Actions CI, plus a live Hugging Face Space.

---

## Glossary of Terms & Metrics

| Term | Meaning |
|---|---|
| **`S0`–`S3`** | The 4 cleaned Marathi instruction datasets: `S0` (Alpaca-mr), `S1` (IndicAlign), `S2` (SandLogic), `S3` (Aya-mr). |
| **`v0`** | Initial pilot QLoRA adapter ([`DragonLegend/marathi-qwen2.5-lora`](https://huggingface.co/DragonLegend/marathi-qwen2.5-lora)) trained before the 768-token rebuild. |
| **MILU-Marathi** | Multiple-choice (A/B/C/D) Marathi reasoning benchmark (higher % is better). |
| **Flores-IN (`chrF++`)** | English↔Marathi translation quality score (higher is better). |
| **BPC** | Bits Per Character on held-out Marathi text (lower is better). |
| **Script Purity / English Leak** | % of generated output in Devanagari vs. unintended English words. |
| **Clean EOS Rate** | % of responses that stop cleanly instead of hitting the token limit. |
| **Tokenizer Fertility** | Avg. tokens per Marathi word (lower = faster & fits more context). |

---

## 1. Pilot Results: Base Model vs. `v0` Adapter

Comparing `Qwen2.5-1.5B-Instruct` (Base) against the pilot LoRA adapter ([`DragonLegend/marathi-qwen2.5-lora`](https://huggingface.co/DragonLegend/marathi-qwen2.5-lora)) using matched prompt formats (`alpaca_v0` and `chat`, exact figures in [`results/summary.md`](results/summary.md)):

| Metric | Base (`alpaca_v0`) | Pilot `v0` (`alpaca_v0`) | Δ (`alpaca_v0`) | Base (`chat`) | Pilot `v0` (`chat`) | Δ (`chat`) |
|---|---:|---:|---:|---:|---:|---:|
| **MILU-Marathi val acc (%)** | 26.54 | **35.06** | **+8.52 pp** | 27.16 | **33.33** | **+6.17 pp** |
| **Flores en→mr chrF++** | 10.59 | **14.44** | **+3.85** | 9.45 | **14.39** | **+4.94** |
| **Flores mr→en chrF++** | 12.48 | **29.33** | **+16.84** | 25.47 | **29.69** | **+4.22** |
| **Held-out Marathi BPC** *(lower is better)* | 2.8584 | **2.1942** | **−0.6642** | 2.8584 | **2.1942** | **−0.6642** |

- **Output quality**: Devanagari script purity jumped from `91.86%`–`93.83%` to **`100.00%`**, and clean EOS stopping rose from `0.00%` (`alpaca_v0`) / `36.61%` (`chat`) to **`67.70%` / `69.21%`**.
- **Data Audit**: An initial leakage audit found 4 of 10 legacy test prompts overlapped with training data; the pipeline was rebuilt (`pipeline_version: 2.2`) with fixed Devanagari word tokenization ([`src/marathi_llm/data/text.py`](src/marathi_llm/data/text.py)) and widened decontamination checks. *(Details in [`docs/legacy/leakage_audit.md`](docs/legacy/leakage_audit.md).)*

---

## 2. Finding the Right Context Length (`max_seq_len = 768`)

At `max_seq_len = 512`, over half of `IndicAlign` (53%) and `SandLogic` (71%) rows were truncated. Profiling on the RTX 3050 Ti (4 GB VRAM) showed:
- Increasing `max_seq_len` from `512` to `2048` only raised peak reserved VRAM from `1.42 GB` to `1.70 GB` (zero OOMs).
- A paired 6k-row test confirmed `768` tokens significantly improved BPC (`2.3245 → 2.2879`) and `mr→en` translation (`+3.09` chrF++).
- **Decision**: Rebuilt all datasets (`S0`–`S3`) at `max_seq_len = 768`. Retraining the `Qwen2.5-1.5B-Instruct` control at `768` (`A_qwen25_1p5b_768`) improved MILU (`28.64% → 29.14%`), BPC (`2.2342 → 2.1724`), and EOS rate (`37.11% → 42.43%`).

---

## 3. Dataset Screening (`Qwen2.5-1.5B-Instruct`, `max_seq_len = 768`)

Each dataset was trained for 1 epoch (`seed=0`, response-only loss) and evaluated on MILU dev (`n=810`), Flores-IN (`n=200`), and BPC (`n=997`):

| Metric | `S0`: Alpaca-mr (`12k`) | `S1`: IndicAlign (`12k`) | `S2`: SandLogic (`12k`) | `S3`: Aya-mr (`1.2k`) | **50% `S2` + 50% `S0` (`12k`)** |
|---|---:|---:|---:|---:|---:|
| **MILU dev acc (%)** | 29.14 | 28.77 | 30.12 | 28.77 | **31.60** |
| **Flores en→mr chrF++** | **11.60** | 11.12 | 10.69 | 7.62 | 11.58 |
| **Flores mr→en chrF++** | 27.18 | 23.32 | **29.67** | 22.98 | 26.97 |
| **Held-out BPC** *(lower is better)* | 2.1724 | 2.1860 | 2.1721 | 2.6156 | **2.1550** |
| **Devanagari Purity (%)** | **100.00** | **100.00** | 84.39 | 99.38 | 99.92 |
| **English Leak (%)** | **0.00** | **0.00** | 15.61 | 0.62 | 0.08 |
| **Clean EOS Rate (%)** | **42.43** | 16.50 | 33.00 | 13.50 | 35.00 |

**Takeaway**: `SandLogic` (`S2`) boosted reasoning (`MILU`) and `mr→en` translation, but leaked `15.61%` English. Mixing it **50/50 with `Alpaca-mr` (`S0`)** achieved the best MILU (`31.60%`) and lowest BPC (`2.1550`) while cutting English leakage to `0.08%`. *(Full tables: [`results/summary.md`](results/summary.md).)*

---

## 4. Candidate Models & Tokenizer Efficiency *(Screening Planned)*

Tokenizers with better Devanagari support fit far more Marathi text into `max_seq_len = 768`:

| Model | Tokens / Marathi Word | Rows Kept at `768` (`S0` / `S1` / `S2` / `S3`) | Status |
|---|---:|---|---|
| `Qwen2.5-1.5B-Instruct` | 6.60 | `94.3%` / `59.6%` / `47.6%` / `88.8%` | Done (Control) |
| `Qwen3-1.7B` | — | `94.8%` / `60.0%` / `48.7%` / `88.9%` | Planned |
| `Gemma-3-1B-it` | — | `100.0%` / `90.5%` / `98.8%` / `97.6%` | Planned |
| `Llama-3.2-1B-Instruct` | — | `99.0%` / `72.0%` / `67.6%` / `90.5%` | Planned |
| `Sarvam-1` | **1.77** | `100.0%` / `91.2%` / `99.6%` / `98.0%` | Planned |

### Potential Benchmark & Tokenizer Upgrades
- **Newer AI4Bharat Eval Suites**: For final held-out testing, `Indic-LLM-Eval-Suite` offers updated, human-validated replacements for our current benchmarks—specifically **`MILU-1.5`** (`ai4bharat/MILU-1.5`, 8 domains / 41 subjects) and **`Indic-IFEval-1.5`**, along with **`Indic-Bias`** for social-bias/fairness checks.
- **Tokenizer & Script Follow-ups**: **`VocabAdaptation`** and **`RomanSetu`** are relevant future directions for reducing `Qwen2.5-1.5B`'s high Marathi token fertility (`6.60` tokens/word) and supporting Romanized Marathi inputs.

---

## Hardware Profile (RTX 3050 Ti Laptop, 4 GB VRAM)

- **Peak VRAM**: `1.38 GB` allocated (`1.45 GB` reserved) at `batch=1, accum=8, max_seq_len=512`
- **Speed & Thermals**: `~1.99 samples/s`, `59 °C`, `33.2 W` (~1.67 hours for a 12k run) — [`results/hw_profile.json`](results/hw_profile.json)

---

## Quickstart & Reproduction

```bash
# 1. Activate environment
source .venv/bin/activate        # or .venv/bin/activate.fish for fish

# 2. Run tests
.venv/bin/pytest

# 3. Reproduce the 4-way Base vs. v0 evaluation
.venv/bin/python -m marathi_llm.eval.runner --run-id base_chat   --prompt-format chat      --skip-ifeval
.venv/bin/python -m marathi_llm.eval.runner --run-id base_alpaca --prompt-format alpaca_v0 --skip-ifeval
.venv/bin/python -m marathi_llm.eval.runner --run-id v0_alpaca   --prompt-format alpaca_v0 --skip-ifeval --adapter DragonLegend/marathi-qwen2.5-lora
.venv/bin/python -m marathi_llm.eval.runner --run-id v0_chat     --prompt-format chat      --skip-ifeval --adapter DragonLegend/marathi-qwen2.5-lora

# 4. Rebuild Alpaca-mr dataset & run contamination audit
.venv/bin/python -m marathi_llm.data.build --config configs/data/s0_alpaca.yaml
.venv/bin/python scripts/audit_v0_contamination.py
```

<details>
<summary>Repository Structure</summary>

```text
marathi-llm/
├── configs/        # Model, data, and training YAML configs
├── data/           # Cleaned 768-token datasets (S0–S3), splits, and eval benchmarks
├── docs/           # EVAL.md, DATA_CARD.md, and legacy/ Phase 1 audit reports
├── results/        # Benchmark summaries, figures, tables, and hardware profile
├── scripts/        # Audit, profiling, and screening scripts
├── src/marathi_llm/# Core package (data/, eval/, train.py, generate.py)
└── tests/          # Unit and regression tests
```

</details>
