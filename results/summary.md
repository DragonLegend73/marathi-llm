# Marathi LLM Study — Benchmark Evaluation Summary

Generated automatically from `results/runs` across 16 run(s).

## 1. Overview Comparison Table

| System | Run ID | Prompt Format | MILU Val Acc (%) | Flores en→mr (chrF++) | Flores mr→en (chrF++) | Flores n | Held-out BPC | Script Purity (%) | EOS Rate (%) | IFEval Ground (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B (base, alpaca) | `base_alpaca` | `alpaca_v0` | 26.54 [23.58, 29.63] | 10.59 [10.42, 10.76] | 12.48 [12.11, 12.85] | 997 | 2.8584 | 93.83% | 0.00% | — |
| Qwen2.5-1.5B (base) | `base_chat` | `chat` | 27.16 [24.20, 30.37] | 9.45 [9.16, 9.73] | 25.47 [24.71, 26.15] | 997 | 2.8584 | 91.86% | 36.61% | — |
| Gemma-3-1B (base) | `base_gemma3_1b` | `chat` | 24.81 [21.98, 27.65] | 25.67 [24.65, 26.84] | 34.85 [33.42, 36.27] | 200 | 2.3547 [2.3258, 2.3845] | 90.66% | 99.00% | — |
| Llama-3.2-1B (base) | `base_llama32_1b` | `chat` | 26.79 [23.82, 29.88] | 17.61 [16.69, 18.54] | 25.64 [23.16, 27.95] | 200 | 2.3113 [2.2875, 2.3363] | 97.34% | 71.00% | — |
| Qwen3-1.7B (base) | `base_qwen3_1p7b` | `chat` | 27.78 [24.69, 30.74] | 11.88 [11.07, 12.74] | 39.17 [37.54, 40.80] | 200 | 2.6169 [2.5892, 2.6435] | 89.88% | 25.00% | — |
| Sarvam-1 (base) | `base_sarvam1` | `chat` | 37.90 [34.69, 41.11] | 31.08 [29.05, 33.32] | 21.45 [18.60, 24.27] | 200 | 1.5288 [1.5085, 1.5492] | 95.46% | 83.00% | — |
| Qwen2.5-1.5B + Alpaca-mr (cap=512) | `qwen25_1p5b_alpaca_512` | `chat` | 28.64 [25.68, 31.98] | 10.70 [10.40, 11.03] | 28.26 [27.48, 29.09] | 997 | 2.2342 | 100.00% | 37.11% | — |
| Qwen2.5-1.5B + Alpaca-mr | `qwen25_1p5b_alpaca_768` | `chat` | 29.14 [25.93, 32.22] | 11.20 [10.86, 11.56] | 28.86 [27.91, 29.78] | 997 | 2.1724 | 100.00% | 42.43% | — |
| Qwen2.5-1.5B + Aya-mr (1.2k) | `qwen25_1p5b_aya_768` | `chat` | 28.77 [25.80, 31.85] | 7.62 [7.10, 8.15] | 22.98 [21.37, 24.70] | 200 | 2.6156 | 99.38% | 13.50% | — |
| Qwen2.5-1.5B + IndicAlign | `qwen25_1p5b_indicalign_768` | `chat` | 28.77 [25.43, 31.98] | 11.12 [10.52, 11.74] | 23.32 [21.29, 25.54] | 200 | 2.1860 | 100.00% | 16.50% | — |
| Qwen2.5-1.5B + 50/50 SandLogic+Alpaca | `qwen25_1p5b_mix_sandlogic_alpaca_768` | `chat` | 31.60 [28.64, 34.82] | 11.58 [10.76, 12.36] | 26.97 [24.73, 29.12] | 200 | 2.1550 [2.1325, 2.1784] | 99.92% | 35.00% | — |
| Qwen2.5-1.5B + SandLogic | `qwen25_1p5b_sandlogic_768` | `chat` | 30.12 [27.16, 33.33] | 10.69 [9.97, 11.39] | 29.67 [27.51, 31.79] | 200 | 2.1721 | 84.39% | 33.00% | — |
| Qwen2.5-1.5B + IndicAlign 6k (cap=512) | `seqlen_indicalign_6k_cap512` | `chat` | 27.41 [24.44, 30.49] | 9.85 [9.29, 10.40] | 21.67 [19.69, 23.95] | 200 | 2.3245 | 99.69% | 23.00% | — |
| Qwen2.5-1.5B + IndicAlign 6k (cap=768) | `seqlen_indicalign_6k_cap768` | `chat` | 27.41 [24.32, 30.37] | 9.92 [9.38, 10.43] | 24.76 [22.78, 27.10] | 200 | 2.2879 | 99.77% | 27.00% | — |
| Qwen2.5-1.5B + v0 Pilot (alpaca) | `v0_alpaca` | `alpaca_v0` | 35.06 [31.85, 38.40] | 14.44 [14.05, 14.84] | 29.33 [28.34, 30.29] | 997 | 2.1942 | 100.00% | 67.70% | — |
| Qwen2.5-1.5B + v0 Pilot (chat) | `v0_chat` | `chat` | 33.33 [30.12, 36.54] | 14.39 [13.98, 14.78] | 29.69 [28.71, 30.70] | 997 | 2.1942 | 100.00% | 69.21% | — |

## 2. Statistical Significance & Paired Tests

### Paired Comparison: `v0_alpaca` vs `base_alpaca`

| Benchmark / Metric | Baseline (base_alpaca) | Target (v0_alpaca) | Delta (Δ) | 95% CI of Δ | Significant? (p < 0.05) |
| --- | --- | --- | --- | --- | --- |
| **MILU Validation Acc** | 26.54% | 35.06% | **+8.52 pp** | [+4.69, +12.10] | ✅ Yes (McNemar p=0.0000) |
| **Flores en→mr (chrF++)** | 10.59 | 14.44 | **+3.85** | [+3.47, +4.25] | ✅ Yes (p=0.0000) |
| **Flores mr→en (chrF++)** | 12.48 | 29.33 | **+16.84** | [+15.96, +17.65] | ✅ Yes (p=0.0000) |
| **Held-out Flores BPC** | 2.9102 | 2.2380 | **-0.6722** | [-0.6888, -0.6564] | ✅ Yes (p=0.0000) |

### Paired Comparison: `v0_chat` vs `base_chat`

| Benchmark / Metric | Baseline (base_chat) | Target (v0_chat) | Delta (Δ) | 95% CI of Δ | Significant? (p < 0.05) |
| --- | --- | --- | --- | --- | --- |
| **MILU Validation Acc** | 27.16% | 33.33% | **+6.17 pp** | [+2.71, +9.26] | ✅ Yes (McNemar p=0.0004) |
| **Flores en→mr (chrF++)** | 9.45 | 14.39 | **+4.94** | [+4.48, +5.46] | ✅ Yes (p=0.0000) |
| **Flores mr→en (chrF++)** | 25.47 | 29.69 | **+4.22** | [+3.42, +5.38] | ✅ Yes (p=0.0000) |
| **Held-out Flores BPC** | 2.9102 | 2.2380 | **-0.6722** | [-0.6888, -0.6564] | ✅ Yes (p=0.0000) |
