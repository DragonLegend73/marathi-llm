# Marathi LLM Study — Benchmark Evaluation Summary

Generated automatically from `results/runs` across 12 run(s).

## 1. Overview Comparison Table

| Run ID | Model | Adapter | Prompt Format | MILU Val Acc (%) | Flores en→mr (chrF++) | Flores mr→en (chrF++) | Flores n | Held-out BPC | Script Purity (%) | EOS Rate (%) | IFEval Ground (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `A_qwen25_1p5b` | Qwen2.5-1.5B-Instruct-bnb-4bit | adapter | `chat` | 28.64 [25.68, 31.98] | 10.70 [10.40, 11.03] | 28.26 [27.48, 29.09] | 997 | 2.2342 | 100.00% | 37.11% | — |
| `A_qwen25_1p5b_768` | Qwen2.5-1.5B-Instruct-bnb-4bit | adapter | `chat` | 29.14 [25.93, 32.22] | 11.20 [10.86, 11.56] | 28.86 [27.91, 29.78] | 997 | 2.1724 | 100.00% | 42.43% | — |
| `B2_s1_indicalign_12k` | Qwen2.5-1.5B-Instruct-bnb-4bit | adapter | `chat` | 28.77 [25.43, 31.98] | 11.12 [10.52, 11.74] | 23.32 [21.29, 25.54] | 200 | 2.1860 | 100.00% | 16.50% | — |
| `B3_s2_sandlogic_12k` | Qwen2.5-1.5B-Instruct-bnb-4bit | adapter | `chat` | 30.12 [27.16, 33.33] | 10.69 [9.97, 11.39] | 29.67 [27.51, 31.79] | 200 | 2.1721 | 84.39% | 33.00% | — |
| `B4_s3_aya_1p2k` | Qwen2.5-1.5B-Instruct-bnb-4bit | adapter | `chat` | 28.77 [25.80, 31.85] | 7.62 [7.10, 8.15] | 22.98 [21.37, 24.70] | 200 | 2.6156 | 99.38% | 13.50% | — |
| `B5_mix_s2_s0_12k` | Qwen2.5-1.5B-Instruct-bnb-4bit | adapter | `chat` | 31.60 [28.64, 34.82] | 11.58 [10.76, 12.36] | 26.97 [24.73, 29.12] | 200 | 2.1550 [2.1325, 2.1784] | 99.92% | 35.00% | — |
| `E3_s1_6k_cap512` | Qwen2.5-1.5B-Instruct-bnb-4bit | adapter | `chat` | 27.41 [24.44, 30.49] | 9.85 [9.29, 10.40] | 21.67 [19.69, 23.95] | 200 | 2.3245 | 99.69% | 23.00% | — |
| `E3_s1_6k_cap768` | Qwen2.5-1.5B-Instruct-bnb-4bit | adapter | `chat` | 27.41 [24.32, 30.37] | 9.92 [9.38, 10.43] | 24.76 [22.78, 27.10] | 200 | 2.2879 | 99.77% | 27.00% | — |
| `base_alpaca` | Qwen2.5-1.5B-Instruct-bnb-4bit | none | `alpaca_v0` | 26.54 [23.58, 29.63] | 10.59 [10.42, 10.76] | 12.48 [12.11, 12.85] | 997 | 2.8584 | 93.83% | 0.00% | — |
| `base_chat` | Qwen2.5-1.5B-Instruct-bnb-4bit | none | `chat` | 27.16 [24.20, 30.37] | 9.45 [9.16, 9.73] | 25.47 [24.71, 26.15] | 997 | 2.8584 | 91.86% | 36.61% | — |
| `v0_alpaca` | Qwen2.5-1.5B-Instruct-bnb-4bit | marathi-qwen2.5-lora | `alpaca_v0` | 35.06 [31.85, 38.40] | 14.44 [14.05, 14.84] | 29.33 [28.34, 30.29] | 997 | 2.1942 | 100.00% | 67.70% | — |
| `v0_chat` | Qwen2.5-1.5B-Instruct-bnb-4bit | marathi-qwen2.5-lora | `chat` | 33.33 [30.12, 36.54] | 14.39 [13.98, 14.78] | 29.69 [28.71, 30.70] | 997 | 2.1942 | 100.00% | 69.21% | — |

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
