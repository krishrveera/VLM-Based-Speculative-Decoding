# Results tables (generated)

## Q1: speedup vs. load, vLLM (600 questions)

| Users | No speculation (tok/s) | EAGLE-3 | Text-only drafter (Qwen2.5-0.5B) | Suffix decoding | N-gram (prompt lookup) |
|---|---|---|---|---|---|
| 1 | 77 | 1.36x [1.34–1.38] | 1.40x [1.36–1.44] | 1.35x [1.32–1.38] | 1.20x [1.17–1.23] |
| 4 | 285 | 1.20x | 1.21x | 1.14x | 1.04x |
| 8 | 493 | 1.17x | 1.18x | 1.10x | 1.00x |
| 16 | 788 | 1.07x | 1.11x | 0.95x | 0.94x |
| 32 | 1097 | 1.01x | 1.02x | 0.82x | 0.87x |
| Accepted tokens / step | – | 0.64 | 1.68 | 0.42 | 0.22 |

## Q1 / H1: speedup by task at one user, vLLM

| Task | EAGLE-3 | Text-only drafter (Qwen2.5-0.5B) | Suffix decoding | N-gram (prompt lookup) |
|---|---|---|---|---|
| General VQA | 1.62x (1.08) | 1.10x (1.01) | 1.22x (0.31) | 1.05x (0.06) |
| Text VQA | 1.33x (0.68) | 1.05x (0.97) | 1.12x (0.20) | 1.04x (0.07) |
| Chart QA | 1.43x (0.80) | 1.34x (1.65) | 1.40x (0.55) | 1.26x (0.33) |
| Captioning | 1.70x (1.00) | 1.07x (0.95) | 1.22x (0.24) | 1.04x (0.02) |
| Reasoning | 1.35x (0.59) | 1.88x (2.56) | 1.60x (0.67) | 1.44x (0.46) |
| Multi-turn | 1.28x (0.54) | 1.45x (1.77) | 1.34x (0.42) | 1.20x (0.24) |

Cell: speedup at one user (accepted draft tokens per step, from streamed chunks).

## Q2: resolution (closed loop)

| Method | Users | Low (~245) | Default (~679) | High (~1,305) | X-high (~4,159) |
|---|---|---|---|---|---|
| No speculation | 1 | 79 tok/s | 77 tok/s | 76 tok/s | 66 tok/s |
| No speculation | 32 | 1242 tok/s | 1097 tok/s | 828 tok/s | 363 tok/s |
| EAGLE-3 | 1 | 1.39x | 1.36x | 1.32x | 1.16x |
| EAGLE-3 | 32 | 1.12x | 1.01x | 1.00x | 0.93x |
| Text-only drafter (Qwen2.5-0.5B) | 1 | 1.46x | 1.40x | 1.37x | 1.20x |
| Text-only drafter (Qwen2.5-0.5B) | 32 | 1.16x | 1.02x | 0.99x | 0.93x |
| Suffix decoding | 1 | 1.38x | 1.35x | 1.30x | 1.15x |
| Suffix decoding | 32 | 0.84x | 0.82x | 0.81x | 0.85x |
| N-gram (prompt lookup) | 1 | 1.23x | 1.20x | 1.16x | 1.04x |
| N-gram (prompt lookup) | 32 | 0.92x | 0.87x | 0.84x | 0.88x |

Visual tokens per image in brackets (mean). Non-default resolutions use 300 questions (50 per task).

## Open loop: goodput and tail latency vs. offered load

| Method | 0.5 req/s | 1 req/s | 2 req/s | 3 req/s | 4 req/s | 6 req/s | 8 req/s |
|---|---|---|---|---|---|---|---|
| No speculation | 0.51 / 7.68 s | 1.01 / 8.13 s | 1.98 / 9.46 s | 2.90 / 10.29 s | 3.79 / 11.66 s | 5.13 / 15.50 s | 5.95 / 23.46 s |
| EAGLE-3 | 0.51 / 7.09 s | 1.02 / 7.27 s | 2.00 / 8.03 s | 2.95 / 9.38 s | 3.85 / 12.55 s | 5.41 / 17.16 s | 4.49 / 27.02 s |
| Text-only drafter (Qwen2.5-0.5B) | 0.51 / 5.22 s | 1.02 / 5.55 s | 2.01 / 6.44 s | 3.00 / 7.76 s | 3.92 / 8.70 s | 5.41 / 13.93 s | 1.79 / 25.11 s |
| Suffix decoding | 0.51 / 5.74 s | 1.01 / 6.13 s | 1.99 / 7.35 s | 2.97 / 8.99 s | 3.88 / 11.60 s | 1.59 / 32.84 s | 0.54 / 38.78 s |
| N-gram (prompt lookup) | 0.51 / 6.19 s | 1.01 / 6.88 s | 1.98 / 8.30 s | 2.93 / 9.89 s | 3.83 / 12.57 s | 3.00 / 27.81 s | 0.85 / 36.14 s |

Cell: goodput (requests/s meeting TTFT <= 2 s and TPOT <= 60 ms) / end-to-end latency p95.

## Run-to-run noise (repeats)

| Method | Users | tok/s run 1 / 2 / 3 | Spread |
|---|---|---|---|
| No speculation | 16 | 788 / 786 / 794 | 0.9% |
| No speculation | 32 | 1097 / 1093 / 1110 | 1.5% |
| EAGLE-3 | 16 | 841 / 849 / 844 | 0.9% |
| EAGLE-3 | 32 | 1105 / 1114 / 1119 | 1.3% |
| Text-only drafter (Qwen2.5-0.5B) | 16 | 874 / 871 / 871 | 0.3% |
| Text-only drafter (Qwen2.5-0.5B) | 32 | 1114 / 1131 / 1131 | 1.4% |
| Suffix decoding | 16 | 750 / 750 / 749 | 0.1% |
| Suffix decoding | 32 | 896 / 890 / 882 | 1.6% |
| N-gram (prompt lookup) | 16 | 743 / 738 / 736 | 0.9% |
| N-gram (prompt lookup) | 32 | 955 / 952 / 951 | 0.4% |

## Second engine: SGLang

| Users | No speculation (tok/s) | EAGLE-1 (MMSpec draft) | EAGLE-3, tree | N-gram (prompt lookup) |
|---|---|---|---|---|
| 1 | 79 | 1.38x [1.35–1.41] | 1.30x [1.28–1.33] | 1.16x [1.13–1.19] |
| 4 | 279 | 1.27x | 1.11x | 1.02x |
| 8 | 473 | 1.21x | 0.98x | 0.98x |
| 16 | 722 | 1.13x | 0.78x | 0.87x |
| 32 | 1013 | 1.07x | 0.63x | 0.73x |
| Accepted tokens / step | – | 1.20 | 1.27 | 0.66 |

## Q2 research-code setting: vision-aware vs. vision-agnostic drafters by resolution

| Method | Resolution | General VQA | Text VQA | Captioning | Chart QA | Reasoning | Multi-turn | Overall |
|---|---|---|---|---|---|---|---|---|
| EAGLE-1 | low | 1.94x (2.31) | 1.77x (1.92) | 2.25x (2.38) | 2.09x (2.37) | 2.41x (2.60) | 2.25x (2.33) | 2.24x (2.37) |
| EAGLE-1 | high | 1.06x (2.24) | 1.29x (2.14) | 1.75x (2.35) | 1.31x (2.36) | 1.79x (2.24) | 1.58x (1.66) | 1.57x (1.88) |
| EAGLE-2 | low | 1.75x (1.76) | 1.63x (1.49) | 1.95x (1.71) | 1.93x (1.90) | 2.13x (2.05) | 1.99x (1.76) | 1.98x (1.79) |
| EAGLE-2 | high | 1.03x (1.71) | 1.25x (1.74) | 1.59x (1.70) | 1.26x (1.85) | 1.67x (1.77) | 1.48x (1.27) | 1.47x (1.45) |
| ViSpec | low | 2.01x (2.40) | 1.80x (1.98) | 2.25x (2.30) | 2.07x (2.34) | 2.29x (2.43) | 2.20x (2.19) | 2.19x (2.25) |
| ViSpec | high | 1.09x (2.30) | 1.30x (2.21) | 1.74x (2.30) | 1.28x (2.22) | 1.85x (2.37) | 1.81x (2.17) | 1.70x (2.23) |

MMSpec research code, A100, batch 1, 300 questions (50 per task); cell: pooled speedup over MMSpec's pure-greedy baseline (accepted draft tokens per step). Low ~245, high ~1,305 visual tokens per image.

## Same method across settings (speedup over no speculation)

| Method | MMSpec paper (A100, batch 1) | Ours, research code (L4, batch 1) | Ours, research code (A100, batch 1) low / high res | Static batching (A6000) b1 / b16 | Production engine 1 / 16 / 32 users |
|---|---|---|---|---|---|
| EAGLE-1 | 2.11x | 1.56x | 2.24 / 1.57 | 1.86 / 0.98 | 1.38 / 1.13 / 1.07 (SGLang, same draft) |
| EAGLE-2 | 2.02x | 1.54x | 1.98 / 1.47 | 1.72 / 1.01 | not supported |
| EAGLE-3 | 0.96x | 0.67x | – | 0.74 / 0.53 | 1.36 / 1.07 / 1.01 (vLLM, community draft) |
| ViSpec | 1.51x | 1.58x | 2.19 / 1.70 | 1.84 / 0.97 | not supported |
| MSD | 2.58x | 1.66x | – | 1.86 / 0.81 | not supported |
| Medusa | 1.49x | 1.09x | – | 1.13 / 0.78 | not supported |
| Prompt lookup / n-gram | 1.05x | 0.99x | – | 1.17 / 1.08 | 1.20 / 0.94 / 0.87 (vLLM n-gram) |
| SAM / suffix | 2.17x | 0.97x | – | 1.19 / 1.10 | 1.35 / 0.95 / 0.82 (vLLM suffix decoding) |
| Text-only drafter | – | – | – | – | 1.40 / 1.11 / 1.02 (vLLM, Qwen2.5-0.5B) |
