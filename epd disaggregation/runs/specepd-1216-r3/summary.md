# SpecEPD run `specepd-1216-r3`

Topology — EPD. One pass per measured cell. C and D are unmeasured.

## Warmup

| Mode | OK | Failed | Distinct captions | Solo = concurrent | Matches A |
|---|---|---|---|---|---|
| A | 4 | 0 | True | True | reference |
| B | 4 | 0 | True | True | False |

## Warmup diagnostics only

| Mode | Tokens | Seconds | TTFT ms | TPOT ms | E2E ms | 128 tokens | Images on E | Local image calls | First solo vs concurrent difference (zero-based) |
|---|---|---|---|---|---|---|---|---|---|
| A | 512 | 20.77 | 317.78 | 30.85 | 4279.53 | 100.0% | 4 | 0 | — |
| B | 512 | 19.42 | 1249.53 | 19.38 | 3681.93 | 100.0% | 4 | 0 | — |

Warmup medians include first-use costs. The image count includes any encoder health probes observed in the interval. These requests are excluded from the measured cells.

## Measured cells

| Cell | OK | Failed | Tokens | Seconds | Tokens/s | TTFT ms | TPOT ms | E2E ms | 128 tokens | Bundled requests |
|---|---|---|---|---|---|---|---|---|---|---|
| A-light | 8 | 0 | 1024 | 32.96 | 31.07 | 205.24 | 30.83 | 4120.69 | 100.0% | 8 |
| B-light | 8 | 0 | 1015 | 21.61 | 46.98 | 239.97 | 19.31 | 2691.82 | 87.5% | 8 |
| A-busy | 32 | 0 | 4087 | 17.39 | 235.08 | 319.69 | 30.97 | 4256.54 | 96.9% | 32 |
| B-busy | 32 | 0 | 4087 | 11.94 | 342.29 | 344.81 | 18.21 | 2707.27 | 96.9% | 32 |
| A-burst | 16 | 0 | 2048 | 7.07 | 289.85 | 507.80 | 30.72 | 4417.10 | 100.0% | 16 |
| B-burst | 16 | 0 | 2039 | 6.74 | 302.37 | 721.15 | 22.97 | 3671.06 | 93.8% | 16 |

Throughput includes partial emissions and spans the first submission to the last completion, including burst gaps. Latencies are medians of successful requests. Bundled chunks limit token timing resolution. TPOT excludes single-token responses.

## Matched comparisons

| Trace | Eligibility | Throughput B/A | TTFT B−A ms | TPOT B−A ms | E2E B−A ms |
|---|---|---|---|---|---|
| light | output mismatch or unchecked | — | — | — | — |
| busy | output mismatch or unchecked | — | — | — | — |
| burst | output mismatch or unchecked | — | — | — | — |

## Token IDs and finish reasons

| Trace | Pairs checked | Exact | First changed request | Zero-based index | Length A / B | Finish A / B |
|---|---|---|---|---|---|---|
| warmup | 4 | 0 | mmspec_282 | 19 | 128 / 128 | length / length |
| light | 8 | 0 | mmspec_204 | 11 | 128 / 128 | length / length |
| busy | 32 | 5 | mmspec_204 | 11 | 128 / 128 | length / length |
| burst | 16 | 1 | mmspec_204 | 11 | 128 / 128 | length / length |

## Burst waves

| Cell | Wave | Scheduled ms | OK | Median TTFT ms | Max TTFT ms | Overlapping arrivals |
|---|---|---|---|---|---|---|
| A-burst | 1 | 0.00 | 4 | 408.59 | 456.68 | 0 |
| A-burst | 2 | 1030.17 | 8 | 1682.98 | 1792.05 | 8 |
| A-burst | 3 | 2678.45 | 4 | 429.02 | 588.69 | 4 |
| B-burst | 1 | 0.00 | 4 | 641.14 | 681.65 | 0 |
| B-burst | 2 | 1030.17 | 8 | 862.48 | 899.48 | 8 |
| B-burst | 3 | 2678.45 | 4 | 720.57 | 721.43 | 4 |

Overlap counts submissions during an earlier wave's first-to-last streamed token interval. Zero overlapping arrivals means the burst did not demonstrate decode contention.

## Execution evidence

| Cell | Images | Encoder calls | Local image calls | Encoder busy | Gap min / median / max ms | Draft calls | Verify calls | Proposed tokens | Accepted drafts |
|---|---|---|---|---|---|---|---|---|---|
| A-light | 8 | 8 | 0 | 0.5% | 4034.22 / 4097.23 / 4207.88 | 0 | 0 | unavailable | unavailable |
| B-light | 8 | 8 | 0 | 0.8% | 2349.27 / 2792.61 / 2996.69 | 498 | 498 | 1470 | 520 |
| A-busy | 32 | 32 | 0 | 4.0% | 8.38 / 17.86 / 3927.58 | 0 | 0 | unavailable | unavailable |
| B-busy | 32 | 32 | 0 | 5.9% | 11.38 / 59.82 / 2228.78 | 293 | 293 | 5901 | 2105 |
| A-burst | 16 | 16 | 0 | 4.8% | 10.80 / 14.91 / 1365.52 | 0 | 0 | unavailable | unavailable |
| B-burst | 16 | 16 | 0 | 5.1% | 11.10 / 15.66 / 1365.77 | 130 | 130 | 2931 | 1054 |

## Observed timing by phase

| Cell | Phase | Batch size → median ms (samples) |
|---|---|---|
| A-light | queue | 1 → 0.10 (8) |
| A-light | encode | 1 → 22.72 (8) |
| A-light | prefill | 1 → 62.00 (8) |
| A-light | ar | 1 → 31.01 (1024) |
| B-light | queue | 1 → 0.06 (8) |
| B-light | encode | 1 → 22.78 (8) |
| B-light | prefill | 1 → 62.37 (8) |
| B-light | draft_prefill | 1 → 4.46 (8) |
| B-light | draft | 1 → 5.06 (498) |
| B-light | verify | 1 → 31.76 (498) |
| B-light | draft_extend | 1 → 2.69 (498) |
| B-light | round | 1 → 40.17 (498) |
| A-busy | queue | 1 → 0.12 (32) |
| A-busy | encode | 1 → 22.19 (32) |
| A-busy | prefill | 1 → 55.31 (20), 2 → 71.08 (6) |
| A-busy | ar | 1 → 39.66 (5), 2 → 31.41 (8), 3 → 32.10 (12), 4 → 33.76 (11), 5 → 30.33 (21), 6 → 30.87 (17), 7 → 30.32 (29), 8 → 31.16 (447) |
| B-busy | queue | 1 → 0.06 (32) |
| B-busy | encode | 1 → 22.48 (32) |
| B-busy | prefill | 1 → 53.29 (23), 2 → 70.51 (3), 3 → 99.77 (1) |
| B-busy | draft_prefill | 1 → 3.89 (23), 2 → 4.51 (3), 3 → 5.52 (1) |
| B-busy | draft | 1 → 5.13 (18), 2 → 5.18 (7), 3 → 5.65 (3), 4 → 7.00 (8), 5 → 5.67 (18), 6 → 5.59 (17), 7 → 5.39 (42), 8 → 5.03 (180) |
| B-busy | verify | 1 → 32.37 (18), 2 → 32.35 (7), 3 → 33.61 (3), 4 → 31.80 (8), 5 → 30.58 (18), 6 → 30.40 (17), 7 → 29.60 (42), 8 → 29.25 (180) |
| B-busy | draft_extend | 1 → 2.72 (18), 2 → 2.81 (7), 3 → 3.00 (3), 4 → 3.40 (8), 5 → 2.75 (18), 6 → 2.70 (17), 7 → 2.67 (42), 8 → 2.62 (180) |
| B-busy | round | 1 → 40.57 (18), 2 → 40.84 (7), 3 → 43.30 (3), 4 → 42.52 (8), 5 → 39.29 (18), 6 → 38.99 (17), 7 → 38.05 (42), 8 → 37.70 (180) |
| A-burst | queue | 1 → 37.25 (16) |
| A-burst | encode | 1 → 21.18 (16) |
| A-burst | prefill | 1 → 46.30 (4), 2 → 122.35 (4), 4 → 158.69 (1) |
| A-burst | ar | 1 → 37.23 (5), 2 → 31.16 (6), 3 → 32.21 (2), 4 → 33.33 (30), 5 → 30.45 (1), 6 → 29.97 (43), 7 → 31.49 (2), 8 → 31.10 (6), 9 → 32.15 (2), 10 → 30.01 (43), 11 → 30.31 (1), 12 → 29.51 (30), 13 → 31.90 (2), 14 → 31.00 (6), 15 → 30.33 (5), 16 → 29.86 (36) |
| B-burst | queue | 1 → 64.72 (16) |
| B-burst | encode | 1 → 21.92 (16) |
| B-burst | prefill | 1 → 55.09 (3), 2 → 71.14 (5), 3 → 99.94 (1) |
| B-burst | draft_prefill | 1 → 3.74 (3), 2 → 4.46 (5), 3 → 5.42 (1) |
| B-burst | draft | 1 → 5.05 (18), 2 → 5.82 (1), 3 → 5.06 (3), 4 → 5.16 (42), 5 → 100.73 (1), 6 → 50.10 (2), 7 → 52.54 (2), 8 → 56.28 (2), 9 → 101.04 (1), 10 → 102.20 (1), 11 → 4.93 (3), 12 → 5.02 (33), 13 → 5.18 (8), 15 → 5.05 (11), 16 → 101.86 (2) |
| B-burst | verify | 1 → 32.10 (18), 2 → 30.86 (1), 3 → 31.57 (3), 4 → 30.90 (42), 5 → 32.17 (1), 6 → 30.16 (2), 7 → 31.56 (2), 8 → 29.63 (2), 9 → 28.69 (1), 10 → 34.68 (1), 11 → 27.99 (3), 12 → 28.14 (33), 13 → 27.81 (8), 15 → 27.00 (11), 16 → 26.66 (2) |
| B-burst | draft_extend | 1 → 2.72 (18), 2 → 2.63 (1), 3 → 2.70 (3), 4 → 2.68 (42), 5 → 2.62 (1), 6 → 2.90 (2), 7 → 2.96 (2), 8 → 2.81 (2), 9 → 2.71 (1), 10 → 2.52 (1), 11 → 2.80 (3), 12 → 2.55 (33), 13 → 2.49 (8), 15 → 2.48 (11), 16 → 2.72 (2) |
| B-burst | round | 1 → 40.45 (18), 2 → 39.36 (1), 3 → 39.66 (3), 4 → 39.54 (42), 5 → 135.57 (1), 6 → 83.21 (2), 7 → 87.12 (2), 8 → 88.77 (2), 9 → 132.49 (1), 10 → 139.44 (1), 11 → 35.89 (3), 12 → 36.25 (33), 13 → 36.54 (8), 15 → 35.27 (11), 16 → 131.29 (2) |

## One-way copy microbenchmark

| Shape | Type | Bytes | Median µs |
|---|---|---|---|
| 4 × 10752 | bfloat16 | 86016 | 23.05 |

Ten synchronized device-to-device copies after one warmup. The payload uses an observed B-light feature shape. This omits RPC, state management, drafting, return and verification.
