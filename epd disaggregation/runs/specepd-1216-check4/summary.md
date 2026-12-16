# SpecEPD run `specepd-1216-check4`

Topology — EPD. One pass per measured cell. C and D are unmeasured.

## Warmup

| Mode | OK | Failed | Distinct captions | Solo = concurrent | Matches A |
|---|---|---|---|---|---|
| A | 4 | 0 | True | True | reference |
| B | 4 | 0 | True | True | False |

## Warmup diagnostics only

| Mode | Tokens | Seconds | TTFT ms | TPOT ms | E2E ms | 128 tokens | Images on E | Local image calls | First solo vs concurrent difference (zero-based) |
|---|---|---|---|---|---|---|---|---|---|
| A | 512 | 23.55 | 447.11 | 31.08 | 4318.06 | 100.0% | 4 | 0 | — |
| B | 512 | 23.02 | 1696.46 | 20.45 | 4207.57 | 100.0% | 4 | 0 | — |

Warmup medians include first-use costs. The image count includes any encoder health probes observed in the interval. These requests are excluded from the measured cells.

## Measured cells

| Cell | OK | Failed | Tokens | Seconds | Tokens/s | TTFT ms | TPOT ms | E2E ms | 128 tokens | Bundled requests |
|---|---|---|---|---|---|---|---|---|---|---|
| A-light | unmeasured | — | — | — | — | — | — | — | — | — |
| B-light | unmeasured | — | — | — | — | — | — | — | — | — |
| A-busy | unmeasured | — | — | — | — | — | — | — | — | — |
| B-busy | unmeasured | — | — | — | — | — | — | — | — | — |
| A-burst | unmeasured | — | — | — | — | — | — | — | — | — |
| B-burst | unmeasured | — | — | — | — | — | — | — | — | — |

Throughput includes partial emissions and spans the first submission to the last completion, including burst gaps. Latencies are medians of successful requests. Bundled chunks limit token timing resolution. TPOT excludes single-token responses.

## Matched comparisons

| Trace | Eligibility | Throughput B/A | TTFT B−A ms | TPOT B−A ms | E2E B−A ms |
|---|---|---|---|---|---|
| light | incomplete pair | — | — | — | — |
| busy | incomplete pair | — | — | — | — |
| burst | incomplete pair | — | — | — | — |

## Token IDs and finish reasons

| Trace | Pairs checked | Exact | First changed request | Zero-based index | Length A / B | Finish A / B |
|---|---|---|---|---|---|---|
| warmup | 4 | 0 | mmspec_282 | 19 | 128 / 128 | length / length |

## Held-out target check

| Image | First index | Emitted argmax A / B | Same argmax | Same top two | Top-two margins A / B | Same mRoPE position |
|---|---|---|---|---|---|---|
| mmspec_282 | 19 | True / True | False | False | 0.00000 / 0.00000 | True |
| mmspec_215 | 10 | True / True | False | False | 0.12500 / 0.00000 | True |
