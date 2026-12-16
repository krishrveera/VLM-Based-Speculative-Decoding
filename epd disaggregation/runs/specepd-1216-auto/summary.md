# SpecEPD run `specepd-1216-auto`

Topology — E+PD. One pass per measured cell. C and D are unmeasured.

## Warmup

| Mode | OK | Failed | Distinct captions | Solo = concurrent | Matches A |
|---|---|---|---|---|---|
| A | 4 | 0 | True | False | reference |

## Warmup diagnostics only

| Mode | Tokens | Seconds | TTFT ms | TPOT ms | E2E ms | 128 tokens | Images on E | Local image calls | First solo vs concurrent difference (zero-based) |
|---|---|---|---|---|---|---|---|---|---|
| A | 512 | 19.88 | 372.82 | 23.01 | 3467.80 | 100.0% | 6 | 0 | 53 |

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
