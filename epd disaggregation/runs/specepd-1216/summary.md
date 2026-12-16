# SpecEPD run `specepd-1216`

Topology — EPD. One pass per measured cell. C and D are unmeasured.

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
