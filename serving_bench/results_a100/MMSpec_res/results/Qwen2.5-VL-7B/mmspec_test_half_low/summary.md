# MMSpec summary — results/Qwen2.5-VL-7B/mmspec_test_half_low

Baseline: `baseline_greedy-temperature-0.jsonl` (300/300 samples). Cells: MAT / speedup_tps (paper speedup in brackets). EM = exact text match vs baseline; Len = same token count per turn.

| Method | GQA | TVQA | IC | CQA | CR | MTC | Overall | EM | Len | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| eagle | 2.31 / 1.94× [1.81×] | 1.92 / 1.77× [1.28×] | 2.38 / 2.25× [2.59×] | 2.37 / 2.09× [1.93×] | 2.60 / 2.41× [2.22×] | 2.33 / 2.25× [2.14×] | 2.37 / 2.24× [2.11×] | 31% | 4% | 300 |
| eagle2 | 1.76 / 1.75× [1.73×] | 1.49 / 1.63× [1.17×] | 1.71 / 1.95× [2.32×] | 1.90 / 1.93× [1.95×] | 2.05 / 2.13× [2.56×] | 1.76 / 1.99× [1.92×] | 1.79 / 1.98× [2.02×] | 33% | 7% | 300 |
| vispec | 2.40 / 2.01× [1.67×] | 1.98 / 1.80× [1.12×] | 2.30 / 2.25× [2.07×] | 2.34 / 2.07× [1.72×] | 2.43 / 2.29× [1.52×] | 2.19 / 2.20× [1.42×] | 2.25 / 2.19× [1.51×] | 26% | 7% | 300 |

## Overall: aggregation check

Same runs, different ways to average. If they disagree a lot, say which one any claim uses.

| Method | MAT (kind) | Pooled tok/s | Pooled time | Mean per-sample | Median per-sample | End-to-end | p50 / p95 latency (s) | Baseline p50 / p95 (s) | Tokens vs base |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| eagle | 2.37 (exact) | 2.24× | 2.28× | 2.04× | 2.01× | — | 1.68 / 16.04 | 3.53 / 42.80 | 0.98 |
| eagle2 | 1.79 (exact) | 1.98× | 1.97× | 1.81× | 1.76× | — | 1.91 / 19.33 | 3.53 / 42.80 | 1.00 |
| vispec | 2.25 (exact) | 2.19× | 2.23× | 2.04× | 2.00× | — | 1.73 / 17.81 | 3.53 / 42.80 | 0.98 |

MAT kind: `exact` = accepted tokens ÷ verify steps; `running_avg` = original MSD output, a cumulative average over the whole run, so per-task MAT cells for it are not task averages (use the `msd_e2e` run).
End-to-end: only for runs that log `embed_prep_time` (`msd_e2e`); adds embedding-prep time (GPU copies, token embedding, vision encoder) that the original MSD timer leaves out. Tokens vs base ≠ 1.00 means outputs differ in length: check before trusting speedup.
