# MMSpec summary — results/Qwen2.5-VL-7B/mmspec_test_half_high

Baseline: `baseline_greedy-temperature-0.jsonl` (300/300 samples). Cells: MAT / speedup_tps (paper speedup in brackets). EM = exact text match vs baseline; Len = same token count per turn.

| Method | GQA | TVQA | IC | CQA | CR | MTC | Overall | EM | Len | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| eagle | 2.24 / 1.06× [1.81×] | 2.14 / 1.29× [1.28×] | 2.35 / 1.75× [2.59×] | 2.36 / 1.31× [1.93×] | 2.24 / 1.79× [2.22×] | 1.66 / 1.58× [2.14×] | 1.88 / 1.57× [2.11×] | 30% | 4% | 300 |
| eagle2 | 1.71 / 1.03× [1.73×] | 1.74 / 1.25× [1.17×] | 1.70 / 1.59× [2.32×] | 1.85 / 1.26× [1.95×] | 1.77 / 1.67× [2.56×] | 1.27 / 1.48× [1.92×] | 1.45 / 1.47× [2.02×] | 32% | 7% | 300 |
| vispec | 2.30 / 1.09× [1.67×] | 2.21 / 1.30× [1.12×] | 2.30 / 1.74× [2.07×] | 2.22 / 1.28× [1.72×] | 2.37 / 1.85× [1.52×] | 2.17 / 1.81× [1.42×] | 2.23 / 1.70× [1.51×] | 27% | 7% | 300 |

## Overall: aggregation check

Same runs, different ways to average. If they disagree a lot, say which one any claim uses.

| Method | MAT (kind) | Pooled tok/s | Pooled time | Mean per-sample | Median per-sample | End-to-end | p50 / p95 latency (s) | Baseline p50 / p95 (s) | Tokens vs base |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| eagle | 1.88 (exact) | 1.57× | 1.54× | 1.34× | 1.29× | — | 2.76 / 23.39 | 3.91 / 38.81 | 1.02 |
| eagle2 | 1.45 (exact) | 1.47× | 1.44× | 1.25× | 1.22× | — | 2.91 / 24.64 | 3.91 / 38.81 | 1.02 |
| vispec | 2.23 (exact) | 1.70× | 1.66× | 1.35× | 1.32× | — | 2.76 / 22.18 | 3.91 / 38.81 | 1.02 |

MAT kind: `exact` = accepted tokens ÷ verify steps; `running_avg` = original MSD output, a cumulative average over the whole run, so per-task MAT cells for it are not task averages (use the `msd_e2e` run).
End-to-end: only for runs that log `embed_prep_time` (`msd_e2e`); adds embedding-prep time (GPU copies, token embedding, vision encoder) that the original MSD timer leaves out. Tokens vs base ≠ 1.00 means outputs differ in length: check before trusting speedup.
