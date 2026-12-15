# Serving benchmark run log

Running record of the production-engine experiments (proposal Q1 and Q2), kept so the
final narrative can be checked against what was actually run.

## Setup (Dec 10, 2026)

- Hardware: 1x NVIDIA A100-SXM4-40GB, GCP spot `a2-highgpu-1g` (zone chosen by availability;
  first runs in asia-northeast3-b), driver 580.196.07.
- Engines: vLLM 0.35.0 (torch 2.14.0+cu130) and SGLang 1.0.0 (torch 2.14.1+cu130).
  Research-code setting: MMSpec at commit 2904868 with torch 2.7.0+cu126, transformers 4.51.3.
- Target: Qwen2.5-VL-7B-Instruct, bf16, greedy (temperature 0, no repetition penalty), up to 1,024
  new tokens per turn. MMSpec system prompt.
- Workload: MMSpec test split, 600 questions (6 tasks x 100), all turns. Images are resized once
  to fixed visual-token budgets so every engine and method sees identical inputs:
  `default` = MMSpec's 256-1280 range, `low` ~256, `high` ~1280, `xhigh` ~4096 tokens.
- Follow-up turns replay a fixed history: the answers from the reference run (vLLM baseline,
  one user at a time), so every method receives identical prompts.
- Prefix caching on (engine default); the cache is cleared before every measured run so runs
  do not reuse each other's prompts.

## Methods

| Engine | Name | What it is |
|---|---|---|
| vLLM | baseline | no speculation |
| vLLM | eagle3 | EAGLE-3 head `Rayzl/qwen2.5-vl-7b-eagle3-sgl`, 3 draft tokens (chain) |
| vLLM | ngram | prompt lookup, 5 draft tokens, n-gram 2-4 |
| vLLM | suffix | suffix decoding (SAM-like, training-free) |
| vLLM | draft_text | text-only drafter `Qwen/Qwen2.5-0.5B-Instruct`, 5 draft tokens |
| SGLang | baseline / eagle1 / eagle3_tree / ngram | second engine; eagle1 = MMSpec's EAGLE-1 draft with a small SGLang patch for image inputs |
| MMSpec code | baseline_greedy / vispec / eagle / eagle2 | research-code setting, batch 1, low and high resolution |

Not runnable in any production engine: ViSpec, MSD, Medusa, Recycling, Lookahead.
vLLM EAGLE-1 cannot take image inputs (raises NotImplementedError).

## Load settings

- Closed loop (Q1): C simulated users, each runs whole questions back to back; C = 1, 4, 8, 16, 32.
- Resolution (Q2): low / high / xhigh at C = 1 and 32, on a 300-question subset (50 per task).
- Open loop: Poisson arrivals at 0.5, 1, 2, 3, 4 requests/s, 400 requests each.
- Repeats: C = 16 and 32 repeated twice more for run-to-run noise.
- SLO for goodput: TTFT <= 2 s and TPOT <= 60 ms (from the midpoint check-in).

## Events

- Dec 10: engine smoke test (60 testmini questions) passed on both engines; results in
  `engine_smoke/a100_20261210/`.
- Dec 10: no spot A100 capacity in europe-west4-a/b; VM created in asia-northeast3-b.
- Dec 11 00:37 UTC: spot preemption 27 minutes after boot. Added boot-time auto-resume
  (crontab `@reboot` -> `autoresume.sh`) and a local watchdog that restarts the VM.
- Dec 11 ~01:00 UTC: harness validation (vLLM baseline): 0 errors; 77.0 tok/s at one user
  (matches the smoke test); cache reset OK; first-turn prompts = visual tokens + 49-162 text
  tokens; TTFT 0.14-0.30 s; 1 token per streamed chunk for the baseline.
- Dec 11 01:11 UTC: first launch skipped every block (runner refused blocks before the
  reference history existed, including the block that creates it). Fixed; relaunched 01:12 UTC.
- Dec 11 01:45 UTC: reference run done (vLLM baseline, one user, default resolution): 723/723
  requests OK, 139,281 output tokens in 1,799 s = 77.4 tok/s; 715 stopped naturally, 8 hit the
  1,024-token cap. history.json: 600 sessions, 723 answers, none empty.
- Dec 11 02:03 UTC: baseline Q1 sweep done (block A, 51 min). Throughput 77 / 285 / 493 / 788 /
  1,097 tok/s at C = 1 / 4 / 8 / 16 / 32; achieved concurrency 0.95 / 3.8 / 7.7 / 15.4 / 30.7
  (continuous batching keeps the batch full, unlike the static-cohort engine, where batch 16 averaged
  5.75 active requests). TTFT p95 0.20 s at C = 1 rising to 0.55 s at C = 32.
- Dec 11 02:44 UTC: EAGLE-3 Q1 done. Speedup 1.36x (paired bootstrap 95% CI 1.34-1.38) / 1.20 /
  1.17 / 1.07 / 1.01 at C = 1 / 4 / 8 / 16 / 32. Acceptance 0.64 draft tokens per step at every load.
  Streamed tokens per chunk 1.63 = 1 + acceptance, so chunk counts give per-request acceptance.
  Corruption flags 0-0.3%, length ratio 0.98-1.02; exact text agreement with baseline ~38-40%
  (bf16 numerics). Control: the baseline itself at C = 4/8/16/32 matches its own C = 1 answers
  only 39/41/39/38% of the time (first turns 44-47%), the same as EAGLE-3 vs baseline (37-39%).
  So EAGLE-3 adds no divergence beyond batching numerics; exact match is only meaningful
  relative to this control.
- Dec 11 03:29 UTC: n-gram (prompt lookup) Q1 done. Speedup 1.20x (CI 1.17-1.23) / 1.04 / 1.00 /
  0.94 / 0.87 at C = 1 / 4 / 8 / 16 / 32; acceptance 0.21-0.23 per step (5 drafted). No corruption,
  length ratio ~1.0. Helps a single user (vLLM's implementation is cheap; MMSpec research code gave
  ~1.00x), costs throughput from C = 16 on because rejected draft tokens still consume verification.
- Dec 11 03:58 UTC: CONTAMINATION FOUND AND FIXED. Suffix decoding keeps a server-wide suffix tree
  of earlier answers (up to 10,000 cached requests); clearing the prefix cache does not clear it.
  Its C = 4 cell ran right after its C = 1 cell on the same server, i.e. after seeing all 723 answers
  to the same questions, and came out ~2x (vs 1.34x at C = 1). Discarded. Fix: every cell of a
  method with cross-request drafter state (vLLM suffix, SGLang ngram) now gets a freshly started
  server, and client warm-up uses a generic one-word question instead of workload questions.
  Suffix C = 1 is rerun too (old warm-up let 3/600 questions see their own answers). The Dec 10
  smoke-test figure "suffix 1.59x with 60 requests" had the same flaw and is not used.
  Restarted 04:00 UTC.
- Dec 11 04:46 UTC: suffix decoding Q1 done (fresh server per cell). Speedup 1.35x (CI 1.32-1.38) /
  1.14 / 1.10 / 0.95 / 0.82 at C = 1 / 4 / 8 / 16 / 32; acceptance 0.42 per step (tokens per chunk
  1.43); corruption 0.1%, length ratio 1.01. Clean C = 1 rerun took 1,342 s vs 1,344 s before the
  warm-up fix (the 3-question leak was negligible); clean C = 4 = 1.14x vs the contaminated ~2x.
- Dec 11 04:46 UTC: text-only drafter refused by vLLM: "Target and draft model should have the same
  vocabulary size" (target 152,064, Qwen2.5-0.5B 151,936; same tokenizer, 151,665 real tokens).
  Fix: zero-padded the drafter's tied embedding table to 152,064 rows
  (`~/bench/drafts/qwen2.5-0.5b-instruct-vocab152064`). Verified on CPU: greedy output identical to
  the original model; padding-row logits 0.0 vs top real logit 18.5. Rerun scheduled right after
  the current baseline cell.
- Dec 11 05:07 UTC: padded text-only drafter accepted by vLLM and works with image inputs. Early
  counters at C = 1: 1.65 accepted tokens per step (of 5 drafted), well above EAGLE-3's 0.64.
- Dec 11 05:45 UTC: Q1 CORE COMPLETE (vLLM, default resolution, 600 questions). Speedup at
  C = 1/4/8/16/32: EAGLE-3 1.36/1.20/1.17/1.07/1.01; text-only drafter 1.40 (CI 1.36-1.44)/1.21/
  1.18/1.11/1.02; suffix 1.35/1.14/1.10/0.95/0.82; n-gram 1.20/1.04/1.00/0.94/0.87. Acceptance per
  step (counters): text-only 1.68, EAGLE-3 0.64, suffix 0.42, n-gram 0.22, flat across load.
  Corruption ~0%, length ratio 1.01-1.02 for all. TTFT p95 at C = 32: 0.49-0.66 s for all; TPOT
  median at C = 32: baseline 26.5 ms, EAGLE-3 24.1, text-only 29.3, n-gram 34.4, suffix 36.6.
  H1 (per task, C = 1): text-only drafter is weakest on image-grounded tasks (general VQA 1.10x,
  text VQA 1.05x, captioning 1.07x) and strongest on text-heavy ones (MMMU-Pro reasoning 1.88x,
  multi-turn 1.45x); EAGLE-3 (drafts from target hidden states, which carry the image) is
  strongest exactly where the blind drafter is weakest (captioning 1.70x, general VQA 1.62x).
  Similar acceptance can give very different speedups: on captioning both draft ~2 tokens/step,
  but the 5-step 0.5B drafter costs far more per round than EAGLE-3's single-layer head.
- Dec 11 05:47-06:31 UTC: baseline resolution cells (300-question half, 50 per task). One user:
  1,021 / 1,072 / 1,254 s at low (~245) / high (~1,305) / xhigh (~4,159) visual tokens (+5% / +23%).
  32 users: 67 / 100 / 228 s (x1.5 / x3.4): image size matters little for one user but a lot under
  load, where prefill of large images dominates. No out-of-memory at xhigh with 32 users.
- Dec 11 06:34 UTC: second spot preemption. Watchdog restarted the VM at 06:34:40; the VM remounted
  the data disk and resumed at 06:35:40 on its own. Lost: the in-progress Poisson cell only.
- Dec 11 07:05 UTC: baseline Poisson runs at 0.5 / 1 / 2 / 3 / 4 req/s took 782 / 395 / 203 / 139 /
  107 s for 400 requests, i.e. the baseline keeps up even at 4 req/s (closed-loop capacity at 32
  users is ~5.7 req/s). The proposal asks for rates up to the baseline's saturation point, so
  6 and 8 req/s were added for every method (run as an extra pass after the main sequence:
  `post_extra.sh`; the watchdog now waits for `EXTRA_DONE`). 0.25 req/s was not run (0.5 req/s
  already leaves the server mostly idle; 400 requests at 0.25 req/s would take ~27 min per method).
- Dec 11 07:15 UTC: baseline stage-C block done. Baseline throughput by resolution, 1 user /
  32 users: low 79 / 1,242; default 77 / 1,097; high 76 / 828; xhigh 66 / 363 tok/s. Repeats at
  C = 16 / 32 within ~2% / ~1% of run 1. MMSpec research-code setup dry-run verified (patched copy
  differs from the original only in the two pixel-bound lines; 300-question subset built).
  Paper tables are generated by `report_tables.py` into `report/tables.md`.
- Dec 11 08:43 UTC: EAGLE-3 stage-C block done. Resolution (speedup, 1 user / 32 users): low
  1.39 / 1.12, default 1.36 / 1.01, high 1.32 / 1.00, xhigh 1.16 / 0.93. H3 (higher resolution
  preserves speedup at large batch) is refuted: larger images shrink the speedup at both loads, and
  at xhigh with 32 users EAGLE-3 is a net loss. Poisson 0.5-4 req/s: goodput equal to baseline
  (both meet the SLO for ~all requests; neither saturates); p95 end-to-end latency lower than the
  baseline up to 3 req/s (e.g. 8.03 vs 9.46 s at 2 req/s), slightly higher at 4 req/s (12.55 vs
  11.66 s). Repeats at C = 16 / 32: spread <= 1.5%; EAGLE-3 at 32 users = 1.01 +/- 0.01x.
- Dec 11 09:01 UTC: third spot preemption (restart 09:01:35, resume 09:02:15, automatic). The resumed
  run loaded the updated plan, so the 6 and 8 req/s cells are filled in as each method's stage-C
  block is revisited. Lost: ~1 minute of the in-progress n-gram cell.
- Dec 11 09:06 UTC: baseline saturation found. Poisson, offered -> served req/s, SLO met, TTFT p95:
  0.5-4 req/s served in full, 100% SLO, TTFT p95 0.23-0.30 s; 6 req/s -> 5.21 served, 98%, 0.42 s;
  8 req/s -> 6.63 served, 90%, 2.42 s (TTFT p95 past the 2 s SLO; mean in-flight 53). Baseline
  goodput peaks at ~5.95 req/s; saturation point ~5-6 req/s.
- Dec 11 10:34 UTC: n-gram stage-C block done. Resolution (1 user / 32 users): low 1.23 / 0.92,
  default 1.20 / 0.87, high 1.16 / 0.84, xhigh 1.04 / 0.88. GOODPUT PAST SATURATION (req/s meeting
  SLO; baseline / EAGLE-3 / n-gram): 4 req/s 3.79 / 3.85 / 3.83; 6 req/s 5.13 / 5.41 / 3.00;
  8 req/s 5.95 / 4.49 / 0.85. Below saturation speculation lowers tail latency (n-gram p95 e2e
  6.19 s vs 7.68 s at 0.5 req/s); near saturation EAGLE-3 even raises goodput; past saturation
  speculation collapses goodput, n-gram catastrophically (0.85 req/s, p95 e2e 36 s).
- Dec 11 ~11:05 UTC: fourth spot preemption; automatic resume 11:06:08 (suffix block, 15 of 17
  cells left; the interrupted cell is rerun on a fresh server).
- Dec 11 12:42 UTC: suffix stage-C block done (fresh server per cell). Resolution (1 user / 32 users):
  low 1.38 / 0.84, default 1.35 / 0.82, high 1.30 / 0.81, xhigh 1.15 / 0.85. Poisson: lowest tail
  latency of all methods at light load (p95 e2e 5.74 s vs baseline 7.68 s at 0.5 req/s), but goodput
  collapses past saturation: 1.59 req/s at 6 and 0.54 at 8 (baseline 5.13 and 5.95).
  Pattern: training-free drafting = best latency when idle, worst collapse when overloaded.
- Dec 11 14:12 UTC: ALL vLLM CELLS COMPLETE (110 = 100 planned + 10 at 6 and 8 req/s). Text-only
  drafter: resolution 1 user 1.46 / 1.40 / 1.37 / 1.20, 32 users 1.16 / 1.02 / 0.99 / 0.93 (low ->
  xhigh); Poisson p95 e2e 5.22 s at 0.5 req/s (lowest of all; baseline 7.68 s), goodput 5.41 at
  6 req/s (> baseline 5.13), 1.79 at 8 req/s. Goodput at 8 req/s, all methods: baseline 5.95,
  EAGLE-3 4.49, text-only 1.79, n-gram 0.85, suffix 0.54 -> every speculative method falls below
  no speculation once the server is overloaded. Repeats: spread <= 1.6% for every method at 16 and
  32 users. Research-code stage started 14:12 UTC (baseline_greedy, low resolution first).
- Dec 11 15:20 UTC: research-code baseline_greedy at low resolution done (300 questions, 68 min;
  MMSpec's HF harness runs ~30 tok/s vs vLLM's 77 and re-encodes multi-turn history every turn,
  so the research stage takes ~6 h, not the ~3.5 h first estimated).
- Dec 11 15:34 UTC: fifth spot preemption during ViSpec (low resolution, ~60/300 done). Watchdog
  restart 15:34:19, automatic resume 15:35:02; MMSpec skips answered questions.
- Dec 11 16:09 UTC: research-code ViSpec, low resolution (~245 visual tokens), 300 questions, A100:
  MAT 2.25 (L4 default-resolution run: 2.27), pooled speedup 2.19x vs the MMSpec pure-greedy baseline
  (GQA 2.01, TextVQA 1.80, captioning 2.25, chart 2.07, reasoning 2.29, multi-turn 2.20); tokens vs
  baseline 0.98. Much larger than any vLLM speedup (max 1.40x) because MMSpec's eager HF baseline is
  slow (~30 tok/s vs vLLM's 77): a slow baseline leaves more to gain, so research-code speedups
  overstate production gains. Summaries: ~/MMSpec_res/results/Qwen2.5-VL-7B/mmspec_test_half_*/summary.md.
- Dec 11 17:37 UTC: research-code low resolution complete (A100, 300 questions). MAT / speedup:
  EAGLE-1 2.37 / 2.24x, ViSpec 2.25 / 2.19x, EAGLE-2 1.79 / 1.98x. Vision-aware ViSpec ~ ties
  vision-agnostic EAGLE-1 at low resolution (ahead only on GQA 2.01 vs 1.94 and TextVQA 1.80 vs 1.77).
  On the A100 the paper's EAGLE-1/2 speedups roughly reproduce (2.24 / 1.98 vs paper 2.11 / 2.02;
  low resolution slightly favourable), unlike Smit's L4 run (EAGLE-1 1.56x): batch-1 speedups depend
  on the GPU. TextVQA is the hardest task for every drafter (1.63-1.80x).
- Dec 11 ~19:30 UTC: research-code high resolution: baseline done, ViSpec 289/300; EAGLE-1 and
  EAGLE-2 next, then SGLang. No preemption since 15:34 UTC.
- Dec 11 19:35 UTC: research-code ViSpec at high resolution (~1,305 visual tokens): MAT 2.23 (low: 2.25,
  acceptance unchanged), speedup 1.70x (low: 2.19x). Per task high vs low: GQA 1.09 vs 2.01, TextVQA
  1.30 vs 1.80, captioning 1.74 vs 2.25, chart 1.28 vs 2.07, reasoning 1.85 vs 2.29, multi-turn 1.81
  vs 2.20. Bigger images do not hurt the drafter; they shrink the decode share of short-answer
  requests, so the gain falls most on short-answer image tasks.
- Dec 11 20:27 UTC: research-code EAGLE-1 at high resolution: overall MAT 1.88, speedup 1.57x vs ViSpec
  1.70x (low resolution: EAGLE-1 2.24x vs ViSpec 2.19x). The vision-aware advantage appears only at high
  resolution and comes from multi-turn conversations: EAGLE-1 multi-turn MAT 2.33 -> 1.66 (low -> high),
  speedup 1.58x vs ViSpec 1.81x (ViSpec multi-turn MAT 2.17). Single-turn image tasks stay tied within
  +/-0.03x (GQA 1.06 vs 1.09, TextVQA 1.29 vs 1.30, captioning 1.75 vs 1.74, chart 1.31 vs 1.28).
  Preliminary: one run, 50 questions per task, no CI yet.
- Dec 11 21:21 UTC: research-code stage complete. EAGLE-2: low 1.98x (MAT 1.79), high 1.47x (MAT 1.45;
  multi-turn MAT 1.27). All eight runs 300/300 questions.
- Dec 12 00:31 UTC: SGLang complete (fresh server per n-gram cell). Speedup at C = 1/4/8/16/32:
  EAGLE-1 (MMSpec draft, image patch) 1.38 (CI 1.35-1.41)/1.27/1.21/1.13/1.07; EAGLE-3 24-token tree
  1.30/1.11/0.98/0.78/0.63; NGRAM 1.16/1.02/0.98/0.87/0.73. SGLang baseline 79 -> 1,013 tok/s
  (vLLM 77 -> 1,097). MMSpec's EAGLE-1 draft holds up best of any method under load; large draft
  trees collapse under load.
- Dec 12 00:32 UTC: EVERYTHING_DONE / EXTRA_DONE. Totals: 110 vLLM cells, 20 SGLang cells, 8 research-
  code runs; 5 spot preemptions, all recovered automatically.
- Dec 12 ~00:50 UTC: cleanup. All results pulled to `serving_bench/results_a100/` (87 MB). Auto-resume
  disabled, VM stopped, final boot-disk snapshot `vlmspec-a100-final-20261212` (28.2 GiB stored: all
  results, all logs incl. server logs, workloads, code, environments), then VM and both disks deleted.
  Remaining: snapshots only (final, smoke-env, original data disk).
