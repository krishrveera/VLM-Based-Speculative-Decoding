# Load-adaptive draft tree on MMSpec image captioning (L4, 2026-12-14)

Exploratory test of Uni-LaSpec Path II (load-adaptive verification, arXiv:2611.01617, Sec. III-D, Eq. 17,
Fig. 6d) inside the Setting B batched research engine. One run per cell, no confidence intervals, and no
Setting B evidence/validation records. Do not mix these numbers with Setting B (A6000) or Setting C (A100).

This folder is self-contained and does not change `full_batch runs/` (Setting B). It reuses Setting B's
unchanged engine modules (`run_cell`, `engine`, `core`, ...) and `config.json` from that folder, and carries
its own patched copies of two Setting B files; see [Code](#code).

## Question
Uni-LaSpec shrinks each request's draft tree as the batch grows, so the shared verification forward stays
near the knee W* of the verifier cost curve. Does that recover speculative speedup at high batch in
MMSpec's engine, where fixed EAGLE falls from 1.86x at batch 1 to 0.98x at batch 16 (Setting B)?

## Answer
No. In this engine, a smaller tree never helped at any batch size. The paper's even-split rule was slower
than the unmodified fixed tree from batch 4 upward (0.62x vs 0.75x at batch 16). A rule calibrated on
measured end-to-end throughput picks the full tree at almost every load, so it matches fixed.

The engine drafts one request at a time, so at high batch drafting, not verification, dominates the step.
A smaller tree lowers accepted tokens per round, adds rounds, and therefore adds drafting time, while
verification time barely changes. The paper's rule assumes a verification-bound step. Engines that draft
all requests in one batched call (vLLM, SGLang) were not tested here; the result does not cover them.

## Setup
| Item | Value |
|---|---|
| GPU | 1x NVIDIA L4 24 GB (GCP g2-standard-8, spot, us-west1-a) |
| Software | torch 2.7.0+cu126, transformers 4.51.3, Python 3.10, SDPA, BF16 |
| Target | Qwen/Qwen2.5-VL-7B-Instruct @ cc594898137f460bfe9f0759e9844b3ce807cfb5 |
| Drafter | Cloudriver/EAGLE-Qwen2.5-VL-7B-Instruct (EAGLE-1) @ 0efa64d433be6eef45f6f58d253b7657fd52ae8d |
| MMSpec | upstream @ 290486861eabd746075ca776adb66175636c1fc0 |
| Engine | `tools/tree_engine.py` (static cohorts, sequential per-request drafting), greedy, max_new_tokens 1024 |
| Questions | MMSpec `test`, topic "image captioning" (100), minus the 10 also in `testmini` = **90** |
| Batch sizes | 1, 2, 4, 8, 16 |
| Metric | tokens/s; speedup vs. greedy in the same engine at the same batch size |

## Modes
| Mode | Draft nodes per request per round |
|---|---|
| greedy | none (baseline) |
| fixed | 29 (MMSpec default tree) |
| adaptive | paper's rule: `max(1, min(29, 64 // active - 1))`, step budget W* = 64 |
| measured | lookup table from calibration: 29/29/29/29/15 for 1/2/4/8/16 active |
| small | constant 3 (control: is a small tree better everywhere?) |

**W\*:** `runs/verify_profile.json`. One target forward on 16 cached rows of 1,024 random text tokens,
1-30 new tokens per row, 20 repeats. Median verify cost 131.9 ms at W=16, 140.2 ms at W=64, 147.4 ms at
W=128, 235.8 ms at W=480. W* = 64 with epsilon = 0.1 (our choice) and reference width 16 (the paper's).

**Calibration:** `runs/calibration.json`. The 10 captioning questions in `testmini` (held out from
evaluation), cycled to fill 2 cohorts per batch size, 256 new tokens, tree sizes 3/7/15/29. The fastest
size per batch forms the table. At batch 16, 15 and 29 nodes were tied (54.16 vs 54.13 tokens/s).

## Results
`runs/summary.json`. Cell = speedup vs. greedy (mean draft nodes, accepted tokens per round).

| Batch | greedy tok/s | fixed | adaptive | measured | small |
|---|---|---|---|---|---|
| 1 | 15.2 | **1.91x** (29.0, 2.36) | 1.91x (29.0, 2.36) | 1.91x (29.0, 2.36) | 1.37x (3.0, 1.26) |
| 2 | 24.4 | **1.60x** (29.0, 2.34) | 1.59x (29.0, 2.34) | 1.60x (29.0, 2.34) | 1.17x (3.0, 1.27) |
| 4 | 37.7 | **1.26x** (29.0, 2.36) | 1.21x (17.4, 2.12) | 1.26x (29.0, 2.36) | 0.92x (3.0, 1.26) |
| 8 | 56.7 | **0.93x** (29.0, 2.36) | 0.82x (9.4, 1.80) | 0.92x (29.0, 2.36) | 0.69x (3.0, 1.26) |
| 16 | 69.2 | 0.75x (29.0, 2.34) | 0.62x (4.5, 1.37) | 0.76x (20.3, 2.19) | 0.60x (3.0, 1.25) |

At batch 1 and 2, adaptive and fixed use the same tree; the small differences are timing noise.
The 0.76x vs 0.75x at batch 16 is within noise of a single run.

**Where the time goes** (16-question smoke run, `runs/smoke_16q/`, batch 16):

| Mode | Elapsed | Drafting | Verification | Accepted/round |
|---|---|---|---|---|
| fixed (29 nodes) | 57.6 s | 28.6 s | 13.4 s | 2.31 |
| adaptive (~5 nodes) | 70.0 s | 39.3 s | 13.0 s | 1.38 |

Shrinking the tree saved 0.4 s of verification and cost 10.7 s of extra drafting.

## Output correctness
Full-sequence exact match against greedy is low for every speculative mode, including the unmodified fixed
tree (0.04-0.11 of turns). In the smoke run, the first differing token appeared between positions 4 and 183.
The budget did not cause this: adaptive and fixed emit identical tokens at batch 1, where both use 29 nodes.
The likely source is BF16 numerical differences between the tree-verify forward and plain decoding, but we
have not confirmed it. Run Setting A's corruption classifier on these outputs before making any quality claim.
Token ids for every turn are in the per-cell JSON files.

## Limitations
- One run per cell; no confidence intervals.
- One GPU type (L4); not comparable to Setting B (A6000), Setting C (A100) or the paper's numbers.
- The W* profile used random text tokens, not image prompts; epsilon = 0.1 is our choice.
- Static cohorts, not continuous batching.
- Only EAGLE-1 was run end to end. The unit tests also cover EAGLE-2 and ViSpec.
- Calibration used only 10 questions (256 tokens, cycled), so the batch-16 table entry is a near tie.

## Reproduce
```bash
cd load_adaptive_caption
MMSPEC_UPSTREAM_ROOT=<MMSpec checkout> python -m pytest tests/test_load_adaptive.py -q    # 11 tests
python tools/run_adaptive_caption.py profile --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 \
  --rows 16 --context 1024 --epsilon 0.1 --out <out>
python tools/run_adaptive_caption.py calibrate --dataset-root <MMSpec>/dataset/MMSpec --split testmini \
  --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 --method eagle \
  --drafter-path <EAGLE snapshot> --upstream-root <MMSpec> --out <out>
python tools/run_adaptive_caption.py run --dataset-root <MMSpec>/dataset/MMSpec --split test \
  --exclude-split testmini --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 --method eagle \
  --drafter-path <EAGLE snapshot> --upstream-root <MMSpec> \
  --modes greedy fixed adaptive measured small --step-budget 64 --table <out>/calibration.json \
  --batch-sizes 1 2 4 8 16 --out <out>
```
On the L4, calibration took about 35 minutes and the full run about 3 hours 20 minutes.

## Files
| Path | Contents |
|---|---|
| `runs/summary.json` | One row per mode x batch size |
| `runs/{mode}_b{B}.json` | Per-cell detail: timers, per-turn token ids, accepted counts, tree budget metadata |
| `runs/calibration.json` | Calibration rows and the chosen table |
| `runs/verify_profile.json` | Verifier cost curve and W* |
| `runs/pipeline.log` | Test, calibration and run log |
| `runs/smoke_16q/`, `runs/smoke.log` | Earlier 16-question smoke run (batch 1 and 16, W* rule only) |

## Code
| Path | Contents |
|---|---|
| `tools/load_adaptive.py` | `TreeBudgetPolicy` (paper's even-split rule), `TableTreePolicy` (measured table, constant control), `knee_width` (Eq. 17) |
| `tools/run_adaptive_caption.py` | `profile` / `calibrate` / `run` commands |
| `tools/tree_engine.py`, `tools/drafter_adapter.py` | Copies of the Setting B files at commit 8721421 with small hooks that let a policy set the tree size each round. With no policy the engine behaves as Setting B's |
| `tools/setting_b_engine.patch` | The exact diff of those two copies against Setting B |
| `tests/test_load_adaptive.py` | 11 tests (policy logic, knee, and GPU checks that adaptive decoding matches fixed for EAGLE-1/2 and ViSpec) |
| `tests/conftest.py`, path setup in `run_adaptive_caption.py` | Put this folder's `tools/` first, then Setting B's `tools/` (and `tests/` for fixtures) |

The runs above were made with these same files placed inside `full_batch runs/`; moving them here changed
only the import paths.
