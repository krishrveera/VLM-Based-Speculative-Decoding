# SLLM Final Project: When Does Speculative Decoding Pay Off in Vision–Language Model Serving?

> **Course:** COMS E6998 008 Scaling LLMs: Systems, Optimization, and Emerging Paradigms, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

Speculative decoding (SD) speeds up generation by using spare GPU capacity to check several drafted tokens at once. A busy server uses the same capacity to batch other users' requests. We survey SD for vision-language models (VLMs) and measure how these two demands interact on Qwen2.5-VL-7B-Instruct with the MMSpec workload: one request at a time, in a batched research engine, and in vLLM and SGLang under load. Our central finding is that the value of an accepted token changes with load. We then test two ways to relieve the decoder: shrinking draft trees and drafting on the vision-encoder GPU.

---

## Team

- **Team ID:** T13
- **Theme:** 8, "Speculative and parallel decoding", applied to vision-language models (also draws on Theme 12, "Vision-language model inference")
- **Members:**
  - Smit Sameer Thakare (st3803, GitHub: [SmitThakare](https://github.com/SmitThakare))
  - Krish Veera (krv2123, GitHub: [krishrveera](https://github.com/krishrveera))
  - Srikar Kovvuri (srk2211, GitHub: [SrikarKovvuri](https://github.com/SrikarKovvuri))

### Contribution statements

- **Smit Sameer Thakare:** Surveyed the VLM speculative decoding literature and built the taxonomy. Ran Setting A, the audit of MMSpec's released code at batch size 1 on an L4 (`mmspec_repro/`), including the pure-greedy baseline, the MSD timer check and the output-corruption classifier. Ran the load-adaptive draft-tree test (`load_adaptive_caption/`) and wrote the first full draft of the paper (`paper/`).
- **Krish Veera:** Ran Setting C, the production-engine study on an A100 (`serving_bench/`, `engine_smoke/`): load from 1 to 32 users in vLLM and SGLang, Poisson-arrival goodput, the image-resolution sweep, and MMSpec's research code on the same GPU. Wrote the SGLang image-input patch for EAGLE-1, built the presentation, and assembled the repository and the final paper.
- **Srikar Kovvuri:** Built the batched research engine and ran Setting B on an RTX A6000 on Columbia's Insomnia cluster (`full_batch runs/`), with Slurm tooling and per-cell validation. Ran the encode-prefill-decode (EPD) pilot on three A100s (`epd disaggregation/`), including the remote-drafting prototype.

## Links

| Item | Link |
| --- | --- |
| Repository | https://github.com/krishrveera/vlm-speculative-decoding-under-load |
| Final paper | [`deliverables/T13_SLLM_Final_Paper.pdf`](deliverables/) (LaTeX source in [`paper/`](paper/); build notes and the source of every table and figure in [`paper/README.md`](paper/README.md)) |
| Final presentation | [`deliverables/T13_SLLM_Final_Presentation.pptx`](deliverables/) (also as `.pdf`) |
| Experiment tracking | Raw outputs and logs in each setting's folder; Setting C's full event log is [`serving_bench/RUN_LOG.md`](serving_bench/RUN_LOG.md) |

---

## 1. Theme and questions

Speculative decoding lets a cheap drafter propose several tokens that the target model verifies in one forward pass. It pays off when decoding leaves GPU compute idle, which is true for one request but not for a loaded server, where batching uses the same capacity. VLMs add hundreds to thousands of visual tokens per image, which lengthen prefill and leave less of each request to speed up. The paper asks how much of the single-user speedup survives when the server is already batching requests. We split that into three questions (the slides use the same labels):

- **Q1.** How do acceptance and speedup change as load grows from 1 to 32 requests, and does MMSpec's finding that vision-aware drafters stay stable under batching hold?
- **Q2.** How does image resolution change the speedup?
- **Q3.** Can a load-aware drafting rule, or drafting on an idle encoder GPU, win the speedup back?

**Changes since the proposal:**

- We added SGLang next to vLLM. vLLM's EAGLE-1 rejects image inputs and neither engine runs EAGLE-2, ViSpec or MSD, so we ran EAGLE-1 in SGLang (with a small image-input patch) and EAGLE-3 in both engines.
- As the proposal's fallback planned, ViSpec, EAGLE-2 and MSD ran in MMSpec's research code (Settings A and C4) and in a batched research engine (Setting B), never under continuous batching.
- We used three GPU types (L4, RTX A6000, A100) instead of one A100. Each setting is reported on its own, and speedups are never ranked across settings.
- We added an audit of MMSpec's batch-1 claims after finding that its baseline is not pure greedy and that three methods corrupt answers.
- We added Q3 and its two tests after Q1 showed the speedup shrinking under load.
- We dropped the LLaVA-1.5-7B check for lack of time. Peak memory is reported only as Setting B's out-of-memory limit.
- Roles shifted from the proposal: Krish ran the production-engine study (Q1, Q2), and Srikar ran the batched research engine and the EPD pilot.

## 2. Map of the field

| Category | Problem it addresses | Core papers |
| --- | --- | --- |
| Draft-then-verify and SD under load | Decoding is memory-bound at small batch; gains shrink as batches grow | Leviathan et al. 2023; Liu et al. 2025 ("Performance or Illusion?") |
| Heads on target features | Cheap drafts from the target's hidden states; the drafter sees the image only through them | EAGLE-1/2/3, Medusa |
| Heads with image tokens (vision-aware) | Answers that depend on image detail | ViSpec; recent: HiViS, TIGER, HAWK, DREAM |
| Separate draft models | A small model drafts on its own: text-only, or a small VLM (vision-aware) | Text-only draft model (Gagrani et al.), MSD; recent: MASSV, Spec-LLaVA |
| Lookup and reuse (copy-based, no training) | No extra model or training | Prompt lookup (PLD), Lookahead, SAM, SuffixDecoding, Token Recycling |
| Load-aware speculation | Speculation wastes compute when the server is busy | SmartSpec, Uni-LaSpec |
| Disaggregated serving | Stages of a request interfere on one GPU | DistServe, EPD disaggregation (Singh et al.) |
| VLM SD benchmarks | Methods measured with different code and timers | MMSpec, SpecVLM |

The paper's Table I compares these families on design choice, assumptions, reported results and limitations, and Table II lists the methods we measured in each family and the settings they ran in (paper Section II). The slides group the same methods by what the drafter sees: text-only, vision-aware and copy-based.

## 3. Methods and setup

| Method | Category | Why we chose it | Implementation and version |
| --- | --- | --- | --- |
| Baseline: greedy, no speculation | n/a | Reference in every setting, same engine and load | MMSpec copy with `repetition_penalty=1.0`; vLLM 0.35.0; SGLang 1.0.0; Setting B engine |
| EAGLE-1, EAGLE-2 | Head on target features | Most widely used heads; MMSpec reports 2.11x and 2.02x | MMSpec `2904868`; SGLang 1.0.0 (EAGLE-1, image patch); Setting B engine |
| EAGLE-3 | Head on target features | Only EAGLE variant vLLM runs for this VLM | vLLM 0.35.0 and SGLang 1.0.0 (community head `Rayzl/qwen2.5-vl-7b-eagle3-sgl`); MMSpec |
| Medusa | Heads on target features | Parallel heads, a different drafting design | MMSpec; Setting B engine |
| Text-only draft model | Separate draft model | First VLM SD approach; tests whether the drafter must see the image | vLLM 0.35.0, Qwen2.5-0.5B-Instruct |
| ViSpec, MSD | Vision-aware (head with image tokens; separate VLM drafter) | MMSpec reports they stay stable as batches grow | MMSpec; Setting B engine |
| PLD / n-gram, Lookahead, SAM, Recycling, suffix decoding | Lookup and reuse | Test whether copying helps when answers live in the image | MMSpec; vLLM; SGLang; Setting B engine |
| Uni-LaSpec tree rule | Load-aware speculation | Shrinks draft trees as the batch grows | Our implementation in the Setting B engine (`load_adaptive_caption/`) |
| Drafting on the encoder GPU | Disaggregated serving | Tests whether an idle encoder GPU can host the drafter | SGLang 1.0.0 E/P/D and a PyTorch prototype (`epd disaggregation/`) |

Every method and its baseline share one setup within a setting:

- **Model:** Qwen2.5-VL-7B-Instruct (revision `cc594898`), BF16, greedy decoding, up to 1,024 new tokens (128 in the EPD pilot).
- **Data:** MMSpec test split, 600 questions over six tasks (GQA, TextVQA, COCO captioning, CharXiv charts, MMMU-Pro reasoning, multi-turn conversation; 723 turns). The load-adaptive test uses its 90 captioning questions outside `testmini`. The EPD pilot uses 32 captions plus 2 warm-ups (seed 42).
- **Settings:**

  | Setting | Folder | Engine | Hardware | Load | In the paper |
  | --- | --- | --- | --- | --- | --- |
  | A | `mmspec_repro/` | MMSpec code `2904868`, torch 2.7.0, transformers 4.51.3 | 1x L4 24 GB (GCP) | batch 1 | Section VI, Table VII, Figure 5 |
  | B | `full_batch runs/` | Batched research engine (Hugging Face target, sequential drafting) | 1x RTX A6000 48 GB (Insomnia) | static batches 1-16 | Section VII, Figure 6, Table VIII |
  | C | `serving_bench/` | vLLM 0.35.0, SGLang 1.0.0; C4: MMSpec code | 1x A100-SXM4 40 GB (GCP) | 1-32 users; Poisson 0.5-8 req/s | Sections IV-V, Figures 1, 3, 4, Tables IV-VI |
  | Load-adaptive | `load_adaptive_caption/` | Setting B engine with a tree-size policy | 1x L4 24 GB (GCP) | static batches 1-16 | Section VIII, Table IX |
  | EPD pilot | `epd disaggregation/` | SGLang 1.0.0 E/P/D; PyTorch prototype | 3x A100-SXM4 80 GB (Modal) | light, busy, burst traces | Section IX, Figures 7-8, Tables X-XI |

- **Why several GPUs:** each experiment needed a different system: MMSpec's released code for the audit (A), our own batched engine (B), production engines (C) and three GPUs in one node for the EPD pilot. We ran each where we had capacity (Google Cloud, Columbia's Insomnia cluster, Modal). Each method is compared only with the baseline of its own setting, on the same GPU, software and inputs.

- **Samples and seeds:** Decoding is greedy, so there is no sampling seed. Fixed seeds:
  - Arrival times and question order (`client.py`): 0
  - vLLM and SGLang servers: 0
  - Bootstrap resampling: 0 (2,000 resamples of questions)
  - EPD workload: 42
- **Repeats:** Setting C repeats 16 and 32 users three times; repeats differ by at most 1.6%. Setting B, the load-adaptive test and the EPD pilot have one run per cell.
- **Metrics:**
  - mean accepted tokens per step (MAT);
  - speedup: pooled output tokens/s over the same setting's baseline;
  - TTFT, TPOT and p95 end-to-end latency;
  - goodput: requests/s meeting TTFT <= 2 s and TPOT <= 60 ms;
  - share of answers corrupted.
- **Compute used:** about 100 GPU-hours.

  | Run | GPU | GPU-hours | Basis |
  | --- | --- | --- | --- |
  | A | NVIDIA L4 | about 35 | run-log timestamps |
  | B | NVIDIA RTX A6000 | 37.4 | Slurm allocation, 50 verified runs |
  | C | NVIDIA A100 40 GB | about 25 | VM time in `RUN_LOG.md` |
  | Load-adaptive | NVIDIA L4 | about 4 | run times in its README |
  | EPD pilot | 3x NVIDIA A100 80 GB | about 1.0 | 20 min of 3-GPU time; $3.03 on Modal |

### Upstream code, models and data

| Item | Version used | License |
| --- | --- | --- |
| [MMSpec](https://github.com/killthefullmoon/MMSpec) code and test split | commit `290486861eabd746075ca776adb66175636c1fc0` | Apache-2.0. The images come from GQA, TextVQA, COCO, CharXiv and MMMU-Pro, which keep their own terms. |
| `Qwen/Qwen2.5-VL-7B-Instruct` | `cc594898137f460bfe9f0759e9844b3ce807cfb5` | Apache-2.0 |
| `Qwen/Qwen2.5-0.5B-Instruct` (text-only drafter) | `7ae55760` | Apache-2.0 |
| `Cloudriver/EAGLE-Qwen2.5-VL-7B-Instruct` (EAGLE-1, EAGLE-2) | `0efa64d433be6eef45f6f58d253b7657fd52ae8d` | MIT |
| `Cloudriver/EAGLE3-Qwen2.5-VL-7B-Instruct` | `b65f7a35` | Apache-2.0 |
| `Cloudriver/ViSpec-Qwen2.5-VL-7B-Instruct` | `7001cbda` | Apache-2.0 |
| `Cloudriver/MSD-Qwen2.5-VL-7B-Instruct` | `20715f9f` | Apache-2.0 |
| `ping69852/Medusa-Qwen2.5-VL-7B-Instruct` | `41b99cce` | Apache-2.0 |
| `Rayzl/qwen2.5-vl-7b-eagle3-sgl` (EAGLE-3 in vLLM, SGLang, EPD) | `38d2bc0a460b6be04a33d489ba647c0fd6f36830` | Apache-2.0 |
| vLLM / SGLang | 0.35.0 / 1.0.0 | Apache-2.0 |

Full commit hashes are the revisions pinned in our run records. Short hashes are the Hugging Face revisions current in December 2026; those weights were downloaded at run time without pinning.

## 4. Results

**Speedup over the same setting's no-speculation baseline.** Read across a row; do not rank across columns, because the hardware, engine and baseline differ.

| Method | A: L4, batch 1 (95% CI) | B: A6000, batch 1 -> 16 | C: A100, 1 -> 32 users | Answers corrupted (A) |
| --- | --- | --- | --- | --- |
| EAGLE-1 | 1.56x (1.52-1.60) | 1.86x -> 0.98x | 1.38x -> 1.07x (SGLang) | 0.5% |
| EAGLE-2 | 1.54x (1.50-1.58) | 1.72x -> 1.01x | not supported | 0.0% |
| EAGLE-3 | 0.67x (0.67-0.68) | 0.74x -> 0.53x | 1.36x -> 1.01x (vLLM, community head) | 0.2% |
| ViSpec | 1.58x (1.55-1.61) | 1.84x -> 0.97x | not supported | 0.3% |
| MSD (vision encoder timed) | 1.47x (1.43-1.52) | 1.86x -> 0.81x | not supported | 14.0% |
| Medusa | 1.09x (1.08-1.11) | 1.13x -> 0.78x | not supported | 0.3% |
| Text-only 0.5B drafter | not run | not run | 1.40x -> 1.02x (vLLM) | n/a |
| PLD / n-gram | 1.00x (0.98-1.01) | 1.17x -> 1.08x | 1.20x -> 0.87x (vLLM) | 0.2% |
| SAM / suffix decoding | 0.97x (0.94-1.00) | 1.19x -> 1.10x | 1.35x -> 0.82x (vLLM suffix) | 55.3% (SAM) |
| Token Recycling | 0.94x (0.93-0.95) | 1.27x -> 1.11x | not supported | 61.3% |
| Lookahead | 0.97x (0.94-1.00) | excluded (failed correctness checks) | not supported | 0.0% |
| Baseline throughput | MMSpec greedy | 32.2 -> 70.0 tok/s | 77 -> 1,097 tok/s (vLLM) | |

**Load and arrivals (Setting C).**

- Acceptance per step stays flat as users are added, while every speedup falls: the best gain drops from 1.40x at one user to 1.07x at 32.
- Under Poisson arrivals, speculation lowers p95 latency below saturation (7.68 s to 5.22 s with the text-only drafter at 0.5 requests/s). At 8 requests/s the baseline serves 5.95 requests/s within the SLO; EAGLE-3 4.49, the text-only drafter 1.79, n-gram 0.85 and suffix decoding 0.54.
- Most misses start with a late first token. With the text-only drafter, 258 of the 287 requests that miss the SLO at 8 requests/s wait more than 2 s for their first token, so removing every per-token violation would rescue only 29. No speculation ranks first under all nine combinations of TTFT limits (1, 2, 4 s) and TPOT limits (40, 60, 80 ms).
- Larger images shrink every speedup and can reverse it. At 32 users, EAGLE-3 and the text-only drafter go from 1.12x and 1.16x at about 245 visual tokens to 0.93x at about 4,159.

**Why the research engine loses its gain (Setting B, EAGLE-1).** The engine drafts one request at a time.

| Batch size | Drafting | Verification | Rest | Total | Greedy total |
| --- | --- | --- | --- | --- | --- |
| 1 | 586 s | 1,312 s | 475 s | 2,374 s | 4,399 s |
| 16 | 587 s | 444 s | 1,019 s | 2,050 s | 2,010 s |

From batch 1 to 16, drafting time does not move, verification gets 3x faster and the rest doubles. Even with free verification, EAGLE-1 at batch 16 could not beat greedy by more than 1.25x. To break even with greedy at batch 16, EAGLE-1 would need to cut its drafting time by only 8.0% (ViSpec 9.6%, MSD 50.8%), though batching proposals would also change memory and packing costs.

**Q3: two attempts to win the speedup back.**

| Test | Hardware | Result | Source |
| --- | --- | --- | --- |
| Uni-LaSpec's load-adaptive tree rule (EAGLE-1, 90 captions) | 1x L4 | Never faster than the fixed tree. Batch 16: 0.62x adaptive vs 0.75x fixed vs greedy. A smaller tree adds 67 s of drafting and saves 12 s of verification. | [`load_adaptive_caption/README.md`](load_adaptive_caption/README.md) |
| SGLang E/P/D, greedy vs local EAGLE-3 (32 captions) | 3x A100 80 GB | Encoder GPU busy only 0.5-5.9% of the time. SGLang cannot draft there, because the drafter needs the target's hidden states. | [`epd disaggregation/REPORT.md`](epd%20disaggregation/REPORT.md) |
| Draft on the encoder GPU: always draft, or skip while 2+ images are queued or encoding (C vs D in CUSTOM.md) | 3x A100 80 GB | About 80 tok/s either way. In the burst, skipping cut total draft queue wait by 78% (1,043 to 229 ms) but raised median TTFT by 82% (254 to 462 ms). | [`epd disaggregation/CUSTOM.md`](epd%20disaggregation/CUSTOM.md) |

**How we measured:**

- Speedup pools output tokens/s over all questions. Every timer includes vision encoding, and Setting C measures end to end at the client.
- 95% confidence intervals come from 2,000 paired bootstrap resamples of questions (A, C4, and C at one user).
- Differences inside an interval, or inside the 1.6% spread between Setting C repeats, count as no measurable difference.

**Quality check:**

- **Corruption:** In A and C4, we classified every answer against greedy, separating mid-answer corruption from junk appended after a finished answer. SAM (55.3%), Recycling (61.3%) and MSD (14.0%) corrupt answers; the other methods corrupt at most 0.5%. In Setting C, at most 0.28% of turns are flagged at default resolution, and at most 0.75% across image sizes.
- **Exact match:** It is not a test of losslessness in BF16, because the baseline disagrees with itself.
  - In Setting C, the baseline at 4 to 32 users matches its own one-user answers only 38-41% of the time.
  - In the Setting B engine, greedy at batch 2 matches greedy at batch 1 on 0 of 90 captions.

**Compared with the papers:**

| Claim | Paper reports | We measured | Why they agree or differ |
| --- | --- | --- | --- |
| MMSpec: EAGLE-1 on Qwen2.5-VL-7B, batch 1 | 2.11x (A100) | 1.56x (L4); 2.24x with the same code on an A100 at low resolution | GPU memory bandwidth and a slow eager baseline; on an optimized engine EAGLE-1 gains 1.38x |
| MMSpec: acceptance (MAT) | e.g. EAGLE-1 2.36 | 2.19; 8 of 10 methods match | ViSpec is higher (2.27 vs 1.29); EAGLE-3 is lower (0.06 vs 0.24; its config loads as the wrong type) |
| MMSpec: SAM 2.17x, MSD 2.58x | fastest methods | SAM 0.97x per token; MSD 1.47x with vision encoding timed | SAM writes 0.48x as many tokens; MSD's timer starts after the vision encoder; both corrupt answers |
| MMSpec: vision-aware drafters stay stable as batches grow | stable | ViSpec 1.84x -> 0.97x (B) | Declines like EAGLE-1 |
| Liu et al.: SD gains shrink with batch in vLLM (text LLMs) | shrinks | Every method <= 1.07x at 32 users (C) | Agrees for VLMs |
| Uni-LaSpec: beats autoregressive decoding at all six load levels | adapts verification to load | Its tree rule never beat a fixed tree; speculation fell below greedy from batch 8 | Our engine is limited by sequential drafting, not by verification |
| EPD disaggregation (Singh et al.) | lower TTFT, better SLO attainment | Encoder GPU idle 94-99% | The spare GPU exists, but the drafter needs the target's state to use it |

**Main finding:** The value of an accepted token changes with load. On Qwen2.5-VL-7B, drafters accept about as many tokens per step at 32 concurrent users as at one, yet single-request speedups of 1.4-2.2x fall to at most 1.07x in vLLM and SGLang, because batching makes the baseline faster. Past saturation, every speculative method lowers goodput (5.95 requests/s without speculation, 0.54-4.49 with), and most misses begin with a late first token. Larger images can reverse a gain even at fixed load. In a research engine, sequential drafting caps the gain. A load-adaptive draft tree saved verification time but cost more drafting, and drafting on the idle encoder GPU traded a 78% cut in draft queue wait for an 82% rise in median TTFT.

## 5. Discussion

Speculation stops paying under load for two different reasons:

- **Production engines** batch the drafting. There, verification competes with useful batched work, so methods that propose many low-acceptance tokens (suffix decoding, n-gram, a 24-token EAGLE-3 tree) fall furthest.
- **Research engines** draft one request at a time. There, drafting and per-request work do not batch at all, which is why Uni-LaSpec's verification-side rule could not help.

The encoder GPU in an EPD deployment is mostly idle, but drafting there needs the target's hidden states, which SGLang 1.0.0 does not pass across GPUs. Our prototype passes them and can pause and resume drafting without replaying the prompt, but it has no same-engine greedy control yet, so whether drafting there beats plain decoding is still open.

What a scheduler should take from this (paper Section XI):

- **Watch requests that are still waiting, not only active ones.** Most overload misses are late first tokens, so a policy driven only by the decode rate of running requests misses the harm to new ones. Queue age and visual tokens awaiting prefill belong next to recent acceptance.
- **Charge for deferred work.** A narrower tree needs more proposal rounds, and a skipped draft leaves state to transfer later.

**Limitations:**

- One target model, one benchmark and greedy decoding only.
- Different GPUs per setting, so we never rank across settings.
- ViSpec and MSD never ran under continuous batching.
- One run per cell in B, the load-adaptive test and the EPD pilot, and one Poisson replay per arrival rate, at default resolution.
- Setting B's generated text is not in this repository, so its outputs were not checked for corruption. Output disagreement and incomplete quality checks limit claims of lossless acceleration.
- We did not compare the three-GPU split with three full replicas of the model on the same GPUs. With the encoder GPU busy at most 5.9% of the time, replicas may serve more requests within the SLO on this workload; the split should pay off only when image encoding keeps a GPU busy.

![Setting C: throughput and speedup versus concurrent users](serving_bench/figures/q1_throughput_speedup.png)

## 6. Repository layout

```
.
├── README.md, LICENSE, requirements.txt   # requirements.txt: rebuild tables and figures (CPU)
├── mmspec_repro/            # Setting A: MMSpec audit at batch 1 on an L4 (tools/, gcp/, runs/, analysis/, reports/)
├── full_batch runs/         # Setting B: batched research engine on an RTX A6000 (tools/, tests/, slurm/, campaigns/)
├── serving_bench/           # Setting C: vLLM/SGLang on an A100 (code, results_a100/, report/, figures/, RUN_LOG.md)
├── engine_smoke/            # Setting C engine smoke test and the SGLang EAGLE-1 image patch
├── load_adaptive_caption/   # Q3: Uni-LaSpec tree rule in the Setting B engine (L4)
├── epd disaggregation/      # Q3: encode-prefill-decode pilot and remote-drafting prototype (3x A100)
├── paper/                   # IEEEtran LaTeX source, bibliography, figures and the scripts that draw them (paper/README.md)
├── deliverables/            # T13 final paper PDF and slides
└── midpoint_figures.zip     # figures from the midpoint check-in
```

Each setting's folder has its own README with full commands, and `requirements*.txt` pins its environment:

| Setting | Requirements file |
| --- | --- |
| A, and C4 | `mmspec_repro/requirements.txt` |
| B and the load-adaptive test | `full_batch runs/requirements.txt` |
| C | `serving_bench/requirements-vllm.txt` and `requirements-sglang.txt` |
| EPD pilot | `epd disaggregation/requirements.txt` (the GPU image is pinned by digest) |

## 7. How to reproduce

**Rebuild the Setting A, C and EPD-prototype tables from the committed raw outputs (CPU, about 2 minutes).** These commands regenerate the tables byte for byte; the figures regenerate with the pinned matplotlib.

```bash
git clone https://github.com/krishrveera/vlm-speculative-decoding-under-load.git
cd vlm-speculative-decoding-under-load
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONUTF8=1                                    # Windows only: write UTF-8 tables

# Setting C: all tables and figures
cd serving_bench
python report_tables.py results_a100/results report/tables.md
python figures.py results_a100/results figures
cd ..

# Setting A: summary, corruption classes, bootstrap CIs, figures
cd mmspec_repro
python tools/summarize_mmspec.py runs/l4_test_600 --baseline baseline_greedy-temperature-0.jsonl \
  --expected 600 --out analysis/l4_test_600/summary_vs_greedy
python tools/analyze_runs.py runs/l4_test_600 > analysis/l4_test_600/analyze_runs.txt
python tools/make_figures.py runs/l4_test_600 analysis/l4_test_600/summary_vs_greedy.csv reports/figures
cd ..

# EPD prototype summary
cd "epd disaggregation" && python custom_summary.py runs/specepd-custom-two && cd ..

# Paper: derived measurements and figures (paper/README.md maps every table and figure to its source)
python paper/measurements.py
python paper/figures.py

git status    # tables unchanged (Windows may show line endings only); figures differ in bytes only
```

Setting B's numbers are in `full_batch runs/campaigns/insomnia-20261130/verified-results-20261201T200033Z.csv`, which includes drafting and verification times. The load-adaptive results are in `load_adaptive_caption/runs/summary.json`. To rebuild the paper PDF, run `cd paper && tectonic main.tex` (Tectonic 0.17.0).

**Requirements for GPU reruns:**

- Python 3.10 or later.
- CUDA 12.6 for Settings A and B; CUDA 13 for C.
- One GPU with at least 24 GB, or 40 GB for Setting C.
- A Modal account for the EPD pilot.

**Main result on a GPU (Setting C, vLLM baseline and EAGLE-3 at 1 to 32 users, about 2 hours on one A100-40GB):**

1. Create `~/venv-vllm` from `serving_bench/requirements-vllm.txt`.
2. Clone MMSpec at `2904868` to get the test split.
3. Run `serving_bench/setup_vm.sh`, which builds the workloads and downloads the drafters. It expects the layout described in the script.
4. Then run:

```bash
python serving_bench/run_matrix.py --root ~/bench --only A-vllm-baseline-q1
python serving_bench/run_matrix.py --root ~/bench --only B-vllm-eagle3-q1
python serving_bench/report_tables.py ~/bench/results serving_bench/report/tables.md
```

**Full GPU reruns:**

| Setting | Instructions | Approximate time |
| --- | --- | --- |
| A | [`mmspec_repro/README.md`](mmspec_repro/README.md) | About 31 hours on one L4 for all ten methods |
| B | [`full_batch runs/README.md`](full_batch%20runs/README.md) and `slurm/` | Slurm jobs, 37 GPU-hours on an A6000 |
| C | [`serving_bench/README.md`](serving_bench/README.md) | About 24 hours on one A100-40GB |
| Load-adaptive | [`load_adaptive_caption/README.md`](load_adaptive_caption/README.md) | About 4 hours on one L4 |
| EPD | [`epd disaggregation/README.md`](epd%20disaggregation/README.md) | About 20 minutes on three A100-80GB, about $3 |

**Large files and checkpoints:** none are stored here. Model weights download from Hugging Face at the revisions above, and the data comes from the MMSpec repository.

## 8. AI tool use

We used Claude and Claude Code (Anthropic) throughout the project, at every stage below, and OpenAI Codex for implementation, trace analysis, figures and revising the paper. The paper's AI statement summarizes this table.

| Tool | What we used it for | Where | How we checked it |
| --- | --- | --- | --- |
| Claude, Claude Code | Reading the literature and organizing it into the map of the field and the literature comparison | Sections 1 and 2 of this README; paper Sections II and X | Cited claims and reported numbers checked against the papers |
| Claude Code | Building the experiment pipeline (benchmark clients, engine patches, job and VM scripts) and launching and monitoring the GPU runs | `mmspec_repro/`, `full_batch runs/`, `serving_bench/`, `engine_smoke/`, `load_adaptive_caption/`, `epd disaggregation/` | Code reviewed by the member who ran it; every run's logs, configs and versions are committed with it |
| Claude, Claude Code | Navigating the run logs and evaluating the results: aggregation, statistics, output checks, tables and figures | The analysis and report scripts in each setting's folder | Every number traces to a committed log or result file; the Setting A and C tables rebuild byte for byte with the commands in Section 7 |
| Claude, Claude Code | Drafting and editing the paper, this README and the slides | `paper/`, `README.md`, `deliverables/` | Every number traces to a log or script output in this repository; we revised the text ourselves |
| OpenAI Codex | Implementation, trace analysis, the paper's figures and revising the paper into its final form | `paper/` (`main.tex`, `figures.py`, `measurements.py`) and parts of the experiment code | `paper/measurements.py` recomputes the derived numbers from committed records and checks that every method received the same scheduled requests; the figures rebuild from committed data |

All three of us reviewed what these tools produced, can explain the methods and results, and take responsibility for everything submitted.

## 9. License and citation

Released under the MIT License. See [`LICENSE`](LICENSE).

- MMSpec is not copied into this repository. Our scripts make modified copies of its files inside a local MMSpec checkout.
- The SGLang patch in `engine_smoke/` modifies SGLang (Apache-2.0) and stays under that license.
- Model weights and datasets keep the licenses listed in Section 3.

```bibtex
@misc{t13sllm2026,
  title  = {When Does Speculative Decoding Pay Off in Vision--Language Model Serving?},
  author = {Thakare, Smit Sameer and Veera, Krish and Kovvuri, Srikar},
  year   = {2026},
  note   = {SLLM Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/krishrveera/vlm-speculative-decoding-under-load}
}
```
