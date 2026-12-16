# Can a vision encoder draft captions between image requests?

**The SGLang pilot completed all six greedy and local EAGLE‑3 cells. Only 6 of 56 paired requests matched exactly.** All 112 measured requests succeeded on one host with three A100‑80GB GPUs. The modes often produced different tokens, so we withhold all speedup ratios. The subsequent [custom PyTorch C/D run](CUSTOM.md) tested remote drafting and two-image admission separately. All results and costs below refer to the SGLang phase.

**Decision.** A focused correctness investigation is justified before building a remote scheduler. The encoder has long gaps under light traffic, and a small peer copy was inexpensive. Most gaps within a burst were short, and an encoder waiting on its image queue may have no safe opportunity to draft. There is no evidence yet that moving the drafter would beat local EAGLE‑3.

| Mode | GPU 0 | GPU 1 | GPU 2 | Outcome |
|---|---|---|---|---|
| A | Encode | Prefill | Greedy target | Light, busy, burst completed |
| B | Encode | Prefill and draft initialization | Local EAGLE‑3 and target verification | Light, busy, burst completed |
| C | Encode and always draft | Prefill | Verify or mandatory fallback | Unimplemented |
| D | Encode and draft when admitted | Prefill | Verify or ordinary decode | CPU policy only |

## Raw single-pass results

[Generated tables](runs/specepd-1216-r3/summary.md) · [Request metrics and runtime metadata](runs/specepd-1216-r3/pilot.json) · [Reproduction](README.md)

| Trace | Mode | OK / failed | Output tokens | Seconds | Tokens/s | Median TTFT ms | Median TPOT ms | Median E2E ms | At 128 tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Light | A | 8 / 0 | 1,024 | 32.96 | 31.07 | 205.24 | 30.83 | 4,120.69 | 100% |
| Light | B | 8 / 0 | 1,015 | 21.61 | 46.98 | 239.97 | 19.31 | 2,691.82 | 87.5% |
| Busy | A | 32 / 0 | 4,087 | 17.39 | 235.08 | 319.69 | 30.97 | 4,256.54 | 96.9% |
| Busy | B | 32 / 0 | 4,087 | 11.94 | 342.29 | 344.81 | 18.21 | 2,707.27 | 96.9% |
| Burst | A | 16 / 0 | 2,048 | 7.07 | 289.85 | 507.80 | 30.72 | 4,417.10 | 100% |
| Burst | B | 16 / 0 | 2,039 | 6.74 | 302.37 | 721.15 | 22.97 | 3,671.06 | 93.8% |

B's observed median TTFT was higher by 34.73, 25.11 and 213.36 ms for light, busy and burst respectively. Median TPOT was lower by 11.52, 12.76 and 7.75 ms. Median E2E was lower by 1,428.87, 1,549.27 and 746.05 ms. These are descriptive differences across unequal output sequences. B/A fails the token gate. C/B, D/C, D/B and D/A have no remote measurements.

### Correctness

Both modes generated distinct captions for the two held-out images. Within each mode the solo and concurrent warmups agreed. Across modes all four warmups differed. Exact agreement including finish reason was **0/8 light, 5/32 busy, 1/16 burst**. The first changed request in submission order for every trace was `mmspec_204` at zero-based token index 11. Both outputs ended at 128 tokens by length. Request IDs, prompt lengths and image-token counts matched. In the private token records, A reproduced all 16 burst captions in busy and B reproduced 8. Both modes reproduced their eight light captions in busy.

The separate [held-out diagnostic](runs/specepd-1216-check4/summary.md) on another three-A100 host looked at the first differing token on the two solo warmups. It matched committed prefixes, excluded rejected draft branches and compared pre-sampling target scores. For `mmspec_282` at index 19 the top-two score margins were 0 in A and B. For `mmspec_215` at index 10 they were 0.125 and 0. Both paths emitted their own target argmax at matching multimodal rotary positions, yet the argmax IDs differed. Ties make top-two membership ambiguous. These observations cover only the two probes.

**Next experiment.** Compare A and B target logits and KV contents at the first shared-prefix divergence using a common attention reduction order. [SGLang's FlashInfer backend](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/flashinfer_backend.py) uses separate decode and verification paths. Numerical differences are plausible. The checks do not identify a specific kernel or exclude a KV discrepancy.

### What happened during the burst?

The A-light median fixed waves of 4, 8 and 4 at 0, 1,030.17 and 2,678.45 ms. All actual submissions were within 3 ms of their wave time in both modes. All 12 later arrivals fell inside an earlier caption's first-to-last streamed token interval. The following figures are TTFT in milliseconds. The second wave had the largest median in both modes. Wave three was still above wave one in both cases.

| Wave | A median / max | B median / max |
|---|---:|---:|
| 1 | 408.59 / 456.68 | 641.14 / 681.65 |
| 2 | 1,682.98 / 1,792.05 | 862.48 / 899.48 |
| 3 | 429.02 / 588.69 | 720.57 / 721.43 |

## Encoder opportunities and measured costs

Every request incurred one GPU 0 image forward. No local image forwards or cached tokens were reported. Encoder busy time covers forward passes only. Queue delay runs from enqueue to dispatch. Gaps exclude time outside the first and last forward. The last column uses the observed 40.17 ms median B-light local round as a reference. Actual remote time remains unknown.

| Cell | Encoder busy | Median queue ms | Gap min / median / max ms | Gaps over 40.17 ms |
|---|---:|---:|---:|---:|
| A light | 0.5% | 0.10 | 4,034 / 4,097 / 4,208 | 7/7 |
| B light | 0.8% | 0.06 | 2,349 / 2,793 / 2,997 | 7/7 |
| A busy | 4.0% | 0.12 | 8.38 / 17.86 / 3,928 | 10/31 |
| B busy | 5.9% | 0.06 | 11.38 / 59.82 / 2,229 | 16/31 |
| A burst | 4.8% | 37.25 | 10.80 / 14.91 / 1,366 | 3/15 |
| B burst | 5.1% | 64.72 | 11.10 / 15.66 / 1,366 | 2/15 |

At one active sequence, median A decode was 31.01 ms. The B local round took 40.17 ms, including a 5.06 ms draft, 31.76 ms verification and 2.69 ms draft extension (separate medians). At eight active sequences in busy, A took 31.16 ms and B took 37.70 ms per round. B recorded 921 draft and 921 verify batch calls on GPU 2. Request counters reported 3,679 accepted drafts out of 10,302 proposed. B emitted about 2.06 tokens per sequence verification after excluding each request's first prefill token. Peak PyTorch allocations on GPUs 0/1/2 were 1,373/20,945/20,772 MiB across the timed cells.

**Copy microbenchmark.** A synchronized GPU 2 → 0 copy of an 86,016-byte BF16 tensor shaped like B-light's observed draft-extension features (4 × 10,752) took a median 23.05 µs across ten copies after one warmup. The buffer contained zeros. This excludes request dispatch, real hidden-state production, draft KV, return traffic, verification and catch-up. A synchronous remote call would still put drafting on the critical path. The copy is small relative to a 5.06 ms local draft. Neither the copy nor a long gap establishes a speedup.

## What blocks remote EAGLE‑3?

In the pinned [EAGLE worker](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/speculative/eagle_worker_v2.py), `_forward_prefill_batch` initializes draft KV from target hidden states, the next token and multimodal embeddings. With separate P and D, [the disaggregation code](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/speculative/eagle_disaggregation.py) reconstructs draft inputs from transferred state. Local decoding calls `draft`, `verify` and `_draft_extend_for_decode` to align the next round with the target's accepted prefix.

The [decoupled messages](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/speculative/decoupled_spec_io.py) identify a request and committed token sequence. No scheduler consumer of `DraftSync` or `VerifyCommit` was found in this wheel. The messages omit the multimodal target features EAGLE‑3 needs. A zero-step local verify still maintains local draft state. Relocating these operations requires a feature channel, independent draft KV ownership, correction handling and synchronization after skipped rounds. It exceeds a small transport change.

[policy.py](policy.py) tests the queue veto, invalid prefixes, one calibration probe per missing bucket and the strict 10% cost margin for batches of 1, 2–4 and 5+. It requires an acknowledgment after each committed prefix change. It has no live engine connection. No measured D decisions or transitions exist.

## Setup and audit trail

- [Frozen workload](manifest.json) of 32 MMSpec captions plus two disjoint warmups, seed 42, original system message and “Describe this image in detail.” The 28-pixel grid uses the team's 256–1,280 visual-token limits. The target template has the image first. The checkpoint records tokenizer, template hashes and processor settings.
- Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`, BF16, TP 1. The team's Rayzl EAGLE‑3 head `38d2bc0a460b6be04a33d489ba647c0fd6f36830` ran with three steps, top-k one and four verification positions on P and D. Greedy temperature zero, normal EOS, at most 128 new tokens. The [team smoke](../engine_smoke/run_sgl.py) used this chain. The [earlier A100 serving study](../serving_bench/RUN_LOG.md) mixed tasks. The [L4 caption study](../load_adaptive_caption/README.md) used a custom EAGLE‑1 engine. Neither supplies a baseline here.
- [Pinned SGLang 1.0.0 image](stage.py), PyTorch 2.14.1+cu130, Transformers 5.19.0, Mooncake 0.3.14. P and D used deterministic FlashInfer with overlap on, CUDA graphs, adaptive speculation, chunked prefill and radix caching off. Each encoder batch held one image. Periodic dummy-image probes were off. E → P used `zmq_to_scheduler`, P → D used Mooncake over TCP. The CUDA UUIDs verified every worker's placement for both modes. CUDA allowed peer access in all six directions. `nvidia-smi topo -m` exited 255, leaving the link type unknown.
- One pass per cell. Light sends eight serial captions. Busy keeps up to eight outstanding over 32 requests. Burst submits 16 open-loop. Client concurrency differs from execution batch size. Tokens/s divides emitted tokens by elapsed time from first loopback submission to last stream completion, including burst gaps. TTFT ends at the first new output ID. TPOT divides the first-to-last token interval by output length minus one. Every measured stream bundled at least one token group, limiting timing precision. Warmups, startup, copy tests and checkpoints are excluded. CUDA events drain asynchronously.
- The first [inventory attempt](runs/specepd-1216/failure.txt) stopped at the topology query. Three capacity waits had zero GPU starts. The next [E+PD warmup](runs/specepd-1216-auto/summary.md) followed a split decode host-memory error and counted two extra encoder forwards consistent with health probes. Solo and concurrent tokens differed. The [measured run](runs/specepd-1216-r3/pilot.json) used per-request CPU retraction backup and disabled periodic probes. Worker logs also recorded local `/freeze_gc` connection refusals. All requests still completed. The private `specepd-results-v1` Volume retains logs and token sequences under each run ID. [Call history](runs/calls.json) includes the unassigned requests.

## Time and spend

The [Modal app meter](runs/meter.json) shows **$2.3548 before credits and storage**, including $2.1147 for A100s, $0.1223 CPU, $0.1124 RAM and $0.0054 egress. At $8.07/hour for three A100s this corresponds to **943.4 seconds (15 min 43 s)** across four starts. The inventory failure used 47.6 s, E+PD warmup 253.7 s, full EPD 352.9 s and the disjoint check 289.2 s. No L40S charge appeared. All apps stopped.

The original two-start planning estimate was $7.74. After reconciling unused time, the last cumulative reservation was $6.55 including $1 for setup, storage during the pilot and egress. The limits were $15 and 45 minutes. The reusable assets Volume retains 17.21 GiB of models, about $1.55/month at [listed rates](https://modal.com/pricing) before storage allowances.
