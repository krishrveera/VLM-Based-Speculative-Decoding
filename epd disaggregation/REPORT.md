# Can an idle vision encoder help draft captions?

**Four greedy warmup captions completed on a single three-A100 host. No measured cells completed.** Full EPD stopped during decode startup. Two-GPU E+PD then generated 512 tokens, but SGLang's periodic health checks added two image forwards to the four requests. The pilot stopped at its encoder count check. Both images also showed a token difference between solo and concurrent decoding.

**Decision.** Defer the remote scheduler. The next useful experiment is a matched greedy and local EAGLE‑3 run on one node with periodic encoder probes disabled. Check batch consistency and token agreement before interpreting any throughput changes. A useful remote prototype needs evidence that encoder gaps can accommodate draft work and feature transfer.

## Comparisons

| Mode | GPU 0 | GPU 1 | GPU 2 | Light / busy / burst |
|---|---|---|---|---|
| A | Encode | Prefill | Greedy decode | All unmeasured |
| B | Encode | Prefill and initialize draft | Local draft and target verification | All unmeasured |
| C | Encode and always draft | Prefill | Target verification or mandatory fallback | All unmeasured |
| D | Encode and draft when admitted | Prefill | Verify or decode normally | All unmeasured |

The table describes planned full EPD placement. [The generated table](runs/specepd-1216-auto/summary.md) withholds B/A because there are no paired A/B requests. C and D are designs only. C/B would isolate relocation, D/C would isolate admission, D/B would compare against local drafting and D/A would measure the total effect. All four are unavailable.

### Two-GPU E+PD warmup only

The [checkpoint](runs/specepd-1216-auto/pilot.json) records distinct captions for the two held-out images, first alone and then together. All four requests succeeded and stopped at 128 tokens. The median time to first token was 372.82 ms, median time per output token 23.01 ms and median end-to-end latency 3,467.80 ms. The first request took 10.43 seconds to emit a token. These numbers include first-use costs. Both solo vs concurrent token comparisons differed. The first difference was at zero-based index 53 for `mmspec_282`, with equal 128-token lengths. The cause is unresolved. There was no B verification.

Worker CUDA UUIDs matched GPU 0 for encoding and GPU 1 for combined prefill and greedy decode. GPU 2 was idle during warmup and billed throughout. SGLang reported BF16, FlashInfer attention, TP 1, overlap enabled, prefill and decode graphs disabled, chunked prefill off and `zmq_to_scheduler` encoder transfer. Peak PyTorch allocations were 1,374 MiB on E and 18,201 MiB on PD. All four requests reported zero cached tokens.

The private logs show four image HTTP completions, four queue events, six encoder forwards and no local vision calls. Two unqueued forwards followed the 10-second [probe interval](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/disaggregation/encoder/receiver.py). SGLang's [health endpoint](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/disaggregation/encoder/http_server.py) can run a dummy image. This explains the count discrepancy, though the original event records lack individual probe labels. The 12.6% encoder busy fraction includes these calls and cold startup effects. It cannot establish usable drafting windows. Without A-light there is no burst schedule, observed contention or per-wave TTFT. Draft, verification and copy timings are unavailable.

## Execution record

The [manifest](manifest.json) and six model shards were staged on the private Modal Volume in 95.55 seconds of CPU preparation. The two earlier image imports lost their local client connections before weights were staged. The successful build used the official SGLang 1.0.0 CUDA 13.0 image pinned by digest in [stage.py](stage.py). The CPU preflight opened the staged configs, checked shard sizes, rendered all 34 prompts offline and parsed the launch arguments. Its installed versions included PyTorch 2.14.1+cu130, Transformers 5.19.0 and Mooncake 0.3.14.

| Run | Requested one-node allocation | Outcome |
|---|---|---|
| [specepd-1216](runs/specepd-1216/pilot.json) | 3 × A100-80GB | Inventory check passed. [Topology query exited 255](runs/specepd-1216/failure.txt) before any workers launched. |
| specepd-1216b | 3 × A100-80GB | No GPU start in 180 seconds. Stopped with zero tasks. |
| specepd-1216l, first request | 3 × L40S | No GPU start in 180 seconds. Stopped with zero tasks. |
| specepd-1216l, second request | 3 × L40S | No GPU start in 480 seconds. Modal reported a capacity wait. App stopped. |
| [specepd-1216-auto](runs/specepd-1216-auto/summary.md) | 3 × A100-80GB or 3 × L40S | One ordered request received three A100-SXM4-80GB devices. EPD startup failed and E+PD completed the greedy warmup. |

The second GPU start recorded the same `nvidia-smi topo -m` exit code 255. CUDA reported peer access in all six directions. The link type remains unknown. Separate decode failed when the default HiCache backup tried to read unavailable cgroup memory statistics. The driver stopped the split workers and switched to E+PD on the same host before warmup. Private logs are in `specepd-results-v1/specepd-1216-auto/attempt-2/`, including `A/D.log`, `split-error.log`, `A-combined/` and `failure.log`. The three unassigned calls reused the pending retry slot. [Modal call status](runs/calls.json) reflects function return, so a successful return can carry a failed pilot checkpoint.

**Changes after the run.** The launcher now sets `SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL=0` while retaining startup readiness and the strict image count check. Split decode uses `--disaggregation-decode-retraction-backup cpu_tensor` to avoid auto-sizing a shared host pool. The pinned Modal CPU preflight rendered all 34 prompts and accepted the updated arguments. Both changes still need GPU validation. The original two-start limit was reached.

### Time and cost

[Modal's meter](runs/meter.json) attributed **$0.7743** to the pilot apps, including $0.6755 for A100s, $0.0516 CPU, $0.0418 RAM and $0.0054 egress. The GPU charges imply **301.3 seconds of three-GPU container time** across both starts (47.6 and 253.7 seconds). The two function timers measured 37.654 and 240.156 seconds, excluding container startup and shutdown. Estimated function costs were $0.0984 and $0.6274. No L40S GPU charge appeared. Metered usage excludes storage and is before credits and allowances.

At the [checked rates](https://modal.com/pricing), the three GPUs cost $8.07/hour on A100-80GB or $5.97/hour on L40S. The estimate allows up to 12 CPU cores and 96 GiB RAM ($1.34/hour combined), plus $1 for image build, CPU staging and checks, short-term storage and egress. The upper planning estimate was $7.74 for two full three-A100 reservations under the $15 cap. The private assets Volume retains 17.21 GiB of weights for reuse. At $0.09/GiB-month that is about $1.55/month before any storage allowance, separate from pilot-time charges.

## Protocol

- The workload uses 32 distinct MMSpec test captions plus two separate warmup images, seed 42. The original user prompt is “Describe this image in detail.” Each image uses the team's 28-pixel grid and 256–1,280 visual-token range. The 32 prepared grids span 266–529 visual tokens (median 391). The client uses the original system message and the target chat template with the image first.
- Target Qwen2.5-VL-7B-Instruct at `cc594898137f460bfe9f0759e9844b3ce807cfb5`, BF16, TP 1. The team's Rayzl EAGLE‑3 head is pinned to `38d2bc0a460b6be04a33d489ba647c0fd6f36830`. Greedy generation stops at EOS or 128 tokens. B requests three steps, top-k one and four verification positions. The [existing smoke test](../engine_smoke/run_sgl.py) specifies this chain. The [earlier A100 serving study](../serving_bench/RUN_LOG.md) used a wider tree on mixed tasks. The [L4 caption experiment](../load_adaptive_caption/README.md) used a custom batched engine and EAGLE‑1. Neither is a baseline here.
- The loopback client preloads images and renders prompts before timing. Light sends eight serial requests. Busy immediately replaces completions up to eight outstanding across 32 requests. Burst sends 4/8/4 at 0, 25% and 65% of A-light's median end-to-end time. These are client arrivals. Execution batch sizes come from worker events.
- Output tokens/s divides emitted token IDs by first submission to last stream completion, including burst gaps. TTFT ends at the first new output ID. TPOT divides first-to-last token time by length minus one, omitting one-token outputs. Bundled stream chunks limit token time resolution. Latency summaries use medians. Model startup, warmup and checkpointing are excluded.
- CUDA event spans cover encoder forwards, ordinary steps and local speculative phases. An asynchronous thread drains completed events. Gaps exclude trace boundaries. Encoder queue time covers entry to scheduler dispatch. Phase durations can overlap. Free intervals alone do not establish how much remote work fits.

## What blocks remote EAGLE‑3?

In the pinned [EAGLE worker](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/speculative/eagle_worker_v2.py), `_forward_prefill_batch` initializes draft KV from target hidden states, the next token and multimodal embeddings. With separate P and D, [the disaggregation code](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/speculative/eagle_disaggregation.py) reconstructs draft inputs from transferred state. Local decoding calls `draft`, `verify` and `_draft_extend_for_decode` to align the next round with the target's accepted prefix.

The [decoupled messages](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/speculative/decoupled_spec_io.py) identify a request and committed token sequence. No scheduler consumer of `DraftSync` or `VerifyCommit` was found in this wheel. The messages omit the multimodal target features EAGLE‑3 needs. A zero-step local verify still maintains local draft state. Relocating these operations requires a feature channel, independent draft KV ownership, correction handling and synchronization after skipped rounds. It exceeds a small transport change.

[policy.py](policy.py) tests the queue veto, invalid prefixes, one calibration probe per missing bucket and the strict 10% cost margin for batches of 1, 2–4 and 5+. It requires an acknowledgment after each committed prefix change. It has no live engine connection. No measured D decisions or transitions exist.

[Reproduction commands](README.md) · [Pinned engine launch code](engine.py) · [CPU analysis](summarize.py)
