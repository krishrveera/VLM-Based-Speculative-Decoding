# Can an idle vision encoder help draft captions?

**No measured cells completed.** One Modal host passed the three-A100 inventory check, then a topology diagnostic stopped the launcher before SGLang started. The corrected job could not obtain a host with three A100s or three L40S GPUs during the bounded waits. The CPU preflight passed. The experiment provides no evidence yet that drafting on the encoder helps captions.

**Decision.** Prioritize a single matched A/B run before investing in a remote scheduler. Start with light and burst on the same node. Require image-conditioned outputs, token agreement and local draft events, then compare the observed encoder gaps with complete local round times. Only proceed to a remote prototype if enough gaps remain to absorb a round and the measured feature-transfer overhead.

## Comparisons

| Mode | GPU 0 | GPU 1 | GPU 2 | Light / busy / burst |
|---|---|---|---|---|
| A | Encode | Prefill | Greedy decode | All unmeasured |
| B | Encode | Prefill and initialize draft | Local draft and target verification | All unmeasured |
| C | Encode and always draft | Prefill | Target verification or mandatory fallback | All unmeasured |
| D | Encode and draft when admitted | Prefill | Verify or decode normally | All unmeasured |

The table describes planned placement. [The generated table](runs/specepd-1216/summary.md) withholds B/A because there are no paired requests. C and D are designs only. C/B would isolate relocation, D/C would isolate admission, D/B would compare against local drafting and D/A would measure the total effect. All four are unavailable.

Zero requests reached the model. There are no output lengths, EOS or divergence checks, observed drafts, encoder intervals, copy timings or latency measurements. Without an A-light median there is no burst schedule, observed contention or per-wave TTFT. No speedup or slowdown can be inferred.

## Execution record

The [manifest](manifest.json) and six model shards were staged on the private Modal Volume in 95.55 seconds of CPU preparation. The two earlier image imports lost their local client connections before weights were staged. The successful build used the official SGLang 1.0.0 CUDA 13.0 image pinned by digest in [stage.py](stage.py). The CPU preflight opened the staged configs, checked shard sizes, rendered all 34 prompts offline and parsed the launch arguments. Its installed versions included PyTorch 2.14.1+cu130, Transformers 5.19.0 and Mooncake 0.3.14.

| Run | Requested one-node allocation | Outcome |
|---|---|---|
| [specepd-1216](runs/specepd-1216/pilot.json) | 3 × A100-80GB | Inventory check passed. [Topology query exited 255](runs/specepd-1216/failure.txt) before any workers launched. |
| specepd-1216b | 3 × A100-80GB | No GPU start in 180 seconds. Stopped with zero tasks. |
| specepd-1216l, first request | 3 × L40S | No GPU start in 180 seconds. Stopped with zero tasks. |
| specepd-1216l, final request | 3 × L40S | No GPU start in 480 seconds. Modal reported a capacity wait. App stopped. |

The startup fix records the exit code and output from `nvidia-smi topo -m` and checks CUDA peer access separately. The fix passed a CPU regression test but never ran on a GPU. Physical IDs, the interconnect and live worker placement remain unverified. All three unassigned calls shared one retry slot and had no start marker or GPU meter entry. [Modal call status](runs/calls.json) reflects function return, so a successful return can carry a failed pilot checkpoint.

### Time and cost

[Modal's meter](runs/meter.json) attributed **$0.1472** to the pilot apps at the final check, including $0.1068 for A100s, $0.0222 CPU, $0.0128 RAM and $0.0054 egress. The GPU charge corresponds to approximately **47.6 seconds on a three-A100 host** at the CLI rate. The function timer measured 37.654 seconds including prompt preparation. It excludes container startup and teardown. The launcher estimated $0.0984 for that shorter interval. No L40S GPU charge appeared. Metered usage excludes storage and is before credits and allowances.

At the [checked rates](https://modal.com/pricing), the three GPUs cost $8.07/hour on A100-80GB or $5.97/hour on L40S. The estimate allows up to 12 CPU cores and 96 GiB RAM ($1.34/hour combined), plus $1 for image build, CPU staging and checks, short-term storage and egress. This gives an upper planning estimate of $6.99 for one full reservation of each type. The private assets Volume retains 17.21 GiB of weights for reuse. At $0.09/GiB-month that is about $1.55/month before any storage allowance, separate from pilot-time charges.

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
