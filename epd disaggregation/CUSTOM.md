# Does skipping drafts help when two images are outstanding?

**In this prototype, the scheduler spent less time waiting for drafts but images waited longer for their first token during a burst.** Both modes completed all 56 captions. Ten paired outputs differed, so these are descriptive results from one pass. We cannot claim a speedup.

[Generated tables](runs/specepd-custom-two/summary.md) · [Compact checkpoint](runs/specepd-custom-two/pilot.json) · [Decision audit](runs/specepd-custom-two/audit.json) · [Reproduction](README.md#custom-cd-prototype)

## What we ran

Run `specepd-custom-two` used three A100-SXM4-80GB GPUs on one Modal node. C and D used the same standalone PyTorch engine, checkpoint revisions, BF16 precision, inputs and round-robin decode order. The only policy change is [admit](custom_schedule.py). This comparison is independent of the [SGLang A/B experiment](REPORT.md). The engines use different batch handling, speculative widths and timing boundaries.

| Outstanding images on GPU 0 | C always-on | D threshold 2 |
|---|---|---|
| Zero or one | Request a draft | Request a draft |
| Two or more | Request a draft | Greedy step on GPU 2 |

Outstanding includes queued images and the image being encoded. It excludes completed encodes still waiting for prefill. With a single FIFO for vision and drafting, a draft request can wait behind several images. D makes one decision per **sequence step**. The decoder processes one sequence at a time. Other ready requests rotate through the queue.

1. **GPU 0** runs the vision encoder and the actual Rayzl EAGLE‑3 head. Separate CPU threads submit arrivals, handle the encoder FIFO and run prefill. The dispatcher synchronously waits for a draft whenever admission succeeds.
2. **GPU 1** runs Qwen2.5-VL-7B prefill using the image features, emits the first token, and transfers target KV to GPU 2.
3. **GPU 2** verifies one proposal in a two-position causal target forward. A match commits the proposal and the target bonus, subject to EOS and the 128-token cap. A rejection commits the target correction and crops the rejected cache entry. An ordinary round uses one target position.
4. The [engine](custom_model.py) pairs target features from layer inputs 2, 14 and 25 with shifted input embeddings and multimodal positions. Each request owns its draft KV. GPU 0 ingests every missing committed row before resuming. The first draft also pays for processing prompt features. The target checks request ID and prefix length. Calls are synchronous, so there is no outstanding proposal when a sequence finishes.

## What changed

| Workload | C → D tokens/s | C → D median TTFT ms | D skipped steps | D resumptions | Exact C/D outputs |
|---|---:|---:|---:|---:|---:|
| Light | 79.31 → 79.31 | 100.67 → 99.60 | 0 | 0 | 8/8 |
| Busy | 80.02 → 81.46 | 103.21 → 102.03 | 13 | 4 | 29/32 |
| Burst | 80.40 → 78.88 | 253.94 → 462.33 | 27 | 15 | 9/16 |

The light control triggered no skips. In busy, D still drafted 25 times with exactly one outstanding image and skipped all 13 decisions with two or more. Median busy TTFT was similar, but its maximum went from 609.45 to 874.12 ms.

### Burst

The original 4/8/4 waves arrived at 0, 1,030.17 and 2,678.45 ms, using the frozen A-light duration solely for scheduling. Both modes submitted within 1.4 ms of the schedule. All 12 later arrivals overlapped generation. For the eight-image middle wave, median TTFT was 364.10 ms in C and 745.49 ms in D.

| Wall-clock observation | C | D |
|---|---:|---:|
| Total wait before draft work, ms | 1,043.10 | 229.12 |
| Median image queue wait, ms | 135.61 | 266.54 |
| Median image encode, ms | 67.57 | 140.48 |
| Median time from encode completion to first token, ms | 42.34 | 94.96 |

These medians are computed independently. D let the decoder keep working while the encoder drained its queue. Concurrent Python dispatch, device transfers or host contention could explain the longer observed encode and prefill times. The measurements cannot separate them. C ran first in each pair. Hardware activity and order effects remain possible.

### Correctness and next experiment

The [audit](audit_custom.py) checked all 8,788 decisions, prefix advances and draft catch-up lengths after the initial draft. There were 19 returns to drafting, including 11 full draft → ordinary → draft transitions. All 43 requests with no skip matched C. Of the 13 that skipped, 10 first differed during a subsequent verification round. The first changed burst request was `mmspec_232` at index 110 (123 versus 117 tokens), and the first changed busy request was the same image at index 37 (123 versus 128). Both modes matched each other on both held-out captions but differed from custom greedy on both, even with no skips.

**Next test.** On one held-out image, force one skip and compare target logits, position IDs and KV at the same committed prefix before and after that skip. Compare one-position and two-position target forwards first. This separates numerical variation in verification from possible state drift. Keep the threshold fixed for that check.

### Measurement limits

The client uses preprocessed images in memory. TTFT includes queuing, encoding and prefill through target selection. End-to-end time ends at the last committed token. Accepted pairs share timestamps. Draft time includes feature transfers, catch-up, proposal computation and return. This is a small scheduling prototype with no continuous batching, RPC, service isolation or kernel tuning. CUDA peer access worked in all directions. NVML topology reporting failed with code 255. Transformers warned that positive cache crop lengths are deprecated in this installed version.

The measured app ran for 255.94 seconds inside the function. The meter implies about 267.4 seconds on a three-GPU host including startup and shutdown. The custom work cost approximately $0.67 including CPU checks. The combined pilot used about 20 min 11 s of three-GPU time and $3.03 in [metered app resources](runs/meter.json) before storage and credits. All 12 primary cells are accounted for.
