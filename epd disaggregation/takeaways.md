# SpecEPD pilot

## Results

- All 224 caption requests completed across four modes and three workloads on three A100 GPUs per node.
- In [SGLang](REPORT.md), local EAGLE-3 recorded higher throughput than greedy decoding across all three workloads. Under busy traffic, throughput went from 235 to 342 tokens/s. Only 6 of 56 output pairs matched exactly.
- In [PyTorch](CUSTOM.md), C always drafted. D skipped drafting when at least two images were queued or encoding. D skipped 40 steps and returned to drafting 19 times.
- Under light traffic, D never skipped. Both modes produced 79.31 tokens/s. Under busy traffic, C produced 80.02 tokens/s and D produced 81.46.
- During bursts, total draft queue wait fell from 1,043 to 229 ms, while median time to first token rose from 254 to 462 ms. Throughput fell from 80.40 to 78.88 tokens/s.

## Key takeaways

- The vision GPU can also draft tokens. The decoder can keep generating while drafting pauses.
- Shorter draft waits did not translate into faster responses during bursts. Median image queue wait nearly doubled, from 136 to 267 ms.
- All 43 requests without skips matched C. Of the 13 that skipped, 10 diverged during later verification. The cause remains open.
- One pass and mismatched outputs prevent a speedup claim. Compare A with B and C with D separately because the engines batch and verify tokens differently.
- Next, force one skip at a fixed prefix and check target logits, token positions and KV cache state when drafting resumes.
