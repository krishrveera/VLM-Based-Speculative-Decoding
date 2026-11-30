# Genuine multi-request MMSpec sweep

This directory holds the new experiment. Historical measurements in `../mmspec_repro/` remain unchanged.

Requested sizes: 2, 4, 8, 16, 32, 64. `batch_1/` holds fresh references for the new execution path. Each batch directory has its own machine-readable status; raw measurements must be associated with a hardware and configuration fingerprint.

## Current state

Implementation in progress. No GPU sweep has run. The configured local GCP project cannot list instances because billing is disabled. The local RTX 4060 has 8 GB VRAM and Python has CPU-only PyTorch. An authorized remote GPU and resource limit are needed before inference.

The pinned MMSpec `--batch-size` iterator yields individual samples. It does not establish GPU batching. Methods are never considered supported merely because an evaluator accepts that argument.

## Protocol

- Target: Qwen/Qwen2.5-VL-7B-Instruct, bfloat16, pure greedy, repetition penalty 1.0, at most 1024 new tokens per turn.
- MMSpec source: `290486861eabd746075ca776adb66175636c1fc0`.
- Image policy: 256–1280 visual tokens, using the historical processor pixel limits.
- Fixed cohorts of at most B questions; no replacement inside a cohort. Multi-turn histories remain per question. Record actual active requests per forward and partial cohorts.
- Primary elapsed time includes input processing, image/embedding preparation, prefill, draft, verification, and decoding. Warmup, model loading, diagnostic traces, and artifact serialization are excluded. This is a fresh timing boundary; compare only new matched runs.
- Throughput = generated output tokens / measured workload elapsed seconds. Never sum overlapping request latencies to compute workload time.
- Compare each speculative method with greedy at the same size, hardware, precision, image policy, and workload. Engine differences must be explicit.
- Acceptance excludes correction/bonus tokens. Missing draft/verification timing is null, never a fabricated zero.
- Validation requires shared-forward evidence, same-path serial comparisons, EOS/length checks, independent request state, and a multi-turn case before full runs.
- Resume only at completed cohort boundaries. An interrupted cohort is rerun in full; never reconstruct a different cohort from leftover questions. Completed cohort elapsed times can be summed because cohorts execute serially.
- Status values: unattempted, running, completed, failed, blocked. An OOM is observed only if an actual run reports it. Larger inferred limits must be labeled separately.

## Layout

- `config.json`: fixed protocol and method/size matrix.
- `batch_1/`, `batch_2/`, `batch_4/`, `batch_8/`, `batch_16/`, `batch_32/`, `batch_64/`: independent experiment artifacts.
- `tools/`: runner, validation, analysis, and environment checks.
- `tests/`: CPU tests of state isolation, accounting, and recovery. These do not establish GPU correctness or speed.

All methods start unvalidated. An implementation blocker is recorded rather than replacing the requested algorithm with another method or serial execution.
