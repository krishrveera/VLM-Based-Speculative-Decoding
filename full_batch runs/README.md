# Genuine multi-request MMSpec sweep

This directory holds the new experiment. Historical measurements in `../mmspec_repro/` remain unchanged.

Active requested sizes: 2, 4, 8, 16, 32. The user retired batch 64 on 2026-12-01; its existing capacity evidence remains archived. `batch_1/` holds fresh references for the new execution path. Each batch directory has its own machine-readable status; raw measurements must be associated with a hardware and configuration fingerprint. The [campaign scope](campaigns/insomnia-20261130/campaign-scope.json) records this change without altering frozen execution configurations.

## Current state

The 2026-12-01 18:20 UTC coverage snapshot contains **49 independently verified full-test runs: 39 of 55 requested cells and 10 of 11 batch-1 anchors**. Recycling at batch 16 remains unresolved. All ten non-Lookahead methods have their own [observed full-workload batch-32 GPU OOM](campaigns/insomnia-20261130/capacity-full-r15-b32.json). Three completed Lookahead runs failed correctness checks and three larger Lookahead runs are held. The [verified measurements](campaigns/insomnia-20261130/verified-results-20261201T175744Z.csv) contain only the 49 admitted results; the [66-row coverage CSV](campaigns/insomnia-20261130/main-coverage-20261201T182036Z.csv) also includes failures, capacity limits and blocked cells. Read the [results and interpretation](RESULTS.md). These are timestamped snapshots, not live job status.

Every batch-32 capacity probe reached the same fourth cohort in the unchanged 600-question workload, after completing 96 questions. Its vision prefill requested another 26.07 GiB on a 47.40 GiB CUDA device. Some smaller smoke cohorts had fitted, which did not establish full-dataset capacity. These observed limits apply to the tested A6000 engine and image policy; diagnostic timings do not enter the performance table. No smaller microbatches replace the requested batch size.

Greedy and all ten speculative methods have shared-target-forward implementations. Real 7B GPU runs are in progress, with completed full-test cells independently checked against their raw outputs, validation evidence, and terminal Slurm accounting. The active 55-cell sweep and 11 fresh batch-1 anchors are still in progress; the [verified campaign artifacts](campaigns/insomnia-20261130/) distinguish completed results from pending or blocked work. Lookahead's completed batch-1, batch-2, and batch-4 workloads have independently verified tree-ancestry failures and are excluded from performance comparisons; larger Lookahead workloads are held under the released algorithm. CPU tests exercise tiny random Qwen2.5-VL weights and the pinned upstream drafters separately from these measurements.

The authorized target is Columbia Insomnia through Ubuntu WSL, with the main campaign running on NVIDIA RTX A6000 GPUs. Independent cells run concurrently on separate GPUs. Execution state and retries are recorded in [campaign metadata](campaigns/insomnia-20261130/campaign.json). See [Insomnia instructions](slurm/README.md) and [implementation limits](IMPLEMENTATION.md).

The pinned MMSpec `--batch-size` iterator yields individual samples. It does not establish GPU batching. Methods are never considered supported merely because an evaluator accepts that argument.

## Protocol

- Target: Qwen/Qwen2.5-VL-7B-Instruct, bfloat16, pure greedy, repetition penalty 1.0, at most 1024 new tokens per turn.
- MMSpec source: `290486861eabd746075ca776adb66175636c1fc0`.
- Image policy: 256–1280 visual tokens, using the historical processor pixel limits.
- Fixed cohorts of at most B questions; no replacement inside a cohort. Multi-turn histories remain per question. Record actual active requests per forward and partial cohorts.
- Primary elapsed time includes input processing, image/embedding preparation, prefill, draft, verification, decoding, and output detokenization (needed for multi-turn histories). Warmup, model loading, diagnostic traces, and artifact serialization are excluded. This is a fresh timing boundary; compare only new matched runs.
- Throughput = generated output tokens / measured workload elapsed seconds. Never sum overlapping request latencies to compute workload time.
- Compare each speculative method with greedy at the same size, hardware, precision, image policy, and workload. Engine differences must be explicit.
- Accepted draft tokens per request verification round = total accepted draft tokens / sum of per-request verification rounds. Acceptance excludes correction/bonus tokens. The occupancy histogram separately counts shared target decode/verification forwards; summing its counts gives the target forward count, not the acceptance denominator. Missing draft/verification timing is null, never a fabricated zero.
- Output-token counts use committed decoder token IDs, including the first terminating EOS when present. Text cleanup does not change token counts. TTFT is measured from turn preprocessing through the first committed token; TPOT is the time from first token to request completion divided by the remaining committed token count, and is null for a one-token response. These are internal generation events, not network streaming latency.
- Peak memory reports PyTorch allocated and reserved bytes, including loaded models. The GPU model and total device memory are recorded separately; allocator peaks do not include every driver allocation. Occupancy is counted per actual target decode/verification forward.
- Validation requires shared-forward evidence, same-path serial comparisons, EOS/length checks, independent request state, and a multi-turn case before full runs.
- Resume only at completed cohort boundaries. An interrupted cohort is rerun in full; never reconstruct a different cohort from leftover questions. Completed cohort elapsed times can be summed because cohorts execute serially.
- Status values: unattempted, running, completed, failed, blocked. An OOM is observed only if an actual run reports it. Larger inferred limits must be labeled separately.

## Layout

- `config.json`: fixed protocol and method/size matrix.
- `batch_1/`, `batch_2/`, `batch_4/`, `batch_8/`, `batch_16/`, `batch_32/`, `batch_64/`: independent experiment artifacts.
- `tools/`: runner, validation, analysis, and environment checks.
- `tests/`: CPU tests of state isolation, accounting, and recovery. These do not establish GPU correctness or speed.
- `slurm/`: repository-specific job wrapper and cluster inspection; submission and monitoring tools record a durable campaign ledger.

All methods start unvalidated. An implementation blocker is recorded rather than replacing the requested algorithm with another method or serial execution.

## Local validation

Use an isolated environment with PyTorch, Transformers 4.51.3, and pytest. The tests instantiate tiny random models and do not download weights:

```bash
python -m pytest "full_batch runs/tests" -q
python "full_batch runs/tools/audit_upstream.py" /path/to/MMSpec
```

## GPU cells

On an authorized single-GPU allocation with pinned requirements, staged MMSpec data, and a fixed HF checkpoint revision:

```bash
export VLM_SWEEP_OUTPUT_ROOT=/path/to/campaign/results
python "full_batch runs/tools/run_cell.py" \
  --dataset-root /path/to/MMSpec/dataset/MMSpec \
  --revision <resolved-40-character-target-commit> \
  --method greedy --batch-size 2 --stage smoke
```

Then use `testmini` and `full` only after the preceding gates pass. No method is automatically considered correct because a process exited successfully. `tools/analyze.py --root "$VLM_SWEEP_OUTPUT_ROOT"` rebuilds summaries from raw cohort checkpoints and matches only compatible same-batch baselines.

The analyzer retains each run's original configuration directory and validation-source hash. A change only to `numerical_evidence.py` does not change measured execution: that verifier runs before model loading and timing. After independently rechecking each run's own validation gates, comparison may reuse a greedy control whose dataset, ordered cohorts, decoding/preprocessing sources, settings, backend flags, CPU threads, and GPU identity match exactly. The selected baseline path is recorded explicitly. Multiple compatible controls without a unique control from the same original configuration leave speedup undefined; the analyzer never selects the fastest control.

Learned methods also require `--checkpoint-manifest /path/to/campaign/manifests/checkpoints.json` and `--upstream-root /path/to/campaign/assets/MMSpec`. Their released drafter weights and configuration must load strictly, with only explicitly verified checkpoint-format exceptions. Each request runs the unchanged upstream proposal algorithm separately; all active requests then share one target tree-verification forward. Draft execution is sequential within the batch and its cost is included in workload time.
