# SpecEPD caption pilot

The [custom C/D experiment](CUSTOM.md) tested real remote EAGLE‑3 with a two-image skip threshold. The separate [SGLang report](REPORT.md) covers A (greedy) and B (local EAGLE‑3). Each engine completed six cells. Token mismatches prevent speedup claims.

## Custom C/D prototype

Start with [the admission decision](custom_schedule.py), [the model implementation](custom_model.py) and [the bounded Modal driver](custom_modal.py). The driver uses the staged assets and reservation ledger below. It uses the pinned container for PyTorch and Transformers without starting SGLang servers. Run the following from this folder to rebuild the table from Git. The optional audit reads private decisions and returns only counts and timing statistics.

```sh
python custom_summary.py runs/specepd-custom-two
python audit_custom.py specepd-custom-two
```

The tested launch at `b7d1663` used the remaining six cells. The original queue was cancelled without GPU assignment before changing the threshold. The current pilot ledger is full. The fetch command retrieves the compact checkpoint without GPU allocation.

```sh
modal run --detach custom_modal.py --run-id specepd-custom-two --credits 17
modal run custom_modal.py --run-id specepd-custom-two --fetch
```

## Reproduce

Use Python 3.12, an authenticated Modal CLI and the repository checkout. From `epd disaggregation` run the following in a virtual environment. Only CPU work runs on the client.

```sh
python -m pip install modal==1.7.0 Pillow==11.1.0
python workload.py
python workload.py --check
python -m unittest discover -v
modal profile list
modal billing rates
modal billing summary --json
modal container list
```

The sampler fetches the test metadata and only the selected images at the pinned MMSpec commit. Use `python workload.py --root /path/to/MMSpec/dataset/MMSpec/test` with an existing complete split. The frozen order, dimensions and hashes live in [manifest.json](manifest.json). Generated PNGs and request text stay under ignored `data/`.

Check available compute credits in the workspace's **Usage & billing** view before using Modal. The CLI summary shows credit consumption. The commands below use the verified conservative starting amount for this session. Supply your own verified amount for an independent run. The launcher caps the pilot at $15 and 45 minutes of three-GPU container time. The GPU commands assume a fresh pilot ledger. Use the fetch and analysis commands at the end for existing checkpoints.

```sh
modal run --detach stage.py --credits 20
modal run --detach modal_pilot.py --run-id specepd-1216 --credits 20 --preflight
modal run --detach modal_pilot.py --run-id specepd-1216 --credits 20
```

CPU staging checks six safetensors files and commits the pinned target, drafter and workload to `specepd-assets-v1`. The CPU preflight renders requests offline and checks CLI arguments inside the same digest-pinned CUDA image as the GPU job. The full command repeats this check before allocating GPUs. Each mode includes two solo captions and the same pair concurrently before any timed traces. A separate smoke-only session uses a GPU reservation. Skip it when running the pilot.

```sh
modal run --detach modal_pilot.py --run-id smoke-only --credits 20 --smoke
```

## One host and one queue

The default `SPECEPD_GPU=auto` uses [Modal's ordered fallback](https://modal.com/docs/examples/gpu_fallbacks) in a single Function input. Modal considers `A100-80GB:3` first and accepts `L40S:3` when available. No competing allocation stays queued. The local entrypoint waits up to six hours for capacity and the remote input rejects late starts. Use `--detach` so a client disconnect after submission leaves the scheduled call intact. Check the app before resubmitting.

The driver verifies three distinct matching GPU IDs from one container, records the selected family, and refuses to mix families on resume. Both use the same fixed chain and 32,768-token pool. The combined weights occupy 17.21 GiB. L40S fit was estimated only. The reservation assumes the A100 price. The function estimate uses the actual family.

## Recovery and limits

The launcher requests three A100-80GBs or three L40S GPUs in [one function on one node](https://modal.com/docs/guide/gpu), with automatic retries off. It reserves up to 1,290 seconds per GPU start across all run IDs in `specepd-reservations-v1`, including 180 seconds for startup, a 1,020-second function timeout and 90 seconds of teardown allowance. The driver starts cleanup at 960 seconds or earlier with a smaller balance. Timeout alone is not a billing guarantee. Never clear the ledger to retry.

After a stopped attempt, reconcile [the meter](runs/meter.json) with `modal billing report --for today --show-resources --json` and `modal app list --json` for the pilot apps only. The guard counts the greater of the function timer and metered three-GPU seconds, rounded up, plus 60 seconds per stopped start. Missing billing or stop evidence keeps the full reservation. A pending capacity request or missing terminal checkpoint blocks a new start. Started cells in other runs count toward the 12-cell cap.

For a disconnected client, inspect `modal container list` and use the fetch command below. The run-specific checkpoint and private worker logs live on `specepd-results-v1`. A completed run with the same configuration returns its checkpoint. If a startup failure needs a fix, verify the earlier container stopped and pass `--retry-fix "description of the fix"` with the full command. Resume the same run ID for an unchanged configuration. A changed configuration requires a fresh ID.

If split workers or the router fail startup or the first warmup request, the driver can switch to E+PD before the first timed request with at least six minutes remaining. This keeps all three GPUs on the original host with two active, including the same encoder placement. It uses one topology throughout measurement. To select that fallback explicitly add `--topology E+PD`.

## Recorded commands

The original `specepd-1216` launch at `3a3dd61` hit [a topology diagnostic error](runs/specepd-1216/failure.txt). The A100 retry at `8c444bb` stayed queued for 180 seconds. Modal reported a terminated call with no task ID. The commands record this session's history. Both original reservations are taken.

```sh
modal run --detach modal_pilot.py --run-id specepd-1216b --credits 20 --retry-fix "Record unavailable NVML topology and verify CUDA peer access"
```

The single-family versions at `1cc432f` and `5cb5469` tried L40S for three and eight minutes. Both calls terminated without a GPU start or GPU meter entry. They retained the same atomic GPU start key.

```powershell
$env:SPECEPD_GPU='L40S'
modal run --detach modal_pilot.py --run-id specepd-1216l --credits 20 --retry-fix "Record unavailable NVML topology and verify CUDA peer access" --unassigned-call fc-01M9YRZHAE6VSXFA7N5WBS03S4
modal run --detach modal_pilot.py --run-id specepd-1216l --credits 20 --retry-fix "Record unavailable NVML topology and verify CUDA peer access" --unassigned-call fc-01M9YSAD6288QYB3AVWJK4MHKK
```

After confirming the earlier app stopped without entering the GPU function, the combined request reused its pending slot at `92a8eca`.

```powershell
$env:SPECEPD_GPU='auto'
modal run --detach modal_pilot.py --run-id specepd-1216-auto --credits 20 --retry-fix "Use verified CUDA inventory if NVML topology fails" --unassigned-call fc-01M9YSKTNAPKSNDYRAH4NTYFWB
```

The CPU check below passed after the warmup. It validates the new split decode backup flag and the encoder probe setting. A standalone preflight reads the staged assets without spending a GPU reservation.

```sh
modal run --detach modal_pilot.py --run-id specepd-1216-check --credits 19 --preflight
```

The next launch at `9ada0a7` used the updated cumulative guard, deterministic FlashInfer on the language workers and a single image per encoder batch. Client concurrency stays unchanged.

```powershell
$env:SPECEPD_GPU='auto'
modal run --detach modal_pilot.py --run-id specepd-1216-r3 --credits 19 --topology EPD --retry-fix "Disable dummy encoder probes, use CPU tensor backup and deterministic FlashInfer"
```

The separate [correctness check](runs/specepd-1216-check4/summary.md) at `470037e` used the same GPU family on another node. With `--smoke` the probe inspects pre-sampling target rankings for the two solo warmups. Its results are excluded from performance tables. Regular runs do not enable the probe.

```powershell
$env:SPECEPD_GPU='A100-80GB'
modal run --detach modal_pilot.py --run-id specepd-1216-check4 --credits 19 --topology EPD --smoke --retry-fix "Inspect greedy and verify target rankings on two disjoint warmup images"
```

Retrieve the compact checkpoints without starting a GPU. Unassigned requests have [call records](runs/calls.json) and no checkpoint. The public export retains divergence indices, lengths and finish reasons. Token values stay on the private Volume.

```sh
modal run modal_pilot.py --run-id specepd-1216 --fetch
python summarize.py runs/specepd-1216
modal run modal_pilot.py --run-id specepd-1216-auto --fetch
python summarize.py runs/specepd-1216-auto
modal run modal_pilot.py --run-id specepd-1216-r3 --fetch
python summarize.py runs/specepd-1216-r3
modal run modal_pilot.py --run-id specepd-1216-check4 --fetch
python summarize.py runs/specepd-1216-check4
```

The loader preserves the [serving workload](../serving_bench/prep_workload.py) image grid and [client](../serving_bench/client.py) system message. The chain follows [the team's SGLang smoke config](../engine_smoke/run_sgl.py). No engine files are modified. [hooks.py](hooks.py) wraps Python calls inside worker processes and collects asynchronous CUDA events. [pilot.py](pilot.py) commits each cell after streaming finishes and exports only compact records. [summarize.py](summarize.py) withholds ratios for incomplete, mismatched or unverified runs.
