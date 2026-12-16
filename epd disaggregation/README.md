# SpecEPD caption pilot

See [the pilot report](REPORT.md) for the outcome. The launcher implements A (greedy) and B (local EAGLE‑3). Neither reached generation. The D admission rule is a CPU reference only.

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

Check available compute credits in the workspace's **Usage & billing** view before using Modal. The CLI summary shows credit consumption. The commands below use the verified conservative starting amount for this session. Supply your own verified amount for an independent run. Keep the same starting budget across attempts. The launcher caps the pilot at $15 and reserves less than $8 at the checked rates. The GPU commands assume a fresh pilot ledger. This session has closed, so use the fetch and analysis commands at the end to reproduce its tables.

```sh
modal run --detach stage.py --credits 20
modal run --detach modal_pilot.py --run-id specepd-1216 --credits 20 --preflight
modal run --detach modal_pilot.py --run-id specepd-1216 --credits 20
```

CPU staging checks six safetensors files and commits the pinned target, drafter and workload to `specepd-assets-v1`. The CPU preflight renders requests offline and checks CLI arguments inside the same digest-pinned CUDA image as the GPU job. The full command repeats this check before allocating GPUs. Each mode includes two solo captions and the same pair concurrently before any timed traces. A separate smoke-only session uses a GPU reservation. Skip it when running the pilot.

```sh
modal run --detach modal_pilot.py --run-id smoke-only --credits 20 --smoke
```

## Recovery and limits

The launcher requests three A100-80GBs or three L40S GPUs in [one function on one node](https://modal.com/docs/guide/gpu), with automatic retries off. It reserves 1,290 seconds per GPU start across all run IDs in `specepd-reservations-v1`, including 180 seconds for startup, a 1,020-second function timeout and 90 seconds of teardown allowance. The driver starts cleanup at 960 seconds or earlier with a smaller balance. The two reservations sum to 43 minutes. Timeout alone is not a billing guarantee. Never clear the ledger to retry.

For a disconnected client, inspect `modal container list` and use the fetch command below. The run-specific checkpoint and private worker logs live on `specepd-results-v1`. A completed run with the same configuration returns its checkpoint. If a startup failure needs a fix, verify the earlier container stopped and pass `--retry-fix "description of the fix"` with the full command. Resume the same run ID for an unchanged configuration. A changed configuration requires a fresh ID. The fallback adds `--topology E+PD`, keeping three GPUs reserved and two active. Never compare across topologies.

The original `specepd-1216` launch at `3a3dd61` hit [a topology diagnostic error](runs/specepd-1216/failure.txt). The A100 retry at `8c444bb` stayed queued for 180 seconds. Modal reported a terminated call with no task ID. The fallback below used the same second start key on L40S. No cells ran on A100. The commands record this session's history. Both reservations are taken.

```sh
modal run --detach modal_pilot.py --run-id specepd-1216b --credits 20 --retry-fix "Record unavailable NVML topology and verify CUDA peer access"
```

For a scheduling fallback only, first confirm that the original call terminated with no task, no GPU meter entry and no start record. The first L40S request also received no task within 180 seconds. The second line with `--unassigned-call` allows up to eight minutes in the queue. Both calls retain the same atomic GPU start key. For a fresh independent reproduction on L40S in another workspace, set the PowerShell variable below before the ordinary pilot command above and use a new run ID.

```powershell
$env:SPECEPD_GPU='L40S'
modal run --detach modal_pilot.py --run-id specepd-1216l --credits 20 --retry-fix "Record unavailable NVML topology and verify CUDA peer access" --unassigned-call fc-01M9YRZHAE6VSXFA7N5WBS03S4
modal run --detach modal_pilot.py --run-id specepd-1216l --credits 20 --retry-fix "Record unavailable NVML topology and verify CUDA peer access" --unassigned-call fc-01M9YSAD6288QYB3AVWJK4MHKK
```

Retrieve and analyze the only GPU checkpoint without starting a GPU. The unassigned requests have [call records](runs/calls.json) and no checkpoint.

```sh
modal run modal_pilot.py --run-id specepd-1216 --fetch
python summarize.py runs/specepd-1216
```

The loader preserves the [serving workload](../serving_bench/prep_workload.py) image grid and [client](../serving_bench/client.py) system message. The chain follows [the team's SGLang smoke config](../engine_smoke/run_sgl.py). No engine files are modified. [hooks.py](hooks.py) wraps Python calls inside worker processes and collects asynchronous CUDA events. [pilot.py](pilot.py) commits each cell after streaming finishes and exports only compact records. [summarize.py](summarize.py) withholds ratios for incomplete, mismatched or unverified runs.
