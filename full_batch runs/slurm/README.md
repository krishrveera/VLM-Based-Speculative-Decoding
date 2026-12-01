# Insomnia execution

Use Ubuntu WSL on the operator's machine, user `skovvuri`, with Columbia VPN and an authenticated SSH control socket for `srk2211@insomnia.rcs.columbia.edu`. Password and Duo entry happen directly in SSH. Do not store credentials in the repo, logs, or chat. Verify first-use host keys against a trusted Columbia record.

The socket path must come from the operator's successful authentication. `ControlPersist=4h` permits four hours idle; `ControlPersist=yes` removes the idle timeout. Neither saves authentication across a dead SSH connection, WSL shutdown, reboot, or VPN failure. Keep the live master active during the attended campaign and close it after collection. Slurm jobs survive a lost SSH connection.

## Inspect before allocating

Run `inspect_cluster.sh` through the authenticated connection. Confirm the account, partition, batch QoS, typed single-GPU GRES, memory/CPU limits, maximum wall time, free shared storage, and node availability. `edu` and `burst` are prior settings, not evidence of current entitlement. Do not guess a QoS or GPU spelling.

## Stage a committed snapshot

Create a new campaign under `/insomnia001/depts/edu/users/srk2211/`. Archive the intended committed project SHA, transfer it through the control socket, and extract under `source/`. Preserve `source.tgz`. Create `manifests/source.json` with `project_sha`, `upstream_sha`, `source_directory`, `source_archive`, `archive_sha256`, and staging time. Submission validates the archive digest, embedded commit, and extracted benchmark files. Create `logs/`, `results/`, and `assets/` on shared storage. Check asset revisions and capacity before downloads; run heavy setup and inference in allocations.

The pinned upstream source and its `dataset/MMSpec/{testmini,test}` are separate assets. Reuse them only when the upstream revision and data hashes match. The runner fingerprints metadata and every image file. Resolve the target's exact Hugging Face commit once, record it, and pass it as `--revision` to every job. Learned adapters use `checkpoint_map.json` and the campaign's pinned `manifests/checkpoints.json`; their compatibility and correctness gates must pass independently.

Use a validated Linux environment with the pinned requirements. A candidate container must pass imports and the tiny-model tests inside a GPU allocation before use. `cell.sbatch` currently supports a native/venv Python executable; it does not assume a TokenFlow image or a model-serving daemon. Record `pip freeze`, CUDA, and the container digest if a container wrapper is added later.

## Submit the batch-2 pilot

After setup has staged the target and dataset, submit the committed snapshot with the inspected resource values:

```bash
python3 "$source/full_batch runs/tools/submit_pilot.py" \
  --campaign "$campaign" --source "$source" \
  --account "$account" --partition "$partition" --qos "$qos" \
  --gres "$single_gpu_gres" --cpus "$cpus" --memory "$host_memory" \
  --wall-time "$wall_time" --batch-size 2 --methods greedy vispec eagle
```

The driver runs tests and actual processor/GPU preflight, then greedy smoke before downloading draft checkpoints. It runs each method's smoke independently and promotes only passed methods to testmini. Submission intents and IDs are saved in `pilot_submission_ledger.json`; commands, logs, attempts, and verified cell accounting are saved in `pilot-ledger-JOB_ID.json`. Prior manual pilot submissions are imported and reconciled before retries. A failed method cannot silently mark the pilot complete.

## Submit one cell

Run the following Python tool on the login node with actual inspected values. It calls `sbatch --parsable` and records exact argv, attempt number, source SHA, GRES, revision, stdout/stderr, and job ID in `manifests/slurm_ledger.json`.

```bash
python3 "$campaign/source/full_batch runs/tools/submit_slurm.py" \
  --campaign "$campaign" --source "$campaign/source" \
  --python "$validated_python" --dataset-root "$dataset_root" \
  --revision "$target_revision" --account "$account" --partition "$partition" \
  --qos "$qos" --gres "$single_gpu_gres" --wall-time "$wall_time" \
  --cpus "$cpus" --memory "$host_memory" \
  --method greedy --batch-size 2 --stage smoke
```

Once the smoke result passes, submit `testmini`, then `full`. `--afterok JOB_ID` can encode an already-submitted prerequisite. The runner independently enforces validation gates. Submit new batch-1 references using the same GPU type and environment. For larger batches, run that size's smoke before its full cell. Keep each method/size cell in its own job for recovery and accounting. Never submit all methods as if their missing adapters were implemented.

The core runner writes to `$campaign/results/batch_<B>/<hardware-config-id>/<stage>/<method>/`. Results from different GPU types remain separate. GPU UUID and Slurm node/job are recorded as provenance but do not prevent matching runs across identical GPU types and environments.

## Separate memory diagnostics

`full_capacity.sbatch CAMPAIGN DIAGNOSTIC_SOURCE CANONICAL_SOURCE --method METHOD --batch-size 32` runs the exact full workload as a capacity diagnostic on one A6000 with four allocated CPUs. Both source directories are immutable committed snapshots; `manifests/<canonical-directory-name>.json` identifies and hashes the benchmark archive. It preserves original full cohorts, warmups and output limits. Its separate diagnostic outputs never enter the throughput table. The attended campaign records exact submissions in `manifests/full_capacity_ledger.json` and `full_capacity_submission_<method>_b32_r1.json`; a nonzero Slurm exit alone does not prove OOM.

The separate `capacity-r2` snapshot also permits `--method recycling --batch-size 16`, recorded in `full_capacity_ledger_b16.json`. Its canonical engine is `source-r16`; the measured execution modules are byte-identical to `source-r15`. A complete capacity diagnostic still does not become a performance measurement.

`offload_reference.sbatch CAMPAIGN REFERENCE_SOURCE CANONICAL_SOURCE` runs the separate FP32 decoder-weight reference. Reserve one A6000 and sufficient host memory; the wrapper records job resources and runs an actual four-CPU Slurm step. Start with `--calibrate --batch-size 2 --methods vispec eagle --offload-layers 24 25 26 27`, then independently build/replay its proof with the verifier from that same frozen reference snapshot. Later references require `--calibration-proof` and matching source, hardware, method group and layer policy. New method groups need their own complete calibration. Record the exact command, source archive, requested environment, job ID and attempt before retrying. Diagnostic reference OOMs and production BF16 capacity OOMs are different outcomes.

`memory_diagnostic.sbatch CAMPAIGN CANONICAL_SOURCE` reserves additional host memory for the unchanged canonical observer, using an actual four-CPU Slurm step within a larger job allocation. The campaign's `memory-wrapper-r1` retry reserves eight job CPUs and 32 GiB host memory. Any allocator environment override is explicit in the submission record. This resource recovery does not change the measured engine or approve a correctness gate.

## Monitor and recover

```bash
python3 "$monitor_source/full_batch runs/tools/monitor_slurm.py" "$campaign"
tail -n 30 "$campaign/logs/JOB_ID.out"
scontrol show job JOB_ID
```

Use the reviewed current monitoring source, recorded separately from the frozen inference snapshots. It writes a new `manifests/slurm-accounting-*.json` per poll, with exact job membership, input hashes, commands and scheduler responses. It leaves submission manifests and ledgers byte-identical so existing evidence bindings remain valid. Older monitoring versions rewrote ledger/submission files and must not be used on a campaign whose evidence is frozen.

For the recorded `specvlm-20261130T072137Z` campaign, run `python3 "$campaign/controllers/monitor_slurm-ddaa008.py" "$campaign"`. Its exact source SHA and script hash are recorded in `manifests/monitor-controller-ddaa008.json`.

Poll approximately every five minutes during an attended run. After reconnecting, inspect the ledger and `sacct` before submitting anything. An ambiguous submission intent blocks resubmission until reconciled. Retrying a terminal failed/preempted cell uses the same immutable snapshot and output directory. Atomic completed cohorts are reused; an unfinished cohort reruns in full. Only cancel exact job IDs from this campaign.

After the pilot, use its measured runtime to choose full-cell wall times and estimate GPU-hours. Submission and successful environment setup are intermediate milestones, never benchmark completion.

## Collect

Sync `results/`, `logs/`, and `manifests/` with `rsync --partial` through the same control socket to a local directory with sufficient space. `bash slurm/sync_wsl.sh "$sock" "$campaign" "$destination"` performs this copy without deleting destination files. Run `tools/analyze.py --root <synced-results>` to regenerate matched throughput and output-integrity comparisons. Check terminal Slurm accounting and exact question/turn coverage before declaring cells complete. Close the SSH master only after the final transfer.
