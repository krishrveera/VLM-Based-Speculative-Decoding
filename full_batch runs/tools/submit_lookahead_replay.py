"""Submit one CPU-only Lookahead ancestry audit with an intent-first ledger.

Use a separately archived analysis snapshot and the unchanged source-r15 runtime.
There is no GPU request and no benchmark execution. Interrupted analysis is
rerun-only: partial proof output is never treated as completion or reused as a
performance timing. Source and producer-plan changes require distinct attempts.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

from artifacts import atomic_json, digest, gpu_lock
from lookahead_full_replay import sha, verify_source as verify_runtime
from submit_slurm import reconcile_afterok, verify_source

RETRYABLE = {"FAILED", "CANCELLED", "TIMEOUT", "PREEMPTED", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def confined(path, campaign):
    path = Path(path).resolve()
    require(path.is_relative_to(campaign), "Audit inputs and outputs must stay inside the campaign")
    return path


def interpreter_path(path, campaign):
    """Keep the venv invocation path even when its interpreter is a symlink.

    Only the final executable may resolve outside the campaign. Resolving the
    invocation itself would bypass pyvenv.cfg and select the shared base env.
    """
    requested = Path(os.path.abspath(path))
    require(requested.is_relative_to(campaign) and requested.parent.resolve().is_relative_to(campaign),
            "Interpreter invocation and its parent must remain inside the campaign")
    resolved = requested.resolve(strict=True)
    require(resolved.is_file(), "CPU audit interpreter is not a file")
    return requested, {"invocation_path": str(requested), "resolved_target": str(resolved),
                       "target_sha256": sha(resolved), "is_symlink": requested.is_symlink()}


def prior_accounting(attempt):
    require(attempt.get("submission_status") not in {"submitting", "ambiguous"}, "Ambiguous previous CPU audit; reconcile before retry")
    job = attempt.get("job_id")
    if not job:
        require(attempt.get("submission_status") == "rejected", "Previous CPU audit lacks a reliable job ID")
        return None
    require(isinstance(job, str) and re.fullmatch(r"[1-9]\d*", job), "Previous CPU audit has an invalid job ID")
    command = ["sacct", "-X", "-nP", "-j", job, "--format=JobID,State%40,ExitCode,End"]
    if attempt.get("cluster"):
        command.append("--clusters=" + attempt["cluster"])
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"CPU audit {job}: accounting unavailable") from error
    rows = [line.strip().split("|") for line in result.stdout.splitlines() if line.strip()]
    require(not result.returncode and len(rows) == 1 and len(rows[0]) == 4 and rows[0][0].strip() == job,
            f"CPU audit {job}: exact accounting unresolved")
    _, state, exit_code, end = [item.strip() for item in rows[0]]
    normalized = state.split()[0] if state else ""
    require(normalized in RETRYABLE and re.fullmatch(r"\d+:\d+", exit_code),
            f"CPU audit {job} is active, completed, or unreconciled ({state}); verify its proof before retry")
    return {"job_id": job, "command": command, "checked_at": time.time(), "stdout": result.stdout,
            "stderr": result.stderr, "returncode": result.returncode, "state": state, "exit_code": exit_code, "end": end}


def submit(args):
    campaign = args.campaign.resolve()
    analysis, runtime, cell = (confined(path, campaign) for path in (args.analysis_source, args.runtime_source, args.cell_directory))
    analysis_manifest, runtime_manifest = (confined(path, campaign) for path in (args.analysis_manifest, args.runtime_manifest))
    analysis_info = json.loads(analysis_manifest.read_text())
    runtime_info = json.loads(runtime_manifest.read_text())
    verify_source(campaign, analysis, analysis_info)
    verify_source(campaign, runtime, runtime_info)
    require(analysis != runtime, "Analysis snapshot must be separate from measured runtime")
    script = analysis / "full_batch runs/slurm/lookahead_replay.sbatch"
    require(script.is_file() and (analysis / "full_batch runs/tools/lookahead_full_replay.py").is_file(),
            "Committed analysis snapshot lacks CPU replay entry points")
    plan_path = cell / "plan.json"
    plan = json.loads(plan_path.read_text())
    identity = plan["identity"]
    require(identity["method"] == "lookahead" and identity["stage"] == "full", "CPU audit requires a full Lookahead producer cell")
    size = identity["batch_size"]
    require(type(size) is int and size in {1, 2, 4, 8, 16, 32, 64}, "Unsupported producer batch size")
    require(cell.parent.name == "full" and cell.name == "lookahead" and cell.parents[2].name == f"batch_{size}"
            and cell.parents[3] == campaign / "results", "Unexpected producer cell layout")
    verify_runtime(identity, runtime)
    require(type(args.cpus) is int and args.cpus > 0 and re.fullmatch(r"\d+[KMGT]?", args.memory)
            and re.fullmatch(r"\d{1,3}:\d{2}:\d{2}", args.wall_time), "Invalid CPU audit resources")
    python, interpreter = interpreter_path(args.python, campaign)
    dataset, processor, upstream = (confined(path, campaign) for path in
        (args.dataset_root, args.processor_path, args.upstream_root))
    require(dataset.is_dir() and upstream.is_dir(), "CPU audit environment/assets are missing")
    processor_manifest = processor / "source-manifest.json"
    pinned = json.loads(processor_manifest.read_text())
    require(pinned["repo_id"] == identity["config"]["target_model"] and pinned["revision"] == identity["model_revision"],
            "Processor checkpoint differs from the producer")
    require(pinned["files"] and all(Path(name).name == name and sha(processor / name) == value
            for name, value in pinned["files"].items()), "Processor manifest file hash mismatch")
    require({path.name for path in processor.iterdir() if path.is_file()} == set(pinned["files"]) | {"source-manifest.json"},
            "Processor folder contains unmanifested files")
    observer_paths = [confined(path, campaign) for path in args.observer_reports]
    reports = [json.loads(path.read_text()) for path in observer_paths]
    require(len(reports) == 2 and {report["dtype"] for report in reports} == {"bfloat16", "float32"}
            and all(report["status"] == "completed" and report["diagnostic_only"] is True for report in reports),
            "Both completed BF16 and FP32 observer reports are required")
    require(args.afterok, "Bind the CPU audit to an exact successful producer job dependency")
    config_id = cell.parents[1].name
    output = campaign / "results/analysis/lookahead_ancestry" / config_id / f"batch_{size}" / "full.json"
    key = {"producer_cell": cell.relative_to(campaign).as_posix(), "producer_plan_sha256": sha(plan_path),
           "analysis_project_sha": analysis_info["project_sha"], "analysis_archive_sha256": analysis_info["archive_sha256"]}
    ledger_path = campaign / "manifests/lookahead_replay_ledger.json"
    with gpu_lock(campaign / "manifests/.lookahead-replay-submit.lock"):
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"schema_version": 1, "attempts": []}
        require(ledger.get("schema_version") == 1 and isinstance(ledger.get("attempts"), list), "Unknown CPU audit ledger schema")
        previous = [row for row in ledger["attempts"] if row.get("audit") == key]
        accounting = [result for row in previous if (result := prior_accounting(row)) is not None]
        dependencies = reconcile_afterok(args.afterok)
        command = ["sbatch", "--parsable", f"--job-name=specvlm-lookahead-cpu-b{size}", f"--account={args.account}",
                   f"--partition={args.partition}", f"--qos={args.qos}", f"--cpus-per-task={args.cpus}",
                   f"--mem={args.memory}", f"--time={args.wall_time}",
                   f"--output={campaign}/logs/%j-lookahead-replay.out", f"--error={campaign}/logs/%j-lookahead-replay.err"]
        if dependencies["submitted_afterok"]:
            command.append("--dependency=afterok:" + ":".join(dependencies["submitted_afterok"]))
        command += [str(script), str(campaign), str(analysis), str(python), str(cell), key["producer_plan_sha256"],
                    interpreter["resolved_target"], interpreter["target_sha256"],
                    "--runtime-source", str(runtime), "--dataset-root", str(dataset), "--processor-path", str(processor),
                    "--upstream-root", str(upstream), "--observer-reports", *map(str, observer_paths), "--output", str(output)]
        attempt = {"audit": key, "attempt": len(previous) + 1, "submission_status": "submitting", "submitted_at": time.time(),
            "command": command, "dependencies": dependencies, "prior_attempts_accounting": accounting,
            "analysis_source": analysis_info, "runtime_source": runtime_info,
            "interpreter": interpreter,
            "producer_identity_sha256": digest(identity), "processor_manifest_sha256": sha(processor_manifest),
            "observer_reports": [{"path": str(path), "sha256": sha(path)} for path in observer_paths],
            "output": str(output), "resume_policy": "rerun_only_analysis; original performance outputs/timings remain read-only",
            "resources": {"cpus": args.cpus, "memory": args.memory, "wall_time": args.wall_time, "gpus": 0}}
        (campaign / "logs").mkdir(parents=True, exist_ok=True)
        ledger["attempts"].append(attempt)
        atomic_json(ledger_path, ledger)
        result = subprocess.run(command, capture_output=True, text=True)
        attempt.update(stdout=result.stdout, stderr=result.stderr, returncode=result.returncode)
        if result.returncode:
            attempt["submission_status"] = "rejected"
        else:
            fields = result.stdout.strip().split(";")
            if not (len(fields) in {1, 2} and re.fullmatch(r"[1-9]\d*", fields[0])
                    and (len(fields) == 1 or re.fullmatch(r"[A-Za-z0-9_.-]+", fields[1]))):
                attempt["submission_status"] = "ambiguous"
                atomic_json(ledger_path, ledger)
                raise RuntimeError("Unrecognized CPU audit submission response; reconcile before retry")
            attempt.update(submission_status="submitted", job_id=fields[0])
            if len(fields) == 2:
                attempt["cluster"] = fields[1]
        atomic_json(ledger_path, ledger)
        if result.returncode:
            raise RuntimeError(result.stderr)
        print(json.dumps(attempt, indent=2))
        return attempt


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "analysis-source", "analysis-manifest", "runtime-source", "runtime-manifest",
                 "cell-directory", "python", "dataset-root", "processor-path", "upstream-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("account", "partition", "qos"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--observer-reports", type=Path, nargs=2, required=True)
    parser.add_argument("--afterok", nargs="+", required=True)
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--memory", default="16G")
    parser.add_argument("--wall-time", default="03:00:00")
    return parser.parse_args(argv)


if __name__ == "__main__":
    submit(parse_args())
