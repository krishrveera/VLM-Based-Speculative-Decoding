"""Submit exactly one campaign cell and persist intent/job ID before further work.

Run on the Insomnia login node after live resource inspection. No automatic
submission of unported methods and no inference on the login node.
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from artifacts import atomic_json, gpu_lock
from run_cell import SUPPORTED


def submit(args):
    campaign = args.campaign.resolve()
    source = args.source.resolve()
    manifest = campaign / "manifests" / "source.json"
    if not manifest.exists():
        raise ValueError("Stage a committed source snapshot with manifests/source.json first")
    source_info = json.loads(manifest.read_text())
    if not re.fullmatch(r"[0-9a-f]{40}", source_info.get("project_sha", "")):
        raise ValueError("Source manifest needs a verified project SHA")
    if args.method not in SUPPORTED:
        raise ValueError(f"{args.method}: no batched adapter; refusing misleading job")
    if not re.fullmatch(r"gpu:[A-Za-z0-9_-]+:1", args.gres):
        raise ValueError("Request one explicitly typed GPU, using the live cluster GRES spelling")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise ValueError("Pin the HF checkpoint revision")
    ledger_path = campaign / "manifests" / "slurm_ledger.json"
    with gpu_lock(campaign / "manifests" / ".submit.lock"):
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"attempts": []}
        cell = {"method": args.method, "batch_size": args.batch_size, "stage": args.stage,
                "gres": args.gres, "revision": args.revision, "project_sha": source_info["project_sha"]}
        previous = [a for a in ledger["attempts"] if a["cell"] == cell]
        for old in previous:
            if old["submission_status"] == "submitting":
                raise ValueError("Ambiguous prior submission; reconcile squeue/sacct before resubmitting")
            if old.get("job_id"):
                state = subprocess.check_output(["sacct", "-X", "-nP", "-j", old["job_id"], "--format=State"], text=True).strip()
                if not state or any(s.split("|")[0].split()[0].rstrip("+") not in {
                    "FAILED", "CANCELLED", "TIMEOUT", "PREEMPTED", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE"
                } for s in state.splitlines()):
                    raise ValueError(f"Prior job {old['job_id']} is active, completed, or unreconciled ({state}); inspect before retry")
        name = f"specvlm-b{args.batch_size}-{args.method}-{args.stage}"
        command = ["sbatch", "--parsable", f"--job-name={name}", f"--account={args.account}",
                   f"--partition={args.partition}", f"--qos={args.qos}", f"--gres={args.gres}",
                   f"--time={args.wall_time}", f"--cpus-per-task={args.cpus}", f"--mem={args.memory}",
                   f"--output={campaign}/logs/%j.out", f"--error={campaign}/logs/%j.err"]
        if args.afterok:
            if not all(re.fullmatch(r"\d+", job) for job in args.afterok):
                raise ValueError("Dependencies must be exact job IDs")
            command.append("--dependency=afterok:" + ":".join(args.afterok))
        command += [str(source / "full_batch runs" / "slurm" / "cell.sbatch"), str(source),
                    str(args.python), str(args.dataset_root), args.revision, args.method,
                    str(args.batch_size), args.stage, str(campaign)]
        (campaign / "logs").mkdir(parents=True, exist_ok=True)
        attempt = {"cell": cell, "attempt": len(previous) + 1, "command": command,
                   "submission_status": "submitting", "submitted_at": time.time()}
        ledger["attempts"].append(attempt)
        atomic_json(ledger_path, ledger)
        result = subprocess.run(command, capture_output=True, text=True)
        attempt.update(stdout=result.stdout, stderr=result.stderr, returncode=result.returncode)
        if result.returncode:
            attempt["submission_status"] = "rejected"
        else:
            job = result.stdout.strip().split(";")[0]
            if not re.fullmatch(r"\d+", job):
                atomic_json(ledger_path, ledger)
                raise RuntimeError("Unrecognized submission result; reconcile before retry")
            attempt.update(submission_status="submitted", job_id=job)
        atomic_json(ledger_path, ledger)
        if result.returncode:
            raise RuntimeError(result.stderr)
        print(json.dumps(attempt, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["campaign", "source", "python", "dataset-root"]:
        p.add_argument("--" + name, type=Path, required=True)
    for name in ["revision", "account", "partition", "qos", "gres", "wall-time", "memory", "method"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--cpus", type=int, required=True)
    p.add_argument("--batch-size", type=int, choices=[1, 2, 4, 8, 16, 32, 64], required=True)
    p.add_argument("--stage", choices=["smoke", "testmini", "full"], required=True)
    p.add_argument("--afterok", nargs="*", default=[])
    submit(p.parse_args())
