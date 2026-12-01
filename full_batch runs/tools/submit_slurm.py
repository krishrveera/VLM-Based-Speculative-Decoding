"""Submit exactly one campaign cell and persist intent/job ID before further work.

Run on the Insomnia login node after live resource inspection. No automatic
submission of unported methods and no inference on the login node.
"""
import argparse
import hashlib
import json
import re
import subprocess
import tarfile
import time
from pathlib import Path, PurePosixPath

from artifacts import atomic_json, gpu_lock
from run_cell import SUPPORTED


ACTIVE_DEPENDENCY_STATES = {
    "PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "RESIZING",
    "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "SIGNALING", "STAGE_OUT",
}


def reconcile_afterok(job_ids):
    """Resolve successful old allocations without relying on controller retention.

    Accounting evidence is returned only after every dependency is validated.
    This does not establish that saved benchmark correctness gates passed.
    """
    requested = list(job_ids)
    if (not all(isinstance(job, str) and re.fullmatch(r"[1-9]\d*", job) for job in requested)
            or len(set(requested)) != len(requested)):
        raise ValueError("Dependencies must be unique exact positive job IDs")
    result = {"requested_afterok": requested, "submitted_afterok": [], "satisfied_afterok": [], "accounting": []}
    for job in requested:
        command = ["sacct", "-X", "-nP", "-j", job, "--format=JobID,State%40,ExitCode,End"]
        checked_at = time.time()
        try:
            response = subprocess.run(command, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ValueError(f"Dependency {job}: accounting unavailable; reconcile before submission") from error
        rows = [line.strip().split("|") for line in response.stdout.splitlines() if line.strip()]
        if (response.returncode or len(rows) != 1 or len(rows[0]) != 4 or rows[0][0].strip() != job):
            raise ValueError(f"Dependency {job}: failed, missing, or ambiguous exact accounting")
        _, state, exit_code, end = [value.strip() for value in rows[0]]
        if exit_code != "0:0" or state not in ACTIVE_DEPENDENCY_STATES | {"COMPLETED"}:
            raise ValueError(f"Dependency {job}: cannot satisfy afterok ({state or 'unknown'}, {exit_code or 'unknown exit'})")
        satisfied = state == "COMPLETED"
        result["satisfied_afterok" if satisfied else "submitted_afterok"].append(job)
        result["accounting"].append({"job_id": job, "command": command, "checked_at": checked_at,
            "stdout": response.stdout, "stderr": response.stderr, "returncode": response.returncode,
            "state": state, "exit_code": exit_code, "end": end,
            "disposition": "satisfied" if satisfied else "retain_afterok"})
    return result


def verify_source(campaign, source, info):
    """Bind the submitted snapshot to the recorded git archive and commit."""
    if not re.fullmatch(r"[0-9a-f]{40}", info.get("project_sha", "")):
        raise ValueError("Source manifest needs a verified project SHA")
    recorded = info.get("source_directory")
    if not isinstance(recorded, str) or not recorded:
        raise ValueError("Source manifest needs source_directory")
    recorded = Path(recorded)
    recorded = recorded if recorded.is_absolute() else campaign / recorded
    if recorded.resolve() != source.resolve():
        raise ValueError("--source differs from manifest source_directory")
    archive_name = info.get("source_archive")
    archive_sha = info.get("archive_sha256")
    if not isinstance(archive_name, str) or not archive_name:
        raise ValueError("Source manifest needs source_archive")
    if not isinstance(archive_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", archive_sha):
        raise ValueError("Source manifest needs archive_sha256")
    archive = Path(archive_name)
    archive = archive if archive.is_absolute() else campaign / archive
    actual_sha = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            actual_sha.update(chunk)
    if actual_sha.hexdigest() != archive_sha:
        raise ValueError("Source archive SHA256 differs from manifest")
    benchmark_root = source / "full_batch runs"
    archived_files = set()
    with tarfile.open(archive, "r:gz") as bundle:
        if bundle.pax_headers.get("comment") != info["project_sha"]:
            raise ValueError("Git archive project SHA differs from manifest")
        for member in bundle:
            relative = PurePosixPath(member.name)
            if not relative.parts or relative.parts[0] != "full_batch runs" or member.isdir():
                continue
            if relative.is_absolute() or ".." in relative.parts or not member.isfile():
                raise ValueError("Benchmark archive must contain only regular files")
            path = source.joinpath(*relative.parts)
            if path.is_symlink() or not path.resolve().is_relative_to(benchmark_root.resolve()):
                raise ValueError("Benchmark file escapes its source snapshot")
            payload = bundle.extractfile(member)
            if not path.is_file() or payload is None or path.read_bytes() != payload.read():
                raise ValueError(f"Staged source differs from archive: {relative}")
            archived_files.add(relative.as_posix())
    required = {"full_batch runs/tools/run_cell.py", "full_batch runs/slurm/cell.sbatch"}
    if not required.issubset(archived_files):
        raise ValueError("Source archive is missing benchmark entry points")
    for path in benchmark_root.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".sbatch", ".json", ".txt"}:
            if path.relative_to(source).as_posix() not in archived_files:
                raise ValueError(f"Unarchived benchmark source file: {path}")


def submit(args):
    campaign = args.campaign.resolve()
    source = args.source.resolve()
    manifest = campaign / "manifests" / "source.json"
    if not manifest.exists():
        raise ValueError("Stage a committed source snapshot with manifests/source.json first")
    source_info = json.loads(manifest.read_text())
    verify_source(campaign, source, source_info)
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
        dependencies = reconcile_afterok(args.afterok)
        name = f"specvlm-b{args.batch_size}-{args.method}-{args.stage}"
        command = ["sbatch", "--parsable", f"--job-name={name}", f"--account={args.account}",
                   f"--partition={args.partition}", f"--qos={args.qos}", f"--gres={args.gres}",
                   f"--time={args.wall_time}", f"--cpus-per-task={args.cpus}", f"--mem={args.memory}",
                   f"--output={campaign}/logs/%j.out", f"--error={campaign}/logs/%j.err"]
        if dependencies["submitted_afterok"]:
            command.append("--dependency=afterok:" + ":".join(dependencies["submitted_afterok"]))
        command += [str(source / "full_batch runs" / "slurm" / "cell.sbatch"), str(source),
                    str(args.python), str(args.dataset_root), args.revision, args.method,
                    str(args.batch_size), args.stage, str(campaign)]
        (campaign / "logs").mkdir(parents=True, exist_ok=True)
        attempt = {"cell": cell, "attempt": len(previous) + 1, "command": command,
                   "dependencies": dependencies,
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
