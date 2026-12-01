"""Submit one reproducible Insomnia pilot with an intent-first Slurm ledger.

Run this short submission command on the login node after inspecting live
resources. Setup, imports and inference remain inside pilot.sbatch's allocation.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

from submit_slurm import SUPPORTED, atomic_json, gpu_lock, verify_source


RETRYABLE = {"FAILED", "CANCELLED", "TIMEOUT", "PREEMPTED", "NODE_FAIL",
             "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE"}


def _pilot_key(project_sha, methods, batch_size, resources=None):
    # GPU type and CPU count affect the evaluator identity. Requested host RAM
    # and scheduler policy do not, so changing them cannot duplicate a pilot.
    key = {"project_sha": project_sha, "methods": sorted(methods), "batch_size": batch_size}
    if resources is not None:
        key["resources"] = _execution_resources(resources)
    return key


def _execution_resources(resources):
    if not isinstance(resources, dict) or not all(key in resources for key in ("gres", "cpus")):
        raise ValueError("Resource identity requires known GPU type and CPU count")
    return {key: resources[key] for key in ("gres", "cpus")}


def _resources(gres, cpus, memory=None):
    if not isinstance(gres, str) or not re.fullmatch(r"gpu:[A-Za-z0-9_-]+:1", gres):
        raise ValueError("Resource identity requires exactly one explicitly typed GPU")
    if not str(cpus).isdigit() or int(cpus) < 1:
        raise ValueError("Resource identity requires a positive CPU count")
    if memory is None:
        return {"gres": gres.lower(), "cpus": int(cpus), "memory_mib": None}
    match = re.fullmatch(r"(\d+)([KMGT]?)", str(memory).strip().upper())
    if not match:
        raise ValueError("Resource identity requires explicit --mem in integer K/M/G/T units")
    amount, unit = match.groups()
    # Slurm's default unit is MiB and smaller requests are rounded up to MiB.
    # Zero retains its distinct meaning of all node memory.
    memory_bytes = int(amount) * {"K": 1024, "": 1024**2, "M": 1024**2, "G": 1024**3, "T": 1024**4}[unit]
    return {"gres": gres.lower(), "cpus": int(cpus), "memory_mib": (memory_bytes + 1024**2 - 1) // 1024**2}


def _command_resources(command):
    """Recover legacy resource requests from exact argv, never shell text."""
    if (not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command)
            or Path(command[0]).name != "sbatch"):
        raise ValueError("Legacy resources require a saved sbatch argument vector")
    script = next((index for index, arg in enumerate(command[1:], 1) if arg.endswith(".sbatch")), None)
    if script is None:
        raise ValueError("Legacy sbatch script boundary is unresolved")
    flags = command[1:script]
    values = {"gres": [], "cpus-per-task": [], "mem": []}
    for index, arg in enumerate(flags):
        for flag in values:
            if arg.startswith("--" + flag + "="):
                values[flag].append(arg.partition("=")[2])
            elif arg == "--" + flag:
                values[flag].append(flags[index + 1] if index + 1 < len(flags) else "")
        if arg == "-c":
            values["cpus-per-task"].append(flags[index + 1] if index + 1 < len(flags) else "")
        elif re.fullmatch(r"-c\d+", arg):
            values["cpus-per-task"].append(arg[2:])
    if any(len(values[key]) != 1 for key in ("gres", "cpus-per-task")) or len(values["mem"]) > 1:
        raise ValueError("Legacy resources require unambiguous --gres and --cpus-per-task/-c flags")
    return _resources(values["gres"][0], values["cpus-per-task"][0], values["mem"][0] if values["mem"] else None)


def _normalize_resources(ledger, current, ledger_path):
    """Migrate old keys without guessing whether an unknown resource set matches."""
    changed, blocked = False, []
    current_base = {key: current[key] for key in ("project_sha", "methods", "batch_size")}
    for attempt in ledger["attempts"]:
        old = attempt.get("pilot", {})
        if not all(key in old for key in ("project_sha", "methods", "batch_size")):
            raise ValueError("Prior pilot identity is incomplete; reconcile the ledger")
        base = _pilot_key(old["project_sha"], old["methods"], old["batch_size"])
        try:
            requested = _command_resources(attempt.get("command"))
            resources = _execution_resources(requested)
            if "resources" in old and _execution_resources(old["resources"]) != resources:
                raise ValueError("Saved pilot resource key disagrees with its sbatch command")
            if old.get("resources") != resources:
                history_key = "pilot_key_before_resources" if "resources" not in old else "pilot_key_before_memory_exclusion"
                attempt.setdefault(history_key, dict(old))
                attempt["pilot"] = {**base, "resources": resources}
                changed = True
            if "requested_resources" not in attempt:
                attempt["requested_resources"] = requested
                changed = True
            if attempt.pop("resource_identity_error", None) is not None:
                changed = True
        except ValueError as error:
            if attempt.get("resource_identity_error") != str(error):
                attempt["resource_identity_error"] = str(error)
                changed = True
            if base == current_base:
                blocked.append(str(attempt.get("job_id") or attempt.get("imported_from") or "unknown job"))
    if changed:
        atomic_json(ledger_path, ledger)
    if blocked:
        raise ValueError("Unresolved legacy pilot resources; reconcile before retry: " + ", ".join(blocked))


def _import_manual(ledger, manifests, ledger_path):
    """Retain earlier manual submission evidence without assuming job outcome."""
    changed = False
    for path in sorted(manifests.glob("pilot_submission_*.json")):
        if path == ledger_path:
            continue
        old = json.loads(path.read_text())
        if (old.get("kind") != "pilot" or not re.fullmatch(r"[0-9a-f]{40}", old.get("project_sha", ""))
                or not isinstance(old.get("methods"), list) or not old["methods"]
                or not all(isinstance(method, str) for method in old["methods"])
                or type(old.get("batch_size")) is not int):
            raise ValueError(f"Unrecognized manual pilot record; reconcile {path}")
        job = str(old.get("job_id", ""))
        if job and not re.fullmatch(r"\d+", job):
            raise ValueError(f"Invalid manual pilot job ID in {path}")
        if any(a.get("imported_from") == path.name and a.get("job_id", "") == job
               for a in ledger["attempts"]):
            continue
        state = old.get("status")
        status = ("submitting" if state in {"intent", "submitting"} else
                  "ambiguous" if state == "ambiguous" else
                  "submitted" if job else "rejected" if state == "rejected" else "ambiguous")
        item = {"pilot": _pilot_key(old["project_sha"], old["methods"], old["batch_size"]),
                "attempt": old.get("attempt", 1), "submission_status": status,
                "imported_from": path.name, "imported_at": time.time(), "manual_record": old,
                "command": old.get("command"), "submitted_at": old.get("submitted_at"),
                "stdout": old.get("stdout", ""), "stderr": old.get("stderr", ""),
                "returncode": old.get("returncode")}
        if job:
            item["job_id"] = job
        ledger["attempts"].append(item)
        changed = True
    return changed


def _reconcile(attempt, ledger, ledger_path):
    if attempt.get("submission_status") in {"submitting", "ambiguous"}:
        raise ValueError("Ambiguous prior pilot submission; reconcile squeue/sacct before retry")
    job = attempt.get("job_id")
    if not job:
        if attempt.get("submission_status") == "rejected":
            return
        raise ValueError("Prior pilot has no reliable job ID; reconcile before retry")
    command = ["sacct", "-X", "-nP", "-j", job, "--format=JobID,State%40,ExitCode,End"]
    if attempt.get("cluster"):
        command.append("--clusters=" + attempt["cluster"])
    try:
        result = subprocess.run(command, capture_output=True, text=True)
    except OSError as error:
        attempt["accounting"] = {"command": command, "checked_at": time.time(), "error": str(error)}
        atomic_json(ledger_path, ledger)
        raise ValueError(f"Could not reconcile prior pilot {job}") from error
    attempt["accounting"] = {"command": command, "checked_at": time.time(),
                             "stdout": result.stdout, "stderr": result.stderr,
                             "returncode": result.returncode}
    rows = [line.split("|") for line in result.stdout.splitlines() if line.strip()]
    exact = [row for row in rows if len(row) >= 4 and row[0].strip() == job]
    state = exact[0][1].strip() if len(exact) == 1 else ""
    normalized = state.split()[0].rstrip("+") if state else ""
    attempt["accounting"]["state"] = state or None
    if len(exact) == 1:
        attempt["accounting"].update(exit_code=exact[0][2].strip(), end=exact[0][3].strip())
    atomic_json(ledger_path, ledger)
    if result.returncode or normalized not in RETRYABLE:
        raise ValueError(f"Prior pilot {job} is active, completed, or unreconciled ({state or 'no exact accounting'}); inspect before retry")


def submit(args):
    campaign, source = args.campaign.resolve(), args.source.resolve()
    manifests = campaign / "manifests"
    source_info = json.loads((manifests / "source.json").read_text())
    verify_source(campaign, source, source_info)
    root = source / "full_batch runs"
    script = root / "slurm" / "pilot.sbatch"
    if not script.is_file() or not (root / "tools" / "pilot.py").is_file():
        raise ValueError("Verified source snapshot is missing pilot entry points")
    config = json.loads((root / "config.json").read_text())
    mapping = json.loads((root / "checkpoint_map.json").read_text())
    methods = list(args.methods)
    if (not methods or len(set(methods)) != len(methods) or set(methods) - SUPPORTED
            or set(methods) - set(config["methods"])):
        raise ValueError("Pilot requires unique supported methods from the staged configuration")
    if args.batch_size not in config["batch_sizes"] or args.cpus < 1:
        raise ValueError("Pilot requires a configured batch size and positive CPU count")
    if not re.fullmatch(r"gpu:[A-Za-z0-9_-]+:1", args.gres):
        raise ValueError("Request exactly one explicitly typed GPU using live GRES spelling")
    target = json.loads((manifests / "checkpoints.json").read_text()).get("target", {})
    if (target.get("status") != "ready" or target.get("repo_id") != config["target_model"]
            or target.get("repo_id") != mapping["target"]
            or not re.fullmatch(r"[0-9a-f]{40}", target.get("revision", ""))):
        raise ValueError("Pilot requires the mapped target checkpoint ready at a pinned revision")
    requested_resources = _resources(args.gres, args.cpus, args.memory)
    pilot = _pilot_key(source_info["project_sha"], methods, args.batch_size, requested_resources)
    ledger_path = manifests / "pilot_submission_ledger.json"
    with gpu_lock(manifests / ".submit.lock"):
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"schema_version": 1, "attempts": []}
        if ledger.get("schema_version") != 1 or not isinstance(ledger.get("attempts"), list):
            raise ValueError("Unknown pilot submission ledger schema; reconcile before submission")
        if _import_manual(ledger, manifests, ledger_path):
            atomic_json(ledger_path, ledger)
        _normalize_resources(ledger, pilot, ledger_path)
        previous = [a for a in ledger["attempts"] if a.get("pilot") == pilot]
        for old in previous:
            _reconcile(old, ledger, ledger_path)
        command = ["sbatch", "--parsable", f"--job-name=specvlm-pilot-b{args.batch_size}",
                   f"--account={args.account}", f"--partition={args.partition}", f"--qos={args.qos}",
                   f"--gres={args.gres}", f"--cpus-per-task={args.cpus}", f"--mem={args.memory}",
                   f"--time={args.wall_time}", f"--output={campaign}/logs/%j.out", f"--error={campaign}/logs/%j.err",
                   str(script), str(campaign), str(source), "--batch-size", str(args.batch_size),
                   "--methods", *methods]
        (campaign / "logs").mkdir(parents=True, exist_ok=True)
        attempt = {"pilot": pilot, "attempt": len(previous) + 1, "requested_methods": methods,
                   "requested_resources": requested_resources,
                   "source_directory": str(source), "source_archive": source_info["source_archive"],
                   "archive_sha256": source_info["archive_sha256"],
                   "target": {key: target[key] for key in ["repo_id", "revision"]},
                   "command": command, "output_directory": str(campaign / "results"),
                   "submission_status": "submitting", "submitted_at": time.time()}
        ledger["attempts"].append(attempt)
        atomic_json(ledger_path, ledger)
        try:
            result = subprocess.run(command, capture_output=True, text=True)
        except OSError as error:
            attempt.update(submission_status="ambiguous", submission_error=str(error))
            atomic_json(ledger_path, ledger)
            raise RuntimeError("Pilot submission did not return a reliable result; reconcile before retry") from error
        attempt.update(stdout=result.stdout, stderr=result.stderr, returncode=result.returncode)
        if result.returncode:
            attempt["submission_status"] = "rejected"
            atomic_json(ledger_path, ledger)
            raise RuntimeError(result.stderr)
        match = re.fullmatch(r"(\d+)(?:;([A-Za-z0-9_.-]+))?", result.stdout.strip())
        if not match:
            attempt["submission_status"] = "ambiguous"
            atomic_json(ledger_path, ledger)
            raise RuntimeError("Unrecognized pilot submission result; reconcile before retry")
        job, cluster = match.groups()
        attempt.update(submission_status="submitted", job_id=job,
                       pilot_ledger=str(manifests / f"pilot-ledger-{job}.json"),
                       stdout_path=str(campaign / "logs" / f"{job}.out"),
                       stderr_path=str(campaign / "logs" / f"{job}.err"))
        if cluster:
            attempt["cluster"] = cluster
        atomic_json(ledger_path, ledger)
        print(json.dumps(attempt, indent=2))
        return attempt


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["campaign", "source"]:
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ["account", "partition", "qos", "gres", "memory", "wall-time"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--cpus", type=int, required=True)
    parser.add_argument("--batch-size", type=int, choices=[1, 2, 4, 8, 16, 32, 64], default=2)
    parser.add_argument("--methods", nargs="+", default=["greedy", "vispec", "eagle"])
    return parser.parse_args(argv)


if __name__ == "__main__":
    submit(parse_args())
