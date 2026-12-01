"""Poll campaign-owned Slurm jobs into a new immutable accounting snapshot.

Submission manifests, source manifests and ledgers are evidence inputs and are
never rewritten. Scheduler completion does not validate inference outputs.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import uuid

LEDGERS = {"slurm_ledger.json", "pilot_submission_ledger.json", "full_capacity_ledger.json",
           "lookahead_replay_ledger.json", "diagnostic_ledger.json", "setup_submission_ledger.json"}
SUBMISSIONS = ("setup_submission*.json", "pilot_submission*.json", "diagnostic_submission*.json",
               "full_capacity_submission*.json", "full_capacity_ledger*.json", "capacity_submission*.json",
               "lookahead_replay_submission*.json", "lookahead_submission*.json",
               "cpu_lookahead_submission*.json", "pilot-ledger-*.json")
ACCOUNTING_FIELDS = ("job_id", "state", "exit_code", "elapsed", "allocated_resources", "end", "nodes")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def campaign_inputs(manifests):
    """Read exact input bytes once; do not recursively discover unrelated IDs."""
    paths = {manifests / name for name in LEDGERS}
    for pattern in SUBMISSIONS:
        paths.update(manifests.glob(pattern))
    inputs, membership = [], {}
    for path in sorted(path for path in paths if path.exists()):
        if not path.is_file() or path.is_symlink() or path.resolve().parent != manifests.resolve():
            raise ValueError("Submission input must be a regular file inside campaign manifests")
        raw = path.read_bytes()
        value = json.loads(raw)
        if isinstance(value, list):
            attempts = list(enumerate(value))
        elif isinstance(value, dict):
            attempts = [("root", value)]
            if "attempts" in value:
                if not isinstance(value["attempts"], list):
                    raise ValueError("Campaign attempts must be a list")
                attempts.extend(enumerate(value["attempts"]))
        else:
            raise ValueError("Campaign submission input must be an object or attempt list")
        inputs.append({"path": "manifests/" + path.name, "sha256": hashlib.sha256(raw).hexdigest(),
                       "bytes": len(raw)})
        for index, attempt in attempts:
            if not isinstance(attempt, dict):
                raise ValueError("Campaign attempt must be an object")
            job = attempt.get("job_id")
            if job is None:
                continue
            if not isinstance(job, str) or re.fullmatch(r"[1-9][0-9]*", job) is None:
                raise ValueError("Campaign manifest contains a nonnumeric Slurm job identifier")
            membership.setdefault(job, []).append({"path": "manifests/" + path.name, "attempt": index})
    return inputs, membership


def poll(command):
    result = {"command": command, "started_at_utc": utc_now()}
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
        result.update(returncode=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)
    except (OSError, subprocess.TimeoutExpired) as error:
        def text(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else value or ""
        result.update(returncode=None, stdout=text(getattr(error, "stdout", "")),
                      stderr=text(getattr(error, "stderr", "")),
                      error={"type": type(error).__name__, "message": str(error)})
    result["finished_at_utc"] = utc_now()
    return result


def parse_rows(result, ids, fields):
    """Never derive states from a failed command or accept unrequested rows."""
    rows, errors, unexpected, duplicates = {}, [], [], set()
    if result["returncode"] != 0:
        return rows, errors, unexpected
    for line in result["stdout"].splitlines():
        if not line.strip():
            continue
        values = line.strip().split("|")
        if len(values) == len(fields) + 1 and values[-1] == "":
            values.pop()
        if len(values) != len(fields):
            errors.append({"line": line, "reason": "Unexpected field count"})
            continue
        job = values[0]
        if job not in ids:
            unexpected.append(job)
            continue
        if job in rows or job in duplicates:
            duplicates.add(job)
            rows.pop(job, None)
            errors.append({"job_id": job, "reason": "Duplicate accounting row"})
            continue
        rows[job] = dict(zip(fields, values))
    return rows, errors, sorted(set(unexpected))


def monitor(campaign):
    campaign = Path(campaign).resolve()
    manifests = campaign / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    inputs, membership = campaign_inputs(manifests)
    ids = sorted(membership, key=int)
    snapshot = {"schema_version": 1, "kind": "campaign_slurm_accounting_snapshot",
                "started_at_utc": utc_now(), "campaign": str(campaign),
                "monitor_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "inputs": inputs, "job_ids": ids, "membership": membership, "polls": {},
                "accounting": {}, "queue": {}, "status": "no_jobs",
                "scope": "Scheduler observations only; raw output and correctness validation remain mandatory."}
    if ids:
        joined = ",".join(ids)
        snapshot["polls"] = {
            "sacct": poll(["sacct", "-X", "-nP", "-j", joined,
                           "--format=JobID,State%40,ExitCode,Elapsed,AllocTRES,End,NodeList"]),
            "squeue": poll(["squeue", "-h", "-j", joined, "-o", "%i|%T|%M|%R|%j"]),
        }
        for name, key, fields in (("sacct", "accounting", ACCOUNTING_FIELDS),
                                  ("squeue", "queue", ("job_id", "state", "elapsed", "reason", "name"))):
            rows, errors, unexpected = parse_rows(snapshot["polls"][name], ids, fields)
            snapshot[key] = rows
            snapshot["polls"][name].update(parse_errors=errors, unexpected_job_ids=unexpected)
        snapshot["missing_accounting_job_ids"] = [job for job in ids if job not in snapshot["accounting"]]
        snapshot["status"] = "completed" if all(
            result["returncode"] == 0 and not result["parse_errors"] and not result["unexpected_job_ids"]
            for result in snapshot["polls"].values()) and not snapshot["missing_accounting_job_ids"] else "incomplete"
    else:
        print("No submitted campaign jobs")
    snapshot["finished_at_utc"] = utc_now()
    name = "slurm-accounting-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = manifests / (name + "-" + uuid.uuid4().hex + ".json")
    # Exclusive creation: even a collision cannot replace historical evidence.
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(snapshot, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps({"snapshot": str(output), "status": snapshot["status"], "campaign_jobs": len(ids)}))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    output = monitor(parser.parse_args(argv).campaign)
    return 0 if json.loads(output.read_text())["status"] in {"completed", "no_jobs"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
