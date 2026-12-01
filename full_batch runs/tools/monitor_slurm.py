"""One short read-only Slurm poll, persisted to the campaign ledger."""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from artifacts import atomic_json, gpu_lock


def monitor(campaign):
    manifests = campaign / "manifests"
    with gpu_lock(campaign / "manifests" / ".submit.lock"):
        paths = {manifests / "slurm_ledger.json", manifests / "pilot_submission_ledger.json"}
        paths.update(manifests.glob("setup_submission*.json"))
        paths.update(manifests.glob("pilot_submission_r*.json"))
        paths.update(manifests.glob("diagnostic_submission*.json"))
        ledgers = [(path, json.loads(path.read_text())) for path in sorted(paths) if path.exists()]
        attempts = [attempt for _, ledger in ledgers for attempt in ledger.get("attempts", [ledger])]
        ids = sorted({a["job_id"] for a in attempts if a.get("job_id")})
        if any(not re.fullmatch(r"\d+(?:_\d+)?", job) for job in ids):
            raise ValueError("Campaign manifest contains a non-Slurm job identifier")
        if not ids:
            print("No submitted campaign jobs")
            return
        result = subprocess.run(["sacct", "-X", "-nP", "-j", ",".join(ids),
                                  "--format=JobID,State,ExitCode,Elapsed,AllocTRES,End,NodeList"],
                                 capture_output=True, text=True, check=True)
        states = {}
        for line in result.stdout.splitlines():
            fields = line.split("|")
            if len(fields) >= 7:
                states[fields[0]] = dict(zip(["job_id", "state", "exit_code", "elapsed", "allocated_resources", "end", "nodes"], fields))
        for attempt in attempts:
            if attempt.get("job_id") in states:
                attempt["accounting"] = states[attempt["job_id"]]
        for path, ledger in ledgers:
            ledger["last_polled_at"] = time.time()
            atomic_json(path, ledger)
        print(result.stdout)
        pending = subprocess.run(["squeue", "-h", "-j", ",".join(ids), "-o", "%i %T %M %R %j"],
                                 capture_output=True, text=True)
        print(pending.stdout)
        print("Job exit alone does not validate output coverage; run analyze.py against raw cohorts.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign", type=Path)
    monitor(p.parse_args().campaign)
