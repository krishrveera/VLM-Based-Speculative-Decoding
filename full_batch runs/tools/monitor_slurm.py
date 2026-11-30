"""One short read-only Slurm poll, persisted to the campaign ledger."""
import argparse
import json
import subprocess
import time
from pathlib import Path

from artifacts import atomic_json, gpu_lock


def monitor(campaign):
    path = campaign / "manifests" / "slurm_ledger.json"
    with gpu_lock(campaign / "manifests" / ".submit.lock"):
        ledger = json.loads(path.read_text())
        ids = sorted({a["job_id"] for a in ledger["attempts"] if a.get("job_id")})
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
        for attempt in ledger["attempts"]:
            if attempt.get("job_id") in states:
                attempt["accounting"] = states[attempt["job_id"]]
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
