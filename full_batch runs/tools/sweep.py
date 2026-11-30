"""Durable sequential sweep driver. Unsupported methods remain explicitly blocked."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from artifacts import atomic_json, gpu_lock
from run_cell import ROOT, OUTPUT_ROOT, SUPPORTED


def run(args):
    config = json.loads((ROOT / "config.json").read_text())
    if args.max_hours <= 0:
        raise ValueError("A positive authorized time limit is required")
    deadline = time.monotonic() + args.max_hours * 3600
    log_dir = OUTPUT_ROOT / "run_logs"
    log_dir.mkdir(exist_ok=True)
    journal = []
    manifest = OUTPUT_ROOT / "sweep_status.json"
    with gpu_lock(OUTPUT_ROOT / ".sweep.lock"):
        for size in config["batch_sizes"]:
            statuses = []
            for method in config["methods"]:
                if method not in SUPPORTED:
                    statuses.append({"method": method, "status": "blocked", "reason": "Substantial batching port required; see upstream_audit.json"})
                    continue
                stages = ["smoke", "testmini", "full"] if size <= 2 else ["smoke", "full"]
                for stage in stages:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        atomic_json(manifest, {"status": "blocked", "reason": "Authorized time limit exhausted", "attempts": journal})
                        return 2
                    label = f"batch_{size}_{method}_{stage}"
                    log = log_dir / f"{label}_{time.time_ns()}.log"
                    command = [sys.executable, str(ROOT / "tools" / "run_cell.py"),
                               "--dataset-root", str(args.dataset_root), "--revision", args.revision,
                               "--method", method, "--batch-size", str(size), "--stage", stage]
                    if args.checkpoint_manifest:
                        command += ["--checkpoint-manifest", str(args.checkpoint_manifest)]
                    if args.upstream_root:
                        command += ["--upstream-root", str(args.upstream_root)]
                    attempt = {"batch_size": size, "method": method, "stage": stage,
                               "status": "running", "started_at": time.time(), "log": str(log.relative_to(OUTPUT_ROOT))}
                    journal.append(attempt)
                    atomic_json(manifest, {"status": "running", "attempts": journal})
                    print(f"Starting {label}", flush=True)
                    with log.open("w", encoding="utf-8") as output:
                        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
                        try:
                            rc = process.wait(timeout=remaining)
                        except subprocess.TimeoutExpired:
                            process.terminate()
                            try:
                                process.wait(timeout=20)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.wait()
                            rc = 124
                        except BaseException:
                            process.terminate()
                            process.wait()
                            raise
                    attempt.update(status="completed" if rc == 0 else "failed", exit_code=rc, finished_at=time.time())
                    # Mark a killed cell interrupted; atomically completed cohorts remain resumable.
                    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
                        if line.startswith("CELL_DIRECTORY="):
                            cell = Path(line.split("=", 1)[1])
                            attempt["cell_directory"] = str(cell.relative_to(OUTPUT_ROOT))
                            if rc == 124:
                                atomic_json(cell / "status.json", {"status": "failed", "category": "time_limit_interruption",
                                            "error": "Driver time limit reached; resume intact cohorts with the same command"})
                    statuses.append(dict(attempt))
                    atomic_json(manifest, {"status": "running", "attempts": journal})
                    if rc != 0:
                        print(f"Failed {label}; preserving evidence and continuing independent cells", flush=True)
                        break
            atomic_json(OUTPUT_ROOT / f"batch_{size}" / "status.json", {"requested_batch_size": size, "cells": statuses})
        failed = any(a["status"] != "completed" for a in journal)
        atomic_json(manifest, {"status": "incomplete", "reason": "Unsupported method ports remain blocked",
                              "supported_cells_failed": failed, "attempts": journal})
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--checkpoint-manifest", type=Path)
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--max-hours", required=True, type=float,
                        help="Authorized wall-clock cap; does not provision or stop cloud instances")
    sys.exit(run(parser.parse_args()))
