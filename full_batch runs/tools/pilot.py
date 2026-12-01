"""Durable sequential smoke/pilot campaign, executed inside one Slurm allocation."""
import argparse
from contextlib import contextmanager, ExitStack
import errno
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from artifacts import RunStore, atomic_json, digest, gpu_lock, summarize
from run_cell import validate_saved_smoke


EVIDENCE_ENVIRONMENT = ("VLM_NUMERICAL_CERTIFICATE", "VLM_NUMERICAL_CERTIFICATE_DIR", "VLM_EVIDENCE_ROOT")


def verified_cell(directory, output_root, method, stage, size, revision, config):
    """Exit zero alone cannot certify a benchmark: recount saved terminal work."""
    directory = Path(directory).resolve()
    if not directory.is_relative_to(output_root.resolve()):
        raise ValueError("Reported cell is outside campaign results")
    plan = json.loads((directory / "plan.json").read_text())
    identity = plan["identity"]
    for key, wanted in (("method", method), ("stage", stage), ("batch_size", size), ("model_revision", revision)):
        if identity.get(key) != wanted:
            raise ValueError(f"Cell identity differs: {key}")
    status = json.loads((directory / "status.json").read_text())
    if status.get("status") != "completed":
        raise ValueError("Cell does not have terminal completed status")
    store = RunStore(directory, identity, plan["cohorts"])
    records = store.completed()
    if len(records) != len(plan["cohorts"]):
        raise ValueError("Cell is missing completed cohorts")
    summary = summarize(records[i] for i in range(len(records)))
    split = "test" if stage == "smoke" and size > 60 else "testmini"
    expected = config["splits"][split]
    if stage == "smoke":
        expected = min(expected, max(6, size))
        validate_saved_smoke(directory, identity, plan["cohorts"])
    if summary["completed_questions"] != expected:
        raise ValueError("Cell question count does not match the requested workload")
    if json.loads((directory / "summary.json").read_text()) != summary:
        raise ValueError("Saved summary differs from terminal cohort accounting")
    if any(status.get(key) != value for key, value in summary.items()):
        raise ValueError("Completed status disagrees with saved accounting")
    return summary


class Pilot:
    def __init__(self, args):
        self.args = args
        self.job = os.environ.get("SLURM_JOB_ID", "")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", self.job):
            raise RuntimeError("Pilot requires a valid SLURM_JOB_ID")
        self.campaign = args.campaign.resolve()
        self.source = args.source.resolve()
        self.root = self.source / "full_batch runs"
        self.output = self.campaign / "results"
        self.manifests = self.campaign / "manifests"
        self.path = self.manifests / f"pilot-ledger-{self.job}.json"
        self.logs = self.campaign / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.config = json.loads((self.root / "config.json").read_text())
        self.mapping = json.loads((self.root / "checkpoint_map.json").read_text())
        if args.batch_size < 1 or not args.methods or len(set(args.methods)) != len(args.methods):
            raise ValueError("Positive batch size and unique requested methods are required")
        if set(args.methods) - set(self.config["methods"]):
            raise ValueError("Unknown requested method")
        target = self.checkpoints().get("target", {})
        if (target.get("status") != "ready" or target.get("repo_id") != self.config["target_model"]
                or not re.fullmatch(r"[0-9a-f]{40}", target.get("revision", ""))):
            raise ValueError("A pinned ready target checkpoint is required before pilot")
        self.revision = target["revision"]
        self.env = dict(os.environ, HF_HOME=str(self.campaign / "assets" / "hf"),
                        VLM_SWEEP_OUTPUT_ROOT=str(self.output), PYTHONUNBUFFERED="1",
                        TOKENIZERS_PARALLELISM="false", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                        MMSPEC_UPSTREAM_ROOT=str(self.campaign / "assets" / "MMSpec"))
        self.env.pop("PYTHONPATH", None)
        self.ledger = (json.loads(self.path.read_text()) if self.path.exists() else
                       {"job_id": self.job, "attempts": [], "created_at": time.time()})
        for item in self.ledger["attempts"]:
            if item["status"] in {"intent", "running"}:
                item.update(status="interrupted", reason="Driver restarted before terminal record")
        self.ledger.update(source=str(self.source), methods=args.methods, batch_size=args.batch_size,
                           target_revision=self.revision, status="running",
                           numerical_evidence_environment={key: self.env.get(key) for key in EVIDENCE_ENVIRONMENT})
        self.child = None
        self.stopping = False
        self.signal_number = None
        self.runtime = None

    def checkpoints(self):
        return json.loads((self.manifests / "checkpoints.json").read_text())

    def save(self):
        self.ledger["updated_at"] = time.time()
        atomic_json(self.path, self.ledger)

    def stop(self, signum, frame=None):
        self.stopping = True
        self.signal_number = signum
        if self.child is not None and self.child.poll() is None:
            self.terminate_child()

    def terminate_child(self, kill=False):
        try:
            if os.name == "posix":
                os.killpg(self.child.pid, signal.SIGKILL if kill else signal.SIGTERM)
            elif kill:
                self.child.kill()
            else:
                self.child.terminate()
        except ProcessLookupError:
            pass

    @contextmanager
    def waiting_lock(self, path):
        """Wait cooperatively for shared work, without losing TERM handling."""
        with ExitStack() as stack:
            while True:
                if self.stopping:
                    raise InterruptedError("Pilot stopped while waiting for a shared lock")
                try:
                    stack.enter_context(gpu_lock(path))
                    break
                except OSError as error:
                    if error.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                    time.sleep(0.25)
            yield

    def operation_lock_path(self, kind, method, stage):
        if kind == "stage_assets":
            # stage_assets performs read-modify-write of one shared manifest.
            return self.manifests / ".pilot-checkpoints.lock"
        if kind == "cell":
            if self.runtime is None:
                raise ValueError("Cell execution requires a current GPU preflight identity")
            # run_cell locks physical GPUs, not result directories. Equal
            # hardware/CPU identities can share a cell directory across devices.
            # Omitting source/dataset here is conservative: it serializes a
            # superset of potential directory collisions without changing any
            # measured source identity or blocking different GPU types.
            key = {"hardware": self.runtime["hardware"], "cpu_threads": self.runtime["cpu_threads"],
                   "method": method, "stage": stage, "batch_size": self.args.batch_size}
            return self.manifests / (".pilot-cell-" + digest(key)[:24] + ".lock")
        return None

    def command(self, kind, method, stage, command):
        if self.stopping:
            return None
        path = self.operation_lock_path(kind, method, stage)
        with ExitStack() as stack:
            if path is not None:
                stack.enter_context(self.waiting_lock(path))
            result = self._command(kind, method, stage, command)
            if kind == "stage_assets" and result is not None:
                # Capture readiness before another pilot can start staging the
                # same checkpoint and temporarily mark it downloading again.
                result["checkpoint"] = self.checkpoints().get(method, {})
                self.save()
            return result

    def _command(self, kind, method, stage, command):
        key = f"{kind}:{method}:{stage}:B{self.args.batch_size}"
        with self.waiting_lock(self.manifests / ".pilot-intents.lock"):
            prior = [item for path in self.manifests.glob("pilot-ledger-*.json")
                     for item in json.loads(path.read_text()).get("attempts", []) if item.get("key") == key]
            attempt = 1 + max((item["attempt"] for item in prior), default=0)
            log = self.logs / f"pilot-{self.job}-{method}-{stage}-{kind}-a{attempt}.log"
            item = {"key": key, "kind": kind, "method": method, "stage": stage,
                    "batch_size": self.args.batch_size, "attempt": attempt, "command": list(map(str, command)),
                    "log": str(log), "status": "intent", "intent_at": time.time(), "exit_code": None,
                    "numerical_evidence_environment": self.ledger["numerical_evidence_environment"],
                    "cell_directory": None}
            self.ledger["attempts"].append(item)
            self.save()  # Durable intent must precede process creation.
        print(f"PILOT_START {method} {stage} {kind} attempt={attempt} log={log}", flush=True)
        terminated_at = None
        try:
            with log.open("w", encoding="utf-8") as output:
                self.child = subprocess.Popen(item["command"], cwd=self.source, env=self.env,
                                              stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                item.update(status="running", pid=self.child.pid, started_at=time.time())
                self.save()
                while True:
                    if self.stopping:
                        if terminated_at is None:
                            terminated_at = time.monotonic()
                            self.terminate_child()
                        elif time.monotonic() - terminated_at >= 20:
                            self.terminate_child(kill=True)
                    try:
                        item["exit_code"] = self.child.wait(timeout=0.5)
                        break
                    except subprocess.TimeoutExpired:
                        self.capture_cell(item, log)
            self.capture_cell(item, log)
            if self.stopping:
                item.update(status="interrupted", signal=self.signal_number)
            elif item["exit_code"] != 0:
                item.update(status="failed", reason="Child command exited nonzero")
            elif kind == "cell":
                if not item["cell_directory"]:
                    raise ValueError("Successful process emitted no CELL_DIRECTORY/results evidence")
                item["summary"] = verified_cell(Path(item["cell_directory"]), self.output, method, stage,
                                                self.args.batch_size, self.revision, self.config)
                item["status"] = "completed"
            else:
                item["status"] = "completed"
        except Exception as error:
            item.update(status="interrupted" if self.stopping else "failed", reason=str(error))
            if self.child is not None and self.child.poll() is None:
                self.terminate_child()
                try:
                    self.child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.terminate_child(kill=True)
                    self.child.wait()
        finally:
            self.child = None
            item["finished_at"] = time.time()
            self.save()
        print(f"PILOT_END {method} {stage} {item['status']} rc={item['exit_code']}", flush=True)
        return item

    def capture_cell(self, item, log):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("CELL_DIRECTORY="):
                value = line.partition("=")[2]
                if item["cell_directory"] and item["cell_directory"] != value:
                    raise ValueError("Child reported more than one cell directory")
                if item["cell_directory"] != value:
                    item["cell_directory"] = value
                    self.save()

    def cell(self, method, stage):
        return self.command("cell", method, stage, [self.args.python, "-u", self.root / "tools" / "run_cell.py",
            "--dataset-root", self.args.dataset_root, "--revision", self.revision, "--method", method,
            "--batch-size", str(self.args.batch_size), "--stage", stage,
            "--checkpoint-manifest", self.manifests / "checkpoints.json",
            "--upstream-root", self.campaign / "assets" / "MMSpec"])

    def run_methods(self, passed, completed):
        methods = sorted(self.args.methods, key=lambda method: method != "greedy")
        for method in methods:
            if self.stopping:
                break
            if self.mapping.get(method):
                assets = self.command("stage_assets", method, "staging", [self.args.python,
                    self.root / "tools" / "stage_assets.py", self.campaign, "--methods", method])
                ready = (assets or {}).get("checkpoint", {})
                if (assets is None or assets["status"] != "completed" or ready.get("status") != "ready"
                        or ready.get("repo_id") != self.mapping[method]
                        or not re.fullmatch(r"[0-9a-f]{40}", ready.get("revision", ""))):
                    if assets and assets["status"] == "completed":
                        assets.update(status="failed", reason="Staging returned without a pinned ready checkpoint")
                        self.save()
                    continue
            result = self.cell(method, "smoke")
            if result and result["status"] == "completed":
                passed.append(method)
        for method in passed:
            if self.stopping:
                break
            result = self.cell(method, "testmini")
            if result and result["status"] == "completed":
                completed.append(method)

    def run(self):
        self.save()
        old = {sig: signal.signal(sig, self.stop) for sig in (signal.SIGTERM, signal.SIGINT)}
        passed = []
        completed = []
        try:
            tests = self.command("tests", "all", "preflight", [self.args.python, "-m", "pytest",
                self.root / "tests", "-q", f"--junitxml={self.manifests / ('pilot-tests-' + self.job + '.xml')}"])
            if tests is None or tests["status"] != "completed":
                self.ledger["reason"] = "Allocated upstream/engine tests did not pass"
                return 143 if self.stopping else 1
            preflight = self.command("gpu_preflight", "all", "preflight", [self.args.python,
                self.root / "tools" / "preflight_gpu.py", self.campaign, self.source])
            evidence = self.manifests / f"setup-preflight-{self.job}.json"
            proof = json.loads(evidence.read_text()) if evidence.exists() else {}
            if (preflight is None or preflight["status"] != "completed" or not evidence.exists()
                    or proof.get("passed") is not True or proof.get("slurm_job_id") != self.job
                    or proof.get("target_revision") != self.revision
                    or proof.get("checked_at", 0) < preflight.get("started_at", float("inf"))):
                self.ledger["reason"] = "Allocated GPU/processor preflight did not pass"
                return 143 if self.stopping else 1
            runtime = proof.get("environment", {})
            uuid = runtime.get("selected_gpu_uuid", "")
            if (not re.fullmatch(r"GPU-[A-Za-z0-9-]+", uuid)
                    or not isinstance(runtime.get("hardware"), dict) or not runtime["hardware"]
                    or not isinstance(runtime.get("cpu_threads"), dict) or not runtime["cpu_threads"]):
                self.ledger["reason"] = "GPU preflight lacks the physical and logical lock identity"
                return 1
            self.runtime = runtime
            physical_lock = self.manifests / (".pilot-gpu-" + uuid + ".lock")
            self.ledger["execution_lock"] = {"gpu_uuid": uuid, "path": str(physical_lock),
                                             "hardware": runtime["hardware"], "cpu_threads": runtime["cpu_threads"]}
            self.save()
            # The short preflight child has exited. Avoid querying CUDA in this
            # parent, which could create a persistent context detected as an
            # unrelated compute process by the measured child.
            with self.waiting_lock(physical_lock):
                self.run_methods(passed, completed)
            return 143 if self.stopping else (0 if set(completed) == set(self.args.methods) else 1)
        except InterruptedError:
            if not self.stopping:
                raise
            return 143
        finally:
            self.ledger.update(status=("interrupted" if self.stopping else
                "completed" if set(completed) == set(self.args.methods) else "incomplete"),
                smoke_passed=passed, testmini_completed=completed, signal=self.signal_number)
            self.save()
            for sig, handler in old.items():
                signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--methods", nargs="+", default=["greedy", "vispec", "eagle"])
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.dataset_root is None:
        args.dataset_root = args.campaign / "assets" / "MMSpec" / "dataset" / "MMSpec"
    job = os.environ.get("SLURM_JOB_ID", "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", job):
        raise RuntimeError("Pilot requires a valid SLURM_JOB_ID")
    # Per-job ownership protects its ledger; GPU and cell ownership is acquired
    # after the current preflight, allowing independent hardware concurrently.
    with gpu_lock(args.campaign / "manifests" / (".pilot-job-" + job + ".lock")):
        return Pilot(args).run()


if __name__ == "__main__":
    sys.exit(main())
