"""Durable orchestration tests without Slurm, downloads, or GPU subprocesses."""
import json
from pathlib import Path
import signal
import time
from types import SimpleNamespace

import pytest

from artifacts import RunStore, atomic_json, digest, summarize
from pilot import Pilot, verified_cell


@pytest.fixture
def campaign(tmp_path_factory, monkeypatch):
    # Keep paths below Windows' legacy path limit in the desktop sandbox.
    tmp_path = tmp_path_factory.mktemp("p")
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    source = tmp_path / "source"
    root = source / "full_batch runs"
    atomic_json(root / "config.json", {"target_model": "target/repo", "methods": ["greedy", "vispec", "eagle"],
                                      "splits": {"testmini": 4, "test": 8}})
    atomic_json(root / "checkpoint_map.json", {"target": "target/repo", "vispec": "draft/vispec", "eagle": "draft/eagle"})
    atomic_json(tmp_path / "manifests/checkpoints.json", {
        "target": {"status": "ready", "repo_id": "target/repo", "revision": "a" * 40}})
    args = SimpleNamespace(campaign=tmp_path, source=source, python=Path("python"),
                           dataset_root=tmp_path / "data", batch_size=2,
                           methods=["greedy", "vispec", "eagle"])
    return Pilot(args)


def result_cell(pilot, method, stage):
    directory = pilot.output / "batch_2" / "configuration" / stage / method
    identity = {"method": method, "stage": stage, "batch_size": 2, "model_revision": pilot.revision}
    store = RunStore(directory, identity, [["q0", "q1"], ["q2", "q3"]])
    records = []
    for index, ids in enumerate(store.cohorts):
        record = {"identity_hash": digest(identity), "elapsed_s": 1.0,
                  "active_requests_per_decode_forward": {"2": 1},
                  "questions": [{"question_id": q, "expected_turns": 1, "turns": [{
                      "request_id": q, "turn_index": 0,
                      "new_tokens": 1, "token_ids": [7], "finish_reason": "length",
                      "accepted_draft_tokens": None, "verification_rounds": None}]} for q in ids]}
        store.save(index, record)
        records.append(record)
    summary = summarize(records)
    atomic_json(directory / "summary.json", summary)
    atomic_json(directory / "validation.json", {"passed": True, "shared_decode_forward": True,
                                               "shared_speculative_forward": True})
    store.status("completed", **summary)
    return directory


def fake_children(pilot, monkeypatch, *, fail=(), no_results=(), interrupt=None):
    commands = []
    class Child:
        def __init__(self, command, **kwargs):
            ledger = json.loads(pilot.path.read_text())
            self.item = ledger["attempts"][-1]
            assert self.item["status"] == "intent" and self.item["command"] == command
            assert kwargs["env"]["MMSPEC_UPSTREAM_ROOT"].endswith("MMSpec")
            assert "PYTHONPATH" not in kwargs["env"]
            self.pid, self.returncode = 42, None
            key = (self.item["kind"], self.item["method"], self.item["stage"])
            commands.append(key)
            self.key = key
            self.rc = 1 if key in fail else 0
            if key[0] == "stage_assets" and not self.rc:
                manifest = pilot.checkpoints()
                manifest[key[1]] = {"status": "ready", "revision": "b" * 40, "repo_id": pilot.mapping[key[1]]}
                atomic_json(pilot.manifests / "checkpoints.json", manifest)
            if key[0] == "cell" and not self.rc and key not in no_results and key != interrupt:
                kwargs["stdout"].write(f"CELL_DIRECTORY={result_cell(pilot, key[1], key[2])}\n")
                kwargs["stdout"].flush()

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            if self.key[0] == "gpu_preflight" and not self.rc and self.key not in no_results:
                atomic_json(pilot.manifests / f"setup-preflight-{pilot.job}.json", {
                    "passed": True, "checked_at": time.time(), "slurm_job_id": pilot.job,
                    "target_revision": pilot.revision,
                    "environment": {"selected_gpu_uuid": "GPU-test-123", "hardware": {"name": "A6000"},
                                    "cpu_threads": {"torch_intraop": 4, "torch_interop": 1}}})
            if self.key == interrupt and not pilot.stopping:
                pilot.stop(signal.SIGTERM)
            self.returncode = -15 if pilot.stopping else self.rc
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9
    monkeypatch.setattr("pilot.subprocess.Popen", Child)
    # Tests exercise orchestration without sending real signals to fake PID42.
    monkeypatch.setattr(pilot, "terminate_child", lambda kill=False: pilot.child.kill() if kill else pilot.child.terminate())
    return commands


def test_greedy_precedes_downloads_and_failed_method_does_not_block_others(campaign, monkeypatch):
    commands = fake_children(campaign, monkeypatch, fail=[("cell", "vispec", "smoke")])
    assert campaign.run() == 1
    assert commands[:3] == [("tests", "all", "preflight"), ("gpu_preflight", "all", "preflight"),
                            ("cell", "greedy", "smoke")]
    assert ("cell", "vispec", "testmini") not in commands
    assert ("cell", "greedy", "testmini") in commands and ("cell", "eagle", "testmini") in commands
    saved = json.loads(campaign.path.read_text())
    assert saved["testmini_completed"] == ["greedy", "eagle"]
    assert saved["status"] == "incomplete"
    assert all(item["command"] and item["log"] and item["attempt"] == 1 for item in saved["attempts"])


def test_zero_exit_without_results_is_not_completed(campaign, monkeypatch):
    commands = fake_children(campaign, monkeypatch, no_results=[("cell", "greedy", "smoke")])
    assert campaign.run() == 1
    assert ("cell", "greedy", "testmini") not in commands
    failed = next(item for item in campaign.ledger["attempts"] if item["method"] == "greedy")
    assert failed["status"] == "failed" and failed["exit_code"] == 0
    assert "no CELL_DIRECTORY" in failed["reason"]


def test_term_preserves_interrupted_ledger_and_starts_no_more_work(campaign, monkeypatch):
    commands = fake_children(campaign, monkeypatch, interrupt=("cell", "greedy", "smoke"))
    assert campaign.run() == 143
    assert len(commands) == 3
    saved = json.loads(campaign.path.read_text())
    assert saved["status"] == "interrupted"
    assert saved["attempts"][-1]["status"] == "interrupted"
    assert saved["attempts"][-1]["exit_code"] == -15


def test_failing_allocated_tests_prevent_preflight_and_gpu_work(campaign, monkeypatch):
    commands = fake_children(campaign, monkeypatch, fail=[("tests", "all", "preflight")])
    assert campaign.run() == 1
    assert commands == [("tests", "all", "preflight")]


def test_missing_cohort_rejects_completed_status(campaign):
    directory = result_cell(campaign, "greedy", "smoke")
    (directory / "cohort_0001.json").unlink()
    with pytest.raises(ValueError, match="missing completed cohorts"):
        verified_cell(directory, campaign.output, "greedy", "smoke", 2, campaign.revision, campaign.config)


def test_restart_recovers_intent_and_increments_attempt(campaign, monkeypatch):
    campaign.save()
    campaign.ledger["attempts"].append({"key": "tests:all:preflight:B2", "attempt": 1, "status": "running"})
    campaign.save()
    restarted = Pilot(campaign.args)
    commands = fake_children(restarted, monkeypatch, fail=[("tests", "all", "preflight")])
    assert restarted.run() == 1
    assert restarted.ledger["attempts"][0]["status"] == "interrupted"
    assert restarted.ledger["attempts"][1]["attempt"] == 2


def test_requires_slurm_and_ready_target(campaign, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID")
    with pytest.raises(RuntimeError, match="SLURM_JOB_ID"):
        Pilot(campaign.args)


def test_all_requested_pilots_are_required_for_completed(campaign, monkeypatch):
    fake_children(campaign, monkeypatch)
    assert campaign.run() == 0
    assert campaign.ledger["status"] == "completed"
    assert campaign.ledger["testmini_completed"] == campaign.args.methods


def test_zero_preflight_exit_without_new_proof_blocks_inference(campaign, monkeypatch):
    atomic_json(campaign.manifests / f"setup-preflight-{campaign.job}.json", {
        "passed": True, "checked_at": 1, "slurm_job_id": campaign.job, "target_revision": campaign.revision})
    calls = fake_children(campaign, monkeypatch, no_results=[("gpu_preflight", "all", "preflight")])
    assert campaign.run() == 1
    assert len(calls) == 2 and campaign.ledger["status"] == "incomplete"


def numerical_result_cell(root):
    """Fabricated content-bound evidence for consumer tests, never GPU evidence."""
    from test_runner_numerical import numerical_cell
    from run_cell import resume_saved_smoke
    original_store, original, certificate = numerical_cell(root / "evidence")
    directory = root / "results" / "batch_2" / "configuration" / "smoke" / "vispec"
    store = RunStore(directory, original_store.identity, original_store.cohorts)
    for path in [*original_store.directory.glob("cohort_*.json"), original_store.directory / "original_validation.json"]:
        (directory / path.name).write_bytes(path.read_bytes())
    assert resume_saved_smoke(store, "configuration", certificate, root / "evidence")
    return store, original, certificate


def test_pilot_revalidates_numerical_evidence_and_preserves_differences(tmp_path):
    store, original, _ = numerical_result_cell(tmp_path)
    identity = store.identity
    summary = verified_cell(store.directory, tmp_path / "results", "vispec", "smoke", 2,
                            identity["model_revision"], identity["config"])
    assert summary["completed_questions"] == 6 and summary["completed_turns"] == 9
    path = store.directory / "validation.json"
    validation = json.loads(path.read_text())
    assert validation["token_differences"] == original["token_differences"]
    assert validation["numerical_evidence_passed"] and not validation["bitwise_equivalent"]
    validation["numerical_evidence_binding"]["paths_sha256"] = "f" * 64
    atomic_json(path, validation)
    with pytest.raises(ValueError, match="no longer validates"):
        verified_cell(store.directory, tmp_path / "results", "vispec", "smoke", 2,
                      identity["model_revision"], identity["config"])


def test_pilot_rejects_forged_numerical_pass_without_bound_evidence(campaign):
    directory = result_cell(campaign, "greedy", "smoke")
    atomic_json(directory / "validation.json", {"passed": True, "status": "validated_numerical",
                "shared_decode_forward": True, "token_differences": [{"question_id": "q0", "turn": 0}],
                "numerical_evidence_passed": True, "bitwise_equivalent": False})
    with pytest.raises(ValueError, match="immutable original"):
        verified_cell(directory, campaign.output, "greedy", "smoke", 2, campaign.revision, campaign.config)
