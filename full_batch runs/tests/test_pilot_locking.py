"""Pilot concurrency uses filesystem locks without initializing parent CUDA."""
import json
import threading

import pytest

from artifacts import atomic_json, gpu_lock
from pilot import EVIDENCE_ENVIRONMENT, Pilot
from test_pilot import campaign, fake_children


def runtime(uuid, name="A6000", cpus=4):
    return {"selected_gpu_uuid": uuid, "hardware": {"name": name, "memory_bytes": 48_000},
            "cpu_threads": {"torch_intraop": cpus, "torch_interop": 1}}


def second_pilot(first, monkeypatch, *, uuid="GPU-other", name="A6000", cpus=4):
    monkeypatch.setenv("SLURM_JOB_ID", "456")
    other = Pilot(first.args)
    other.runtime = runtime(uuid, name, cpus)
    return other


def test_different_hardware_overlaps_but_same_logical_cell_is_serialized(campaign, monkeypatch):
    campaign.runtime = runtime("GPU-first")
    same = second_pilot(campaign, monkeypatch)
    h100 = second_pilot(campaign, monkeypatch, uuid="GPU-h100", name="H100")
    a = campaign.operation_lock_path("cell", "greedy", "smoke")
    assert a == same.operation_lock_path("cell", "greedy", "smoke")
    assert a != h100.operation_lock_path("cell", "greedy", "smoke")
    assert a != campaign.operation_lock_path("cell", "vispec", "smoke")
    assert a != campaign.operation_lock_path("cell", "greedy", "testmini")
    attempted, entered = threading.Event(), threading.Event()
    def duplicate():
        attempted.set()
        with same.waiting_lock(a):
            entered.set()
    with gpu_lock(a):
        thread = threading.Thread(target=duplicate)
        thread.start()
        assert attempted.wait(1)
        assert not entered.wait(0.3)
        with h100.waiting_lock(h100.operation_lock_path("cell", "greedy", "smoke")):
            assert not entered.is_set()
    thread.join(2)
    assert not thread.is_alive() and entered.is_set()


def test_shared_checkpoint_staging_preserves_both_method_entries(campaign, monkeypatch):
    other = second_pilot(campaign, monkeypatch, name="H100")
    assert campaign.operation_lock_path("stage_assets", "vispec", "staging") == other.operation_lock_path(
        "stage_assets", "eagle", "staging")
    first_read, allow_first_write, second_started = threading.Event(), threading.Event(), threading.Event()
    results, errors = {}, []
    def stage(owner, method):
        manifest = owner.checkpoints()
        if method == "vispec":
            first_read.set()
            assert allow_first_write.wait(2)
        else:
            second_started.set()
        manifest[method] = {"status": "ready", "repo_id": owner.mapping[method], "revision": "b" * 40}
        atomic_json(owner.manifests / "checkpoints.json", manifest)
        return {"status": "completed"}
    monkeypatch.setattr(campaign, "_command", lambda kind, method, stage_name, argv: stage(campaign, method))
    monkeypatch.setattr(other, "_command", lambda kind, method, stage_name, argv: stage(other, method))
    def run(owner, method):
        try:
            results[method] = owner.command("stage_assets", method, "staging", [])
        except BaseException as error:
            errors.append(error)
    first = threading.Thread(target=run, args=(campaign, "vispec"))
    second = threading.Thread(target=run, args=(other, "eagle"))
    first.start()
    assert first_read.wait(1)
    second.start()
    assert not second_started.wait(0.3)
    allow_first_write.set()
    first.join(2)
    second.join(2)
    assert not errors and not first.is_alive() and not second.is_alive()
    assert {"target", "vispec", "eagle"} <= campaign.checkpoints().keys()
    assert all(result["checkpoint"]["status"] == "ready" for result in results.values())


def test_waiting_for_shared_work_remains_interruptible(campaign):
    path = campaign.manifests / ".occupied.lock"
    waiting, stopped = threading.Event(), threading.Event()
    def wait():
        waiting.set()
        try:
            with campaign.waiting_lock(path):
                pytest.fail("The held lock must not be acquired")
        except InterruptedError:
            stopped.set()
    with gpu_lock(path):
        thread = threading.Thread(target=wait)
        thread.start()
        assert waiting.wait(1)
        campaign.stopping = True
        thread.join(2)
        assert not thread.is_alive() and stopped.is_set()


def test_preflight_supplies_physical_lock_identity_and_records_only_safe_environment(campaign, monkeypatch):
    for index, key in enumerate(EVIDENCE_ENVIRONMENT):
        monkeypatch.setenv(key, str(campaign.campaign / f"evidence-{index}"))
    monkeypatch.setenv("UNRELATED_SECRET", "must-not-appear-in-ledger")
    updated = Pilot(campaign.args)
    fake_children(updated, monkeypatch)
    assert updated.run() == 0
    ledger = json.loads(updated.path.read_text())
    assert ledger["execution_lock"]["gpu_uuid"] == "GPU-test-123"
    assert ledger["execution_lock"]["path"].endswith(".pilot-gpu-GPU-test-123.lock")
    assert set(ledger["numerical_evidence_environment"]) == set(EVIDENCE_ENVIRONMENT)
    assert "UNRELATED_SECRET" not in json.dumps(ledger)
    assert "must-not-appear-in-ledger" not in json.dumps(ledger)
    assert all(item["numerical_evidence_environment"] == ledger["numerical_evidence_environment"]
               for item in ledger["attempts"])


def test_cell_cannot_run_before_current_preflight_identity(campaign):
    with pytest.raises(ValueError, match="preflight identity"):
        campaign.operation_lock_path("cell", "greedy", "smoke")


def test_concurrent_intents_reserve_unique_attempts_before_children_start(campaign, monkeypatch):
    other = second_pilot(campaign, monkeypatch, name="H100")
    children_overlap = threading.Barrier(2)
    class Child:
        pid = 42
        def __init__(self, *args, **kwargs):
            pass
        def wait(self, timeout=None):
            children_overlap.wait(2)
            return 0
        def poll(self):
            return 0
    monkeypatch.setattr("pilot.subprocess.Popen", Child)
    results, errors = [], []
    def run(owner):
        try:
            results.append(owner.command("tests", "all", "preflight", ["fake-child"]))
        except BaseException as error:
            errors.append(error)
    threads = [threading.Thread(target=run, args=(owner,)) for owner in (campaign, other)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(3)
    assert not errors and all(not thread.is_alive() for thread in threads)
    assert sorted(item["attempt"] for item in results) == [1, 2]
    assert all(item["status"] == "completed" for item in results)
    assert len({item["log"] for item in results}) == 2


def test_preflight_without_lock_identity_starts_no_cells(campaign, monkeypatch):
    calls = fake_children(campaign, monkeypatch)
    original = campaign.command
    def command(kind, method, stage, argv):
        result = original(kind, method, stage, argv)
        if kind == "gpu_preflight":
            path = campaign.manifests / f"setup-preflight-{campaign.job}.json"
            proof = json.loads(path.read_text())
            del proof["environment"]
            atomic_json(path, proof)
        return result
    monkeypatch.setattr(campaign, "command", command)
    assert campaign.run() == 1
    assert len(calls) == 2
    assert "lock identity" in campaign.ledger["reason"]
