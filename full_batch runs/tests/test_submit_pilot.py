"""Immutable-source and durable Slurm submission checks without remote calls."""
import hashlib
import io
import json
import tarfile
from types import SimpleNamespace

import pytest

from artifacts import atomic_json
from submit_pilot import parse_args, submit


@pytest.fixture
def staged(tmp_path):
    source = tmp_path / "source"
    config = {"target_model": "target/repo", "methods": ["greedy", "vispec", "eagle"], "batch_sizes": [1, 2, 4]}
    files = {"tools/run_cell.py": b"# runner\n", "tools/pilot.py": b"# pilot\n",
             "slurm/cell.sbatch": b"#!/usr/bin/env bash\n", "slurm/pilot.sbatch": b"#!/usr/bin/env bash\n",
             "config.json": json.dumps(config).encode(),
             "checkpoint_map.json": json.dumps({"target": "target/repo"}).encode()}
    archive = tmp_path / "source.tgz"
    with tarfile.open(archive, "w:gz", format=tarfile.PAX_FORMAT, pax_headers={"comment": "a" * 40}) as bundle:
        for relative, data in files.items():
            name = "full_batch runs/" + relative
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            member = tarfile.TarInfo(name)
            member.size = len(data)
            bundle.addfile(member, io.BytesIO(data))
    atomic_json(tmp_path / "manifests/source.json", {"project_sha": "a" * 40, "source_directory": str(source),
                "source_archive": archive.name, "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()})
    atomic_json(tmp_path / "manifests/checkpoints.json", {"target": {
        "repo_id": "target/repo", "revision": "b" * 40, "status": "ready"}})
    return SimpleNamespace(campaign=tmp_path, source=source, methods=["greedy", "vispec", "eagle"],
                           batch_size=2, account="edu", partition="burst", qos="batch",
                           gres="gpu:a6000:1", cpus=4, memory="48G", wall_time="02:00:00")


def ledger(args):
    return json.loads((args.campaign / "manifests/pilot_submission_ledger.json").read_text())


def fake_slurm(monkeypatch, args, state="FAILED", submission="12345;insomnia\n"):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "sacct":
            output = f"12345|{state}|1:0|2026-11-30T10:00:00|\n" if state else ""
            return SimpleNamespace(returncode=0, stdout=output, stderr="")
        assert command[0] == "sbatch"
        intent = ledger(args)["attempts"][-1]
        assert intent["submission_status"] == "submitting" and intent["command"] == command
        return SimpleNamespace(returncode=0, stdout=submission, stderr="")
    monkeypatch.setattr("submit_pilot.subprocess.run", run)
    return calls


def test_exact_command_intent_and_default_priority_methods(staged, monkeypatch):
    calls = fake_slurm(monkeypatch, staged)
    result = submit(staged)
    assert result["job_id"] == "12345" and result["cluster"] == "insomnia"
    assert result["target"]["revision"] == "b" * 40
    assert result["pilot"]["resources"] == {"gres": "gpu:a6000:1", "cpus": 4}
    assert result["requested_resources"]["memory_mib"] == 48 * 1024
    assert calls[0][-5:] == ["2", "--methods", "greedy", "vispec", "eagle"]
    assert "--gres=gpu:a6000:1" in calls[0]
    assert str(staged.source / "full_batch runs/slurm/pilot.sbatch") in calls[0]
    parsed = parse_args(["--campaign", str(staged.campaign), "--source", str(staged.source),
                         "--account", "edu", "--partition", "burst", "--qos", "batch",
                         "--gres", "gpu:a6000:1", "--cpus", "4", "--memory", "48G", "--wall-time", "02:00:00"])
    assert parsed.methods == ["greedy", "vispec", "eagle"] and parsed.batch_size == 2


@pytest.mark.parametrize("state", ["RUNNING", "COMPLETED", ""])
def test_same_resources_cannot_duplicate_after_method_or_scheduler_changes(staged, monkeypatch, state):
    calls = fake_slurm(monkeypatch, staged, state)
    submit(staged)
    staged.methods.reverse()
    staged.qos, staged.wall_time = "other-qos", "04:00:00"
    staged.memory = "64G"  # Host RAM does not change the evaluator identity.
    with pytest.raises(ValueError, match="active, completed, or unreconciled"):
        submit(staged)
    assert sum(command[0] == "sbatch" for command in calls) == 1
    assert ledger(staged)["attempts"][0]["accounting"]["state"] == (state or None)


def test_terminal_failure_reconciles_exact_job_then_records_attempt_two(staged, monkeypatch):
    calls = fake_slurm(monkeypatch, staged, "CANCELLED by 1234")
    submit(staged)
    second = submit(staged)
    assert second["attempt"] == 2
    accounting = next(command for command in calls if command[0] == "sacct")
    assert accounting[accounting.index("-j") + 1] == "12345"
    assert "--clusters=insomnia" in accounting


def test_ambiguous_response_is_durable_and_blocks_retry(staged, monkeypatch):
    calls = fake_slurm(monkeypatch, staged, submission="unexpected scheduler response\n")
    with pytest.raises(RuntimeError, match="Unrecognized"):
        submit(staged)
    assert ledger(staged)["attempts"][-1]["submission_status"] == "ambiguous"
    with pytest.raises(ValueError, match="Ambiguous"):
        submit(staged)
    assert len(calls) == 1


@pytest.mark.parametrize("fault", ["source", "target", "gres", "method"])
def test_bad_source_target_or_request_never_reaches_scheduler(staged, monkeypatch, fault):
    calls = fake_slurm(monkeypatch, staged)
    if fault == "source":
        (staged.source / "full_batch runs/tools/pilot.py").write_text("# mutated")
    elif fault == "target":
        atomic_json(staged.campaign / "manifests/checkpoints.json", {"target": {
            "repo_id": "target/repo", "revision": "main", "status": "ready"}})
    elif fault == "gres":
        staged.gres = "gpu:a6000:2"
    else:
        staged.methods = ["not_implemented"]
    with pytest.raises(ValueError):
        submit(staged)
    assert not calls


def test_manual_submission_import_never_assumes_its_terminal_state(staged, monkeypatch):
    manual = {"kind": "pilot", "attempt": 1, "project_sha": "a" * 40,
              "command": ["sbatch", "--gres", "gpu:a6000:1", "-c4", "--mem", "48G", "old.sbatch"],
              "status": "submitted", "batch_size": 2, "methods": ["greedy", "vispec", "eagle"],
              "job_id": "12345", "stdout": "12345\n", "stderr": "", "returncode": 0}
    path = staged.campaign / "manifests/pilot_submission_r3.json"
    atomic_json(path, manual)
    calls = fake_slurm(monkeypatch, staged, "RUNNING")
    for _ in range(2):
        with pytest.raises(ValueError, match="active, completed, or unreconciled"):
            submit(staged)
    attempts = ledger(staged)["attempts"]
    assert len(attempts) == 1 and attempts[0]["manual_record"] == manual
    assert attempts[0]["imported_from"] == path.name
    assert attempts[0]["accounting"]["state"] == "RUNNING"
    assert attempts[0]["pilot"]["resources"] == {"gres": "gpu:a6000:1", "cpus": 4}
    assert attempts[0]["requested_resources"]["memory_mib"] == 49152
    assert all(command[0] == "sacct" for command in calls)
    assert json.loads(path.read_text()) == manual


@pytest.mark.parametrize("resource,value", [("gres", "gpu:h100:1"), ("cpus", 8)])
def test_distinct_hardware_resource_request_is_independent_of_active_job(staged, monkeypatch, resource, value):
    fake_slurm(monkeypatch, staged, "RUNNING")
    first = submit(staged)
    setattr(staged, resource, value)
    calls = fake_slurm(monkeypatch, staged, "RUNNING", submission="12346;insomnia\n")
    second = submit(staged)
    assert second["attempt"] == 1 and second["job_id"] == "12346"
    assert first["pilot"]["resources"] != second["pilot"]["resources"]
    assert len(calls) == 1 and calls[0][0] == "sbatch"
    assert len(ledger(staged)["attempts"]) == 2


@pytest.mark.parametrize("state", ["RUNNING", "COMPLETED"])
def test_previous_memory_bearing_key_migrates_without_authorizing_duplicate(staged, monkeypatch, state):
    fake_slurm(monkeypatch, staged, state)
    submit(staged)
    path = staged.campaign / "manifests/pilot_submission_ledger.json"
    previous = ledger(staged)
    old = previous["attempts"][0]
    old["pilot"]["resources"]["memory_mib"] = 49152
    del old["requested_resources"]
    atomic_json(path, previous)
    staged.memory = "96G"
    calls = fake_slurm(monkeypatch, staged, state, submission="12346\n")
    with pytest.raises(ValueError, match="active, completed, or unreconciled"):
        submit(staged)
    migrated = ledger(staged)["attempts"][0]
    assert migrated["pilot"]["resources"] == {"gres": "gpu:a6000:1", "cpus": 4}
    assert migrated["requested_resources"]["memory_mib"] == 49152
    assert migrated["pilot_key_before_memory_exclusion"]["resources"]["memory_mib"] == 49152
    assert all(command[0] == "sacct" for command in calls)
    assert len(ledger(staged)["attempts"]) == 1


def test_legacy_ledger_a6000_is_recovered_before_independent_h100_submission(staged, monkeypatch):
    fake_slurm(monkeypatch, staged, "RUNNING")
    submit(staged)
    path = staged.campaign / "manifests/pilot_submission_ledger.json"
    previous = ledger(staged)
    del previous["attempts"][0]["pilot"]["resources"]
    old_key = dict(previous["attempts"][0]["pilot"])
    atomic_json(path, previous)
    staged.gres = "gpu:h100:1"
    calls = fake_slurm(monkeypatch, staged, "RUNNING", submission="12346\n")
    submit(staged)
    historical = ledger(staged)["attempts"][0]
    assert historical["pilot_key_before_resources"] == old_key
    assert historical["pilot"]["resources"]["gres"] == "gpu:a6000:1"
    assert historical["submission_status"] == "submitted" and historical["job_id"] == "12345"
    assert len(calls) == 1 and calls[0][0] == "sbatch"


@pytest.mark.parametrize("fault", ["missing", "conflicting", "key_mismatch"])
def test_unresolved_legacy_resources_never_authorize_new_hardware_job(staged, monkeypatch, fault):
    fake_slurm(monkeypatch, staged, "RUNNING")
    submit(staged)
    path = staged.campaign / "manifests/pilot_submission_ledger.json"
    previous = ledger(staged)
    old = previous["attempts"][0]
    if fault == "missing":
        del old["pilot"]["resources"]
        old["command"] = [arg for arg in old["command"] if not arg.startswith("--gres=")]
    elif fault == "conflicting":
        del old["pilot"]["resources"]
        old["command"].insert(1, "--gres=gpu:h100:1")
    else:
        old["pilot"]["resources"]["gres"] = "gpu:h100:1"
    atomic_json(path, previous)
    staged.gres = "gpu:h100:1"
    calls = fake_slurm(monkeypatch, staged, "RUNNING", submission="12346\n")
    with pytest.raises(ValueError, match="Unresolved legacy pilot resources"):
        submit(staged)
    assert not calls and len(ledger(staged)["attempts"]) == 1
    assert ledger(staged)["attempts"][0]["resource_identity_error"]
