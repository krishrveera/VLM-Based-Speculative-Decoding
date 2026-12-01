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
    assert calls[0][-5:] == ["2", "--methods", "greedy", "vispec", "eagle"]
    assert "--gres=gpu:a6000:1" in calls[0]
    assert str(staged.source / "full_batch runs/slurm/pilot.sbatch") in calls[0]
    parsed = parse_args(["--campaign", str(staged.campaign), "--source", str(staged.source),
                         "--account", "edu", "--partition", "burst", "--qos", "batch",
                         "--gres", "gpu:a6000:1", "--cpus", "4", "--memory", "48G", "--wall-time", "02:00:00"])
    assert parsed.methods == ["greedy", "vispec", "eagle"] and parsed.batch_size == 2


@pytest.mark.parametrize("state", ["RUNNING", "COMPLETED", ""])
def test_active_complete_or_unaccounted_pilot_cannot_duplicate_after_resource_changes(staged, monkeypatch, state):
    calls = fake_slurm(monkeypatch, staged, state)
    submit(staged)
    staged.methods.reverse()
    staged.cpus, staged.memory, staged.gres = 8, "64G", "gpu:h100:1"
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
    manual = {"kind": "pilot", "attempt": 1, "project_sha": "a" * 40, "command": ["sbatch", "old.sbatch"],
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
    assert all(command[0] == "sacct" for command in calls)
    assert json.loads(path.read_text()) == manual
