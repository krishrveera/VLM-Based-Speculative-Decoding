import hashlib
import io
import json
import subprocess
import tarfile
from types import SimpleNamespace

import pytest

from artifacts import atomic_json
from submit_slurm import reconcile_afterok, submit, verify_source


@pytest.fixture
def staged_source(tmp_path):
    source = tmp_path / "source"
    archive = tmp_path / "source.tgz"
    files = {"full_batch runs/tools/run_cell.py": b"# immutable runner\n",
             "full_batch runs/slurm/cell.sbatch": b"#!/usr/bin/env bash\n"}
    with tarfile.open(archive, "w:gz", format=tarfile.PAX_FORMAT,
                      pax_headers={"comment": "a" * 40}) as bundle:
        for name, content in files.items():
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            entry = tarfile.TarInfo(name)
            entry.size = len(content)
            bundle.addfile(entry, io.BytesIO(content))
    manifest = {"project_sha": "a" * 40, "source_directory": str(source),
                "source_archive": archive.name,
                "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
    atomic_json(tmp_path / "manifests/source.json", manifest)
    return source, manifest


@pytest.fixture
def submission_args(tmp_path):
    return SimpleNamespace(campaign=tmp_path, source=tmp_path / "source", method="greedy",
                           batch_size=2, stage="smoke", gres="gpu:h100:1", revision="b" * 40,
                           account="edu", partition="burst", qos="inspected", wall_time="00:30:00",
                           cpus=4, memory="32G", afterok=[], python=tmp_path / "python",
                           dataset_root=tmp_path / "data")


def test_submission_ledger_and_duplicate_protection(tmp_path, staged_source, submission_args, monkeypatch, capsys):
    args = submission_args
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="12345\n", stderr="")

    monkeypatch.setattr("submit_slurm.subprocess.run", run)
    submit(args)
    ledger = json.loads((tmp_path / "manifests/slurm_ledger.json").read_text())
    assert ledger["attempts"][0]["job_id"] == "12345"
    assert "--gres=gpu:h100:1" in calls[0]
    monkeypatch.setattr("submit_slurm.subprocess.check_output", lambda *a, **k: "RUNNING|\n")
    with pytest.raises(ValueError, match="Prior job"):
        submit(args)
    assert len(calls) == 1
    args.method = "unported_method"
    with pytest.raises(ValueError, match="no batched adapter"):
        submit(args)


@pytest.mark.parametrize("active_state", [None, "PENDING", "RUNNING", "COMPLETING"])
def test_completed_dependencies_leave_sbatch_but_keep_durable_accounting(
        tmp_path, staged_source, submission_args, monkeypatch, active_state):
    args = submission_args
    args.afterok = ["14201622"] + (["14201771"] if active_state else [])
    ledger_path = tmp_path / "manifests/slurm_ledger.json"
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "sacct":
            assert command[1:4] == ["-X", "-nP", "-j"]
            assert command[-1] == "--format=JobID,State%40,ExitCode,End"
            assert kwargs["timeout"] == 30
            job = command[4]
            state = "COMPLETED" if job == "14201622" else active_state
            end = "2026-11-30T20:30:00" if state == "COMPLETED" else "Unknown"
            return SimpleNamespace(returncode=0, stdout=f"{job}|{state}|0:0|{end}\n", stderr="")
        assert command[0] == "sbatch"
        # Intent and the complete accounting decision precede submission.
        attempt = json.loads(ledger_path.read_text())["attempts"][0]
        assert attempt["submission_status"] == "submitting"
        decision = attempt["dependencies"]
        assert decision["requested_afterok"] == args.afterok
        assert decision["satisfied_afterok"] == ["14201622"]
        assert decision["submitted_afterok"] == (["14201771"] if active_state else [])
        assert decision["accounting"][0]["state"] == "COMPLETED"
        assert decision["accounting"][0]["exit_code"] == "0:0"
        assert decision["accounting"][0]["disposition"] == "satisfied"
        flags = [arg for arg in command if arg.startswith("--dependency=")]
        assert flags == (["--dependency=afterok:14201771"] if active_state else [])
        return SimpleNamespace(returncode=0, stdout="14202000\n", stderr="")

    monkeypatch.setattr("submit_slurm.subprocess.run", run)
    submit(args)
    assert args.afterok == ["14201622"] + (["14201771"] if active_state else [])
    attempt = json.loads(ledger_path.read_text())["attempts"][0]
    assert attempt["job_id"] == "14202000" and attempt["submission_status"] == "submitted"
    assert len(attempt["dependencies"]["accounting"]) == len(args.afterok)
    assert all(row["checked_at"] > 0 and row["stdout"] for row in attempt["dependencies"]["accounting"])
    assert [call[0] for call in calls] == ["sacct"] * len(args.afterok) + ["sbatch"]


@pytest.mark.parametrize("response,returncode", [
    ("200|FAILED|1:0|2026-11-30T20:30:00\n", 0),
    ("200|COMPLETED|0:9|2026-11-30T20:30:00\n", 0),
    ("200|CANCELLED by 123|0:0|2026-11-30T20:30:00\n", 0),
    ("200|RUNNING|1:0|Unknown\n", 0),
    ("200|UNKNOWN|0:0|Unknown\n", 0),
    ("200|COMPLETED+|0:0|2026-11-30T20:30:00\n", 0),
    ("200|COMPLETED||2026-11-30T20:30:00\n", 0),
    ("", 0),
    ("201|COMPLETED|0:0|2026-11-30T20:30:00\n", 0),
    ("200.batch|COMPLETED|0:0|2026-11-30T20:30:00\n", 0),
    ("200|COMPLETED|0:0|end\n200|COMPLETED|0:0|end\n", 0),
    ("200|COMPLETED|0:0|end\n201|COMPLETED|0:0|end\n", 0),
    ("200|COMPLETED|0:0|end\n", 1),
])
def test_dependency_validation_is_all_or_nothing_before_ledger_or_submission(
        tmp_path, staged_source, submission_args, monkeypatch, response, returncode):
    submission_args.afterok = ["100", "200"]
    ledger_path = tmp_path / "manifests/slurm_ledger.json"
    atomic_json(ledger_path, {"attempts": [{"cell": {"method": "unrelated"}, "retained": True}]})
    original = ledger_path.read_bytes()
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert command[0] == "sacct", "Invalid dependencies must never reach sbatch"
        if command[4] == "100":
            return SimpleNamespace(returncode=0, stdout="100|COMPLETED|0:0|end\n", stderr="")
        return SimpleNamespace(returncode=returncode, stdout=response, stderr="accounting error" if returncode else "")

    monkeypatch.setattr("submit_slurm.subprocess.run", run)
    with pytest.raises(ValueError, match="Dependency 200"):
        submit(submission_args)
    assert [command[4] for command in calls] == ["100", "200"]
    assert ledger_path.read_bytes() == original
    assert not (tmp_path / "logs").exists()
    assert submission_args.afterok == ["100", "200"]


@pytest.mark.parametrize("jobs", [["123", "123"], ["123", "bad"], ["123_4"], ["1:2"], ["0"], ["01"], [1]])
def test_dependency_ids_are_validated_before_any_accounting(monkeypatch, jobs):
    monkeypatch.setattr("submit_slurm.subprocess.run", lambda *args, **kwargs: pytest.fail("Unexpected accounting query"))
    with pytest.raises(ValueError, match="unique exact positive"):
        reconcile_afterok(jobs)


@pytest.mark.parametrize("error", [OSError("sacct unavailable"), subprocess.TimeoutExpired("sacct", 30)])
def test_unavailable_dependency_accounting_fails_closed(monkeypatch, error):
    def run(*args, **kwargs):
        raise error
    monkeypatch.setattr("submit_slurm.subprocess.run", run)
    with pytest.raises(ValueError, match="accounting unavailable"):
        reconcile_afterok(["123"])


@pytest.mark.parametrize("field,value,reason", [
    ("source_directory", "different-source", "source_directory"),
    ("project_sha", "b" * 40, "project SHA differs"),
    ("archive_sha256", "0" * 64, "archive SHA256 differs"),
    ("source_archive", None, "needs source_archive"),
])
def test_source_manifest_mismatch_is_rejected(tmp_path, staged_source, field, value, reason):
    source, manifest = staged_source
    manifest[field] = value
    with pytest.raises(ValueError, match=reason):
        verify_source(tmp_path, source, manifest)


def test_modified_snapshot_is_rejected(tmp_path, staged_source):
    source, manifest = staged_source
    (source / "full_batch runs/tools/run_cell.py").write_text("# changed\n")
    with pytest.raises(ValueError, match="Staged source differs"):
        verify_source(tmp_path, source, manifest)


def test_unarchived_code_is_rejected_but_bytecode_is_ignored(tmp_path, staged_source):
    source, manifest = staged_source
    bytecode = source / "full_batch runs/tools/__pycache__/run_cell.pyc"
    bytecode.parent.mkdir()
    bytecode.write_bytes(b"cache")
    verify_source(tmp_path, source, manifest)
    (source / "full_batch runs/tools/extra.py").write_text("# untracked source\n")
    with pytest.raises(ValueError, match="Unarchived benchmark source"):
        verify_source(tmp_path, source, manifest)
