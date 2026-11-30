import hashlib
import io
import json
import tarfile
from types import SimpleNamespace

import pytest

from artifacts import atomic_json
from submit_slurm import submit, verify_source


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


def test_submission_ledger_and_duplicate_protection(tmp_path, staged_source, monkeypatch, capsys):
    args = SimpleNamespace(campaign=tmp_path, source=tmp_path / "source", method="greedy",
                           batch_size=2, stage="smoke", gres="gpu:h100:1", revision="b" * 40,
                           account="edu", partition="burst", qos="inspected", wall_time="00:30:00",
                           cpus=4, memory="32G", afterok=[], python=tmp_path / "python",
                           dataset_root=tmp_path / "data")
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
