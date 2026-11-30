import json
from types import SimpleNamespace

import pytest

from artifacts import atomic_json
from submit_slurm import submit


def test_submission_ledger_and_duplicate_protection(tmp_path, monkeypatch, capsys):
    atomic_json(tmp_path / "manifests/source.json", {"project_sha": "a" * 40})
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
    args.method = "vispec"
    with pytest.raises(ValueError, match="no batched adapter"):
        submit(args)
