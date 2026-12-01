import hashlib
import json
import subprocess
from types import SimpleNamespace

import pytest

from monitor_slurm import monitor


def inputs(root, records):
    folder = root / "manifests"
    folder.mkdir(parents=True, exist_ok=True)
    for name, value in records.items():
        (folder / name).write_bytes((json.dumps(value, indent=3) + "\r\n").encode())
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def test_monitor_preserves_inputs_and_polls_only_owned_exact_jobs(tmp_path, monkeypatch):
    before = inputs(tmp_path, {
        "source.json": {"job_id": "999", "project_sha": "a" * 40},
        "setup_submission_r3.json": {"job_id": "100", "status": "submitted"},
        "pilot_submission_r3.json": {"job_id": "101", "status": "submitted"},
        "pilot_submission_ledger.json": {"attempts": [{"job_id": "101"}]},
        "slurm_ledger.json": {"attempts": [{"job_id": "102"}]},
        "diagnostic_submission_r16.json": {"job_id": "103", "previous_failed_job": "998"},
        "full_capacity_ledger.json": [{"job_id": "104"}],
        "full_capacity_ledger_b16.json": [{"job_id": "107"}],
        "full_capacity_submission_recycling_b16.json": {"job_id": "104"},
        "lookahead_replay_ledger.json": {"attempts": [{"job_id": "105"}]},
        "cpu_lookahead_submission_r1.json": {"job_id": "106"},
        "setup_submission.json": {"status": "rejected"},
        "unrelated_submission.json": {"job_id": "997"},
    })
    commands = []
    def run(command, **kwargs):
        commands.append(command)
        assert kwargs["timeout"] == 30 and kwargs["check"] is False
        stdout = "".join(f"{job}|COMPLETED|0:0|00:01:00|gpu=1|end|node|\n" for job in range(100, 108)) if command[0] == "sacct" else ""
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")
    monkeypatch.setattr("monitor_slurm.subprocess.run", run)
    output = monitor(tmp_path)
    saved = json.loads(output.read_text())
    assert saved["status"] == "completed"
    assert saved["job_ids"] == [str(job) for job in range(100, 108)]
    assert len(commands) == 2 and all(c[c.index("-j") + 1] == "100,101,102,103,104,105,106,107" for c in commands)
    assert len(saved["membership"]["104"]) == 2
    assert all((tmp_path / "manifests" / name).read_bytes() == raw for name, raw in before.items())
    assert all(item["sha256"] == hashlib.sha256(before[item["path"].split("/")[-1]]).hexdigest() for item in saved["inputs"])
    first = output.read_bytes()
    second = monitor(tmp_path)
    assert second != output and output.read_bytes() == first


def test_failed_poll_keeps_failure_but_invents_no_terminal_state(tmp_path, monkeypatch):
    before = inputs(tmp_path, {"slurm_ledger.json": {"attempts": [{"job_id": "123", "accounting": {"state": "COMPLETED"}}]}})
    def run(command, **kwargs):
        if command[0] == "sacct":
            return SimpleNamespace(returncode=1, stdout="123|COMPLETED|0:0|x|x|x|x\n", stderr="database unavailable")
        raise subprocess.TimeoutExpired(command, 30, output=b"123|RUNNING|1:00|node|name\n")
    monkeypatch.setattr("monitor_slurm.subprocess.run", run)
    saved = json.loads(monitor(tmp_path).read_text())
    assert saved["status"] == "incomplete" and saved["accounting"] == saved["queue"] == {}
    assert saved["missing_accounting_job_ids"] == ["123"]
    assert saved["polls"]["sacct"]["stderr"] == "database unavailable"
    assert saved["polls"]["squeue"]["error"]["type"] == "TimeoutExpired"
    assert (tmp_path / "manifests/slurm_ledger.json").read_bytes() == before["slurm_ledger.json"]


def test_unrequested_or_duplicate_scheduler_rows_are_not_admitted(tmp_path, monkeypatch):
    inputs(tmp_path, {"slurm_ledger.json": {"attempts": [{"job_id": "123"}]}})
    def run(command, **kwargs):
        return SimpleNamespace(returncode=0, stderr="", stdout=(
            "123|RUNNING|0:0|x|x|x|x\n123|COMPLETED|0:0|x|x|x|x\n999|COMPLETED|0:0|x|x|x|x\n"
            if command[0] == "sacct" else "999|RUNNING|x|x|x\n"))
    monkeypatch.setattr("monitor_slurm.subprocess.run", run)
    saved = json.loads(monitor(tmp_path).read_text())
    assert saved["status"] == "incomplete" and saved["accounting"] == saved["queue"] == {}
    assert saved["polls"]["sacct"]["unexpected_job_ids"] == ["999"]


@pytest.mark.parametrize("job", ["123;cluster", "1-999", "123_4", "123.batch", "0", 123, True, " 123"])
def test_nonexact_identifiers_fail_before_any_poll(tmp_path, monkeypatch, job):
    before = inputs(tmp_path, {"diagnostic_submission_bad.json": {"job_id": job}})
    monkeypatch.setattr("monitor_slurm.subprocess.run", lambda *a, **k: pytest.fail("Unexpected Slurm call"))
    with pytest.raises(ValueError, match="nonnumeric"):
        monitor(tmp_path)
    assert (tmp_path / "manifests/diagnostic_submission_bad.json").read_bytes() == before["diagnostic_submission_bad.json"]


def test_empty_campaign_requires_no_slurm_call(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("monitor_slurm.subprocess.run", lambda *a, **kw: pytest.fail("Unexpected Slurm call"))
    saved = json.loads(monitor(tmp_path).read_text())
    assert saved["status"] == "no_jobs" and saved["polls"] == {}
    assert "No submitted campaign jobs" in capsys.readouterr().out
