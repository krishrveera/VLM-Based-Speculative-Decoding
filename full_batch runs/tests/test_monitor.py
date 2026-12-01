import json
from types import SimpleNamespace

from artifacts import atomic_json
from monitor_slurm import monitor


def test_monitor_reconciles_setup_manual_pilot_and_cell_ledgers_once(tmp_path, monkeypatch):
    records = {
        "setup_submission_r3.json": {"job_id": "100", "status": "submitted"},
        "pilot_submission_r3.json": {"job_id": "101", "status": "submitted"},
        "pilot_submission_ledger.json": {"attempts": [{"job_id": "101"}]},
        "slurm_ledger.json": {"attempts": [{"job_id": "102"}]},
        "setup_submission.json": {"status": "rejected"},
    }
    for name, value in records.items():
        atomic_json(tmp_path / "manifests" / name, value)
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command[0] == "sacct":
            return SimpleNamespace(stdout="100|COMPLETED|0:0|00:30:00|gpu=1|end|node1|\n"
                                           "101|FAILED|1:0|00:01:00|gpu=1|end|node2|\n"
                                           "102|RUNNING|0:0|00:02:00|gpu=1||node3|\n")
        return SimpleNamespace(stdout="102 RUNNING 2:00 node3 specvlm\n")

    monkeypatch.setattr("monitor_slurm.subprocess.run", run)
    monitor(tmp_path)
    assert len(commands) == 2
    assert commands[0][commands[0].index("-j") + 1] == "100,101,102"
    for name in records:
        saved = json.loads((tmp_path / "manifests" / name).read_text())
        assert "last_polled_at" in saved
        for attempt in saved.get("attempts", [saved]):
            if attempt.get("job_id") == "101":
                assert attempt["accounting"]["state"] == "FAILED"


def test_empty_campaign_requires_no_slurm_call(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("monitor_slurm.subprocess.run", lambda *a, **kw: (_ for _ in ()).throw(AssertionError()))
    monitor(tmp_path)
    assert "No submitted campaign jobs" in capsys.readouterr().out
