import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from types import SimpleNamespace

import pytest

from artifacts import atomic_json
from lookahead_full_replay import DEPENDENCIES, UPSTREAM
from submit_lookahead_replay import confined, interpreter_path, submit

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SLURM = TOOLS.parent / "slurm"


@pytest.fixture
def campaign():
    base = (TOOLS.parents[1] / "third_party").resolve()
    base.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="cpu-audit-", dir=base)).resolve()
    try:
        yield folder
    finally:
        assert folder.parent == base and folder.name.startswith("cpu-audit-")
        shutil.rmtree(folder)


def stage(campaign, name, project, analysis=False):
    source, archive = campaign / name, campaign / f"{name}.tgz"
    files = {f"full_batch runs/tools/{name}": (TOOLS / name).read_bytes() for name in DEPENDENCIES}
    files["full_batch runs/slurm/cell.sbatch"] = (SLURM / "cell.sbatch").read_bytes()
    if analysis:
        files["full_batch runs/tools/lookahead_full_replay.py"] = (TOOLS / "lookahead_full_replay.py").read_bytes()
        files["full_batch runs/slurm/lookahead_replay.sbatch"] = (SLURM / "lookahead_replay.sbatch").read_bytes()
    with tarfile.open(archive, "w:gz", format=tarfile.PAX_FORMAT, pax_headers={"comment": project}) as bundle:
        for relative, content in files.items():
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            entry = tarfile.TarInfo(relative)
            entry.size = len(content)
            bundle.addfile(entry, io.BytesIO(content))
    manifest = campaign / "manifests" / f"{name}.json"
    atomic_json(manifest, {"project_sha": project, "source_directory": str(source),
                          "source_archive": archive.name, "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()})
    return source, manifest


@pytest.fixture
def args(campaign):
    analysis, analysis_manifest = stage(campaign, "analysis-source", "a" * 40, analysis=True)
    runtime, runtime_manifest = stage(campaign, "source-r15", "b" * 40)
    cell = campaign / "results/batch_4/config/full/lookahead"
    identity = {"method": "lookahead", "stage": "full", "batch_size": 4,
        "model_revision": "c" * 40, "config": {"target_model": "Qwen/target", "upstream_commit": UPSTREAM},
        "source": {name: hashlib.sha256((runtime / "full_batch runs/tools" / name).read_bytes()).hexdigest() for name in DEPENDENCIES}}
    atomic_json(cell / "plan.json", {"identity": identity, "cohorts": [["one", "two"]]})
    atomic_json(cell / "status.json", {"status": "completed"})
    python = campaign / "env/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("# Python fixture\n")
    dataset, upstream, processor = (campaign / "assets" / name for name in ("dataset", "upstream", "processor"))
    for path in (dataset, upstream, processor):
        path.mkdir(parents=True)
    atomic_json(processor / "config.json", {})
    atomic_json(processor / "source-manifest.json", {"repo_id": "Qwen/target", "revision": "c" * 40,
        "files": {"config.json": hashlib.sha256((processor / "config.json").read_bytes()).hexdigest()}})
    reports = []
    for dtype in ("bfloat16", "float32"):
        path = campaign / "diagnostics" / dtype / "report.json"
        atomic_json(path, {"dtype": dtype, "status": "completed", "diagnostic_only": True})
        reports.append(path)
    return SimpleNamespace(campaign=campaign, analysis_source=analysis, analysis_manifest=analysis_manifest,
        runtime_source=runtime, runtime_manifest=runtime_manifest, cell_directory=cell, python=python,
        dataset_root=dataset, processor_path=processor, upstream_root=upstream, observer_reports=reports,
        afterok=["100"], cpus=4, memory="16G", wall_time="03:00:00", account="edu", partition="inspected-cpu",
        qos="inspected")


def test_cpu_submission_binds_intent_and_omits_satisfied_dependencies(args, monkeypatch):
    calls = []
    original = {path: path.read_bytes() for path in args.cell_directory.iterdir()}
    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "sacct":
            return SimpleNamespace(returncode=0, stdout="100|COMPLETED|0:0|end\n", stderr="")
        assert command[0] == "sbatch"
        assert not any(arg.startswith("--gres") or arg.startswith("--gpus") or arg.startswith("--dependency") for arg in command)
        assert "--cpus-per-task=4" in command and "--mem=16G" in command and "--time=03:00:00" in command
        attempt = json.loads((args.campaign / "manifests/lookahead_replay_ledger.json").read_text())["attempts"][0]
        assert attempt["submission_status"] == "submitting"
        assert attempt["resources"]["gpus"] == 0
        assert attempt["dependencies"]["satisfied_afterok"] == ["100"]
        assert attempt["audit"]["producer_plan_sha256"] in command
        assert "rerun_only_analysis" in attempt["resume_policy"]
        return SimpleNamespace(returncode=0, stdout="200;insomnia\n", stderr="")
    monkeypatch.setattr("submit_lookahead_replay.subprocess.run", run)
    result = submit(args)
    assert result["job_id"] == "200" and result["cluster"] == "insomnia"
    assert Path(result["output"]).as_posix().endswith("results/analysis/lookahead_ancestry/config/batch_4/full.json")
    assert all(path.read_bytes() == content for path, content in original.items())
    assert [call[0] for call in calls] == ["sacct", "sbatch"]


def test_active_producer_keeps_exact_afterok(args, monkeypatch):
    def run(command, **kwargs):
        if command[0] == "sacct":
            return SimpleNamespace(returncode=0, stdout="100|RUNNING|0:0|Unknown\n", stderr="")
        assert "--dependency=afterok:100" in command
        return SimpleNamespace(returncode=0, stdout="200\n", stderr="")
    monkeypatch.setattr("submit_lookahead_replay.subprocess.run", run)
    assert submit(args)["dependencies"]["submitted_afterok"] == ["100"]


def make_symlink(link, target, directory=False):
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip("Windows account lacks symbolic-link creation privilege; also checked in WSL")
        raise


def test_external_interpreter_symlink_keeps_venv_invocation_and_binds_target(args, monkeypatch):
    target = args.campaign.parent / f"{args.campaign.name}-external-python"
    target.write_text("# shared Anaconda interpreter fixture\n")
    args.python.unlink()
    try:
        make_symlink(args.python, target)
        invocation, bound = interpreter_path(args.python, args.campaign)
        assert invocation == args.python and invocation != target.resolve()
        assert bound["resolved_target"] == str(target.resolve())
        assert bound["target_sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
        def run(command, **kwargs):
            if command[0] == "sacct":
                return SimpleNamespace(returncode=0, stdout="100|COMPLETED|0:0|end\n", stderr="")
            script = next(i for i, item in enumerate(command) if item.endswith("lookahead_replay.sbatch"))
            assert command[script + 3] == str(args.python)
            assert command[script + 6:script + 8] == [str(target.resolve()), bound["target_sha256"]]
            return SimpleNamespace(returncode=0, stdout="200\n", stderr="")
        monkeypatch.setattr("submit_lookahead_replay.subprocess.run", run)
        assert submit(args)["interpreter"] == bound
    finally:
        target.unlink(missing_ok=True)


def test_direct_external_interpreter_path_is_still_rejected(args):
    with pytest.raises(ValueError, match="inside the campaign"):
        interpreter_path(args.campaign.parent / "external-python", args.campaign)


def test_interpreter_parent_symlink_and_data_symlink_cannot_escape(args):
    link = args.campaign / "external-parent"
    make_symlink(link, args.campaign.parent, directory=True)
    with pytest.raises(ValueError, match="inside the campaign"):
        interpreter_path(link / "python", args.campaign)
    with pytest.raises(ValueError, match="stay inside the campaign"):
        confined(link, args.campaign)


@pytest.mark.parametrize("response", ["100|FAILED|1:0|end\n", "", "101|COMPLETED|0:0|end\n"])
def test_invalid_producer_accounting_never_submits_or_writes_ledger(args, monkeypatch, response):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        assert command[0] == "sacct"
        return SimpleNamespace(returncode=0, stdout=response, stderr="")
    monkeypatch.setattr("submit_lookahead_replay.subprocess.run", run)
    with pytest.raises(ValueError, match="Dependency"):
        submit(args)
    assert not (args.campaign / "manifests/lookahead_replay_ledger.json").exists()
    assert len(calls) == 1


@pytest.mark.parametrize("state", ["RUNNING", "COMPLETED", "UNKNOWN"])
def test_duplicate_or_unresolved_prior_audit_is_blocked(args, monkeypatch, state):
    def initial(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout="100|COMPLETED|0:0|end\n" if command[0] == "sacct" else "200\n", stderr="")
    monkeypatch.setattr("submit_lookahead_replay.subprocess.run", initial)
    submit(args)
    path = args.campaign / "manifests/lookahead_replay_ledger.json"
    original = path.read_bytes()
    def later(command, **kwargs):
        assert command[0] == "sacct" and command[4] == "200"
        return SimpleNamespace(returncode=0, stdout=f"200|{state}|0:0|end\n", stderr="")
    monkeypatch.setattr("submit_lookahead_replay.subprocess.run", later)
    with pytest.raises(ValueError, match="active, completed, or unreconciled"):
        submit(args)
    assert path.read_bytes() == original


def test_timeout_retry_preserves_prior_attempt_and_original_timings(args, monkeypatch):
    attempts = 0
    def run(command, **kwargs):
        nonlocal attempts
        if command[0] == "sacct":
            job = command[4]
            return SimpleNamespace(returncode=0, stdout=f"{job}|{'TIMEOUT' if job == '200' else 'COMPLETED'}|0:0|end\n", stderr="")
        attempts += 1
        return SimpleNamespace(returncode=0, stdout=f"{199 + attempts}\n", stderr="")
    monkeypatch.setattr("submit_lookahead_replay.subprocess.run", run)
    submit(args)
    result = submit(args)
    assert result["attempt"] == 2 and result["job_id"] == "201"
    assert result["prior_attempts_accounting"][0]["state"] == "TIMEOUT"
    ledger = json.loads((args.campaign / "manifests/lookahead_replay_ledger.json").read_text())
    assert len(ledger["attempts"]) == 2 and ledger["attempts"][0]["job_id"] == "200"


@pytest.mark.parametrize("stdout,returncode", [("", 1), ("submitted something unexpected", 0)])
def test_rejection_and_ambiguous_response_remain_durable(args, monkeypatch, stdout, returncode):
    def run(command, **kwargs):
        if command[0] == "sacct":
            return SimpleNamespace(returncode=0, stdout="100|COMPLETED|0:0|end\n", stderr="")
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr="submission diagnostic")
    monkeypatch.setattr("submit_lookahead_replay.subprocess.run", run)
    with pytest.raises(RuntimeError):
        submit(args)
    row = json.loads((args.campaign / "manifests/lookahead_replay_ledger.json").read_text())["attempts"][0]
    assert row["submission_status"] == ("rejected" if returncode else "ambiguous")
    assert row["dependencies"]["satisfied_afterok"] == ["100"]


@pytest.mark.parametrize("change,reason", [
    ("analysis_source", "Staged source differs"), ("runtime_source", "Staged source differs"),
    ("processor", "hash mismatch"), ("weights", "unmanifested"), ("report", "Both completed"),
    ("missing_dependency", "producer job"), ("same_source", "separate"),
])
def test_snapshot_asset_and_input_guards_run_before_submission(args, monkeypatch, change, reason):
    if change in {"analysis_source", "runtime_source"}:
        (getattr(args, change) / "full_batch runs/tools/core.py").write_text("changed")
    elif change == "processor":
        (args.processor_path / "config.json").write_text("changed")
    elif change == "weights":
        (args.processor_path / "model.safetensors").write_bytes(b"not allowed")
    elif change == "report":
        atomic_json(args.observer_reports[0], {"dtype": "bfloat16", "status": "failed", "diagnostic_only": True})
    elif change == "missing_dependency":
        args.afterok = []
    else:
        args.runtime_source, args.runtime_manifest = args.analysis_source, args.analysis_manifest
    monkeypatch.setattr("submit_lookahead_replay.subprocess.run", lambda *a, **k: pytest.fail("Unexpected submission/accounting"))
    with pytest.raises(ValueError, match=reason):
        submit(args)


def test_cpu_wrapper_has_no_gpu_request_and_propagates_term():
    script = (SLURM / "lookahead_replay.sbatch").read_text()
    assert "#SBATCH --cpus-per-task=4" in script and "#SBATCH --mem=16G" in script and "#SBATCH --time=03:00:00" in script
    assert "--gres" not in script and "--gpus" not in script and 'CUDA_VISIBLE_DEVICES=""' in script
    assert 'kill -TERM "$worker_pid"' in script and "Producer plan changed after audit submission" in script
    assert "Producer cell has not completed" in script and "--cell-directory" in script
    assert '"$python" -u' in script and "Virtual environment interpreter target changed" in script
