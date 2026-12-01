"""Reference CLI/identity checks; no GPU inference and no gate changes."""
import copy
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from diagnose_offload import (SUCCESS, bind_reference_identity, matching_reference,
                               check_prior_calibration, parse_args, reference)


def test_calibration_is_full_b2_fp32_and_larger_runs_need_a_proof():
    args = parse_args(["campaign", "source", "--calibrate"])
    assert args.batch_size == 2 and args.max_new_tokens == 1024
    assert args.dtype == "float32" and args.split == "testmini"
    assert set(args.methods) == {"vispec", "eagle"}
    assert parse_args(["campaign", "source", "--calibrate", "--methods", "eagle", "vispec"]).methods == ["vispec", "eagle"]
    later = parse_args(["campaign", "source", "--batch-size", "32", "--calibration-proof", "proof.json"])
    assert later.split == "testmini" and later.calibration_proof == Path("proof.json")
    assert SUCCESS != "completed"  # Archived ordinary _provenance must reject it.


@pytest.mark.parametrize("extra", [[], ["--calibrate", "--batch-size", "32"],
    ["--calibrate", "--max-new-tokens", "16"], ["--batch-size", "32"],
    ["--calibrate", "--methods", "vispec"], ["--calibrate", "--methods", "vispec", "vispec"],
    ["--batch-size", "64", "--calibration-proof", "proof.json"]])
def test_cli_rejects_incomplete_or_short_calibration(extra):
    with pytest.raises(SystemExit):
        parse_args(["campaign", "source", *extra])


def test_identity_wrapper_binds_policy_without_mutating_original_and_restores_on_error():
    observed = []
    policy = {"kind": "test-only-residency"}
    phases = []

    @contextmanager
    def phase(**entry):
        phases.append(entry)
        yield

    offload = SimpleNamespace(policy=policy, phase=phase)

    def original(*args, **kwargs):
        observed.append(args[7])
        raise RuntimeError("simulated incomplete cohort")

    canonical = SimpleNamespace(run_cohort_set=original)
    identity = {"method": "vispec"}
    with pytest.raises(RuntimeError, match="incomplete cohort"):
        with bind_reference_identity(canonical, offload):
            canonical.run_cohort_set(None, None, None, None, "vispec", "batch", None,
                                     identity, None, None, None)
    assert canonical.run_cohort_set is original
    assert identity == {"method": "vispec"}
    expected_phase = {"scope": "vispec_batch", "method": "vispec", "label": "batch", "mode": "offloaded"}
    assert phases == [expected_phase]
    assert observed == [{"method": "vispec", "reference_memory_policy": policy,
                         "reference_memory_phase": expected_phase}]


def test_larger_reference_cannot_change_calibrated_policy_runtime_or_sources():
    report = {key: {"marker": key} for key in (
        "reference_memory_policy", "reference_sources", "source_sha256", "processor_config", "config", "backend_flags",
        "dataset_sha256", "stop_ids", "pad_id", "attention_implementation", "repetition_penalty")}
    report.update(environment={key: key for key in (
        "python", "torch", "transformers", "cuda", "hardware", "cpu_threads")},
        target={"repo_id": "target", "revision": "pinned"})
    matching_reference(report, copy.deepcopy(report))
    for field in ["reference_memory_policy", "reference_sources", "source_sha256", "dataset_sha256",
                  "stop_ids", "pad_id", "attention_implementation", "repetition_penalty"]:
        altered = copy.deepcopy(report)
        altered[field] = {}
        with pytest.raises(ValueError, match="Calibrated reference changed"):
            matching_reference(report, altered)
    altered = copy.deepcopy(report)
    altered["environment"]["cpu_threads"] = "unmatched"
    with pytest.raises(ValueError, match="runtime changed"):
        matching_reference(report, altered)


def test_reference_records_exact_bytes_and_rejects_escape(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    file = root / "evidence.json"
    file.write_bytes(b'{"actual":true}\n')
    bound = reference(file, root)
    assert bound["path"] == "evidence.json" and bound["bytes"] == 16
    file.write_bytes(b'{"actual":false}\n')
    assert reference(file, root)["sha256"] != bound["sha256"]
    with pytest.raises(ValueError, match="inside the evidence root"):
        reference(file, tmp_path / "other")


def test_prior_calibration_replays_in_isolated_verifier_process_and_rechecks_report(tmp_path, monkeypatch):
    import subprocess
    report = tmp_path / "report.json"
    report.write_text('{"actual":"immutable"}', encoding="utf-8")
    proof = tmp_path / "proof.json"
    proof.write_text(json.dumps({"calibration_report": reference(report, tmp_path)}), encoding="utf-8")
    commands = []

    def checked(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout='{"passed":true}', stderr="")

    monkeypatch.setattr(subprocess, "run", checked)
    verified = {}
    assert check_prior_calibration(proof, tmp_path, verified) == {"actual": "immutable"}
    assert verified == reference(proof, tmp_path)
    assert Path(commands[0][1]).name == "offload_evidence.py"
    assert commands[0][-2:] == ["--proof", str(proof)]
    report.write_text('{"actual":"changed"}', encoding="utf-8")
    with pytest.raises(ValueError, match="binding changed"):
        check_prior_calibration(proof, tmp_path)


def test_prior_proof_replacement_during_replay_is_rejected(tmp_path, monkeypatch):
    import subprocess
    proof = tmp_path / "proof.json"
    proof.write_text('{"original":true}', encoding="utf-8")

    def changed(command, **kwargs):
        proof.write_text('{"replacement":true}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout='{"passed":true}', stderr="")

    monkeypatch.setattr(subprocess, "run", changed)
    with pytest.raises(ValueError, match="changed during independent replay"):
        check_prior_calibration(proof, tmp_path)
