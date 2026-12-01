"""Runner transitions use fabricated fixture reports, never production evidence."""
import copy
import json
import shutil
from types import SimpleNamespace

import pytest

from artifacts import RunStore, atomic_json
import numerical_evidence as ne
import run_cell as runner
from test_numerical_evidence import fixture_bundle, write


def numerical_cell(root, method="vispec", batch=2):
    identity, validation, certificate = fixture_bundle(root, method, batch)
    plan = json.loads((root / "production" / "plan.json").read_text())
    store = RunStore(root / "production", identity, plan["cohorts"])
    # Runner summaries also require throughput counters, unlike the independent
    # verifier's minimal fixtures. Bind the resulting complete raw files again.
    for reference in certificate["production_records"]:
        path = root / reference["path"]
        record = json.loads(path.read_text())
        record["active_requests_per_decode_forward"] = {str(batch): 1}
        for question in record["questions"]:
            for turn in question["turns"]:
                turn.update(accepted_draft_tokens=None, verification_rounds=None)
        write(path, record)
        reference["sha256"] = ne._reference(path, root)["sha256"]
    certificate_path = write(root / "certificate.json", certificate)
    runner.preserve_original_validation(store, validation)
    store.status("failed", error="Original bitwise gate failed")
    return store, validation, certificate_path


def test_numerical_retry_preserves_all_original_bytes_and_revalidates_every_reuse(tmp_path, monkeypatch):
    store, original, certificate = numerical_cell(tmp_path)
    untouched = {path: path.read_bytes() for path in store.directory.glob("cohort_*.json")}
    original_path = store.directory / "original_validation.json"
    original_bytes = original_path.read_bytes()
    calls = []
    verify = ne.verify_numerical_evidence
    def checked(*args):
        calls.append(args)
        return verify(*args)
    monkeypatch.setattr(ne, "verify_numerical_evidence", checked)
    with pytest.raises(RuntimeError, match="Smoke failed"):
        runner.finish_smoke_validation(store)
    assert runner.resume_saved_smoke(store, "config", certificate, tmp_path)
    saved = json.loads((store.directory / "validation.json").read_text())
    assert saved["status"] == "validated_numerical" and saved["passed"]
    assert saved["structural_passed"] and not saved["bitwise_equivalent"]
    assert saved["numerical_evidence_passed"]
    for key in ("token_differences", "same_path_method_vs_greedy_differences",
                "unexplained_method_vs_greedy_differences", "serial_records", "greedy_serial_records"):
        assert saved[key] == original[key]
    assert original_path.read_bytes() == original_bytes
    assert all(path.read_bytes() == before for path, before in untouched.items())
    runner.require_complete(store.directory, store.identity, store.cohorts)
    runner.require_complete(store.directory, store.identity, store.cohorts)
    assert len(calls) == 3


@pytest.mark.parametrize("fault", ["certificate_bytes", "report_bytes", "report_missing", "original_bytes",
                                  "cohort_elapsed", "cohort_missing", "token_count", "hidden_difference",
                                  "status_count", "summary_elapsed", "evidence_path"])
def test_previously_completed_numerical_cell_fails_closed_after_tampering(tmp_path, fault):
    store, _, certificate = numerical_cell(tmp_path)
    runner.resume_saved_smoke(store, "config", certificate, tmp_path)
    if fault in {"certificate_bytes", "report_bytes", "report_missing"}:
        path = certificate if fault == "certificate_bytes" else tmp_path / "fp32" / "report.json"
        if fault == "report_missing":
            path.unlink()
        else:
            path.write_bytes(path.read_bytes() + b" ")
    elif fault == "original_bytes":
        path = store.directory / "original_validation.json"
        path.write_bytes(path.read_bytes() + b" ")
    elif fault in {"cohort_elapsed", "cohort_missing", "token_count"}:
        path = store.directory / "cohort_0000.json"
        if fault == "cohort_missing":
            path.unlink()
        else:
            record = json.loads(path.read_text())
            if fault == "cohort_elapsed":
                record["elapsed_s"] += 1
            else:
                record["questions"][0]["turns"][0]["new_tokens"] += 1
            atomic_json(path, record)
    elif fault in {"hidden_difference", "evidence_path"}:
        path = store.directory / "validation.json"
        validation = json.loads(path.read_text())
        if fault == "hidden_difference":
            validation["token_differences"] = []
        else:
            validation["numerical_evidence_binding"]["report_root"] = str(tmp_path / "missing")
        atomic_json(path, validation)
    else:
        path = store.directory / ("status.json" if fault == "status_count" else "summary.json")
        value = json.loads(path.read_text())
        value["generated_tokens" if fault == "status_count" else "elapsed_s"] += 1
        atomic_json(path, value)
    with pytest.raises((ValueError, FileNotFoundError)):
        runner.require_complete(store.directory, store.identity, store.cohorts)


def test_original_validation_cannot_be_replaced_with_fresh_serial_timings(tmp_path):
    store, validation, _ = numerical_cell(tmp_path)
    changed = copy.deepcopy(validation)
    changed["serial_records"][0]["elapsed_s"] += 1
    with pytest.raises(ValueError, match="immutable"):
        runner.preserve_original_validation(store, changed)


def test_certificate_cannot_bind_alternate_same_identity_cohort_timings(tmp_path):
    store, _, certificate_path = numerical_cell(tmp_path)
    certificate = json.loads(certificate_path.read_text())
    record = json.loads((store.directory / "cohort_0000.json").read_text())
    record["elapsed_s"] += 100
    alternate = write(tmp_path / "alternate.json", record)
    certificate["production_records"][0] = ne._reference(alternate, tmp_path)
    write(certificate_path, certificate)
    with pytest.raises((RuntimeError, ValueError)):
        runner.finish_smoke_validation(store, certificate_path, tmp_path)


def test_exact_path_needs_no_certificate_and_has_no_exception_label(tmp_path):
    store, _, _ = numerical_cell(tmp_path, "greedy", 1)
    records = runner.completed_records(store)
    original = runner.bound_original_validation(store)
    exact = runner.smoke_validation(store.identity, records, records, records)
    decision = runner.smoke_decision(store.identity, exact)
    assert original["token_differences"]
    assert decision["passed"] and decision["bitwise_equivalent"] and decision["status"] == "exact"
    assert not decision["numerical_evidence_passed"] and decision["numerical_evidence_binding"] is None


def test_certificate_cannot_override_failed_structure(tmp_path, monkeypatch):
    store, validation, certificate = numerical_cell(tmp_path)
    validation["shared_decode_forward"] = False
    monkeypatch.setattr(ne, "verify_numerical_evidence", lambda *args: {"passed": True})
    decision = runner.smoke_decision(store.identity, validation, certificate, tmp_path)
    assert not decision["passed"] and not decision["structural_passed"] and decision["status"] == "failed"


def test_documented_inherited_path_remains_passed_but_never_bitwise_exact(tmp_path):
    store, validation, _ = numerical_cell(tmp_path)
    validation.update(token_differences=[], unexplained_method_vs_greedy_differences=[],
                      same_path_method_vs_greedy_differences=[{"question_id": "q", "turn": 0}])
    decision = runner.smoke_decision({**store.identity, "method": "sam"}, validation)
    assert decision["passed"] and decision["status"] == "validated_inherited"
    assert decision["documented_inherited_differences_checked"] and not decision["bitwise_equivalent"]
    assert not decision["numerical_evidence_passed"]


def test_cli_accepts_explicit_and_environment_evidence_paths(tmp_path, monkeypatch):
    argv = ["run_cell", "--dataset-root", str(tmp_path), "--revision", "a" * 40,
            "--method", "greedy", "--batch-size", "2", "--stage", "smoke"]
    captured = []
    monkeypatch.setattr(runner, "execute", captured.append)
    monkeypatch.setenv("VLM_NUMERICAL_CERTIFICATE", str(tmp_path / "environment.json"))
    monkeypatch.setenv("VLM_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("VLM_NUMERICAL_CERTIFICATE_DIR", str(tmp_path / "certificates"))
    monkeypatch.setattr("sys.argv", argv)
    runner.main()
    assert captured[-1].numerical_certificate == tmp_path / "environment.json"
    assert captured[-1].evidence_root == tmp_path
    assert captured[-1].numerical_certificate_dir == tmp_path / "certificates"
    monkeypatch.setattr("sys.argv", argv + ["--numerical-certificate", str(tmp_path / "explicit.json")])
    runner.main()
    assert captured[-1].numerical_certificate == tmp_path / "explicit.json"


def test_certificate_directory_is_scoped_and_explicit_path_wins(tmp_path):
    args = SimpleNamespace(numerical_certificate=None, numerical_certificate_dir=tmp_path,
                           batch_size=2, method="vispec")
    assert runner.selected_numerical_certificate(args, "config") is None
    path = write(tmp_path / "config" / "batch_2" / "vispec.json", {})
    assert runner.selected_numerical_certificate(args, "config") == path
    assert runner.selected_numerical_certificate(args, "different") is None
    args.numerical_certificate = tmp_path / "explicit.json"
    assert runner.selected_numerical_certificate(args, "config") == args.numerical_certificate


def test_transferred_campaign_revalidates_with_original_location_unavailable(tmp_path):
    root = tmp_path / "original"
    store, _, certificate = numerical_cell(root)
    runner.resume_saved_smoke(store, "config", certificate, root)
    validation = json.loads((store.directory / "validation.json").read_text())
    assert validation["numerical_evidence_binding"]["certificate_path"] == "certificate.json"
    assert validation["numerical_evidence_binding"]["report_root"] == ".."
    destination = tmp_path / "transferred"
    shutil.copytree(root, destination)
    root.rename(tmp_path / "unavailable")
    saved = runner.validate_saved_smoke(destination / "production", store.identity, store.cohorts)
    assert saved == validation and saved["numerical_evidence_passed"]


@pytest.mark.parametrize("claim", ["exact", "difference", "numerical"])
def test_legacy_compatibility_cannot_waive_any_difference(tmp_path, claim):
    store, _, _ = numerical_cell(tmp_path)
    (store.directory / "original_validation.json").unlink()
    validation = {"passed": True, "shared_decode_forward": True, "shared_speculative_forward": True}
    if claim == "difference":
        validation["token_differences"] = [{"question_id": "q"}]
    elif claim == "numerical":
        validation["numerical_evidence_passed"] = True
    atomic_json(store.directory / "validation.json", validation)
    if claim == "exact":
        saved = runner.validate_saved_smoke(store.directory, store.identity, store.cohorts)
        assert saved["status"] == "exact" and not saved["numerical_evidence_passed"]
    else:
        with pytest.raises(ValueError, match="Legacy smoke"):
            runner.validate_saved_smoke(store.directory, store.identity, store.cohorts)


@pytest.mark.parametrize("fault", [None, "wrong_prefix", "incomplete_serial"])
def test_legacy_inherited_exception_requires_complete_recomputed_guard_evidence(tmp_path, fault):
    identity = {"method": "pld", "batch_size": 1, "stage": "smoke"}
    record = {"identity_hash": runner.digest(identity), "elapsed_s": 1.0,
              "active_requests_per_decode_forward": {"1": 1},
              "trace": [{"phase": "prefill", "turn_index": 0, "request_ids": ["q"], "prompt_lengths": [2],
                         "projection_check": {"checked": True, "passed": True}}],
              "questions": [{"question_id": "q", "image_sha256": "image", "expected_turns": 1, "turns": [{
                  "request_id": "q", "turn_index": 0, "token_ids": [1] * 64, "new_tokens": 64,
                  "accepted_draft_tokens": 0, "verification_rounds": 64,
                  "finish_reason": "upstream_pld_repetition_guard"}]}]}
    greedy = copy.deepcopy(record)
    greedy["questions"][0]["turns"][0].update(token_ids=[1] * 80 + [2], new_tokens=81, finish_reason="length")
    store = RunStore(tmp_path, identity, [["q"]])
    store.save(0, record)
    validation = runner.smoke_validation(identity, [record], [record], [greedy])
    assert validation["passed"] and validation["same_path_method_vs_greedy_differences"]
    if fault == "wrong_prefix":
        validation["greedy_serial_records"][0]["questions"][0]["turns"][0]["token_ids"][0] = 8
    elif fault == "incomplete_serial":
        validation["serial_records"] = []
    atomic_json(tmp_path / "validation.json", validation)
    if fault:
        with pytest.raises(ValueError):
            runner.validate_saved_smoke(tmp_path, identity, store.cohorts)
    else:
        result = runner.validate_saved_smoke(tmp_path, identity, store.cohorts)
        assert result["status"] == "validated_inherited" and not result["bitwise_equivalent"]
        assert result["documented_inherited_differences_checked"] and not result["numerical_evidence_passed"]


def test_execute_numerical_retry_and_completed_reuse_never_load_target(tmp_path_factory, monkeypatch):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    tmp_path = tmp_path_factory.mktemp("n")
    fixture_store, validation, certificate = numerical_cell(tmp_path / "fixture", "greedy")
    original_records = runner.completed_records(fixture_store)
    fixture_env = fixture_store.identity["environment"]
    monkeypatch.setattr(runner, "OUTPUT_ROOT", tmp_path / "results")
    monkeypatch.setattr(runner, "environment", lambda: {
        **fixture_env, "cuda_available": True, "selected_gpu_uuid": "GPU-fixture",
        "backend_flags": fixture_store.identity["backend_flags"],
    })
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    config = json.loads((runner.ROOT / "config.json").read_text())
    samples = [{"id": row["question_id"]} for record in original_records for row in record["questions"]]
    # Dataset count is checked before the deterministic six-question selection.
    monkeypatch.setattr(runner, "load_samples", lambda path: (
        [*samples, *([samples[0]] * (config["splits"]["testmini"] - len(samples)))], "d" * 64))
    monkeypatch.setattr(runner, "smoke_samples", lambda rows, batch: samples)
    stores = []
    def prepared_store(directory, identity, cohorts):
        store = RunStore(directory, identity, cohorts)
        if not store.completed():
            for index, record in enumerate(copy.deepcopy(original_records)):
                record["identity_hash"] = runner.digest(identity)
                store.save(index, record)
            runner.preserve_original_validation(store, validation)
            store.status("failed", error="Original bitwise check")
        stores.append(store)
        return store
    monkeypatch.setattr(runner, "RunStore", prepared_store)
    verify_calls = []
    # Full verifier integrity is exercised above; this test isolates entrypoint
    # ordering and confirms neither certification nor reuse calls inference.
    def verified(*args):
        verify_calls.append(args)
        return {"passed": True, "classification": "validated_numerical", "reasons": []}
    monkeypatch.setattr(ne, "verify_numerical_evidence", verified)
    def forbidden(*args, **kwargs):
        pytest.fail("Saved numerical evidence must be checked before model/processor load or generation")
    monkeypatch.setattr(Qwen2_5_VLForConditionalGeneration, "from_pretrained", forbidden)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", forbidden)
    monkeypatch.setattr(runner, "run_cohort", forbidden)
    args = SimpleNamespace(dataset_root=tmp_path / "data", revision="a" * 40, method="greedy", batch_size=2,
                           stage="smoke", upstream_root=None, checkpoint_manifest=None,
                           numerical_certificate=certificate, evidence_root=tmp_path / "fixture")
    runner.execute(args)
    assert json.loads((stores[0].directory / "status.json").read_text())["status"] == "completed"
    runner.execute(args)
    assert len(verify_calls) == 2
