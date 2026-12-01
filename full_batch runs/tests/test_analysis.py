import json
import csv

import pytest

from artifacts import RunStore, atomic_json, digest, summarize
from analyze import build_coverage, collect, make_plots, write_csv


def write_run(root, method, elapsed, hardware="same", status="completed", *, stage="full",
              size=2, dataset="fixed", cohorts=None, config=None, status_fields=None):
    directory = root / f"batch_{size}" / hardware / stage / method
    identity = {"method": method, "batch_size": size, "hardware": hardware,
                "dataset_sha256": dataset, "stage": stage}
    if config is not None:
        identity["config"] = config
    cohorts = cohorts or [["a", "b"]]
    store = RunStore(directory, identity, cohorts)
    record = {"identity_hash": digest(identity), "elapsed_s": elapsed,
              "active_requests_per_decode_forward": {str(size): 1}, "questions": [],
              "peak_gpu_allocated_bytes": 1024**3, "peak_gpu_reserved_bytes": 2 * 1024**3}
    for q in cohorts[0]:
        record["questions"].append({"question_id": q, "expected_turns": 1, "turns": [
            {"turn_index": 0, "request_id": q, "token_ids": [1, 2], "new_tokens": 2, "text": "ok",
             "finish_reason": "length", "accepted_draft_tokens": None if method == "greedy" else 1,
             "verification_rounds": None if method == "greedy" else 1,
             "proposed_lengths": None if method == "greedy" else [3],
             "latency_s": elapsed, "ttft_s": 0.1, "tpot_s": elapsed - 0.1}]})
    store.save(0, record)
    store.status(status, **(status_fields or {}))
    if stage == "smoke" and status == "completed":
        atomic_json(directory / "validation.json", {"passed": True, "shared_decode_forward": True,
                                                   "shared_speculative_forward": method != "greedy"})
    return directory


def test_comparison_requires_same_hardware_and_uses_workload_time(tmp_path):
    write_run(tmp_path, "greedy", 4)
    write_run(tmp_path, "pld", 2)
    write_run(tmp_path, "pld", 1, hardware="different")
    write_run(tmp_path, "greedy", 1, hardware="unfinished", status="failed")
    rows = collect(tmp_path)
    assert len(rows) == 3
    matched = next(r for r in rows if r["method"] == "pld" and r["hardware_config_id"] == "same")
    assert matched["speedup_vs_same_batch_greedy"] == 2
    assert matched["output_length_ratio"] == 1
    assert matched["exact_token_match_turn_fraction"] == 1
    other = next(r for r in rows if r["hardware_config_id"] == "different")
    assert other["speedup_vs_same_batch_greedy"] is None


def _execution_metadata(directory, verifier, engine="e" * 64, cpu_threads=4):
    plan = json.loads((directory / "plan.json").read_text())
    plan["identity"].update(hardware="NVIDIA RTX A6000",
                            environment={"cpu_threads": cpu_threads},
                            source={"engine.py": engine, "run_cell.py": "r" * 64,
                                    "numerical_evidence.py": verifier})
    atomic_json(directory / "plan.json", plan)
    record = json.loads((directory / "cohort_0000.json").read_text())
    record["identity_hash"] = digest(plan["identity"])
    atomic_json(directory / "cohort_0000.json", record)


def test_validation_only_revision_reuses_identical_measured_greedy(tmp_path):
    old = write_run(tmp_path, "greedy", 4, hardware="validator-old")
    new = write_run(tmp_path, "pld", 2, hardware="validator-new")
    _execution_metadata(old, "a" * 64)
    _execution_metadata(new, "b" * 64)
    rows = collect(tmp_path)
    baseline, method = (next(row for row in rows if row["method"] == name) for name in ("greedy", "pld"))
    assert method["speedup_vs_same_batch_greedy"] == 2
    assert method["greedy_baseline_source"] == baseline["source"]
    assert method["greedy_baseline_hardware_config_id"] == "validator-old"
    assert method["performance_configuration_id"] == baseline["performance_configuration_id"]
    assert method["validation_source_sha256"] != baseline["validation_source_sha256"]


@pytest.mark.parametrize("change", ["engine", "cpu_threads"])
def test_validation_revision_never_hides_changed_execution(tmp_path, change):
    old = write_run(tmp_path, "greedy", 4, hardware="old")
    new = write_run(tmp_path, "pld", 2, hardware="new")
    _execution_metadata(old, "a" * 64)
    _execution_metadata(new, "b" * 64, **({"engine": "f" * 64} if change == "engine" else {"cpu_threads": 8}))
    method = next(row for row in collect(tmp_path) if row["method"] == "pld")
    assert method["speedup_vs_same_batch_greedy"] is None
    assert method["greedy_baseline_status"] == "missing"


def test_repeated_compatible_greedy_controls_are_not_cherry_picked(tmp_path):
    for name, elapsed in [("old", 4), ("another", 1)]:
        _execution_metadata(write_run(tmp_path, "greedy", elapsed, hardware=name), name)
    _execution_metadata(write_run(tmp_path, "pld", 2, hardware="new"), "new")
    method = next(row for row in collect(tmp_path) if row["method"] == "pld")
    assert method["greedy_baseline_status"] == "ambiguous"
    assert method["speedup_vs_same_batch_greedy"] is None


def test_raw_proposed_accepted_committed_rounds_and_unknown_metrics(tmp_path):
    directory = write_run(tmp_path, "pld", 2)
    row = collect(tmp_path)[0]
    assert row["total_proposed_tokens"] == 6
    assert row["total_accepted_draft_tokens"] == 2
    assert row["total_committed_tokens"] == 4
    assert row["total_verification_rounds"] == 2
    record = json.loads((directory / "cohort_0000.json").read_text())
    record.pop("peak_gpu_allocated_bytes")
    for question in record["questions"]:
        question["turns"][0].pop("proposed_lengths")
    atomic_json(directory / "cohort_0000.json", record)
    row = collect(tmp_path)[0]
    assert row["total_proposed_tokens"] is None and row["peak_gpu_allocated_bytes"] is None


@pytest.mark.parametrize("dataset,cohorts", [("different", None), ("fixed", [["b", "a"]])])
def test_comparison_requires_exact_dataset_and_cohort_order(tmp_path, dataset, cohorts):
    write_run(tmp_path, "greedy", 4)
    write_run(tmp_path, "pld", 2, dataset=dataset, cohorts=cohorts)
    assert next(row for row in collect(tmp_path) if row["method"] == "pld")["speedup_vs_same_batch_greedy"] is None


def test_coverage_has_66_cells_and_11_anchors_per_observed_hardware(tmp_path):
    write_run(tmp_path, "greedy", 4)
    write_run(tmp_path, "pld", 2, hardware="different", stage="testmini")
    rows = build_coverage(tmp_path)
    assert len(rows) == 2 * 77
    for hardware in ("same", "different"):
        assert sum(r["hardware_config_id"] == hardware and r["role"] == "requested_full_test" for r in rows) == 66
        assert sum(r["hardware_config_id"] == hardware and r["role"] == "batch_1_anchor" for r in rows) == 11
    pilot_only = next(r for r in rows if r["hardware_config_id"] == "different" and r["method"] == "pld" and r["batch_size"] == 2)
    assert pilot_only["status"] == "unattempted"
    assert pilot_only["tokens_per_second"] is None
    assert pilot_only["stage_gate_evidence"]["testmini"]["status"] == "completed"
    assert len(collect(tmp_path)) == 1


def test_failed_timings_never_enter_performance(tmp_path):
    write_run(tmp_path, "vispec", 0.1, status="failed", status_fields={
        "category": "observed_oom", "error": "Verification allocation failed", "last_operation": {"phase": "verify"}})
    smoke = write_run(tmp_path, "eagle", 0.2, stage="smoke", status="failed", status_fields={"error": "Token disagreement"})
    atomic_json(smoke / "validation.json", {"passed": False, "token_differences": [{"question_id": "a"}]})
    rows = build_coverage(tmp_path)
    oom = next(r for r in rows if r["method"] == "vispec" and r["batch_size"] == 2)
    blocked = next(r for r in rows if r["method"] == "eagle" and r["batch_size"] == 2)
    assert oom["status"] == "OOM" and "allocation" in oom["reason"]
    assert blocked["status"] == "blocked" and "correctness_failure" in blocked["reason"]
    assert oom["tokens_per_second"] is None and blocked["elapsed_s"] is None
    assert collect(tmp_path) == []


def test_full_completion_with_missing_expected_count_is_rejected(tmp_path):
    write_run(tmp_path, "greedy", 2, config={"splits": {"test": 600, "testmini": 60}})
    with pytest.raises(ValueError, match="question count"):
        collect(tmp_path)
    row = next(r for r in build_coverage(tmp_path) if r["method"] == "greedy" and r["batch_size"] == 2)
    assert row["status"] == "correctness_failure" and row["tokens_per_second"] is None


def test_completed_new_format_requires_matching_stage_gates(tmp_path):
    config = {"splits": {"test": 2, "testmini": 2}}
    write_run(tmp_path, "greedy", 2, config=config)
    def full_row():
        return next(r for r in build_coverage(tmp_path) if r["method"] == "greedy" and r["batch_size"] == 2)
    assert full_row()["status"] == "blocked"
    write_run(tmp_path, "greedy", 2, stage="smoke", config=config)
    write_run(tmp_path, "greedy", 2, stage="testmini", config=config)
    assert full_row()["status"] == "completed"
    assert full_row()["tokens_per_second"] == 2


def test_testmini_plan_in_full_folder_cannot_be_performance(tmp_path):
    directory = write_run(tmp_path, "greedy", 1)
    plan = json.loads((directory / "plan.json").read_text())
    plan["identity"]["stage"] = "testmini"
    atomic_json(directory / "plan.json", plan)
    record = json.loads((directory / "cohort_0000.json").read_text())
    record["identity_hash"] = digest(plan["identity"])
    atomic_json(directory / "cohort_0000.json", record)
    with pytest.raises(ValueError, match="non-full"):
        collect(tmp_path)


def test_csv_retains_status_nulls_and_nested_stage_evidence(tmp_path):
    rows = build_coverage(tmp_path)
    path = tmp_path / "coverage.csv"
    write_csv(path, rows)
    parsed = list(csv.DictReader(path.open()))
    assert len(parsed) == 77 and parsed[0]["tokens_per_second"] == ""
    assert parsed[0]["hardware_config_id"] == ""
    assert json.loads(parsed[0]["stage_gate_evidence"])["full"]["status"] == "unattempted"
    assert make_plots(rows, tmp_path / "plots") == []
    assert not (tmp_path / "plots").exists()


def test_analysis_rejects_forged_numerical_pass_and_retains_raw_differences(tmp_path):
    directory = write_run(tmp_path, "greedy", 1, stage="smoke")
    differences = [{"question_id": "a", "turn": 0, "first_difference_token": 1}]
    atomic_json(directory / "validation.json", {"passed": True, "status": "validated_numerical",
                "shared_decode_forward": True, "token_differences": differences,
                "numerical_evidence_passed": True, "bitwise_equivalent": False})
    row = next(row for row in build_coverage(tmp_path) if row["method"] == "greedy" and row["batch_size"] == 2)
    assert row["status"] == "blocked" and row["validation_status"] == "invalid"
    assert row["numerical_evidence_passed"] is False and row["token_difference_count"] == 1
    assert row["stage_gate_evidence"]["smoke"]["validation"]["token_differences"] == differences
    assert row["tokens_per_second"] is None and row["certificate_sha256"] is None


def test_performance_revalidates_certificate_and_surfaces_numerical_scope(tmp_path_factory):
    from test_pilot import numerical_result_cell
    tmp_path = tmp_path_factory.mktemp("an")
    store, original, certificate = numerical_result_cell(tmp_path)
    root = tmp_path / "results"
    for stage, count in (("testmini", 60), ("full", 600)):
        identity = {**store.identity, "stage": stage,
                    "dataset_sha256": "f" * 64 if stage == "full" else store.identity["dataset_sha256"]}
        groups = [[f"{stage}-{index}", f"{stage}-{index + 1}"] for index in range(0, count, 2)]
        destination = RunStore(root / "batch_2" / "configuration" / stage / "vispec", identity, groups)
        records = []
        for index, group in enumerate(groups):
            record = {"identity_hash": digest(identity), "elapsed_s": 1.0,
                      "active_requests_per_decode_forward": {"2": 1}, "questions": [
                        {"question_id": key, "expected_turns": 1, "turns": [
                            {"request_id": key, "turn_index": 0, "token_ids": [11, 99], "new_tokens": 2,
                             "finish_reason": "eos", "text": "fixture", "accepted_draft_tokens": None,
                             "verification_rounds": None}]} for key in group]}
            destination.save(index, record)
            records.append(record)
        summary = summarize(records)
        atomic_json(destination.directory / "summary.json", summary)
        destination.status("completed", **summary)
    row = collect(root)[0]
    assert row["validation_status"] == "validated_numerical" and row["validation_scope"] == "smoke"
    assert row["bitwise_equivalent"] is False and row["numerical_evidence_passed"] is True
    assert row["token_difference_count"] == len(original["token_differences"]) == 1
    assert len(row["certificate_sha256"]) == 64 and row["tokens_per_second"] == 4
    coverage = next(row for row in build_coverage(root) if row["method"] == "vispec" and row["batch_size"] == 2)
    assert coverage["status"] == "completed" and coverage["certificate_sha256"] == row["certificate_sha256"]
    # Even a JSON-preserving byte change must invalidate the bound certificate
    # on a later analysis invocation, rather than trusting saved passed flags.
    certificate.write_bytes(certificate.read_bytes() + b" ")
    with pytest.raises(ValueError, match="revalidated"):
        collect(root)
    failed = next(row for row in build_coverage(root) if row["method"] == "vispec" and row["batch_size"] == 2)
    assert failed["status"] == "blocked" and failed["numerical_evidence_passed"] is False
    assert failed["token_difference_count"] == 1 and failed["tokens_per_second"] is None
    assert failed["stage_gate_evidence"]["smoke"]["validation"]["token_differences"] == original["token_differences"]
