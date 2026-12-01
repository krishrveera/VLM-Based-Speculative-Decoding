import json
import csv
from pathlib import Path
import tempfile

import pytest

from artifacts import RunStore, atomic_json, digest, summarize
from analyze import build_coverage, build_performance_coverage, collect, make_plots, write_csv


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


def test_completed_lookahead_waits_for_full_ancestry_even_with_smoke_and_mini(tmp_path):
    root = tmp_path / "results"
    directory = write_run(root, "lookahead", 2)
    write_run(root, "lookahead", 0.1, stage="smoke")
    write_run(root, "lookahead", 0.2, stage="testmini")
    with pytest.raises(ValueError, match="independent full Lookahead ancestry"):
        collect(root)
    row = _canonical_cell(build_coverage(root), "lookahead")
    assert row["status"] == "blocked" and row["tokens_per_second"] is None
    assert row["stage_gate_evidence"]["full"]["raw_status"] == "completed"
    assert row["stage_gate_evidence"]["smoke"]["status"] == "completed"
    assert json.loads((directory / "status.json").read_text())["status"] == "completed"
    canonical = _canonical_cell(build_performance_coverage(root), "lookahead")
    assert canonical["status"] == "blocked" and canonical["completed_run_count"] == 0


def test_unbound_lookahead_proof_cannot_admit_timing(tmp_path):
    root = tmp_path / "results"
    write_run(root, "lookahead", 2)
    proof = root / "analysis/lookahead_ancestry/same/batch_2/full.json"
    atomic_json(proof, {"schema_version": 1, "diagnostic_only": True,
                        "status": "completed", "passed": True})
    row = _canonical_cell(build_coverage(root), "lookahead")
    assert row["status"] == "blocked" and row["tokens_per_second"] is None
    assert row["stage_gate_evidence"]["full"]["lookahead_ancestry"]["passed"] is False


@pytest.fixture
def lookahead_campaign():
    # Windows sandbox temp roots can exceed MAX_PATH with canonical proof paths.
    parent = Path(__file__).resolve().parents[2] / "third_party"
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="la-analysis-", dir=parent) as directory:
        yield Path(directory)


def _lookahead_with_bound_proof(campaign):
    from test_lookahead_full_replay import valid_proof
    root = campaign / "results"
    directory = write_run(root, "lookahead", 2)
    proof = valid_proof(directory, campaign)
    identity = json.loads((directory / "plan.json").read_text())["identity"]
    for stage in ("smoke", "testmini"):
        gate = write_run(root, "lookahead", 0.1, stage=stage)
        plan = json.loads((gate / "plan.json").read_text())
        plan["identity"] = {**identity, "stage": stage}
        atomic_json(gate / "plan.json", plan)
        record = json.loads((gate / "cohort_0000.json").read_text())
        record["identity_hash"] = digest(plan["identity"])
        atomic_json(gate / "cohort_0000.json", record)
    return root, directory, proof


def test_bound_full_lookahead_replay_admits_only_its_verified_measurement(lookahead_campaign):
    root, directory, proof = _lookahead_with_bound_proof(lookahead_campaign)
    row = _canonical_cell(build_coverage(root), "lookahead")
    assert row["status"] == "completed" and row["tokens_per_second"] == 4
    assert row["lookahead_ancestry_proof"]["passed"] is True
    assert row["lookahead_ancestry_proof"]["proof"] == str(proof)
    assert _canonical_cell(build_performance_coverage(root), "lookahead")["status"] == "completed"
    assert collect(root)[0]["lookahead_ancestry_proof"]["replay"]["checked_turns"] == 2


@pytest.mark.parametrize("change", ["raw_timing", "calibration", "checker", "rehashed_sibling", "missing_turn"])
def test_stale_or_tampered_lookahead_proof_excludes_performance(lookahead_campaign, change):
    root, directory, proof_path = _lookahead_with_bound_proof(lookahead_campaign)
    proof = json.loads(proof_path.read_text())
    if change == "raw_timing":
        path = directory / "cohort_0000.json"
        record = json.loads(path.read_text())
        record["elapsed_s"] += 1
        atomic_json(path, record)
    elif change == "calibration":
        atomic_json(lookahead_campaign / proof["calibration"][0]["inputs"][0]["path"], {"changed": True})
    elif change == "checker":
        proof["checker_sha256"] = "0" * 64
    else:
        record = proof["records"][0]
        if change == "missing_turn":
            record["turn_proofs"].pop()
        else:
            turn = record["turn_proofs"][0]
            turn["round_proofs"][0]["ancestor_bits"][2] = 5
            turn["proposal_chain_sha256"] = digest(turn["round_proofs"])
        record["turns_sha256"] = digest(record["turn_proofs"])
    atomic_json(proof_path, proof)
    row = _canonical_cell(build_coverage(root), "lookahead")
    assert row["status"] == "blocked" and row["tokens_per_second"] is None
    assert row["stage_gate_evidence"]["full"]["raw_status"] == "completed"
    canonical = _canonical_cell(build_performance_coverage(root), "lookahead")
    assert canonical["status"] == "blocked" and canonical["completed_run_count"] == 0


def test_bound_lookahead_sibling_failure_is_a_correctness_failure(lookahead_campaign):
    from test_lookahead_full_replay import BranchCache, turn
    from lookahead_full_replay import AncestryFailure, replay_turn, reference
    root, directory, proof_path = _lookahead_with_bound_proof(lookahead_campaign)
    path = directory / "cohort_0000.json"
    record = json.loads(path.read_text())
    bad = turn((10, 11, 12, 13, 99), (3,))
    bad["request_id"] = record["questions"][0]["question_id"]
    record["questions"][0]["turns"] = [bad]
    atomic_json(path, record)
    with pytest.raises(AncestryFailure) as raised:
        replay_turn(BranchCache, [1, 2], bad, {99}, 1024)
    proof = json.loads(proof_path.read_text())
    proof.update(status="correctness_failure", passed=False, records=[], checked_questions=0,
                 checked_turns=0, checked_rounds=0, failing_cohort=reference(path, lookahead_campaign),
                 failure=raised.value.witness, error=str(raised.value))
    atomic_json(proof_path, proof)
    row = _canonical_cell(build_coverage(root), "lookahead")
    assert row["status"] == "correctness_failure" and row["tokens_per_second"] is None
    assert "does not follow its actual tree ancestry" in row["reason"]
    assert _canonical_cell(build_performance_coverage(root), "lookahead")["status"] == "correctness_failure"


def _lookahead_block_fixture(campaign):
    import hashlib
    from analyze import performance_family_identity
    from test_lookahead_full_replay import BranchCache, turn, valid_proof
    from lookahead_full_replay import AncestryFailure, replay_turn, reference
    root, refs = campaign / "results", []
    for size in (1, 2, 4):
        cell = write_run(root, "lookahead", 2, size=size, cohorts=[["a"]] if size == 1 else None)
        proof_path = valid_proof(cell, campaign)
        path = cell / "cohort_0000.json"
        record = json.loads(path.read_text())
        bad = turn((10, 11, 12, 13, 99), (3,))
        bad["request_id"] = record["questions"][0]["question_id"]
        record["questions"][0]["turns"] = [bad]
        atomic_json(path, record)
        with pytest.raises(AncestryFailure) as raised:
            replay_turn(BranchCache, [1, 2], bad, {99}, 1024)
        proof = json.loads(proof_path.read_text())
        proof.update(status="correctness_failure", passed=False, records=[], checked_questions=0,
                     checked_turns=0, checked_rounds=0, failing_cohort=reference(path, campaign),
                     failure=raised.value.witness, error=str(raised.value))
        atomic_json(proof_path, proof)
        refs.append({"batch_size": size, "cell": cell.relative_to(campaign).as_posix(),
                     "proof": proof_path.relative_to(campaign).as_posix(),
                     "proof_sha256": hashlib.sha256(proof_path.read_bytes()).hexdigest()})
    identity = json.loads((cell / "plan.json").read_text())["identity"]
    block = {"schema_version": 1, "kind": "lookahead_execution_block", "method": "lookahead",
             "blocked_batches": [8, 16, 32, 64], "execution_identity": performance_family_identity(identity),
             "full_dataset_sha256": identity["dataset_sha256"],
             "lookahead_adapter_sha256": identity["source"]["lookahead_adapter.py"],
             "upstream_revision": identity["config"]["upstream_commit"], "failure_proofs": refs}
    path = root / "analysis/lookahead_ancestry/block-unrun.json"
    atomic_json(path, block)
    return root, path, identity


def test_lookahead_execution_hold_distinguishes_observed_failure_from_unrun(lookahead_campaign):
    root, _, _ = _lookahead_block_fixture(lookahead_campaign)
    rows = build_coverage(root)
    for size in (1, 2, 4):
        row = next(r for r in rows if r["method"] == "lookahead" and r["batch_size"] == size)
        assert row["status"] == "correctness_failure"
    for size in (8, 16, 32, 64):
        row = next(r for r in rows if r["method"] == "lookahead" and r["batch_size"] == size)
        assert row["status"] == "blocked" and row["tokens_per_second"] is None
        assert row["stage_gate_evidence"]["full"]["status"] == "unattempted"
        assert row["lookahead_execution_block"]["valid"] is True
        assert "not an observed correctness failure" in row["reason"]
    assert next(r for r in rows if r["method"] == "greedy" and r["batch_size"] == 8)["status"] == "unattempted"
    canonical = build_performance_coverage(root, rows)
    assert next(r for r in canonical if r["method"] == "lookahead" and r["batch_size"] == 8)["status"] == "blocked"


@pytest.mark.parametrize("rebind", [False, True])
def test_lookahead_execution_hold_rejects_tampered_failure_proof(lookahead_campaign, rebind):
    import hashlib
    from analyze import lookahead_execution_block
    root, block_path, _ = _lookahead_block_fixture(lookahead_campaign)
    block = json.loads(block_path.read_text())
    ref = block["failure_proofs"][0]
    proof_path = lookahead_campaign / ref["proof"]
    proof = json.loads(proof_path.read_text())
    proof["failure"]["tree_mask"][3] = [1, 1, 1, 1]
    proof["failure"]["tree_depths"][3] = 3
    atomic_json(proof_path, proof)
    if rebind:
        ref["proof_sha256"] = hashlib.sha256(proof_path.read_bytes()).hexdigest()
        atomic_json(block_path, block)
    assert lookahead_execution_block(root)["valid"] is False
    row = next(r for r in build_coverage(root) if r["method"] == "lookahead" and r["batch_size"] == 8)
    assert row["status"] == "unattempted" and "lookahead_execution_block" not in row


@pytest.mark.parametrize("change", ["adapter", "hardware", "dataset"])
def test_lookahead_execution_hold_excludes_other_implementation_or_workload(lookahead_campaign, change):
    root, _, identity = _lookahead_block_fixture(lookahead_campaign)
    cell = write_run(root, "greedy", 2, hardware="other")
    other = {**identity, "method": "greedy", "batch_size": 2, "source": dict(identity["source"])}
    if change == "adapter":
        other["source"]["lookahead_adapter.py"] = "b" * 64
    elif change == "hardware":
        other["hardware"] = "another GPU"
    else:
        other["dataset_sha256"] = "another full dataset"
    plan = json.loads((cell / "plan.json").read_text())
    plan["identity"] = other
    atomic_json(cell / "plan.json", plan)
    raw = json.loads((cell / "cohort_0000.json").read_text())
    raw["identity_hash"] = digest(other)
    atomic_json(cell / "cohort_0000.json", raw)
    row = next(r for r in build_coverage(root) if r["method"] == "lookahead"
               and r["batch_size"] == 8 and r["hardware_config_id"] == "other")
    assert row["status"] == "unattempted" and "lookahead_execution_block" not in row


def test_campaign_scope_retires_b64_without_changing_saved_evidence(tmp_path, monkeypatch):
    import analyze
    root = tmp_path / "results"
    retained = write_run(root, "greedy", 2, size=64)
    write_run(root, "greedy", 3, size=32)
    raw_status = (retained / "status.json").read_bytes()
    scope = {"schema_version": 1, "requested_batch_sizes": [2, 4, 8, 16, 32],
             "anchor_batch_sizes": [1], "retired_batch_sizes": [64],
             "reason": "User capped the main sweep at batch32", "effective_at_utc": "2026-12-01T16:30:00Z"}
    atomic_json(root / "analysis/campaign_scope.json", scope)
    rows = build_coverage(root)
    retired = next(r for r in rows if r["method"] == "greedy" and r["batch_size"] == 64)
    assert retired["status"] == "out_of_scope" and retired["tokens_per_second"] is None
    assert retired["status_before_scope_change"] == "completed"
    assert retired["stage_gate_evidence"]["full"]["status"] == "completed"
    assert (retained / "status.json").read_bytes() == raw_status
    assert next(r for r in rows if r["method"] == "greedy" and r["batch_size"] == 32)["status"] == "completed"
    canonical = build_performance_coverage(root, rows)
    assert all(r["status"] == "out_of_scope" for r in canonical if r["batch_size"] == 64)
    calls = []
    monkeypatch.setattr(analyze, "make_plots", lambda rows, directory, batch_sizes: calls.append(batch_sizes) or [])
    monkeypatch.setattr("sys.argv", ["analyze", "--root", str(root), "--plots"])
    analyze.main()
    saved = json.loads((root / "analysis/performance_coverage.json").read_text())
    assert saved["requested_full_cells_per_performance_family"] == 55
    assert saved["batch_1_anchors_per_performance_family"] == 11
    assert calls == [[1, 2, 4, 8, 16, 32]]
    assert b"\r\n" not in (root / "analysis/coverage.csv").read_bytes()


def test_invalid_campaign_scope_cannot_silently_hide_cells(tmp_path):
    from analyze import campaign_scope
    atomic_json(tmp_path / "analysis/campaign_scope.json", {
        "schema_version": 1, "requested_batch_sizes": [2, 4, 8, 16, 32, 64],
        "anchor_batch_sizes": [1], "retired_batch_sizes": [64],
        "reason": "invalid overlap", "effective_at_utc": "2026-12-01T16:30:00Z"})
    with pytest.raises(ValueError, match="reporting-scope"):
        campaign_scope(tmp_path)


def test_plot_identifies_model_precision_gpu_and_measured_workload(tmp_path):
    row = {"status": "completed", "method": "greedy", "batch_size": 2,
           "performance_configuration_id": "family123", "target_model": "Qwen/Qwen2.5-VL-7B-Instruct",
           "parameter_dtypes": ["torch.bfloat16"], "gpu_name": "NVIDIA RTX A6000",
           "completed_questions": 600, "completed_turns": 723, "tokens_per_second": 40}
    paths = make_plots([row], tmp_path / "plots")
    assert len(paths) == 1
    svg = (tmp_path / "plots/family123-tokens_per_second.svg").read_text(encoding="utf-8")
    for label in ("Qwen2.5-VL-7B-Instruct", "BF16", "NVIDIA RTX A6000", "600 questions / 723 turns",
                  "Performance family family123", "Aggregate output tokens / second"):
        assert label in svg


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


def _canonical_cell(rows, method, size=2):
    return next(row for row in rows if row["method"] == method and row["batch_size"] == size)


def test_canonical_family_coalesces_validator_only_revisions_and_preserves_raw_sources(tmp_path):
    _execution_metadata(write_run(tmp_path, "greedy", 4, hardware="r10"), "old-validator")
    _execution_metadata(write_run(tmp_path, "vispec", 2, hardware="r13"), "new-validator")
    raw = build_coverage(tmp_path)
    rows = build_performance_coverage(tmp_path, raw)
    assert len(raw) == 154 and len(rows) == 77
    assert sum(row["role"] == "requested_full_test" for row in rows) == 66
    greedy, method = (_canonical_cell(rows, name) for name in ("greedy", "vispec"))
    assert greedy["status"] == method["status"] == "completed"
    assert method["performance_configuration_id"] == greedy["performance_configuration_id"]
    assert method["hardware_config_id"] == "r13"
    assert method["hardware_config_ids"] == ["r10", "r13"]
    assert method["speedup_vs_same_batch_greedy"] == 2
    assert method["greedy_baseline_source"] == greedy["source"]
    assert method["validation_source_sha256"] == "new-validator"
    assert {item["hardware_config_id"] for item in method["source_history"]} == {"r10", "r13"}
    assert len(method["raw_config_history"]) == 2
    assert method["stage_gate_evidence_by_raw_config"]["r13"]["full"]["status"] == "completed"
    assert collect(tmp_path)[1]["source"] in method["completed_run_sources"]


@pytest.mark.parametrize("change", ["engine", "hardware", "cpu_threads"])
def test_canonical_families_keep_execution_or_hardware_changes_separate(tmp_path, change):
    _execution_metadata(write_run(tmp_path, "greedy", 4, hardware="r10"), "old")
    directory = write_run(tmp_path, "vispec", 2, hardware="r13")
    _execution_metadata(directory, "new", **({"engine": "x" * 64} if change == "engine" else
                                             {"cpu_threads": 8} if change == "cpu_threads" else {}))
    if change == "hardware":
        plan = json.loads((directory / "plan.json").read_text())
        plan["identity"]["hardware"] = "NVIDIA H100 80GB HBM3"
        atomic_json(directory / "plan.json", plan)
        record = json.loads((directory / "cohort_0000.json").read_text())
        record["identity_hash"] = digest(plan["identity"])
        atomic_json(directory / "cohort_0000.json", record)
    rows = build_performance_coverage(tmp_path)
    assert len(rows) == 154
    assert len({row["performance_configuration_id"] for row in rows}) == 2
    method = next(row for row in rows if row["method"] == "vispec" and row["status"] == "completed")
    assert method["speedup_vs_same_batch_greedy"] is None


def test_duplicate_completed_cells_are_ambiguous_without_fastest_or_average(tmp_path):
    for revision, elapsed in (("old", 20), ("new", 1)):
        _execution_metadata(write_run(tmp_path, "vispec", elapsed, hardware=revision), revision)
    rows = build_performance_coverage(tmp_path)
    method = _canonical_cell(rows, "vispec")
    assert len(rows) == 77 and method["status"] == "ambiguous"
    assert method["completed_run_count"] == 2 and len(method["completed_run_sources"]) == 2
    assert method["elapsed_s"] is None and method["tokens_per_second"] is None
    assert method["hardware_config_id"] is None and method["source"] is None
    assert len(collect(tmp_path)) == 2
    assert make_plots(rows, tmp_path / "plots") == []
    assert make_plots(collect(tmp_path), tmp_path / "raw-plots") == []


def test_duplicate_controls_clear_canonical_comparisons_even_when_raw_config_has_a_control(tmp_path):
    for revision, elapsed in (("old", 20), ("new", 4)):
        _execution_metadata(write_run(tmp_path, "greedy", elapsed, hardware=revision), revision)
    _execution_metadata(write_run(tmp_path, "vispec", 2, hardware="new"), "new")
    raw_method = next(row for row in collect(tmp_path) if row["method"] == "vispec")
    assert raw_method["speedup_vs_same_batch_greedy"] == 2
    rows = build_performance_coverage(tmp_path)
    assert _canonical_cell(rows, "greedy")["status"] == "ambiguous"
    method = _canonical_cell(rows, "vispec")
    assert method["status"] == "completed" and method["tokens_per_second"] == 2
    assert method["speedup_vs_same_batch_greedy"] is None
    assert method["canonical_greedy_baseline_status"] == "ambiguous"
    assert method["greedy_baseline_source"] == raw_method["greedy_baseline_source"]


def test_canonical_success_keeps_prior_failure_and_only_actual_method_batch_oom(tmp_path):
    _execution_metadata(write_run(tmp_path, "vispec", 0.001, hardware="old", status="failed", status_fields={
        "category": "observed_oom", "error": "BF16 target verify allocation", "last_operation": {"phase": "verify"}}), "old")
    _execution_metadata(write_run(tmp_path, "vispec", 2, hardware="new"), "new")
    _execution_metadata(write_run(tmp_path, "eagle", 0.001, hardware="old", status="failed", size=4, status_fields={
        "category": "observed_oom", "error": "BF16 prefill allocation", "last_operation": {"phase": "prefill"}}), "old")
    rows = build_performance_coverage(tmp_path)
    success = _canonical_cell(rows, "vispec")
    assert success["status"] == "completed" and success["completed_run_count"] == 1
    assert success["tokens_per_second"] == 2 and success["observed_statuses"] == ["OOM", "completed"]
    assert success["stage_gate_evidence_by_raw_config"]["old"]["full"]["status"] == "OOM"
    oom = _canonical_cell(rows, "eagle", 4)
    assert oom["status"] == "OOM" and "BF16 prefill allocation" in oom["reason"]
    assert oom["tokens_per_second"] is None
    assert _canonical_cell(rows, "eagle", 8)["status"] == "unattempted"
    assert _canonical_cell(rows, "vispec", 4)["status"] == "unattempted"


def test_unbound_capacity_claim_does_not_reclassify_unrun_full_cell(tmp_path):
    _execution_metadata(write_run(tmp_path, "greedy", 4, hardware="r15"), "old")
    atomic_json(tmp_path / "analysis/full_capacity/vispec/batch_32.json", {
        "passed": True, "status": "OOM", "method": "vispec", "batch_size": 32})
    row = _canonical_cell(build_performance_coverage(tmp_path), "vispec", 32)
    assert row["status"] == "unattempted" and row["tokens_per_second"] is None
    assert row["full_capacity_evidence"]["valid"] is False
    assert not row.get("capacity_only", False)


@pytest.mark.parametrize("status,fields", [("completed", {}), ("running", {}), ("failed", {
    "category": "observed_oom", "error": "Actual measured full allocation failure"})])
def test_capacity_overlay_preserves_existing_full_run_outcomes(tmp_path, monkeypatch, status, fields):
    import analyze
    _execution_metadata(write_run(tmp_path, "greedy", 4, hardware="r15"), "old")
    _execution_metadata(write_run(tmp_path, "vispec", 2, hardware="r15", size=32,
                                  status=status, status_fields=fields), "old")
    # This method already has a measured full attempt. Even a purported capacity
    # proof must not replace its completed, live, failed, or invalid outcome.
    def no_replay(root, identity):
        if identity["method"] == "vispec":
            raise AssertionError("Existing full outcome must not be overlaid")
        return None
    monkeypatch.setattr(analyze, "full_capacity_evidence", no_replay)
    row = _canonical_cell(build_performance_coverage(tmp_path), "vispec", 32)
    assert row["status"] == {"completed": "completed", "running": "running", "failed": "OOM"}[status]
    assert "full_capacity_evidence" not in row


def _bound_capacity_family(campaign, monkeypatch, method="greedy"):
    from test_full_capacity_evidence import fixture_bundle
    bundle = fixture_bundle(campaign, monkeypatch, method=method)
    root = campaign / "results"
    directory = write_run(root, method, 1, hardware="frozen", status="failed")
    plan = json.loads((directory / "plan.json").read_text())
    plan["identity"] = {**bundle["identity"], "batch_size": 2}
    atomic_json(directory / "plan.json", plan)
    proof = root / f"analysis/full_capacity/{method}/batch_32.json"
    atomic_json(proof, json.loads(bundle["proof_path"].read_text()))
    bundle["proof_path"] = proof
    return root, bundle, directory


@pytest.mark.parametrize("method", ["greedy", "recycling"])
def test_bound_capacity_oom_resolves_only_its_method_without_approving_gates(lookahead_campaign, monkeypatch, method):
    root, bundle, _ = _bound_capacity_family(lookahead_campaign, monkeypatch, method)
    smoke = write_run(root, method, 0.01, hardware="frozen", size=32, stage="smoke", status="failed",
                      status_fields={"category": "validation_or_environment", "error": "Numerical prerequisites pending"})
    plan = json.loads((smoke / "plan.json").read_text())
    plan["identity"] = {**bundle["identity"], "stage": "smoke", "dataset_sha256": "mini"}
    atomic_json(smoke / "plan.json", plan)
    before = {path: path.read_bytes() for path in root.glob("batch_*/*/*/*/*.json")}
    raw = build_coverage(root)
    assert _canonical_cell(raw, method, 32)["status"] == "blocked"
    rows = build_performance_coverage(root, raw)
    row = _canonical_cell(rows, method, 32)
    assert row["status"] == "OOM" and row["capacity_only"] is True
    assert row["status_before_capacity_evidence"] == "blocked"
    assert row["full_capacity_evidence"]["valid"] is True
    assert row["full_capacity_evidence"]["replay"]["details"]["completed_questions"] == 32
    assert row["numerical_evidence_passed"] is not True
    assert row["stage_gate_evidence_by_raw_config"]["frozen"]["smoke"]["raw_status"] == "failed"
    assert row["stage_gate_evidence_by_raw_config"]["frozen"]["full"]["status"] == "unattempted"
    assert row["completed_questions"] is None and row["elapsed_s"] is None and row["tokens_per_second"] is None
    assert row["peak_gpu_allocated_bytes"] is None
    assert "not approved" in row["reason"]
    assert _canonical_cell(rows, "vispec", 32)["status"] == "unattempted"
    assert _canonical_cell(rows, method, 16)["status"] == "unattempted"
    assert all(path.read_bytes() == content for path, content in before.items())


@pytest.mark.parametrize("change", ["raw_hash", "rehashed_geometry", "hardware", "engine", "dataset", "wrong_method",
                                   "precision", "engine_tag", "prefill_policy"])
def test_capacity_overlay_rejects_tampering_and_unrelated_workloads(lookahead_campaign, monkeypatch, change):
    from test_full_capacity_evidence import refresh
    root, bundle, directory = _bound_capacity_family(lookahead_campaign, monkeypatch)
    if change == "raw_hash":
        path = bundle["paths"]["report"].parent / "workload/cohort_0000.json"
        raw = json.loads(path.read_text())
        raw["elapsed_s"] = 100.0
        atomic_json(path, raw)
    elif change == "rehashed_geometry":
        refresh(bundle, "report", lambda r: r["last_target_forward"]["shapes"]["input_ids"].__setitem__(0, 1))
    elif change in {"hardware", "engine", "dataset", "precision", "engine_tag", "prefill_policy"}:
        plan = json.loads((directory / "plan.json").read_text())
        identity = plan["identity"]
        if change == "hardware": identity["environment"]["hardware"]["name"] = "NVIDIA H100"
        if change == "engine": identity["source"]["engine.py"] = "a" * 64
        if change == "dataset": identity["dataset_sha256"] = "b" * 64
        if change == "precision": identity["parameter_dtypes"] = ["torch.float32"]
        if change == "engine_tag": identity["engine"] = "different_engine"
        if change == "prefill_policy": identity["prefill_logits_policy"] = "full_logits_all_methods"
        atomic_json(directory / "plan.json", plan)
    else:
        atomic_json(root / "analysis/full_capacity/eagle/batch_32.json", json.loads(bundle["proof_path"].read_text()))
    method = "eagle" if change == "wrong_method" else "greedy"
    row = _canonical_cell(build_performance_coverage(root), method, 32)
    assert row["status"] == "unattempted" and row["tokens_per_second"] is None
    assert row["full_capacity_evidence"]["valid"] is False


def test_unvalidated_full_timing_never_becomes_canonical_measurement(tmp_path):
    config = {"splits": {"test": 2, "testmini": 2}}
    _execution_metadata(write_run(tmp_path, "vispec", 0.001, hardware="old", config=config), "old")
    _execution_metadata(write_run(tmp_path, "pld", 1, hardware="new", config=config, stage="testmini"), "new")
    rows = build_performance_coverage(tmp_path)
    assert len(rows) == 154  # The mini-only revision cannot establish its full dataset.
    row = next(row for row in rows if row["method"] == "vispec" and row["batch_size"] == 2
               and row["hardware_config_ids"] == ["old"])
    assert row["status"] == "blocked" and row["completed_run_count"] == 0
    assert row["tokens_per_second"] is None and "prerequisites" in row["reason"]
    assert row["stage_gate_evidence_by_raw_config"]["old"]["full"]["status"] == "completed"


def test_different_full_dataset_fingerprints_define_separate_families_and_plot_groups(tmp_path):
    for revision, dataset in (("old", "full-v1"), ("new", "full-v2")):
        _execution_metadata(write_run(tmp_path, "greedy", 2, hardware=revision, dataset=dataset), revision)
    rows = build_performance_coverage(tmp_path)
    assert len(rows) == 154
    completed = [row for row in rows if row["status"] == "completed"]
    assert len(completed) == 2
    assert {row["full_dataset_sha256"] for row in completed} == {"full-v1", "full-v2"}
    assert len({row["performance_configuration_id"] for row in completed}) == 2
    raw = collect(tmp_path)
    assert len({row["performance_configuration_id"] for row in raw}) == 2
    assert {row["performance_configuration_id"] for row in raw} == {row["performance_configuration_id"] for row in completed}


def test_full_and_testmini_are_distinct_legitimate_splits_within_one_family(tmp_path):
    _execution_metadata(write_run(tmp_path, "greedy", 2, hardware="old", dataset="full-v1"), "old")
    _execution_metadata(write_run(tmp_path, "pld", 2, hardware="new", dataset="full-v1"), "new")
    _execution_metadata(write_run(tmp_path, "vispec", 2, hardware="new", stage="testmini", dataset="mini-v1"), "new")
    rows = build_performance_coverage(tmp_path)
    assert len(rows) == 77 and all(row["family_identity_verified"] for row in rows)
    assert all(row["full_dataset_sha256"] == "full-v1" for row in rows)
    history = next(item for item in rows[0]["source_history"] if item["hardware_config_id"] == "new")
    assert history["split_fingerprints"] == {"test": ["full-v1"], "testmini": ["mini-v1"]}


@pytest.mark.parametrize("stage,size", [("full", 2), ("testmini", 2), ("smoke", 64)])
def test_conflicting_fingerprints_within_one_split_block_canonical_family(tmp_path, stage, size):
    _execution_metadata(write_run(tmp_path, "greedy", 2, dataset="full-v1"), "one")
    first = "full-v1" if stage in {"full", "smoke"} else "mini-v1"
    if stage == "testmini":
        _execution_metadata(write_run(tmp_path, "greedy", 2, stage=stage, dataset=first), "one")
    _execution_metadata(write_run(tmp_path, "pld", 2, stage=stage, size=size, dataset="different"), "one")
    rows = build_performance_coverage(tmp_path)
    assert len(rows) == 77
    assert all(not row["family_identity_verified"] and row["status"] == "blocked" for row in rows)
    assert all(row["tokens_per_second"] is None for row in rows)
    assert "Conflicting dataset fingerprints" in rows[0]["reason"]


def test_testmini_only_config_remains_provisional_until_b64_smoke_establishes_full_split(tmp_path):
    _execution_metadata(write_run(tmp_path, "greedy", 2, hardware="known", dataset="full-v1"), "old")
    _execution_metadata(write_run(tmp_path, "pld", 2, hardware="new", stage="testmini", dataset="mini-v1"), "new")
    rows = build_performance_coverage(tmp_path)
    assert len(rows) == 154
    provisional = next(row for row in rows if row["hardware_config_ids"] == ["new"])
    assert provisional["full_dataset_sha256"] is None and not provisional["family_identity_verified"]
    assert "testmini is not a substitute" in provisional["reason"]
    _execution_metadata(write_run(tmp_path, "pld", 2, hardware="new", stage="smoke", size=64,
                                  dataset="full-v1", status="failed"), "new")
    rows = build_performance_coverage(tmp_path)
    assert len(rows) == 77 and all(row["full_dataset_sha256"] == "full-v1" for row in rows)


def test_cli_preserves_raw_artifacts_and_uses_canonical_rows_for_plots(tmp_path, monkeypatch):
    import analyze
    _execution_metadata(write_run(tmp_path, "greedy", 4, hardware="r10"), "old")
    _execution_metadata(write_run(tmp_path, "vispec", 2, hardware="r13"), "new")
    plotted = []
    monkeypatch.setattr(analyze, "make_plots", lambda rows, directory, batch_sizes=None: plotted.extend(rows) or [])
    monkeypatch.setattr("sys.argv", ["analyze.py", "--root", str(tmp_path), "--plots"])
    analyze.main()
    folder = tmp_path / "analysis"
    assert len(json.loads((folder / "coverage.json").read_text())["rows"]) == 154
    assert len(json.loads((folder / "matrix.json").read_text())["rows"]) == 2
    assert len(json.loads((folder / "performance_coverage.json").read_text())["rows"]) == 77
    canonical = json.loads((folder / "performance_matrix.json").read_text())
    assert canonical["complete_unambiguous_cells"] == 2
    assert {row["source"] for row in plotted} == {row["source"] for row in canonical["rows"]}
    assert len({row["performance_configuration_id"] for row in plotted}) == 1
    with (folder / "performance_coverage.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 77


def test_raw_proposed_accepted_committed_rounds_and_unknown_metrics(tmp_path):
    directory = write_run(tmp_path, "pld", 2)
    row = collect(tmp_path)[0]
    assert row["total_proposed_tokens"] == 6
    assert row["total_accepted_draft_tokens"] == 2
    assert row["total_committed_tokens"] == 4
    assert row["total_verification_rounds"] == 2
    assert row["target_decode_verification_forward_count"] == 1
    assert row["mean_active_requests_per_decode_forward"] == 2
    assert row["accepted_draft_tokens_per_round"] == 1  # two accepted / two request rounds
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
    canonical = build_performance_coverage(tmp_path, rows)
    assert _canonical_cell(canonical, "vispec")["status"] == "OOM"
    failure = _canonical_cell(canonical, "eagle")
    assert failure["status"] == "blocked" and "correctness_failure" in failure["reason"]
    assert failure["stage_gate_evidence_by_raw_config"]["same"]["smoke"]["validation"]["token_differences"] == [{"question_id": "a"}]


def test_running_full_stage_is_in_progress_with_null_performance(tmp_path):
    write_run(tmp_path, "greedy", 0.001, status="running")
    raw = build_coverage(tmp_path)
    full = _canonical_cell(raw, "greedy")
    assert full["status"] == "running" and "running" in full["reason"]
    assert full["tokens_per_second"] is None and full["elapsed_s"] is None
    assert full["stage_gate_evidence"]["full"]["raw_status"] == "running"
    assert _canonical_cell(build_performance_coverage(tmp_path, raw), "greedy")["status"] == "running"
    assert collect(tmp_path) == []


@pytest.mark.parametrize("stage", ["smoke", "testmini"])
def test_running_validation_stage_is_in_progress_and_not_a_failed_gate(tmp_path, stage):
    write_run(tmp_path, "greedy", 0.001, stage=stage, status="running")
    row = _canonical_cell(build_coverage(tmp_path), "greedy")
    assert row["status"] == "running" and stage in row["reason"]
    assert row["stage_gate_evidence"][stage]["status"] == "running"
    assert row["tokens_per_second"] is None
    provisional = _canonical_cell(build_performance_coverage(tmp_path), "greedy")
    assert provisional["status"] == "running" and not provisional["family_identity_verified"]
    assert provisional["tokens_per_second"] is None
    # A separate genuine validation failure still blocks the requested full cell.
    failed_stage = "testmini" if stage == "smoke" else "smoke"
    failure = write_run(tmp_path, "greedy", 0.001, stage=failed_stage, status="failed")
    if failed_stage == "smoke":
        atomic_json(failure / "validation.json", {"passed": False})
    blocked = _canonical_cell(build_coverage(tmp_path), "greedy")
    assert blocked["status"] == "blocked" and failed_stage in blocked["reason"]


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


def test_stage_cache_reuses_semantic_replay_only_within_one_build(tmp_path, monkeypatch):
    import analyze
    write_run(tmp_path, "vispec", 1, stage="smoke")
    write_run(tmp_path, "vispec", 1, stage="testmini")
    write_run(tmp_path, "vispec", 1)
    calls = []
    original = analyze.validate_saved_smoke

    def observed(*args):
        calls.append(args[0])
        return original(*args)

    monkeypatch.setattr(analyze, "validate_saved_smoke", observed)
    first = build_coverage(tmp_path)
    assert len(calls) == 1
    assert build_coverage(tmp_path) == first
    assert len(calls) == 2  # No cache survives the invocation.


@pytest.mark.parametrize("name", ["status.json", "plan.json", "validation.json", "cohort_0000.json",
                                  "summary.json", "original_validation.json", "cohort_9999.json"])
def test_stage_cache_rejects_second_call_mutation_even_with_preserved_mtime(tmp_path, name):
    import os
    from analyze import _StageEvidenceCache
    directory = write_run(tmp_path, "greedy", 1, stage="smoke")
    cache = _StageEvidenceCache()
    assert cache(directory)["status"] == "completed"
    path = directory / name
    if path.exists():
        stat = path.stat()
        raw = path.read_bytes()
        # JSON whitespace replacement preserves both file size and mtime.
        path.write_bytes(raw.replace(b" ", b"\t", 1))
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    else:
        path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="changed during analysis"):
        cache(directory)


def test_stage_cache_rejects_mutation_during_first_semantic_replay(tmp_path, monkeypatch):
    import analyze
    directory = write_run(tmp_path, "greedy", 1, stage="smoke")
    validate = analyze.validate_saved_smoke

    def changing(*args):
        result = validate(*args)
        path = directory / "cohort_0000.json"
        path.write_bytes(path.read_bytes() + b" ")
        return result

    monkeypatch.setattr(analyze, "validate_saved_smoke", changing)
    with pytest.raises(ValueError, match="changed during analysis"):
        analyze._StageEvidenceCache()(directory)


def test_stage_cache_does_not_cache_running_or_failed_stage(tmp_path, monkeypatch):
    import analyze
    directory = write_run(tmp_path, "greedy", 1, stage="testmini", status="running")
    cache = analyze._StageEvidenceCache()
    assert cache(directory)["status"] == "running"
    atomic_json(directory / "status.json", {"status": "failed", "error": "failure"})
    assert cache(directory)["status"] == "blocked"
    atomic_json(directory / "status.json", {"status": "completed"})
    assert cache(directory)["status"] == "completed"
    assert len(cache.entries) == 1


def test_stage_cache_checks_sources_and_protects_returned_mapping(tmp_path):
    from analyze import _StageEvidenceCache
    directory = write_run(tmp_path, "greedy", 1, stage="smoke")
    cache = _StageEvidenceCache()
    first = cache(directory)
    first["identity"]["method"] = "altered"
    assert cache(directory)["identity"]["method"] == "greedy"
    sources = tmp_path / "verifier_sources"
    sources.mkdir()
    source = sources / "verifier.py"
    source.write_text("# original\n", encoding="utf-8")
    cache.source_directories = {sources}
    cache.sources = cache._sources()
    source.write_text("# changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source changed"):
        cache(directory)


@pytest.mark.parametrize("change", ["certificate", "report", "raw", "oracle", "diagnostic_plan"])
def test_stage_cache_binds_transitive_numerical_evidence(lookahead_campaign, change, monkeypatch):
    import analyze
    from test_pilot import numerical_result_cell
    store, _, certificate = numerical_result_cell(lookahead_campaign)
    cache = analyze._StageEvidenceCache()
    calls = []
    validate = analyze.validate_saved_smoke

    def observed(*args):
        calls.append(1)
        return validate(*args)

    monkeypatch.setattr(analyze, "validate_saved_smoke", observed)
    assert cache(store.directory)["numerical_evidence_passed"] is True
    assert cache(store.directory)["numerical_evidence_passed"] is True
    assert len(calls) == 1
    certificate_value = json.loads(certificate.read_text())
    root = lookahead_campaign / "evidence"
    report_path = root / certificate_value["fp32_smoke"]["path"]
    report = json.loads(report_path.read_text())
    run = report["methods"]["vispec"]["runs"]["batch"]
    path = {"certificate": certificate, "report": report_path,
            "raw": report_path.parent / run["records"][0]["path"],
            "oracle": root / certificate_value["bf16_oracles"][0]["path"],
            "diagnostic_plan": report_path.parent / run["plan"]["path"]}[change]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed during analysis"):
        cache(store.directory)
    # A fresh invocation performs semantic validation and refuses the tampering.
    assert analyze._StageEvidenceCache()(store.directory)["status"] == "correctness_failure"


def test_stage_cache_binds_observer_sidecars_and_report_relative_journals(lookahead_campaign):
    from analyze import _StageEvidenceCache
    from offload_recycling_fixture import recycling_resident_fixture
    import numerical_evidence as ne
    root = lookahead_campaign / "evidence"
    bundle = recycling_resident_fixture(root)
    certificate = root / "cache-test-certificate.json"
    atomic_json(certificate, bundle["certificate"])
    directory = write_run(lookahead_campaign / "results", "recycling", 1, stage="smoke")
    # This test inspects the byte dependency graph, not a fabricated correctness
    # verdict: the fixture's certificate itself passed the real observer replay.
    import os
    atomic_json(directory / "validation.json", {"numerical_evidence_binding": {
        "report_root": Path(os.path.relpath(root, directory)).as_posix(),
        "certificate_path": certificate.name}})
    snapshot = _StageEvidenceCache._snapshot(directory)
    report = ne._json(bundle["report_path"])
    reference = report["methods"]["recycling"]["runs"]["batch"]["records"][0]["diagnostic_audit"]
    sidecar = bundle["report_path"].parent / reference["path"]
    journal = bundle["report_path"].parent / ne._json(sidecar)["events_journal"]["path"]
    destinations = {resolved for resolved, _ in snapshot.values()}
    assert str(sidecar.resolve()) in destinations and str(journal.resolve()) in destinations
    journal.write_bytes(journal.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed during analysis"):
        _StageEvidenceCache._assert_snapshot(directory.resolve(), snapshot)


def test_stage_cache_end_check_rejects_later_change_or_missing_cohort(tmp_path):
    from analyze import _StageEvidenceCache
    directory = write_run(tmp_path, "greedy", 1, stage="smoke")
    cache = _StageEvidenceCache()
    assert cache(directory)["status"] == "completed"
    cache.assert_unchanged()
    (directory / "cohort_0000.json").unlink()
    with pytest.raises(ValueError, match="changed during analysis"):
        cache.assert_unchanged()


def test_stage_cache_unknown_certificate_extension_remains_uncached(lookahead_campaign, monkeypatch):
    import analyze
    from test_pilot import numerical_result_cell
    store, _, certificate = numerical_result_cell(lookahead_campaign)
    document = json.loads(certificate.read_text())
    document["future_evidence_extension"] = {"path": "new-proof.json"}
    atomic_json(certificate, document)
    # Unknown dependency graphs must not acquire a cache entry, regardless of
    # whether a future semantic verifier knows how to accept the extension.
    assert analyze._StageEvidenceCache._snapshot(store.directory) is None
    cache = analyze._StageEvidenceCache()
    assert cache(store.directory)["status"] == "correctness_failure"
    assert not cache.entries
