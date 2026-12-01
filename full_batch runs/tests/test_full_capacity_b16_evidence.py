"""Synthetic B16 Recycling evidence; immutable B32 policy remains untouched."""
import copy

import pytest

import full_capacity_evidence as b32
import full_capacity_b16_evidence as b16
from test_full_capacity_evidence import fixture_bundle as original_fixture, write


def fixture_bundle(root, monkeypatch):
    bundle = original_fixture(root, monkeypatch, "recycling")
    monkeypatch.setattr(b16, "SOURCES", dict(b32.SOURCES))
    monkeypatch.setattr(b16, "QUESTIONS", b32.QUESTIONS)
    report = b32.read(bundle["paths"]["report"])
    ids = [q for group in report["cohorts"] for q in group]
    groups = [ids[i:i + 16] for i in range(0, 600, 16)]
    def forward(group):
        count = len(group)
        return {"operation": {"phase": "prefill", "request_ids": group, "active_sequence_count": count,
                              "input_shape": [count, 4]},
                "shapes": {"input_ids": [count, 4], "image_grid_thw": [count, 3],
                           "pixel_values": [count * 4, 1176], "position_ids": [3, count, 4]},
                "image_grid_thw": [[1, 2, 2] for _ in group]}
    report.update(batch_size=16, cohorts=groups, active_question_ids=groups[1], completed_questions=16,
                  completed_turns=16, first_prefills=[{"phase": "warmup", "cohort_index": i, **forward(groups[0])} for i in range(3)]
                  + [{"phase": "workload", "cohort_index": i, **forward(groups[i])} for i in range(2)],
                  last_target_forward=forward(groups[1]), last_operation=forward(groups[1])["operation"])
    report["command"][-1] = "16"
    plan = b32.read(bundle["paths"]["plan"])
    plan["identity"]["batch_size"] = 16
    plan["cohorts"] = groups
    write(bundle["paths"]["plan"], plan)
    raw_path = bundle["paths"]["plan"].parent / "cohort_0000.json"
    raw = b32.read(raw_path)
    raw["questions"] = raw["questions"][:16]
    raw["identity_hash"] = b32.digest(plan["identity"])
    write(raw_path, raw)
    report["records"][0].update(b32.reference(raw_path, bundle["paths"]["report"].parent))
    write(bundle["paths"]["report"], report)
    submission = b32.read(bundle["paths"]["submission"])
    submission["command"][-1] = "16"
    write(bundle["paths"]["submission"], submission)
    accounting = b32.read(bundle["paths"]["accounting"])
    accounting["reports"][0]["sha256_at_observation"] = b32.reference(bundle["paths"]["report"], root)["sha256"]
    write(bundle["paths"]["accounting"], accounting)
    proof_path = root / "proof-b16.json"
    b16.build_capacity_evidence(bundle["paths"], root, proof_path)
    return {**bundle, "proof_path": proof_path, "identity": {**bundle["identity"], "batch_size": 16}}


def refresh_report(bundle, mutate):
    report_path = bundle["paths"]["report"]
    report = b32.read(report_path)
    mutate(report)
    write(report_path, report)
    proof = b32.read(bundle["proof_path"])
    proof["report"] = b32.reference(report_path, bundle["root"])
    accounting = b32.read(bundle["paths"]["accounting"])
    accounting["reports"][0]["sha256_at_observation"] = proof["report"]["sha256"]
    write(bundle["paths"]["accounting"], accounting)
    proof["accounting"] = b32.reference(bundle["paths"]["accounting"], bundle["root"])
    write(bundle["proof_path"], proof)


def test_b16_recycling_failure_is_fully_scoped_and_never_performance(tmp_path, monkeypatch):
    helper_before = b32.sha(b32.Path(b32.__file__).read_bytes())
    bundle = fixture_bundle(tmp_path, monkeypatch)
    result = b16.verify_capacity_evidence(bundle["proof_path"], tmp_path, bundle["identity"])
    assert result["passed"], result
    assert result["details"]["batch_size"] == 16 and result["details"]["method"] == "recycling"
    assert result["details"]["full_questions"] == 600 and result["details"]["full_turns"] == 723
    assert result["details"]["completed_questions"] == 16 and not result["details"]["performance_eligible"]
    assert b32.sha(b32.Path(b32.__file__).read_bytes()) == helper_before


@pytest.mark.parametrize("method,batch", [("greedy", 16), ("vispec", 16), ("recycling", 32)])
def test_different_measured_cells_cannot_inherit_b16_oom(tmp_path, monkeypatch, method, batch):
    bundle = fixture_bundle(tmp_path, monkeypatch)
    identity = {**bundle["identity"], "method": method, "batch_size": batch}
    assert not b16.verify_capacity_evidence(bundle["proof_path"], tmp_path, identity)["passed"]


@pytest.mark.parametrize("field,value", [("batch_size", 32), ("method", "greedy"), ("max_new_tokens", 16),
    ("status", "completed_diagnostic_only"), ("dtype", "float32"), ("completed_questions", 32)])
def test_rehashed_scope_and_completion_cannot_masquerade_as_b16_oom(tmp_path, monkeypatch, field, value):
    bundle = fixture_bundle(tmp_path, monkeypatch)
    refresh_report(bundle, lambda r: r.update({field: value}))
    assert not b16.verify_capacity_evidence(bundle["proof_path"], tmp_path)["passed"]


def test_b32_proof_is_not_reinterpreted_by_new_policy(tmp_path, monkeypatch):
    bundle = original_fixture(tmp_path, monkeypatch, "recycling")
    assert b32.verify_capacity_evidence(bundle["proof_path"], tmp_path, bundle["identity"])["passed"]
    assert not b16.verify_capacity_evidence(bundle["proof_path"], tmp_path)["passed"]


def test_shared_helper_source_binding_cannot_be_substituted(tmp_path, monkeypatch):
    bundle = fixture_bundle(tmp_path, monkeypatch)
    proof = b32.read(bundle["proof_path"])
    proof["helper_sha256"] = "0" * 64
    write(bundle["proof_path"], proof)
    assert not b16.verify_capacity_evidence(bundle["proof_path"], tmp_path)["passed"]


def test_actual_target_rows_must_be_sixteen_distinct_requests(tmp_path, monkeypatch):
    bundle = fixture_bundle(tmp_path, monkeypatch)
    refresh_report(bundle, lambda r: r["last_target_forward"]["operation"].update(request_ids=["q016"] * 16))
    assert not b16.verify_capacity_evidence(bundle["proof_path"], tmp_path)["passed"]
