"""Synthetic complete method-group bundles; never GPU calibration evidence."""
import copy
import json
import tempfile
from pathlib import Path

import pytest

import numerical_evidence as ne
import offload_evidence as base
import offload_methods_evidence as group_policy
import test_numerical_evidence as plain
from test_offload_evidence import descriptor, lifecycle, policy_fixture, write


@pytest.fixture
def observer_root():
    # Nested audited records exceed Windows MAX_PATH under the sandbox temp dir.
    parent = Path(__file__).resolve().parents[2] / "third_party"
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="group-audit-", dir=parent) as directory:
        yield Path(directory)


def ordinary(root, method, batch):
    if method == "recycling":
        from offload_recycling_fixture import recycling_resident_fixture
        return recycling_resident_fixture(root, batch)
    identity, validation, certificate = plain.fixture_bundle(root, method=method, batch=batch)
    return {"identity": identity, "validation": validation, "certificate": certificate,
            "report_path": root / "fp32/report.json"}


def copy_run(run, source_report, target_report, policy, phase, group):
    source_root, target_root = source_report.parent, target_report.parent
    plan = ne._json(source_root / run["plan"]["path"])
    plan["identity"].update(reference_memory_policy=policy, reference_memory_phase=phase,
                             reference_calibration_group=group, reference_producer_sources=group_policy.PRODUCERS[0])
    directory = target_root / phase["scope"]
    run["plan"] = ne._reference(write(directory / "plan.json", plan), target_root)
    raws = []
    for ref in run["records"]:
        raw = ne._json(source_root / ref["path"])
        raw["identity_hash"] = ne._digest(plan["identity"])
        if "diagnostic_audit" in raw:
            audit = ne._json(source_root / raw["diagnostic_audit"]["path"])
            audit["identity_hash"] = ne._digest(plan["identity"])
            journal = source_root / audit["events_journal"]["path"]
            journal_path = directory / f"audit_{ref['index']:04d}.events.jsonl"
            journal_path.write_bytes(journal.read_bytes())
            audit["events_journal"] = {**ne._reference(journal_path, target_root), "bytes": journal_path.stat().st_size}
            audit_path = write(directory / f"audit_{ref['index']:04d}.json", audit)
            raw["diagnostic_audit"] = {**ne._reference(audit_path, target_root), "bytes": audit_path.stat().st_size}
            ref["diagnostic_audit"] = raw["diagnostic_audit"]
        path = write(directory / f"cohort_{ref['index']:04d}.json", raw)
        ref.update(ne._reference(path, target_root))
        raws.append(raw)
    return raws


def short_from_full(report, raw_runs, policy):
    keys = ("source_sha256", "environment", "backend_flags", "target", "processor_config", "config", "upstream",
            "stop_ids", "pad_id", "attention_implementation", "repetition_penalty", "dataset_sha256",
            "reference_sources", "reference_memory_policy", "calibration_group", "diagnostic_observers")
    short = {"schema_version": 1, "kind": "resident_vs_decoder_offload_forward_v1", "status": "completed",
             "question_ids": base.IDS[:2], "max_new_tokens": 16, **{k: copy.deepcopy(report[k]) for k in keys}}
    cases = [("batch", raw_runs["greedy_batch"][0])] + [("serial:" + key, raw_runs["greedy_serial"][i])
                                                              for i, key in enumerate(base.IDS[:2])]
    runs, shapes = [], []
    for label, record in cases:
        ids = [row["question_id"] for row in record["questions"]]
        rows = []
        prefill = next(call for call in record["trace"] if call["phase"] == "prefill" and call["turn_index"] == 0)
        lengths = dict(zip(ids, prefill["prompt_lengths"]))
        for question in record["questions"]:
            full = question["turns"][0]
            rows.append({"request_id": question["question_id"], "token_ids": full["token_ids"][:16],
                         "new_tokens": min(16, len(full["token_ids"])),
                         "finish_reason": full["finish_reason"] if len(full["token_ids"]) <= 16 else "length"})
        calls = []
        for step in range(max(row["new_tokens"] for row in rows)):
            active = [row["request_id"] for row in rows if row["new_tokens"] > step]
            b, q = len(active), prefill["input_shape"][1] if step == 0 else 1
            past = q if step == 0 else max(lengths[key] for key in active) + step
            inputs = {"input_ids": descriptor([b, q], "torch.int64"),
                      "attention_mask": descriptor([b, past], "torch.int64"),
                      "position_ids": descriptor([3, b, q], "torch.int64")}
            if step == 0:
                inputs.update(pixel_values=descriptor([b * 8, 1176]), image_grid_thw=descriptor([b, 3], "torch.int64"))
            calls.append({"inputs": inputs, "logits": descriptor([b, 1, 152064]),
                          "cache": [[descriptor([b, 4, past, 128], label=f"{i}:K"),
                                     descriptor([b, 4, past, 128], label=f"{i}:V")] for i in range(28)]})
            shapes.append([b, q, 3584])
        runs.append({"label": label, "request_ids": ids, "calls": calls, "requests": rows})
    count = sum(len(run["calls"]) for run in runs)
    phase = (base._phase("short_offloaded", "greedy", "short", "offloaded"), count)
    short.update(resident={"runs": runs}, offloaded={"runs": copy.deepcopy(runs)}, offload_checks=lifecycle(policy, [phase], shapes))
    return short, phase, shapes


def transform_report(report, source_paths, target_path, group, calibration_proof=None):
    policy, _ = policy_fixture()
    report.update(status=base.SUCCESS, requested_batch_size=report["smoke_workload"]["batch_size"],
                  diagnostic_token_cap=1024, methods_requested=list(report["methods"]), calibration_group=group,
                  diagnostic_observers=["recycling"] if group == "recycling" else [],
                  certificate_eligible=False, external_validation_required=True,
                  reference_sources=dict(group_policy.PRODUCERS[0]), reference_memory_policy=policy)
    phases, shapes, raw_runs = [], [], {}
    for method in report["methods"]:
        for label, run in base._runs(report, method).items():
            if label in raw_runs:
                continue
            name, side = label.rsplit("_", 1)
            phase = base._phase(label, name, side, "offloaded" if side == "batch" else "resident")
            raws = copy_run(run, source_paths[method], target_path, policy, phase, group)
            raw_runs[label] = raws
            phases.append((phase, sum(len(raw["trace"]) for raw in raws)))
            if side == "batch":
                shapes.extend([*call["input_shape"], 3584] for raw in raws for call in raw["trace"])
    if calibration_proof is None:
        short, phase, short_shapes = short_from_full(report, raw_runs, policy)
        short_path = write(target_path.parent / "short.json", short)
        report["short_calibration"] = {**ne._reference(short_path, target_path.parent), "bytes": short_path.stat().st_size}
        phases.insert(0, phase)
        shapes = short_shapes + shapes
    else:
        report["calibration_proof"] = calibration_proof
    report["offload_checks"] = lifecycle(policy, phases, shapes)
    write(target_path, report)


def group_fixture(root, monkeypatch, group="eagle23", method=None, batch=32):
    for key, value in (("IDS", base.IDS), ("TURNS", base.TURNS), ("PAIRS", [base.COHORTS[0], base.COHORTS[2], base.COHORTS[1]])):
        monkeypatch.setattr(plain, key, value)
    methods = group_policy.GROUPS[group]
    method = method or methods[0]
    sources, residents, anchors = {}, {}, dict(group_policy.ANCHORS)
    for name in methods:
        bundle = ordinary(root / "resident" / name, name, 2)
        path = bundle["report_path"]
        report = ne._json(path)
        report.update(methods_requested=[name], slurm_job_id=anchors[name]["job_id"])
        write(path, report)
        sources[name], residents[name] = path, report
        anchors[name] = {"job_id": report["slurm_job_id"], "sha256": ne._reference(path, root)["sha256"]}
    monkeypatch.setattr(group_policy, "ANCHORS", anchors)
    report = copy.deepcopy(residents[methods[0]])
    report["methods"] = {name: copy.deepcopy(residents[name]["methods"][name]) for name in methods}
    calibration_path = root / "group-calibration/report.json"
    transform_report(report, sources, calibration_path, group)
    proof_path = root / "group-proof.json"
    group_policy.build_offload_calibration(calibration_path, sources, root, proof_path)
    if batch is None:
        return {"root": root, "proof_path": proof_path, "report_path": calibration_path,
                "calibration_report_path": calibration_path}
    bundle = ordinary(root / "requested", method, batch)
    report = ne._json(bundle["report_path"])
    target_path = root / "offloaded-reference/report.json"
    proof_ref = {**ne._reference(proof_path, root), "bytes": proof_path.stat().st_size}
    transform_report(report, {method: bundle["report_path"]}, target_path, group, proof_ref)
    certificate = bundle["certificate"]
    for role in ("production_plan", "fp32_smoke", "bf16_method_smoke"):
        if role in certificate:
            certificate[role] = ne._reference(root / "requested" / certificate[role]["path"], root)
    for role in ("production_records", "bf16_oracles", "fp32_oracles"):
        certificate[role] = [ne._reference(root / "requested" / ref["path"], root) for ref in certificate[role]]
    certificate["fp32_smoke"] = ne._reference(target_path, root)
    certificate["fp32_offload_calibration"] = ne._reference(proof_path, root)
    return {**bundle, "root": root, "certificate": certificate, "report_path": target_path,
            "proof_path": proof_path, "calibration_report_path": calibration_path}


def check(bundle):
    report = ne._json(bundle["report_path"])
    return base.verify_offload_reference(report, bundle["report_path"], bundle["root"], bundle["identity"],
              report["smoke_workload"]["expected_turns_by_question"], report["smoke_workload"]["cohorts"],
              bundle["certificate"]["fp32_offload_calibration"])


@pytest.mark.parametrize("group", ["first3", "eagle23", "heads", "lookup"])
def test_fresh_groups_replay_full_b2_and_requested_b32(tmp_path, monkeypatch, group):
    bundle = group_fixture(tmp_path, monkeypatch, group)
    result = check(bundle)
    assert result["passed"], result
    assert result["details"]["calibration_replay"]["calibration_group"] == group
    assert result["details"]["completed_questions_per_path"] == 32
    assert not result["details"]["performance_eligible"]


@pytest.mark.parametrize("field,value", [("calibration_group", "heads"), ("requested_batch_size", 8),
                                         ("diagnostic_observers", ["recycling"])])
def test_group_scope_changes_are_not_authorized(tmp_path, monkeypatch, field, value):
    bundle = group_fixture(tmp_path, monkeypatch)
    report = ne._json(bundle["report_path"])
    report[field] = value
    write(bundle["report_path"], report)
    assert not check(bundle)["passed"]


def test_old_r2_producer_cannot_claim_new_group_calibration(tmp_path, monkeypatch):
    bundle = group_fixture(tmp_path, monkeypatch, batch=None)
    report = ne._json(bundle["report_path"])
    report["reference_sources"] = dict(base.REVIEWED_PRODUCER_TUPLES[0])
    write(bundle["report_path"], report)
    proof = ne._json(bundle["proof_path"])
    proof["calibration_report"] = ne._reference(bundle["report_path"], tmp_path)
    write(bundle["proof_path"], proof)
    result = group_policy.verify_offload_calibration(bundle["proof_path"], tmp_path)
    assert not result["passed"] and "own reviewed producer tuple" in " ".join(result["reasons"])


def test_group_plan_cannot_omit_producer_membership(tmp_path, monkeypatch):
    bundle = group_fixture(tmp_path, monkeypatch)
    report = ne._json(bundle["report_path"])
    run = report["methods"]["eagle2"]["runs"]["batch"]
    plan_path = bundle["report_path"].parent / run["plan"]["path"]
    plan = ne._json(plan_path)
    del plan["identity"]["reference_producer_sources"]
    write(plan_path, plan)
    run["plan"] = ne._reference(plan_path, bundle["report_path"].parent)
    for reference in run["records"]:
        record_path = bundle["report_path"].parent / reference["path"]
        record = ne._json(record_path)
        record["identity_hash"] = ne._digest(plan["identity"])
        write(record_path, record)
        reference.update(ne._reference(record_path, bundle["report_path"].parent))
    write(bundle["report_path"], report)
    result = check(bundle)
    assert not result["passed"] and "reference_producer_sources" in " ".join(result["reasons"])


@pytest.mark.parametrize("batch", [16, 32])
def test_recycling_full_group_replays_both_observers_and_requested_batch(observer_root, monkeypatch, batch):
    bundle = group_fixture(observer_root, monkeypatch, "recycling", batch=batch)
    result = check(bundle)
    assert result["passed"], result
    assert result["details"]["completed_questions_per_path"] == batch
    assert result["details"]["calibration_replay"]["calibration_group"] == "recycling"
    assert not result["details"]["performance_eligible"]
    # A recalculated report hash cannot erase mandatory full-logit observer scope.
    report = ne._json(bundle["report_path"])
    report["diagnostic_observers"] = []
    write(bundle["report_path"], report)
    assert not check(bundle)["passed"]


def test_observer_semantics_ignore_only_process_storage_identity(tmp_path):
    events = [{"kind": "verify", "raw_logits_sha256": "a" * 64,
               "state": {"state_identity": "object-A", "adjacency_storage_identity": "storage-A",
                         "adjacency_sha256": "b" * 64},
               "escape": {"suppressed": [7], "selected": 9, "score": 1.25}}]
    resident = write(tmp_path / "resident.json", {"events": events})
    actual_events = copy.deepcopy(events)
    actual_events[0]["state"].update(state_identity="object-B", adjacency_storage_identity="storage-B")
    actual = write(tmp_path / "actual.json", {"events": actual_events})
    def run(path):
        return {"records": [{"diagnostic_audit": ne._reference(path, tmp_path)}]}
    group_policy._compare_observers(run(actual), tmp_path / "report.json", run(resident), tmp_path / "report.json", tmp_path)
    actual_events[0]["escape"]["score"] = 1.5
    write(actual, {"events": actual_events})
    with pytest.raises(ValueError, match="semantic events differ"):
        group_policy._compare_observers(run(actual), tmp_path / "report.json", run(resident), tmp_path / "report.json", tmp_path)
