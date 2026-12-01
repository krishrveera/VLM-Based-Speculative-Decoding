"""Adversarial manifest tests; fabricated tiny JSON is fixture data, never evidence."""
import copy
import json
from pathlib import Path

import pytest

import numerical_evidence as ne


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    return path


IDS = ["mmspec_401", "mmspec_236", "mmspec_459", "mmspec_565", "mmspec_10", "mmspec_20"]
TURNS = {key: 2 if index % 2 == 0 else 1 for index, key in enumerate(IDS)}
PAIRS = [IDS[index:index + 2] for index in range(0, 6, 2)]


def cohort_record(ids, method, identity=None):
    questions, trace = [], []
    for key in ids:
        questions.append({"question_id": key, "image_sha256": ne._digest(key), "expected_turns": TURNS[key],
                          "turns": [{"request_id": key, "turn_index": index, "token_ids": [11, 99],
                                     "new_tokens": 2, "finish_reason": "eos"} for index in range(TURNS[key])]})
    for turn in range(max(TURNS[key] for key in ids)):
        active = [key for key in ids if TURNS[key] > turn]
        trace.append({"phase": "prefill", "turn_index": turn, "request_ids": active,
                      "prompt_lengths": [4 + index for index in range(len(active))],
                      "projection_check": {"checked": True, "passed": True}})
        for current in (active, active[:1]):
            trace.append({"phase": "decode" if method == "greedy" else "verify", "turn_index": turn,
                          "request_ids": current, "active_sequence_count": len(current), "input_shape": [len(current), 3],
                          "requests": [{"request_id": key, "proposed": 0 if method == "greedy" else 2,
                                        "accepted": index if method != "greedy" else 0} for index, key in enumerate(current)]})
    record = {"questions": questions, "trace": trace, "elapsed_s": 1.0}
    if identity is not None:
        record["identity_hash"] = ne._digest(identity)
    return record


def oracle_report(base, ids, dtype="bfloat16"):
    report = copy.deepcopy(base)
    report.update(dtype=dtype, target_parameter_dtypes=[f"torch.{dtype}"], question_ids=ids,
                  max_new_tokens=224, turn_index=0, isolation_check=True,
                  input_shapes={"input_ids": [2, 20], "pixel_values": [8, 12]})
    if dtype == "bfloat16":
        report["backend_flags"]["effective"] = copy.deepcopy(base["production_flags"])
    rows = [{"request_id": key, "token_ids": [11, 99], "new_tokens": 2, "finish_reason": "eos"} for key in ids]
    trace = [{"request_ids": ids}, {"request_ids": ids[:1]}]
    report["runs"] = {"engine_batch": {"requests": rows, "trace": trace}, "hf_batch": {"requests": rows},
                      "engine_serial": [{"requests": [row]} for row in rows], "hf_serial": [{"requests": [row]} for row in rows]}
    report["processor_alignment"] = [{"request_id": key, **{field: {"equal": True} for field in
                                      ("input_ids", "position_ids", "pixel_values", "image_grid_thw")}} for key in ids]
    geometry = {"request_ids": ids, "input_shape": [2, 1], "attention_shape": [2, 20], "position_shape": [3, 2, 1]}
    comparison = {"exact_tokens": True, "first_difference_token": None, "left_tokens": [11, 99], "right_tokens": [11, 99],
                  "steps": [{"step": index, "identical_emitted_prefix": True,
                              "logit_delta": {"equal": True, "nonfinite_mismatches": 0, "max_abs_delta": 0., "rms_delta": 0.},
                              "forward_geometry": {"left": geometry, "right": geometry}} for index in range(2)]}
    report["isolation"] = {"pixel_perturbation": {key: {"equal": True} for key in
                            ("first_image_unchanged", "input_ids_unchanged", "attention_mask_unchanged")},
                           "unchanged_first_request": copy.deepcopy(comparison),
                           "perturbed_run": {"requests": copy.deepcopy(rows)},
                           "swapped_run": {"requests": copy.deepcopy(list(reversed(rows)))},
                           "swapped_processor_alignment": copy.deepcopy(list(reversed(report["processor_alignment"]))),
                           "row_swap": {key: copy.deepcopy(comparison) for key in ids}}
    report["isolation"]["pixel_perturbation"]["second_image_change"] = {"equal": False}
    for comparison in report["isolation"]["row_swap"].values():
        for row in comparison["steps"]:
            row["forward_geometry"]["right"] = {**geometry, "request_ids": list(reversed(ids))}
            # Independent FP32 row permutations need not produce bitwise logits.
            row["logit_delta"].update(equal=False, max_abs_delta=0.00007, rms_delta=0.000001)
    return report


def fixture_bundle(root, method="vispec", batch=2):
    config = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())
    flags = {"cuda_matmul.allow_tf32": True, "cudnn.allow_tf32": True,
             "cuda_matmul.allow_bf16_reduced_precision_reduction": True}
    env = {"python": "3.11.0", "torch": "2.7.0", "transformers": "4.51.3", "cuda": "12.6",
           "hardware": {"name": "A6000", "driver": "575", "memory_bytes": 48000, "compute_capability": [8, 6]},
           "cpu_threads": {"torch_intraop": 4, "torch_interop": 1, "slurm_cpus_per_task": "4"}}
    target = {"repo_id": config["target_model"], "revision": "a" * 40}
    checkpoint = None if method == "greedy" else {"repo_id": f"owner/{method}", "revision": "b" * 40}
    source = {name: ne._digest(name) for name in ne.COMMON | {"tree_engine.py", "drafter_adapter.py"}}
    identity = {"config": config, "environment": env, "model_revision": target["revision"],
                "engine": "hf_qwen_ragged_cache_v2", "source": source, "attention": "sdpa",
                "backend_flags": flags, "parameter_dtypes": ["torch.bfloat16"], "method": method,
                "batch_size": batch, "stage": "smoke", "dataset_sha256": "d" * 64,
                "drafter_checkpoint": checkpoint}
    groups = PAIRS if batch == 2 else [[key] for key in IDS]
    records = [cohort_record(group, method, identity) for group in groups]
    serial = [cohort_record([key], method) for key in IDS]
    greedy_serial = [cohort_record([key], "greedy") for key in IDS]
    # One real fixture discrepancy must remain visible after a numerical pass.
    records[0]["questions"][0]["turns"][0]["token_ids"][0] = 12
    validation = {**ne._observed_structure(records, method, batch), "serial_records": serial,
                  "greedy_serial_records": greedy_serial, "token_differences": ne._differences(records, serial),
                  "same_path_method_vs_greedy_differences": [], "unexplained_method_vs_greedy_differences": [], "passed": False}
    plan = write(root / "production" / "plan.json", {"identity": identity, "cohorts": groups})
    record_paths = [write(root / "production" / f"cohort_{index:04}.json", record) for index, record in enumerate(records)]
    report = {"status": "completed", "diagnostic_only": True, "dtype": "float32",
              "target_parameter_dtypes": ["torch.float32"], "target": target, "config": config,
              "processor_config": ne._processor(identity), "dataset_sha256": identity["dataset_sha256"],
              "attention_implementation": "sdpa", "repetition_penalty": 1.0, "environment": env,
              "upstream": {"commit": ne.UPSTREAM, "method_source_clean": True}, "source_sha256": source,
              "backend_flags": {"effective": {**flags, "cuda_matmul.allow_tf32": False, "cudnn.allow_tf32": False}},
              "production_flags": flags, "mode": "smoke_cohorts", "max_new_tokens": 1024,
              "stop_ids": [99], "pad_id": 0,
              "question_ids": IDS, "smoke_workload": {"batch_size": 2, "cohorts": PAIRS, "expected_questions": 6,
                                                       "expected_turns": 9, "expected_turns_by_question": TURNS},
              "greedy_batch_vs_serial": [], "runs": {}, "methods": {}}
    report_path = root / "fp32" / "report.json"
    def make_run(name, actual_method, actual_groups, pin):
        planned = {"diagnostic_only": True, "diagnostic_mode": "smoke_cohorts", "method": actual_method,
                   "batch_size": max(map(len, actual_groups)), "config": config, "dtype": "float32", "target": target,
                   "drafter_checkpoint": pin, "upstream_commit": ne.UPSTREAM, "dataset_sha256": identity["dataset_sha256"],
                   "processor_config": ne._processor(identity), "expected_turns_by_question": TURNS,
                   "environment": env, "source_sha256": source, "backend_flags": report["backend_flags"]["effective"]}
        directory = report_path.parent / name
        planned_path = write(directory / "plan.json", {"identity": planned, "cohorts": actual_groups})
        refs = []
        for index, group in enumerate(actual_groups):
            path = write(directory / f"cohort_{index:04}.json", cohort_record(group, actual_method, planned))
            refs.append({**ne._reference(path, report_path.parent), "index": index, "question_ids": group,
                         "completed_questions": len(group), "completed_turns": sum(TURNS[key] for key in group)})
        return {"status": "completed", "expected_questions": 6, "expected_turns": 9,
                "completed_questions": 6, "completed_turns": 9,
                "plan": ne._reference(planned_path, report_path.parent), "records": refs}
    report["runs"]["greedy_batch"] = make_run("greedy/batch", "greedy", PAIRS, None)
    report["runs"]["greedy_serial"] = make_run("greedy/serial", "greedy", [[key] for key in IDS], None)
    if method != "greedy":
        report["methods"][method] = {"status": "completed", "checkpoint": checkpoint,
                                     "drafter_parameter_dtypes": ["torch.float32"],
                                     "runs": {"batch": make_run(f"{method}/batch", method, PAIRS, checkpoint),
                                              "serial": make_run(f"{method}/serial", method, [[key] for key in IDS], checkpoint)},
                                     "comparisons": {key: [] for key in ("batch_vs_own_serial", "batch_vs_greedy_batch", "own_serial_vs_greedy_serial")}}
    write(report_path, report)
    oracle_paths = [write(root / f"oracle{index}.json", oracle_report(report, ids)) for index, ids in enumerate(PAIRS[:2])]
    fp32_oracle_paths = [write(root / f"fp32-oracle{index}.json", oracle_report(report, ids, "float32"))
                        for index, ids in enumerate(PAIRS[:2])]
    certificate = ne.build_certificate(identity, validation, root, production_plan=plan,
                                       production_records=record_paths, fp32_smoke=report_path,
                                       bf16_oracles=oracle_paths, fp32_oracles=fp32_oracle_paths)
    return identity, validation, certificate


def mutate_report(root, certificate, mutate, role="fp32_smoke"):
    reference = (certificate[role] if role == "fp32_smoke" else
                 certificate["fp32_oracles" if role == "fp32_oracle" else "bf16_oracles"][0])
    path = root / reference["path"]
    report = json.loads(path.read_text())
    mutate(report)
    write(path, report)
    reference["sha256"] = ne._reference(path, root)["sha256"]


@pytest.mark.parametrize("method,batch", [("greedy", 1), ("greedy", 2), ("vispec", 1), ("vispec", 2), ("eagle", 2)])
def test_content_bound_full_witness_preserves_differences_and_inputs(tmp_path, method, batch):
    identity, validation, certificate = fixture_bundle(tmp_path, method, batch)
    before = copy.deepcopy((identity, validation, certificate))
    path = write(tmp_path / "certificate.json", certificate)
    result = ne.verify_numerical_evidence(identity, validation, path, tmp_path)
    assert result["passed"] and result["classification"] == "validated_numerical"
    assert not result["bitwise_equivalent"] and result["token_difference_count"] == 1
    assert (identity, validation, certificate) == before


@pytest.mark.parametrize("mutation,reason", [
    (lambda r: r.update(max_new_tokens=64), "full-length"),
    (lambda r: r.update(mode="pair"), "full-length"),
    (lambda r: r.update(status="completed_with_failures"), "not completed"),
    (lambda r: r["smoke_workload"].update(expected_turns=8), "workload differs"),
    (lambda r: r["source_sha256"].pop("core.py"), "core.py"),
    (lambda r: r["source_sha256"].update(**{"runtime.py": "e" * 64}), "runtime.py"),
    (lambda r: r["target"].update(revision="b" * 40), "Target checkpoint"),
    (lambda r: r["environment"]["hardware"].update(name="H100"), "hardware"),
    (lambda r: r["backend_flags"]["effective"].update(**{"cuda_matmul.allow_tf32": True}), "Backend flag"),
    (lambda r: r["processor_config"].update(use_fast=False), "Processor"),
    (lambda r: r["methods"]["vispec"].update(drafter_parameter_dtypes=["torch.bfloat16"]), "drafter parameters"),
    (lambda r: r["methods"]["vispec"]["checkpoint"].update(revision="e" * 40), "Drafter checkpoint"),
    (lambda r: r["runs"]["greedy_batch"]["records"].pop(), "indices"),
])
def test_semantic_rejection_even_when_outer_report_hash_is_updated(tmp_path, mutation, reason):
    identity, validation, certificate = fixture_bundle(tmp_path)
    mutate_report(tmp_path, certificate, mutation)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and reason in " ".join(result["reasons"])


def test_hash_failure_and_path_traversal_fail_closed(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path)
    path = tmp_path / certificate["fp32_smoke"]["path"]
    path.write_text(path.read_text() + " ")
    assert "hash mismatch" in str(ne.verify_numerical_evidence(identity, validation, certificate, tmp_path))
    certificate["fp32_smoke"]["path"] = "../outside.json"
    assert "confined" in str(ne.verify_numerical_evidence(identity, validation, certificate, tmp_path))


@pytest.mark.parametrize("mutation,reason", [
    (lambda r: r.update(max_new_tokens=16), "short"),
    (lambda r: r["runs"]["hf_batch"]["requests"][0]["token_ids"].__setitem__(0, 42), "HF batch parity"),
    (lambda r: r["isolation"]["unchanged_first_request"]["steps"][0]["logit_delta"].update(equal=False), "isolation logits"),
    (lambda r: r["runs"]["engine_batch"].update(trace=[{"request_ids": IDS[:2]}]), "retirement"),
    (lambda r: r["processor_alignment"][0]["pixel_values"].update(equal=False), "preprocessing"),
])
def test_independent_bf16_oracles_are_mandatory_and_scoped(tmp_path, mutation, reason):
    identity, validation, certificate = fixture_bundle(tmp_path)
    mutate_report(tmp_path, certificate, mutation, "oracle")
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and reason in str(result)


def test_raw_fp32_tokens_override_summary_claims(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path)
    def mutate(report):
        ref = report["methods"]["vispec"]["runs"]["batch"]["records"][0]
        path = tmp_path / "fp32" / ref["path"]
        record = json.loads(path.read_text())
        record["questions"][0]["turns"][0]["token_ids"][0] = 42
        write(path, record)
        ref["sha256"] = ne._reference(path, tmp_path)["sha256"]
    mutate_report(tmp_path, certificate, mutate)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "FP32 method equality" in str(result)


def test_certificate_cannot_hide_original_differences_or_structural_failure(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path)
    validation["token_differences"] = []
    certificate["original_validation_sha256"] = ne._digest(ne.legacy_validation(validation))
    assert "differences do not match" in str(ne.verify_numerical_evidence(identity, validation, certificate, tmp_path))
    validation["shared_decode_forward"] = False
    certificate["original_validation_sha256"] = ne._digest(ne.legacy_validation(validation))
    assert "structural gate failed" in str(ne.verify_numerical_evidence(identity, validation, certificate, tmp_path))


def test_unrelated_source_changes_do_not_invalidate_method_evidence(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path)
    identity["source"]["medusa_adapter.py"] = "c" * 64
    plan_path = tmp_path / certificate["production_plan"]["path"]
    plan = json.loads(plan_path.read_text())
    plan["identity"] = identity
    write(plan_path, plan)
    certificate["production_plan"] = ne._reference(plan_path, tmp_path)
    certificate["production_identity_sha256"] = ne._digest(identity)
    for ref in certificate["production_records"]:
        path = tmp_path / ref["path"]
        record = json.loads(path.read_text())
        record["identity_hash"] = ne._digest(identity)
        write(path, record)
        ref["sha256"] = ne._reference(path, tmp_path)["sha256"]
    assert ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)["passed"]


@pytest.mark.parametrize("method,batch", [("sam", 2), ("vispec", 4)])
def test_no_global_method_or_batch_exception(tmp_path, method, batch):
    identity, validation, certificate = fixture_bundle(tmp_path)
    identity.update(method=method, batch_size=batch)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"]


@pytest.mark.parametrize("change,reason", [("turn", "Turn identity"), ("eos", "Terminal accounting"),
                                          ("raw_identity", "Raw record identity"), ("trace", "Trace active batch")])
def test_raw_accounting_and_tensor_batch_proof_cannot_be_replaced_by_booleans(tmp_path, change, reason):
    identity, validation, certificate = fixture_bundle(tmp_path)
    def mutate(report):
        ref = report["methods"]["vispec"]["runs"]["batch"]["records"][0]
        path = tmp_path / "fp32" / ref["path"]
        record = json.loads(path.read_text())
        if change == "turn":
            record["questions"][0]["turns"][1]["turn_index"] = 0
        elif change == "eos":
            record["questions"][0]["turns"][0]["token_ids"][-1] = 12
        elif change == "raw_identity":
            record["identity_hash"] = "a" * 64
        else:
            record["trace"][1]["input_shape"][0] = 1
        write(path, record)
        ref["sha256"] = ne._reference(path, tmp_path)["sha256"]
    mutate_report(tmp_path, certificate, mutate)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and reason in str(result)


def test_duplicate_or_missing_oracle_pairs_are_not_coverage(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path)
    certificate["bf16_oracles"][1] = certificate["bf16_oracles"][0]
    assert "Duplicate oracle pair" in str(ne.verify_numerical_evidence(identity, validation, certificate, tmp_path))
    certificate["bf16_oracles"].pop()
    assert "Two independent" in str(ne.verify_numerical_evidence(identity, validation, certificate, tmp_path))


def test_malformed_certificate_and_duplicate_json_fields_return_failed_details(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path)
    path = tmp_path / "certificate.json"
    path.write_text('{"schema_version":1,"schema_version":1}')
    assert "Duplicate JSON key" in str(ne.verify_numerical_evidence(identity, validation, path, tmp_path))
    path.write_text("[]")
    assert not ne.verify_numerical_evidence(identity, validation, path, tmp_path)["passed"]


def test_build_helper_refuses_incomplete_evidence_and_never_writes_a_certificate(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path)
    with pytest.raises(ValueError, match="Two independent"):
        ne.build_certificate(identity, validation, tmp_path,
                             production_plan=tmp_path / certificate["production_plan"]["path"],
                             production_records=[tmp_path / ref["path"] for ref in certificate["production_records"]],
                             fp32_smoke=tmp_path / certificate["fp32_smoke"]["path"], bf16_oracles=[],
                             fp32_oracles=[tmp_path / ref["path"] for ref in certificate["fp32_oracles"]])
    assert not (tmp_path / "certificate.json").exists()


def change_swap_output(report):
    first = report["question_ids"][0]
    row = next(row for row in report["isolation"]["swapped_run"]["requests"] if row["request_id"] == first)
    row["token_ids"] = [42, 99]
    comparison = report["isolation"]["row_swap"][first]
    comparison.update(exact_tokens=False, first_difference_token=0, right_tokens=[42, 99])
    comparison["steps"][1]["identical_emitted_prefix"] = False
    comparison["steps"][0]["logit_delta"].update(max_abs_delta=0.5, rms_delta=0.01)


def test_bf16_row_swap_changes_require_matching_independent_fp32_witnesses(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path)
    mutate_report(tmp_path, certificate, change_swap_output, "oracle")
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert result["passed"]
    evidence = result["oracle_diagnostics"]["bfloat16"][0]["row_swap"][IDS[0]]
    assert not evidence["exact_tokens"] and evidence["first_difference_token"] == 0
    assert evidence["max_same_prefix_logit_delta"] == 0.5
    del certificate["fp32_oracles"]
    assert not ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)["passed"]


def test_row_permutation_is_not_identical_numerical_geometry():
    original = {"request_ids": ["a", "b"], "input_shape": [2, 1], "attention_shape": [2, 20], "position_shape": [3, 2, 1]}
    assert not ne._same_geometry(original, {**original, "request_ids": ["b", "a"]})
    assert ne._same_geometry(original, copy.deepcopy(original))


@pytest.mark.parametrize("mutate,reason", [
    (change_swap_output, "FP32 isolation/row-swap tokens differ"),
    (lambda r: r["isolation"]["swapped_processor_alignment"][0]["pixel_values"].update(equal=False), "swapped preprocessing"),
    (lambda r: r["isolation"]["row_swap"][IDS[0]]["steps"][0]["logit_delta"].update(rms_delta=None), "logit delta"),
    (lambda r: r["isolation"]["row_swap"][IDS[0]]["steps"].pop(), "per-prefix logit evidence"),
    (lambda r: r.update(max_new_tokens=256), "workload/layout mismatch"),
])
def test_fp32_swap_witness_must_be_complete_and_exact(tmp_path, mutate, reason):
    identity, validation, certificate = fixture_bundle(tmp_path)
    mutate_report(tmp_path, certificate, mutate, "fp32_oracle")
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and reason in str(result)


def test_bf16_swapped_processor_corruption_is_never_numerical(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path)
    mutate_report(tmp_path, certificate,
                  lambda r: r["isolation"]["swapped_processor_alignment"][1]["position_ids"].update(equal=False), "oracle")
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "swapped preprocessing" in str(result)


def test_fp32_batch_serial_divergence_is_not_waived(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path)
    def mutate(report):
        for name in ("engine_serial", "hf_serial"):
            report["runs"][name][0]["requests"][0]["token_ids"] = [42, 99]
    mutate_report(tmp_path, certificate, mutate, "fp32_oracle")
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "FP32 batch/serial token parity" in str(result)


def test_original_cohort_byte_bindings_reject_alternate_timings(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path)
    validation.update(identity_hash=ne._digest(identity),
                      cohort_hashes={f"cohort_{index:04d}.json": ref["sha256"]
                                     for index, ref in enumerate(certificate["production_records"])})
    assert ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)["passed"]
    original = tmp_path / certificate["production_records"][0]["path"]
    alternate = json.loads(original.read_text())
    alternate["elapsed_s"] += 1.0
    path = write(tmp_path / "alternate" / "cohort_0000.json", alternate)
    certificate["production_records"][0] = ne._reference(path, tmp_path)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "original cohort byte bindings" in str(result)


def test_optional_original_identity_binding_must_match(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path)
    validation["identity_hash"] = "a" * 64
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "Original validation identity" in str(result)
