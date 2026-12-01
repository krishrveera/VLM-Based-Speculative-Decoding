"""Adversarial manifest tests; fabricated tiny JSON is fixture data, never evidence."""
import copy
import json
from pathlib import Path
import tempfile

import pytest

import numerical_evidence as ne


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    return path


IDS = ["mmspec_401", "mmspec_236", "mmspec_459", "mmspec_565", "mmspec_10", "mmspec_20"]
TURNS = {key: 2 if index % 2 == 0 else 1 for index, key in enumerate(IDS)}
PAIRS = [IDS[index:index + 2] for index in range(0, 6, 2)]


def cohort_record(ids, method, identity=None, inherited=None, turns=None):
    turns = turns or TURNS
    questions, trace = [], []
    for key in ids:
        questions.append({"question_id": key, "image_sha256": ne._digest(key), "expected_turns": turns[key],
                          "turns": [{"request_id": key, "turn_index": index, "token_ids": [11, 99],
                                     "new_tokens": 2, "finish_reason": "eos"} for index in range(turns[key])]})
    if inherited and IDS[0] in ids:
        row = next(row for row in questions if row["question_id"] == IDS[0])
        before = [5] * 64 if inherited == "pld" else [5, 6] * 3
        if method == "greedy":
            row["turns"][0].update(token_ids=before + [7, 99], new_tokens=len(before) + 2)
        else:
            emitted = before if inherited == "pld" else before[:-2]
            row["turns"][0].update(token_ids=emitted, new_tokens=len(emitted), finish_reason=ne.INHERITED_GUARDS[inherited])
            if inherited == "sam":
                row["turns"][0]["repetition_trim"] = {"before_trim_token_ids": before, "trim_tail_tokens": 2,
                    "repeat_times": 3, "trimmed_token_ids": before[-2:], "trimmed_accepted_by_round": {}, "round_index": 1}
            row["turns"][1].update(token_ids=[42, 99])
    for turn in range(max(turns[key] for key in ids)):
        active = [key for key in ids if turns[key] > turn]
        trace.append({"phase": "prefill", "turn_index": turn, "request_ids": active,
                      "active_sequence_count": len(active), "input_shape": [len(active), 4 + len(active)],
                      "prompt_lengths": [4 + index for index in range(len(active))],
                      "projection_check": {"checked": True, "passed": True} if len(active) <= 2 and method != "recycling" else None})
        for current in (active, active[:1]):
            trace.append({"phase": "decode" if method == "greedy" else "verify", "turn_index": turn,
                          "request_ids": current, "active_sequence_count": len(current), "input_shape": [len(current), 3],
                          "requests": [{"request_id": key, "proposed": 0 if method == "greedy" else 2,
                                        "accepted": index % 2 if method != "greedy" else 0} for index, key in enumerate(current)]})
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


def fixture_bundle(root, method="vispec", batch=2, inherited=False):
    config = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())
    flags = {"cuda_matmul.allow_tf32": True, "cudnn.allow_tf32": True,
             "cuda_matmul.allow_bf16_reduced_precision_reduction": True}
    env = {"python": "3.11.0", "torch": "2.7.0", "transformers": "4.51.3", "cuda": "12.6",
           "hardware": {"name": "A6000", "driver": "575", "memory_bytes": 48000, "compute_capability": [8, 6]},
           "cpu_threads": {"torch_intraop": 4, "torch_interop": 1, "slurm_cpus_per_task": "4"}}
    target = {"repo_id": config["target_model"], "revision": "a" * 40}
    checkpoint = {"repo_id": f"owner/{method}", "revision": "b" * 40} if method in ne.LEARNED else None
    source = {name: ne._digest(name) for name in ne.COMMON | set().union(*ne.METHOD_DEPENDENCIES.values())}
    question_ids = IDS + [f"mmspec_extra_{index}" for index in range(max(6, batch) - 6)]
    turns = {key: TURNS.get(key, 1) for key in question_ids}
    split = "test" if batch == 64 else "testmini"
    identity = {"config": config, "environment": env, "model_revision": target["revision"],
                "engine": "hf_qwen_ragged_cache_v2", "source": source, "attention": "sdpa",
                "backend_flags": flags, "parameter_dtypes": ["torch.bfloat16"], "method": method,
                "batch_size": batch, "stage": "smoke", "dataset_sha256": ("f" if batch == 64 else "d") * 64,
                "drafter_checkpoint": checkpoint}
    groups = [question_ids[index:index + batch] for index in range(0, len(question_ids), batch)]
    reference_batch = max(2, batch)
    reference_groups = [question_ids[index:index + reference_batch] for index in range(0, len(question_ids), reference_batch)]
    inherited_method = method if inherited else None
    records = [cohort_record(group, method, identity, inherited_method, turns) for group in groups]
    serial = [cohort_record([key], method, inherited=inherited_method, turns=turns) for key in question_ids]
    greedy_serial = [cohort_record([key], "greedy", inherited=inherited_method, turns=turns) for key in question_ids]
    # One real fixture discrepancy must remain visible after a numerical pass.
    changed_question = next(row for record in records for row in record["questions"]
                            if row["question_id"] == IDS[1 if inherited else 0])
    if method != "lookahead":
        changed_question["turns"][0]["token_ids"][0] = 12
    greedy_differences = ne._differences(serial, greedy_serial)
    unexplained, _ = ne._inherited_differences(method, serial, greedy_serial, greedy_differences)
    validation = {**ne._observed_structure(records, method, batch), "serial_records": serial,
                  "greedy_serial_records": greedy_serial, "token_differences": ne._differences(records, serial),
                  "same_path_method_vs_greedy_differences": greedy_differences,
                  "unexplained_method_vs_greedy_differences": unexplained, "passed": False}
    plan = write(root / "production" / "plan.json", {"identity": identity, "cohorts": groups})
    record_paths = [write(root / "production" / f"cohort_{index:04}.json", record) for index, record in enumerate(records)]
    report = {"status": "completed", "diagnostic_only": True, "dtype": "float32",
              "target_parameter_dtypes": ["torch.float32"], "target": target, "config": config,
              "processor_config": ne._processor(identity), "dataset_sha256": identity["dataset_sha256"],
              "split": split,
              "attention_implementation": "sdpa", "repetition_penalty": 1.0, "environment": env,
              "upstream": {"commit": ne.UPSTREAM, "method_source_clean": True}, "source_sha256": source,
              "backend_flags": {"effective": {**flags, "cuda_matmul.allow_tf32": False, "cudnn.allow_tf32": False}},
              "production_flags": flags, "mode": "smoke_cohorts", "max_new_tokens": 1024,
              "stop_ids": [99], "pad_id": 0,
              "question_ids": question_ids, "smoke_workload": {"batch_size": reference_batch, "cohorts": reference_groups,
                  "expected_questions": len(question_ids), "expected_turns": sum(turns.values()), "expected_turns_by_question": turns},
              "greedy_batch_vs_serial": [], "runs": {}, "methods": {}}
    if batch > 2:
        report.update(requested_batch_size=batch, diagnostic_token_cap=1024,
                      short_final_batch_policy=ne.SHORT_FINAL_BATCH_POLICY)
        report["smoke_workload"].update(requested_batch_size=batch, max_new_tokens=1024, split=split,
                                        short_final_batch_policy=ne.SHORT_FINAL_BATCH_POLICY)
    report_path = root / "fp32" / "report.json"
    def make_run(name, actual_method, actual_groups, pin):
        planned = {"diagnostic_only": True, "diagnostic_mode": "smoke_cohorts", "method": actual_method,
                   "batch_size": max(map(len, actual_groups)), "config": config, "dtype": "float32", "target": target,
                   "drafter_checkpoint": pin, "upstream_commit": ne.UPSTREAM, "dataset_sha256": identity["dataset_sha256"],
                   "processor_config": ne._processor(identity), "expected_turns_by_question": turns,
                   "environment": env, "source_sha256": source, "backend_flags": report["backend_flags"]["effective"]}
        directory = report_path.parent / name
        planned_path = write(directory / "plan.json", {"identity": planned, "cohorts": actual_groups})
        refs, raw = [], []
        for index, group in enumerate(actual_groups):
            record = cohort_record(group, actual_method, planned, inherited_method, turns)
            raw.append(record)
            path = write(directory / f"cohort_{index:04}.json", record)
            refs.append({**ne._reference(path, report_path.parent), "index": index, "question_ids": group,
                         "completed_questions": len(group), "completed_turns": sum(turns[key] for key in group)})
        result = {"status": "completed", "expected_questions": len(question_ids), "expected_turns": sum(turns.values()),
                  "completed_questions": len(question_ids), "completed_turns": sum(turns.values()),
                  "plan": ne._reference(planned_path, report_path.parent), "records": refs}
        if batch > 2:
            result.update(requested_batch_size=planned["batch_size"], max_new_tokens=1024,
                          short_final_batch_policy=ne.SHORT_FINAL_BATCH_POLICY,
                          batching_proof=ne._requested_batch_proof(raw, actual_method, planned["batch_size"]))
        return result
    report["runs"]["greedy_batch"] = make_run("greedy/batch", "greedy", reference_groups, None)
    report["runs"]["greedy_serial"] = make_run("greedy/serial", "greedy", [[key] for key in question_ids], None)
    if method != "greedy":
        report["methods"][method] = {"status": "completed", "checkpoint": checkpoint,
                                     "drafter_parameter_dtypes": ["torch.float32"] if method in ne.LEARNED else [],
                                     "runs": {"batch": make_run(f"{method}/batch", method, reference_groups, checkpoint),
                                              "serial": make_run(f"{method}/serial", method, [[key] for key in question_ids], checkpoint)},
                                     "comparisons": {"batch_vs_own_serial": [],
                                                     "batch_vs_greedy_batch": greedy_differences,
                                                     "own_serial_vs_greedy_serial": greedy_differences}}
    write(report_path, report)
    oracle_paths = [write(root / f"oracle{index}.json", oracle_report(report, ids)) for index, ids in enumerate(PAIRS[:2])]
    fp32_oracle_paths = [write(root / f"fp32-oracle{index}.json", oracle_report(report, ids, "float32"))
                        for index, ids in enumerate(PAIRS[:2])]
    if method in ne.AUDITED_METHODS:
        # Deliberately incomplete legacy-style fixture: it must not acquire an
        # observer approval. Complete observed bundles are exercised separately.
        certificate = {"schema_version": 1, "policy": ne.POLICY, "method": method, "batch_sizes": [batch],
            "production_identity_sha256": ne._digest(identity), "original_validation_sha256": ne._digest(ne.legacy_validation(validation)),
            "production_plan": ne._reference(plan, root), "production_records": [ne._reference(path, root) for path in record_paths],
            "fp32_smoke": ne._reference(report_path, root), "bf16_oracles": [ne._reference(path, root) for path in oracle_paths],
            "fp32_oracles": [ne._reference(path, root) for path in fp32_oracle_paths]}
    else:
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


@pytest.mark.parametrize("marker", ["reference_memory_policy", "reference_sources", "offload_checks",
                                     "calibration_proof", "external_validation_required", "calibration_group",
                                     "reference_calibration_group", "reference_producer_sources"])
def test_offload_markers_require_explicit_certificate_proof(tmp_path, marker):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=32)
    mutate_report(tmp_path, certificate, lambda report: report.update({marker: {"passed": True}}))
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "explicit calibrated-proof reference" in str(result)


@pytest.mark.parametrize("method,batch", [("vispec", 2), ("vispec", 16), ("vispec", 64)])
def test_offload_reference_scope_cannot_expand_implicitly(tmp_path, method, batch):
    identity, validation, certificate = fixture_bundle(tmp_path, method=method, batch=batch)
    mutate_report(tmp_path, certificate, lambda report: report.update(kind="decoder_offload_reference"))
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "only for B32" in str(result)


@pytest.mark.parametrize("marker", ["reference_memory_phase", "reference_calibration_group", "reference_producer_sources"])
def test_offload_plan_markers_cannot_be_hidden_by_relabeling_report(tmp_path, marker):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=32)
    def mark_plan(report):
        run = report["runs"]["greedy_batch"]
        path = tmp_path / "fp32" / run["plan"]["path"]
        plan = json.loads(path.read_text())
        plan["identity"][marker] = {"mode": "offloaded"}
        write(path, plan)
        run["plan"] = ne._reference(path, tmp_path / "fp32")
        # Keep record identities internally consistent so only the stripped
        # residency metadata, not a stale outer digest, explains the rejection.
        for reference in run["records"]:
            raw_path = tmp_path / "fp32" / reference["path"]
            record = json.loads(raw_path.read_text())
            record["identity_hash"] = ne._digest(plan["identity"])
            write(raw_path, record)
            reference.update(ne._reference(raw_path, tmp_path / "fp32"))
    mutate_report(tmp_path, certificate, mark_plan)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "explicit calibrated-proof reference" in str(result)


def test_offload_proof_cannot_relabel_an_ordinary_resident_report(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=32)
    certificate["fp32_offload_calibration"] = ne._reference(write(tmp_path / "proof.json", {"passed": True}), tmp_path)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "ordinary resident" in str(result)


@pytest.mark.parametrize("marker", ["reference_memory_policy", "reference_memory_phase", "reference_calibration_group"])
def test_reference_residency_fields_never_authorize_measured_offload(tmp_path, marker):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=32)
    report, path = ne._load(certificate["fp32_smoke"], tmp_path)
    # Even a resident reference cannot authorize changing measured residency.
    with pytest.raises(ValueError, match="measured production residency"):
        ne._fp32_certificate_reference(report, path, tmp_path, {**identity, marker: "unapproved"},
                                        report["smoke_workload"]["expected_turns_by_question"],
                                        report["smoke_workload"]["cohorts"], certificate)


def test_offload_proof_path_is_explicitly_confined_before_replay(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=32)
    mutate_report(tmp_path, certificate, lambda report: report.update(kind="decoder_offload_reference"))
    certificate["fp32_offload_calibration"] = {"path": "../outside.json", "sha256": "a" * 64}
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "confined" in str(result)


@pytest.mark.parametrize("method,batch", [("greedy", 1), ("vispec", 2), ("eagle", 32)])
def test_ordinary_certificate_result_schema_remains_unchanged(tmp_path, method, batch):
    identity, validation, certificate = fixture_bundle(tmp_path, method=method, batch=batch)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    expected = {"passed", "classification", "policy", "bitwise_equivalent", "token_difference_count",
                "method_vs_greedy_difference_count", "certificate_sha256", "fp32_report_sha256",
                "bf16_oracle_sha256", "fp32_oracle_sha256", "oracle_diagnostics",
                "isolation_same_geometry_steps", "reasons"}
    if batch > 2:
        expected.add("workload_coverage")
    assert result["passed"] and set(result) == expected
    assert "fp32_offload_calibration" not in certificate


@pytest.fixture
def offload_consumer_root():
    # Keep nested synthetic calibration/report paths below Windows MAX_PATH.
    parent = Path(__file__).resolve().parents[2] / "third_party"
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="offload-consumer-", dir=parent) as directory:
        yield Path(directory)


def _refresh_offload_proof(bundle):
    report = json.loads(bundle["report_path"].read_text())
    report["calibration_proof"] = {**ne._reference(bundle["proof_path"], bundle["root"]),
                                   "bytes": bundle["proof_path"].stat().st_size}
    write(bundle["report_path"], report)
    bundle["certificate"]["fp32_smoke"] = ne._reference(bundle["report_path"], bundle["root"])
    bundle["certificate"]["fp32_offload_calibration"] = ne._reference(bundle["proof_path"], bundle["root"])


@pytest.mark.parametrize("method", ["greedy", "vispec", "eagle"])
def test_offloaded_b32_reference_requires_real_calibration_and_all_ordinary_gates(offload_consumer_root, monkeypatch, method):
    from test_offload_evidence import reference_fixture
    root = offload_consumer_root
    bundle = reference_fixture(root, monkeypatch, method)
    before = copy.deepcopy((bundle["identity"], bundle["validation"], bundle["certificate"]))
    bytes_before = {path: path.read_bytes() for path in (bundle["report_path"], bundle["proof_path"])}
    result = ne.verify_numerical_evidence(*before, root)
    assert result["passed"] and result["token_difference_count"] == 1
    evidence = result["fp32_reference_memory_evidence"]
    assert evidence["raw_report_status"] == "completed_external_validation_required"
    assert evidence["details"]["requested_batch_size"] == 32
    assert evidence["details"]["completed_questions_per_path"] == 32
    assert evidence["details"]["completed_turns_per_path"] == 35
    assert not evidence["details"]["performance_eligible"]
    assert evidence["measured_production_residency_unchanged"]
    certificate = bundle["certificate"]
    rebuilt = ne.build_certificate(bundle["identity"], bundle["validation"], root,
        production_plan=root / certificate["production_plan"]["path"],
        production_records=[root / ref["path"] for ref in certificate["production_records"]],
        fp32_smoke=bundle["report_path"], bf16_oracles=[root / ref["path"] for ref in certificate["bf16_oracles"]],
        fp32_oracles=[root / ref["path"] for ref in certificate["fp32_oracles"]],
        fp32_offload_calibration=bundle["proof_path"])
    assert rebuilt == certificate
    assert (bundle["identity"], bundle["validation"], bundle["certificate"]) == before
    assert all(path.read_bytes() == value for path, value in bytes_before.items())


@pytest.mark.parametrize("change,reason", [("tokens", "FP32 method equality"),
                                            ("geometry", "Trace"), ("oracle", "HF batch parity")])
def test_offload_calibration_cannot_waive_existing_raw_checks(offload_consumer_root, monkeypatch, change, reason):
    from test_offload_evidence import reference_fixture
    bundle = reference_fixture(offload_consumer_root, monkeypatch)
    root, certificate = bundle["root"], bundle["certificate"]
    if change == "oracle":
        mutate_report(root, certificate,
                      lambda report: report["runs"]["hf_batch"]["requests"][0]["token_ids"].__setitem__(0, 42), "oracle")
    else:
        report = json.loads(bundle["report_path"].read_text())
        ref = report["methods"]["vispec"]["runs"]["batch"]["records"][0]
        path = bundle["report_path"].parent / ref["path"]
        record = json.loads(path.read_text())
        if change == "tokens":
            record["questions"][0]["turns"][0]["token_ids"][0] = 42
        else:
            record["trace"][0]["input_shape"][0] = 16
        write(path, record)
        ref.update(ne._reference(path, bundle["report_path"].parent))
        write(bundle["report_path"], report)
        certificate["fp32_smoke"] = ne._reference(bundle["report_path"], root)
    result = ne.verify_numerical_evidence(bundle["identity"], bundle["validation"], certificate, root)
    assert not result["passed"] and reason in str(result)


def test_offload_cached_success_cannot_hide_rehashed_bad_calibration(offload_consumer_root, monkeypatch):
    from test_offload_evidence import reference_fixture, mutate_short
    bundle = reference_fixture(offload_consumer_root, monkeypatch)
    mutate_short(bundle["root"], bundle["calibration_report_path"], bundle["proof_path"],
                 lambda short: short["offloaded"]["runs"][0]["calls"][0]["logits"].update(sha256="e" * 64))
    proof = json.loads(bundle["proof_path"].read_text())
    proof["passed"] = True
    write(bundle["proof_path"], proof)
    _refresh_offload_proof(bundle)
    result = ne.verify_numerical_evidence(bundle["identity"], bundle["validation"], bundle["certificate"], bundle["root"])
    assert not result["passed"] and "differ bitwise" in str(result)


def test_offload_certificate_must_name_the_report_bound_calibration_path(offload_consumer_root, monkeypatch):
    import shutil
    from test_offload_evidence import reference_fixture
    bundle = reference_fixture(offload_consumer_root, monkeypatch)
    other = bundle["root"] / "identical-proof-other-path.json"
    shutil.copyfile(bundle["proof_path"], other)
    bundle["certificate"]["fp32_offload_calibration"] = ne._reference(other, bundle["root"])
    result = ne.verify_numerical_evidence(bundle["identity"], bundle["validation"], bundle["certificate"], bundle["root"])
    assert not result["passed"] and "same calibration proof" in str(result)


def test_offload_first3_calibration_cannot_authorize_another_method(offload_consumer_root, monkeypatch):
    from test_offload_evidence import reference_fixture
    bundle = reference_fixture(offload_consumer_root, monkeypatch, method="eagle2")
    result = ne.verify_numerical_evidence(bundle["identity"], bundle["validation"], bundle["certificate"], bundle["root"])
    assert not result["passed"] and "independent replay" in str(result)


def test_offload_reviewed_original_verifier_pair_is_explicit_not_per_file(offload_consumer_root, monkeypatch):
    import offload_evidence as oe
    from test_offload_evidence import reference_fixture
    bundle = reference_fixture(offload_consumer_root, monkeypatch)
    proof = json.loads(bundle["proof_path"].read_text())
    proof["verifier_sources"] = copy.deepcopy(oe.REVIEWED_VERIFIER_TUPLES[0])
    write(bundle["proof_path"], proof)
    _refresh_offload_proof(bundle)
    result = ne.verify_numerical_evidence(bundle["identity"], bundle["validation"], bundle["certificate"], bundle["root"])
    assert result["passed"]
    assert result["fp32_reference_memory_evidence"]["details"]["calibration_replay"]["verifier_compatibility"] == "reviewed_original_r1_r2"
    proof["verifier_sources"]["numerical_evidence.py"] = oe.verifier_sources()["numerical_evidence.py"]
    write(bundle["proof_path"], proof)
    _refresh_offload_proof(bundle)
    result = ne.verify_numerical_evidence(bundle["identity"], bundle["validation"], bundle["certificate"], bundle["root"])
    assert not result["passed"] and "source binding" in str(result)


@pytest.mark.parametrize("group,method,batch", [
    ("first3", "vispec", 32), ("eagle23", "eagle2", 32), ("eagle23", "eagle3", 32),
    ("heads", "medusa", 32), ("heads", "msd", 32), ("lookup", "pld", 32), ("lookup", "sam", 32),
    ("recycling", "recycling", 16), ("recycling", "recycling", 32),
])
def test_fresh_calibrated_method_groups_pass_all_consumer_checks(offload_consumer_root, monkeypatch, group, method, batch):
    from test_offload_methods_evidence import group_fixture
    import offload_methods_evidence as policy
    bundle = group_fixture(offload_consumer_root, monkeypatch, group=group, method=method, batch=batch)
    before = copy.deepcopy((bundle["identity"], bundle["validation"], bundle["certificate"]))
    result = ne.verify_numerical_evidence(*before, bundle["root"])
    assert result["passed"], result
    details = result["fp32_reference_memory_evidence"]["details"]
    assert details["requested_batch_size"] == batch
    assert details["completed_questions_per_path"] == batch
    assert details["completed_turns_per_path"] == batch + 3
    calibration = details["calibration_replay"]
    assert calibration["calibration_group"] == group
    assert calibration["produced_verifier_sources"] == policy.verifier_sources(group)
    assert calibration["replayed_verifier_sources"] == policy.verifier_sources(group)
    assert (bundle["identity"], bundle["validation"], bundle["certificate"]) == before
    assert not details["performance_eligible"]
    if method == "recycling":
        # Both the FP32 reference and the production-bound BF16 observer must
        # survive their complete independent state/ancestry replay.
        assert result["observer_evidence"]["passed"]
        assert result["observer_evidence"]["bf16_method_report_sha256"]


def test_fresh_group_calibration_does_not_expand_b16_consumer_scope(offload_consumer_root, monkeypatch):
    from test_offload_methods_evidence import group_fixture
    bundle = group_fixture(offload_consumer_root, monkeypatch, group="eagle23", method="eagle2", batch=16)
    result = ne.verify_numerical_evidence(bundle["identity"], bundle["validation"], bundle["certificate"], bundle["root"])
    assert not result["passed"] and "only for B32 methods or B16 Recycling" in str(result)


def test_group_calibration_cannot_transfer_to_a_different_method_group(offload_consumer_root, monkeypatch):
    from test_offload_methods_evidence import group_fixture
    bundle = group_fixture(offload_consumer_root, monkeypatch, group="heads", method="medusa")
    report = json.loads(bundle["report_path"].read_text())
    report["calibration_group"] = "eagle23"
    write(bundle["report_path"], report)
    bundle["certificate"]["fp32_smoke"] = ne._reference(bundle["report_path"], bundle["root"])
    result = ne.verify_numerical_evidence(bundle["identity"], bundle["validation"], bundle["certificate"], bundle["root"])
    assert not result["passed"] and "independent replay" in str(result)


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


@pytest.mark.parametrize("method,batch", [("recycling", 2), ("vispec", 4)])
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


@pytest.mark.parametrize("method", ["eagle2", "eagle3", "medusa", "msd", "pld", "sam"])
def test_remaining_methods_require_their_own_complete_fp32_witness(tmp_path, method):
    identity, validation, certificate = fixture_bundle(tmp_path, method)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert result["passed"] and result["token_difference_count"] == (0 if method == "lookahead" else 1)
    report = json.loads((tmp_path / certificate["fp32_smoke"]["path"]).read_text())
    assert report["methods"][method]["drafter_parameter_dtypes"] == (["torch.float32"] if method in ne.LEARNED else [])


@pytest.mark.parametrize("method,dependency", [("eagle2", "drafter_adapter.py"), ("eagle3", "eagle3_adapter.py"),
    ("eagle3", "drafter_adapter.py"), ("medusa", "medusa_adapter.py"), ("medusa", "drafter_adapter.py"),
    ("msd", "msd_adapter.py"), ("msd", "drafter_adapter.py"), ("sam", "sam_adapter.py"),
    ("pld", "core.py")])
def test_adapter_and_shared_loader_dependencies_cannot_be_omitted(tmp_path, method, dependency):
    identity, validation, certificate = fixture_bundle(tmp_path, method)
    mutate_report(tmp_path, certificate, lambda report: report["source_sha256"].pop(dependency))
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and dependency in str(result)


@pytest.mark.parametrize("method", ["pld", "sam"])
@pytest.mark.parametrize("field,value", [("checkpoint", {"repo_id": "fake/weights", "revision": "e" * 40}),
                                        ("drafter_parameter_dtypes", ["torch.float32"])])
def test_nonlearned_methods_do_not_accept_fictitious_weights(tmp_path, method, field, value):
    identity, validation, certificate = fixture_bundle(tmp_path, method)
    mutate_report(tmp_path, certificate, lambda report: report["methods"][method].update({field: value}))
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "Checkpoint-free" in str(result)


@pytest.mark.parametrize("method", ["pld", "sam"])
def test_replayed_inherited_guard_and_changed_history_remain_visible(tmp_path, method):
    identity, validation, certificate = fixture_bundle(tmp_path, method, inherited=True)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert result["passed"] and not result["bitwise_equivalent"]
    assert result["method_vs_greedy_difference_count"] == 2
    events = result["inherited_event_evidence"]
    assert len(events["bf16_own_serial_vs_greedy"]) == 2
    assert events["bf16_own_serial_vs_greedy"][0]["kind"].startswith(method)
    assert events["bf16_own_serial_vs_greedy"][1]["kind"] == "changed_conversation_history"
    assert events["fp32"]["batch_vs_own_serial"] == []
    assert len(events["fp32"]["batch_vs_greedy_batch"]) == 2
    assert validation["same_path_method_vs_greedy_differences"]  # Preserved, never rewritten as equality.


def mutate_fp32_method_records(root, certificate, method, mutation, layouts=("batch", "serial")):
    def mutate(report):
        item = report["methods"][method]
        for layout in layouts:
            for ref in item["runs"][layout]["records"]:
                path = root / "fp32" / ref["path"]
                record = json.loads(path.read_text())
                mutation(record)
                write(path, record)
                ref["sha256"] = ne._reference(path, root)["sha256"]
        def records(run):
            return [json.loads((root / "fp32" / ref["path"]).read_text()) for ref in run["records"]]
        batched, serial = records(item["runs"]["batch"]), records(item["runs"]["serial"])
        item["comparisons"] = {"batch_vs_own_serial": ne._differences(batched, serial),
            "batch_vs_greedy_batch": ne._differences(batched, records(report["runs"]["greedy_batch"])),
            "own_serial_vs_greedy_serial": ne._differences(serial, records(report["runs"]["greedy_serial"]))}
    mutate_report(root, certificate, mutate)


@pytest.mark.parametrize("fault", ["width", "tail", "repeat_count", "accepted_rollback", "wrong_prefix", "eos"])
def test_sam_inherited_difference_requires_exact_guard_replay(tmp_path, fault):
    identity, validation, certificate = fixture_bundle(tmp_path, "sam", inherited=True)
    def mutate(record):
        for row in record["questions"]:
            if row["question_id"] != IDS[0]:
                continue
            turn = row["turns"][0]
            trim = turn["repetition_trim"]
            if fault == "width":
                trim["trim_tail_tokens"] = 3
            elif fault == "tail":
                trim["trimmed_token_ids"] = [1, 2]
            elif fault == "repeat_count":
                trim["repeat_times"] = 2
            elif fault == "accepted_rollback":
                trim["trimmed_accepted_by_round"] = {"0": 3}
            else:
                before = [42, 43 if fault == "wrong_prefix" else 99] * 3
                trim.update(before_trim_token_ids=before, trimmed_token_ids=before[-2:])
                turn["token_ids"] = before[:-2]
    mutate_fp32_method_records(tmp_path, certificate, "sam", mutate)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"]
    if fault == "wrong_prefix":
        assert "no waiver for unproven algorithmic divergence" in str(result)


@pytest.mark.parametrize("fault", ["short", "wrong_prefix", "batch_only"])
def test_pld_guard_does_not_waive_unproven_or_batch_introduced_changes(tmp_path, fault):
    identity, validation, certificate = fixture_bundle(tmp_path, "pld", inherited=True)
    def mutate(record):
        for row in record["questions"]:
            if row["question_id"] == IDS[0]:
                ids = [5] * (63 if fault == "short" else 65 if fault == "batch_only" else 64)
                if fault == "wrong_prefix":
                    ids[0] = 42
                row["turns"][0].update(token_ids=ids, new_tokens=len(ids))
    layouts = ("batch",) if fault == "batch_only" else ("batch", "serial")
    mutate_fp32_method_records(tmp_path, certificate, "pld", mutate, layouts)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"]
    if fault == "batch_only":
        assert "batch_vs_own_serial" in str(result)


def test_lookahead_algorithmic_divergence_is_not_an_inherited_exception(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path, "lookahead")
    def mutate(record):
        for row in record["questions"]:
            if row["question_id"] == IDS[0]:
                row["turns"][0]["token_ids"][0] = 42
    mutate_fp32_method_records(tmp_path, certificate, "lookahead", mutate)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "requires a full BF16 observed-method" in str(result)


@pytest.mark.parametrize("same_path", [False, True])
def test_lookahead_fp32_equality_cannot_excuse_unproven_bf16_storage_path(tmp_path, same_path):
    identity, validation, certificate = fixture_bundle(tmp_path, "lookahead")
    ref = certificate["production_records"][0]
    path = tmp_path / ref["path"]
    record = json.loads(path.read_text())
    record["questions"][0]["turns"][0]["token_ids"][0] = 42
    write(path, record)
    ref["sha256"] = ne._reference(path, tmp_path)["sha256"]
    if same_path:
        validation["serial_records"][0]["questions"][0]["turns"][0]["token_ids"][0] = 42
    records = [json.loads((tmp_path / item["path"]).read_text()) for item in certificate["production_records"]]
    validation["token_differences"] = ne._differences(records, validation["serial_records"])
    validation["same_path_method_vs_greedy_differences"] = ne._differences(validation["serial_records"], validation["greedy_serial_records"])
    validation["unexplained_method_vs_greedy_differences"] = validation["same_path_method_vs_greedy_differences"]
    certificate["original_validation_sha256"] = ne._digest(ne.legacy_validation(validation))
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "requires a full BF16 observed-method" in str(result)


def test_recycling_reports_the_missing_raw_proof_instead_of_skipping_projection_checks(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path)
    identity["method"] = "recycling"
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"]
    assert "requires a full BF16 observed-method" in str(result) or "method/batch scope mismatch" in str(result)


def test_first_three_keep_the_existing_result_schema(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert "inherited_event_evidence" not in result
    assert set(result) == {"passed", "classification", "policy", "bitwise_equivalent", "token_difference_count",
        "method_vs_greedy_difference_count", "certificate_sha256", "fp32_report_sha256", "bf16_oracle_sha256",
        "fp32_oracle_sha256", "oracle_diagnostics", "isolation_same_geometry_steps", "reasons"}


@pytest.mark.parametrize("batch", [4, 8, 16, 32, 64])
def test_full_requested_batch_witness_and_dynamic_workload_are_required(tmp_path, batch):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=batch)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert result["passed"] and result["token_difference_count"] == 1
    coverage = result["workload_coverage"]
    assert coverage["requested_batch_size"] == batch
    assert coverage["completed_questions"] == max(batch, 6)
    assert coverage["completed_turns"] == max(batch, 6) + 3
    assert list(map(len, coverage["cohorts"])) == ([4, 2] if batch == 4 else [batch])
    assert coverage["singleton_projection_audits_passed"]
    assert coverage["dataset_split"] == ("test" if batch == 64 else "testmini")
    if batch >= 8:
        assert validation["prefill_projection_checks"] == []
        assert validation["prefill_projection_checks_passed"] is None


@pytest.mark.parametrize("method,inherited", [("greedy", False), ("eagle2", False), ("pld", True), ("sam", True)])
def test_requested_batch_policy_keeps_method_and_inherited_constraints(tmp_path, method, inherited):
    identity, validation, certificate = fixture_bundle(tmp_path, method, batch=4, inherited=inherited)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert result["passed"]
    if inherited:
        assert result["inherited_event_evidence"]["fp32"]["batch_vs_own_serial"] == []


@pytest.mark.parametrize("mutation,reason", [
    (lambda r: r.update(requested_batch_size=2), "requested batch/cap"),
    (lambda r: r["smoke_workload"].update(batch_size=2), "workload differs"),
    (lambda r: r["smoke_workload"].update(expected_questions=4), "workload differs"),
    (lambda r: r["smoke_workload"].update(expected_turns=8), "workload differs"),
    (lambda r: r.update(diagnostic_token_cap=64), "requested batch/cap"),
    (lambda r: r.update(short_final_batch_policy="split_into_pairs"), "short-final policy"),
    (lambda r: r["runs"]["greedy_batch"].update(requested_batch_size=2), "run batch/cap"),
    (lambda r: r["runs"]["greedy_batch"].update(completed_questions=4), "complete requested-workload"),
    (lambda r: r["runs"]["greedy_batch"]["batching_proof"].update(observed_max_active_sequences=64), "occupancy disagrees"),
])
def test_higher_batch_claims_must_match_raw_scope_and_counts(tmp_path, mutation, reason):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=4)
    mutate_report(tmp_path, certificate, mutation)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and reason in str(result)


def test_reported_requested_batch_cannot_cover_smaller_actual_target_forwards(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=8)
    def mutate(record):
        for entry in record["trace"]:
            if entry["phase"] != "prefill" and len(entry["request_ids"]) > 2:
                entry["request_ids"] = entry["request_ids"][:2]
                entry["requests"] = entry["requests"][:2]
                entry["active_sequence_count"] = entry["input_shape"][0] = 2
    mutate_fp32_method_records(tmp_path, certificate, "vispec", mutate, ("batch",))
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "No actual requested-size target" in str(result)


def test_full_batch_prefill_and_small_speculative_forward_are_insufficient(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=4)
    def mutate(record):
        for entry in record["trace"]:
            if entry["phase"] != "prefill" and len(entry["request_ids"]) == 4:
                for row in entry["requests"]:
                    row["proposed"] = []
    # The short final pair retains actual proposals, so a generic shared-forward
    # check alone passes; the requested-size speculative proof must reject it.
    mutate_fp32_method_records(tmp_path, certificate, "vispec", mutate, ("batch",))
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "No actual requested-size target" in str(result)


@pytest.mark.parametrize("fault,reason", [("rank3", "target tensor"), ("small_tensor", "target tensor"),
    ("duplicate", "ownership"), ("missing_turn", "missing a conversation-turn prefill"),
    ("resurrect", "resurrected"), ("prefill_split", "Prefill omitted, split")])
def test_requested_batch_trace_must_bind_ids_shapes_and_retirement(tmp_path, fault, reason):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=8)
    def mutate(record):
        trace = record["trace"]
        if fault == "rank3":
            trace[1]["input_shape"].append(1)
        elif fault == "small_tensor":
            trace[1]["input_shape"][0] = 2
        elif fault == "duplicate":
            trace[1]["request_ids"][1] = trace[1]["request_ids"][0]
        elif fault == "missing_turn":
            record["trace"] = [entry for entry in trace if entry["turn_index"] == 0]
        elif fault == "prefill_split":
            trace[0]["request_ids"] = trace[0]["request_ids"][:2]
            trace[0]["active_sequence_count"] = trace[0]["input_shape"][0] = 2
        else:
            trace.insert(3, copy.deepcopy(trace[1]))
    mutate_fp32_method_records(tmp_path, certificate, "vispec", mutate, ("batch",))
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and reason in str(result)


def test_production_plan_cannot_relabel_pairs_as_batch_four(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=4)
    path = tmp_path / certificate["production_plan"]["path"]
    plan = json.loads(path.read_text())
    plan["cohorts"] = PAIRS
    write(path, plan)
    certificate["production_plan"] = ne._reference(path, tmp_path)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "split below requested batch" in str(result)


def test_large_batch_optional_projection_does_not_remove_mandatory_singleton_audits(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=8)
    assert validation["prefill_projection_checks"] == []
    def mutate(record):
        for entry in record["trace"]:
            if entry["phase"] == "prefill":
                entry["projection_check"] = None
    mutate_fp32_method_records(tmp_path, certificate, "vispec", mutate, ("serial",))
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "Projection structural gate failed" in str(result)


def test_every_available_large_batch_projection_audit_must_pass(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=4)
    def mutate(record):
        for entry in record["trace"]:
            if entry.get("projection_check"):
                entry["projection_check"]["passed"] = False
    mutate_fp32_method_records(tmp_path, certificate, "vispec", mutate, ("batch",))
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "Projection structural gate failed" in str(result)


@pytest.mark.parametrize("role,field,value", [("oracle", "split", "testmini"),
    ("fp32_oracle", "dataset_sha256", "d" * 64), ("fp32_smoke", "split", "testmini")])
def test_batch64_requires_full_test_fingerprint_and_oracles(tmp_path, role, field, value):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=64)
    mutate_report(tmp_path, certificate, lambda report: report.update({field: value}), role)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and ("split differs" in str(result) or "Dataset fingerprint" in str(result))


def test_fp32_diagnostic_oom_leaves_production_unvalidated_and_unchanged(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=16)
    before = copy.deepcopy((identity, validation))
    mutate_report(tmp_path, certificate, lambda report: report.update(status="observed_oom"))
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and result["classification"] == "unvalidated"
    assert "not completed" in str(result) and (identity, validation) == before


def test_higher_batch_still_requires_full_fp32_method_equality(tmp_path):
    identity, validation, certificate = fixture_bundle(tmp_path, batch=8)
    def mutate(record):
        for row in record["questions"]:
            if row["question_id"] == IDS[0]:
                row["turns"][0]["token_ids"][0] = 42
    mutate_fp32_method_records(tmp_path, certificate, "vispec", mutate)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert not result["passed"] and "no waiver for unproven algorithmic divergence" in str(result)
