"""Synthetic calibration manifests exercise replay, never stand in for GPU data."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

import numerical_evidence as ne
import offload_evidence as oe
import test_numerical_evidence as fixtures


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def descriptor(shape, dtype="torch.float32", device="cuda:0", label="fixture"):
    strides, stride = [], 1
    for dim in reversed(shape):
        strides.insert(0, stride)
        stride *= dim
    return {"shape": shape, "stride": strides, "numel": stride, "dtype": dtype, "device": device,
            "sha256": ne._digest([label, shape, dtype]), "all_finite": True}


def policy_fixture():
    sources = dict(oe.REVIEWED_PRODUCER_TUPLES[0])
    shapes = oe._weight_shapes()
    indices = [24, 25, 26, 27]
    resident = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight", "visual.patch_embed.proj.weight"]
    resident += [f"model.layers.{i}.{name}" for i in range(28) if i not in indices for name in shapes]
    policy = {"schema_version": 1, "kind": "decoder_weight_cpu_offload_v1", "execution_device": "cuda:0",
              "compute_dtype": "torch.float32", "offload_buffers": False, "materialization": "complete_decoder_block",
              "phase_policy": "batch_offloaded_serial_resident_v1",
              "decoder_layer_count": 28, "accelerate_version": "1.6.0", "decoder_layer_indices": indices,
              "accelerate_sources": {name: sorted(hashes)[0] for name, hashes in oe.ACCELERATE_SOURCES.items()},
              "runtime_source_sha256": sources["offload_runtime.py"], "resident_parameter_names": resident,
              "cpu_backing_weights": {f"model.layers.{i}": {name: descriptor(shape, device="cpu", label=f"{i}:{name}")
                                      for name, shape in shapes.items()} for i in indices}}
    return policy, sources


def test_reviewed_producer_files_cannot_be_mixed_across_eol_variants():
    policy, sources = policy_fixture()
    sources["offload_runtime.py"] = oe.REVIEWED_PRODUCER_TUPLES[1]["offload_runtime.py"]
    policy["runtime_source_sha256"] = sources["offload_runtime.py"]
    with pytest.raises(ValueError, match="Unreviewed offload source tuple"):
        oe._memory_policy({"reference_sources": sources, "reference_memory_policy": policy})


def lifecycle(policy, phases, shapes):
    calls, entries = 0, []
    for phase, count in phases:
        start = dict.fromkeys(policy["cpu_backing_weights"], calls)
        calls += count if phase["mode"] == "offloaded" else 0
        checks = {"resident_parameters_checked": len(policy["resident_parameter_names"]),
                  "cpu_backing_weights_unchanged": True, "selected_parameter_dtypes": ["torch.float32"],
                  "selected_parameter_devices": ["meta"] if phase["mode"] == "offloaded" else ["cuda:0"],
                  "selected_weight_bytes_verified": True}
        entries.append({**phase, "status": "completed", "target_calls": count,
                        "weight_manifest_sha256": ne._digest(policy["cpu_backing_weights"]),
                        "start_layer_calls": start, "end_layer_calls": dict.fromkeys(start, calls),
                        "entry_checks": checks, "exit_checks": copy.deepcopy(checks)})
    return {"passed": True, "resident_parameters_checked": len(policy["resident_parameter_names"]),
            "cpu_backing_weights_unchanged": True, "failures": [], "phases": entries,
            "layers": {name: {"calls": calls, "offloaded_after_calls": calls,
                               "parameters_checked": len(weights), "input_shapes": oe._unique_shapes(shapes),
                               "output_shapes": oe._unique_shapes(shapes)}
                       for name, weights in policy["cpu_backing_weights"].items()}}


def short_fixture(report, policy):
    short = {"schema_version": 1, "kind": "resident_vs_decoder_offload_forward_v1", "status": "completed",
             "question_ids": oe.IDS[:2], "max_new_tokens": 16,
             **{key: copy.deepcopy(report[key]) for key in ("source_sha256", "environment", "backend_flags", "target",
                "processor_config", "config", "upstream", "stop_ids", "pad_id", "attention_implementation",
                "repetition_penalty", "dataset_sha256", "reference_sources", "reference_memory_policy")}}
    runs = []
    for label, ids in [("batch", oe.IDS[:2])] + [("serial:" + key, [key]) for key in oe.IDS[:2]]:
        b = len(ids)
        calls = []
        for index in range(2):
            width = 4 + b  # same synthetic first-turn geometry as cohort_record
            query, past = (width, width) if index == 0 else (1, width + 1)
            inputs = {"input_ids": descriptor([b, query], "torch.int64"),
                      "attention_mask": descriptor([b, past], "torch.int64"),
                      "position_ids": descriptor([3, b, query], "torch.int64")}
            if index == 0:
                inputs.update(pixel_values=descriptor([8 * b, 1176]), image_grid_thw=descriptor([b, 3], "torch.int64"))
            calls.append({"inputs": inputs, "logits": descriptor([b, 1, 152064]),
                          "cache": [[descriptor([b, 4, past, 128], label=f"{layer}:K"),
                                     descriptor([b, 4, past, 128], label=f"{layer}:V")] for layer in range(28)]})
        runs.append({"label": label, "request_ids": ids, "calls": calls,
                     "requests": [{"request_id": key, "token_ids": [11, 99], "new_tokens": 2, "finish_reason": "eos",
                                   "accepted_draft_tokens": None, "verification_rounds": None,
                                   "acceptance_lengths": [], "proposed_lengths": []} for key in ids]})
    phases = [(oe._phase("short_offloaded", "greedy", "short", "offloaded"), 6)]
    shapes = [[*call["inputs"]["input_ids"]["shape"], 3584] for run in runs for call in run["calls"]]
    short.update(resident={"runs": runs}, offloaded={"runs": copy.deepcopy(runs)},
                 offload_checks=lifecycle(policy, phases, shapes))
    return short


def fixture_bundle(root, monkeypatch):
    # Replace only the hard-coded trusted anchors with synthetic test reports.
    # Production defaults always name the immutable actual resident reports.
    monkeypatch.setattr(fixtures, "IDS", oe.IDS)
    monkeypatch.setattr(fixtures, "TURNS", oe.TURNS)
    monkeypatch.setattr(fixtures, "PAIRS", [oe.COHORTS[0], oe.COHORTS[2], oe.COHORTS[1]])
    resident_paths, residents = {}, {}
    for method in oe.METHODS:
        fixtures.fixture_bundle(root / method, method=method)
        path = root / method / "fp32" / "report.json"
        report = ne._json(path)
        report.update(methods_requested=[method], slurm_job_id=oe.RESIDENT_ANCHORS[method]["job_id"])
        write(path, report)
        resident_paths[method], residents[method] = path, report
    monkeypatch.setattr(oe, "RESIDENT_ANCHORS", {method: {"job_id": report["slurm_job_id"],
                          "sha256": ne._reference(resident_paths[method], root)["sha256"]}
                          for method, report in residents.items()})
    report = copy.deepcopy(residents["vispec"])
    report["methods"]["eagle"] = copy.deepcopy(residents["eagle"]["methods"]["eagle"])
    policy, sources = policy_fixture()
    report.update(status=oe.SUCCESS, requested_batch_size=2, diagnostic_token_cap=1024,
                  methods_requested=list(oe.METHODS), reference_memory_policy=policy, reference_sources=sources,
                  certificate_eligible=False, external_validation_required=True, slurm_job_id="fixture")
    offload_path = root / "offload" / "report.json"
    short = short_fixture(report, policy)
    phases = [(oe._phase("short_offloaded", "greedy", "short", "offloaded"), 6)]
    shapes = [[*call["inputs"]["input_ids"]["shape"], 3584] for run in short["resident"]["runs"] for call in run["calls"]]
    seen = set()
    for method in oe.METHODS:
        for label, run in oe._runs(report, method).items():
            if label in seen:
                continue
            seen.add(label)
            resident_path = resident_paths[method]
            plan, _ = ne._load(run["plan"], root.resolve(), resident_path.parent)
            plan["identity"]["reference_memory_policy"] = policy
            run_method, run_label = label.rsplit("_", 1)
            phase = oe._phase(label, run_method, run_label, "offloaded" if run_label == "batch" else "resident")
            plan["identity"]["reference_memory_phase"] = phase
            directory = offload_path.parent / label
            run["plan"] = ne._reference(write(directory / "plan.json", plan), offload_path.parent)
            calls = 0
            for ref in run["records"]:
                raw, _ = ne._load(ref, root.resolve(), resident_path.parent)
                raw.update(identity_hash=ne._digest(plan["identity"]), elapsed_s=5.)
                calls += len(raw["trace"])
                if phase["mode"] == "offloaded":
                    shapes.extend([*row["input_shape"], 3584] for row in raw["trace"])
                new_path = write(directory / f"cohort_{ref['index']:04}.json", raw)
                ref.update(ne._reference(new_path, offload_path.parent))
            phases.append((phase, calls))
    short_path = write(offload_path.parent / "short_calibration.json", short)
    report.update(short_calibration={**ne._reference(short_path, offload_path.parent), "bytes": short_path.stat().st_size},
                  offload_checks=lifecycle(policy, phases, shapes))
    write(offload_path, report)
    proof_path = root / "proof.json"
    oe.build_offload_calibration(offload_path, resident_paths, root, proof_path)
    return offload_path, resident_paths, proof_path


def mutate_report(root, report_path, proof_path, change):
    report = ne._json(report_path)
    change(report)
    write(report_path, report)
    proof = ne._json(proof_path)
    proof["calibration_report"] = ne._reference(report_path, root)
    write(proof_path, proof)


def mutate_short(root, report_path, proof_path, change):
    def update(report):
        path = report_path.parent / report["short_calibration"]["path"]
        short = ne._json(path)
        change(short)
        write(path, short)
        report["short_calibration"] = {**ne._reference(path, report_path.parent), "bytes": path.stat().st_size}
    mutate_report(root, report_path, proof_path, update)


def reference_fixture(root, monkeypatch, method="vispec"):
    """Real pure replay of synthetic B2+B32 manifests, for consumer integration."""
    calibration_path, _, proof_path = fixture_bundle(root, monkeypatch)
    original = ne._json(calibration_path)
    identity, validation, certificate = fixtures.fixture_bundle(root / "b32", method=method, batch=32)
    report_path = root / "b32" / certificate["fp32_smoke"]["path"]
    report = ne._json(report_path)
    if method == "greedy":
        # The real driver always includes a speculative method plus greedy.
        # Obtain independently validated synthetic ViSpec paths with identical
        # config/data and copy their files into this diagnostic directory.
        other_root = root / "b32-spec"
        fixtures.fixture_bundle(other_root, method="vispec", batch=32)
        other_path = other_root / "fp32/report.json"
        other = ne._json(other_path)
        report["methods"] = copy.deepcopy(other["methods"])
        for run in report["methods"]["vispec"]["runs"].values():
            for ref in [run["plan"], *run["records"]]:
                # References may stay root-confined without copying raw files.
                import shutil
                source = other_path.parent / ref["path"]
                destination = report_path.parent / "vispec-extra" / ref["path"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
                ref.update(ne._reference(destination, report_path.parent))
    requested = list(report["methods"])
    policy = copy.deepcopy(original["reference_memory_policy"])
    report.update(status=oe.SUCCESS, methods_requested=requested, reference_memory_policy=policy,
                  reference_sources=original["reference_sources"], certificate_eligible=False,
                  external_validation_required=True, calibration_proof={**ne._reference(proof_path, root),
                                                                       "bytes": proof_path.stat().st_size})
    phases, shapes, seen = [], [], set()
    for actual_method in requested:
        for label, run in oe._runs(report, actual_method).items():
            if label in seen:
                continue
            seen.add(label)
            run_method, run_label = label.rsplit("_", 1)
            phase = oe._phase(label, run_method, run_label, "offloaded" if run_label == "batch" else "resident")
            plan_path = report_path.parent / run["plan"]["path"]
            plan = ne._json(plan_path)
            plan["identity"].update(reference_memory_policy=policy, reference_memory_phase=phase)
            write(plan_path, plan)
            run["plan"] = ne._reference(plan_path, report_path.parent)
            calls = 0
            for ref in run["records"]:
                path = report_path.parent / ref["path"]
                raw = ne._json(path)
                raw["identity_hash"] = ne._digest(plan["identity"])
                write(path, raw)
                ref.update(ne._reference(path, report_path.parent))
                calls += len(raw["trace"])
                if phase["mode"] == "offloaded":
                    shapes.extend([*row["input_shape"], 3584] for row in raw["trace"])
            phases.append((phase, calls))
    report["offload_checks"] = lifecycle(policy, phases, shapes)
    write(report_path, report)
    # The ordinary fixture's references were relative to b32/. Rebind only the
    # outer certificate to the common campaign root; nested diagnostic refs
    # remain relative to their own report directory.
    for role in ("production_plan", "fp32_smoke"):
        path = root / "b32" / certificate[role]["path"]
        certificate[role] = ne._reference(path, root)
    for role in ("production_records", "bf16_oracles", "fp32_oracles"):
        certificate[role] = [ne._reference(root / "b32" / ref["path"], root) for ref in certificate[role]]
    certificate["fp32_offload_calibration"] = ne._reference(proof_path, root)
    return {"identity": identity, "validation": validation, "certificate": certificate,
            "report_path": report_path, "proof_path": proof_path,
            "calibration_report_path": calibration_path, "root": root}


def check_reference(bundle):
    report = ne._json(bundle["report_path"])
    return oe.verify_offload_reference(report, bundle["report_path"], bundle["root"], bundle["identity"],
            report["smoke_workload"]["expected_turns_by_question"], report["smoke_workload"]["cohorts"],
            bundle["certificate"]["fp32_offload_calibration"])


def test_complete_content_bound_replay_never_admits_performance(tmp_path, monkeypatch):
    report, residents, proof = fixture_bundle(tmp_path, monkeypatch)
    before = {path: path.read_bytes() for path in [report, proof, *residents.values()]}
    result = oe.verify_offload_calibration(proof, tmp_path)
    assert result["passed"] and result["details"]["checked_cohort_records"] == 27
    assert result["details"]["questions_per_path"] == 6 and result["details"]["turns_per_path"] == 9
    assert result["details"]["classification"] == "calibrated_reference_only"
    assert not any(result["details"][key] for key in ("performance_eligible", "ordinary_certificate_eligible", "larger_batch_admitted"))
    assert all(path.read_bytes() == contents for path, contents in before.items())


@pytest.mark.parametrize("change,reason", [
    (lambda r: r.update(status="completed"), "quarantined"),
    (lambda r: r.update(certificate_eligible=True), "quarantined"),
    (lambda r: r.update(requested_batch_size=32), "B2"),
    (lambda r: r.update(max_new_tokens=16), "full-length"),
    (lambda r: r["reference_sources"].update(**{"offload_runtime.py": "e" * 64}), "Unreviewed"),
    (lambda r: r["reference_memory_policy"].update(offload_buffers=True), "arithmetic"),
    (lambda r: r["reference_memory_policy"]["accelerate_sources"].update(**{"hooks.py": "e" * 64}), "Accelerate"),
    (lambda r: r["reference_memory_policy"]["cpu_backing_weights"]["model.layers.24"].pop("mlp.up_proj.weight"), "parameters"),
    (lambda r: r["reference_memory_policy"]["resident_parameter_names"].remove("lm_head.weight"), "residency"),
    (lambda r: r["offload_checks"].update(cpu_backing_weights_unchanged=False), "immutable"),
    (lambda r: r["offload_checks"]["layers"]["model.layers.24"].update(offloaded_after_calls=0), "counts"),
    (lambda r: r["offload_checks"]["phases"].pop(), "phases"),
    (lambda r: r["offload_checks"]["phases"][2].update(mode="offloaded"), "scope/order"),
    (lambda r: r["offload_checks"]["phases"][2]["exit_checks"].update(selected_parameter_devices=["meta"]), "transition"),
    (lambda r: r["offload_checks"]["phases"][2].update(target_calls=1), "raw target forwards"),
    (lambda r: r["methods"]["eagle"]["runs"]["serial"].update(completed_turns=8), "coverage"),
    (lambda r: r["environment"]["hardware"].update(name="H100"), "Short/full"),
])
def test_bad_full_evidence_rejected_after_outer_rehash(tmp_path, monkeypatch, change, reason):
    report, _, proof = fixture_bundle(tmp_path, monkeypatch)
    mutate_report(tmp_path, report, proof, change)
    result = oe.verify_offload_calibration(proof, tmp_path)
    assert not result["passed"] and reason in " ".join(result["reasons"])


@pytest.mark.parametrize("change,reason", [
    (lambda r: r["offloaded"]["runs"][0]["calls"][1]["logits"].update(sha256="e" * 64), "bitwise"),
    (lambda r: r["offloaded"]["runs"][0]["calls"][1]["cache"][-1][1].update(sha256="e" * 64), "bitwise"),
    (lambda r: r["resident"]["runs"].pop(), "bitwise"),
    (lambda r: r.update(max_new_tokens=1), "scope"),
    (lambda r: r["offload_checks"]["layers"]["model.layers.24"].update(parameters_checked=1), "parameters"),
])
def test_short_descriptor_and_completeness_failures(tmp_path, monkeypatch, change, reason):
    report, _, proof = fixture_bundle(tmp_path, monkeypatch)
    mutate_short(tmp_path, report, proof, change)
    result = oe.verify_offload_calibration(proof, tmp_path)
    assert not result["passed"] and reason in " ".join(result["reasons"])


@pytest.mark.parametrize("change,reason", [
    (lambda call: call["cache"].pop(), "every target layer"),
    (lambda call: call["cache"][-1][0].update(device="cpu"), "execution device"),
    (lambda call: call["logits"].update(dtype="torch.bfloat16"), "dtype"),
    (lambda call: call["logits"].update(all_finite=False), "nonfinite"),
    (lambda call: call["inputs"]["input_ids"].update(shape=[1, 3], numel=3), "active requests"),
    (lambda call: call["inputs"].pop("pixel_values"), "image"),
    (lambda call: call["inputs"]["pixel_values"].update(dtype="torch.bfloat16"), "FP32 dtype"),
])
def test_matching_but_incomplete_or_wrong_geometry_is_rejected(tmp_path, monkeypatch, change, reason):
    report, _, proof = fixture_bundle(tmp_path, monkeypatch)
    def update(short):
        change(short["resident"]["runs"][0]["calls"][0])
        short["offloaded"] = copy.deepcopy(short["resident"])
    mutate_short(tmp_path, report, proof, update)
    result = oe.verify_offload_calibration(proof, tmp_path)
    assert not result["passed"] and reason in " ".join(result["reasons"])


def test_full_proposal_change_fails_even_when_tokens_and_counts_match(tmp_path, monkeypatch):
    report, _, proof = fixture_bundle(tmp_path, monkeypatch)
    def update(value):
        ref = value["methods"]["vispec"]["runs"]["batch"]["records"][0]
        path = report.parent / ref["path"]
        record = ne._json(path)
        record["trace"][1]["requests"][0]["proposed"] += 1
        write(path, record)
        ref.update(ne._reference(path, report.parent))
    mutate_report(tmp_path, report, proof, update)
    result = oe.verify_offload_calibration(proof, tmp_path)
    assert not result["passed"] and "target decisions" in " ".join(result["reasons"])


def test_coherently_altered_short_tokens_cannot_change_calibrated_prefix(tmp_path, monkeypatch):
    report, _, proof = fixture_bundle(tmp_path, monkeypatch)
    def update(short):
        for run in short["resident"]["runs"]:
            for row in run["requests"]:
                row["token_ids"][0] = 42
        short["offloaded"] = copy.deepcopy(short["resident"])
    mutate_short(tmp_path, report, proof, update)
    result = oe.verify_offload_calibration(proof, tmp_path)
    assert not result["passed"] and "full calibrated greedy prefix" in " ".join(result["reasons"])


def test_short_prefill_shape_is_bound_to_full_first_turn(tmp_path, monkeypatch):
    report, _, _ = fixture_bundle(tmp_path, monkeypatch)
    value = ne._json(report)
    short = ne._json(report.parent / value["short_calibration"]["path"])
    records = {label: [ne._load(ref, tmp_path.resolve(), report.parent)[0] for ref in value["runs"][label]["records"]]
               for label in ("greedy_batch", "greedy_serial")}
    short["resident"]["runs"][1]["calls"][0]["inputs"]["input_ids"]["shape"][1] += 1
    with pytest.raises(ValueError, match="prefill geometry"):
        oe._short_matches_full(short, records["greedy_batch"], records["greedy_serial"])


def test_missing_plan_residency_cannot_hide_behind_matching_output(tmp_path, monkeypatch):
    report, _, proof = fixture_bundle(tmp_path, monkeypatch)
    def update(value):
        run = value["methods"]["vispec"]["runs"]["batch"]
        path = report.parent / run["plan"]["path"]
        plan = ne._json(path)
        plan["identity"].pop("reference_memory_policy")
        write(path, plan)
        run["plan"] = ne._reference(path, report.parent)
        for ref in run["records"]:
            p = report.parent / ref["path"]
            raw = ne._json(p)
            raw["identity_hash"] = ne._digest(plan["identity"])
            write(p, raw)
            ref.update(ne._reference(p, report.parent))
    mutate_report(tmp_path, report, proof, update)
    result = oe.verify_offload_calibration(proof, tmp_path)
    assert not result["passed"] and "RunStore identity" in " ".join(result["reasons"])


def test_cached_success_and_wholesale_resident_replacement_are_not_trusted(tmp_path, monkeypatch):
    _, residents, proof = fixture_bundle(tmp_path, monkeypatch)
    path = residents["vispec"]
    value = ne._json(path)
    value["slurm_job_id"] = "fabricated"
    write(path, value)
    data = ne._json(proof)
    data["passed"] = True
    data["resident_reports"]["vispec"] = ne._reference(path, tmp_path)
    write(proof, data)
    result = oe.verify_offload_calibration(proof, tmp_path)
    assert not result["passed"] and "immutable calibration anchor" in " ".join(result["reasons"])


def test_hash_and_verifier_binding_and_traversal(tmp_path, monkeypatch):
    report, _, proof = fixture_bundle(tmp_path, monkeypatch)
    data = ne._json(proof)
    data["calibration_report"]["path"] = "../report.json"
    write(proof, data)
    assert not oe.verify_offload_calibration(proof, tmp_path)["passed"]
    data["calibration_report"] = ne._reference(report, tmp_path)
    data["verifier_sources"]["offload_evidence.py"] = "e" * 64
    write(proof, data)
    assert "source binding" in " ".join(oe.verify_offload_calibration(proof, tmp_path)["reasons"])


def test_failed_build_creates_no_proof(tmp_path, monkeypatch):
    report, residents, _ = fixture_bundle(tmp_path, monkeypatch)
    value = ne._json(report)
    value["status"] = "observed_oom"
    write(report, value)
    output = tmp_path / "not_written.json"
    with pytest.raises(ValueError, match="quarantined"):
        oe.build_offload_calibration(report, residents, tmp_path, output)
    assert not output.exists()


def test_cached_summary_flags_cannot_replace_independent_replay(tmp_path, monkeypatch):
    report, _, proof = fixture_bundle(tmp_path, monkeypatch)
    # False summary booleans cannot hide the complete raw equality either.
    mutate_short(tmp_path, report, proof, lambda short: short.update(passed=False))
    mutate_report(tmp_path, report, proof, lambda value: value["offload_checks"].update(passed=False))
    data = ne._json(proof)
    data["details"] = {"performance_eligible": True, "larger_batch_admitted": True}
    write(proof, data)
    result = oe.verify_offload_calibration(proof, tmp_path)
    assert result["passed"]
    assert not result["details"]["performance_eligible"] and not result["details"]["larger_batch_admitted"]


def test_old_numerical_consumer_cannot_accept_offloaded_report(tmp_path, monkeypatch):
    report, residents, _ = fixture_bundle(tmp_path, monkeypatch)
    original = ne._json(residents["vispec"])
    identity = oe._identity(original, "vispec")
    with pytest.raises(ValueError, match="not completed"):
        ne._provenance(ne._json(report), identity, "vispec", "float32")


def test_pure_verifier_does_not_import_inference_packages():
    code = "import sys; import offload_evidence; assert not any(n in sys.modules for n in ('torch','transformers','accelerate'))"
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(oe.__file__).parent, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("method", ["greedy", "vispec", "eagle"])
def test_requested_b32_reference_requires_full_calibration_and_raw_replay(tmp_path, monkeypatch, method):
    bundle = reference_fixture(tmp_path, monkeypatch, method)
    result = check_reference(bundle)
    assert result["passed"], result
    assert result["details"]["completed_questions_per_path"] == 32
    assert result["details"]["completed_turns_per_path"] == 35
    assert result["details"]["production_gates_still_required"]
    assert not result["details"]["performance_eligible"]


@pytest.mark.parametrize("change,reason", [
    (lambda r: r.update(status="completed"), "quarantined"),
    (lambda r: r.update(requested_batch_size=16), "scope"),
    (lambda r: r.update(max_new_tokens=16), "full-length"),
    (lambda r: r.update(dataset_sha256="e" * 64), "dataset_sha256"),
    (lambda r: r["environment"]["hardware"].update(name="H100"), "hardware"),
    (lambda r: r["methods"]["vispec"]["checkpoint"].update(revision="e" * 40), "drafter"),
    (lambda r: r["runs"]["greedy_batch"].update(completed_questions=2), "coverage"),
    (lambda r: r["methods"]["vispec"]["runs"]["serial"]["records"].pop(), "indices"),
    (lambda r: r["offload_checks"]["phases"][0].update(target_calls=1), "raw target forwards"),
    (lambda r: r["calibration_proof"].update(sha256="e" * 64), "hash mismatch"),
])
def test_b32_reference_tampering_fails_closed(tmp_path, monkeypatch, change, reason):
    bundle = reference_fixture(tmp_path, monkeypatch)
    report = ne._json(bundle["report_path"])
    change(report)
    write(bundle["report_path"], report)
    result = check_reference(bundle)
    assert not result["passed"] and reason in " ".join(result["reasons"])


def test_only_exact_reviewed_original_verifier_tuple_is_compatible(tmp_path, monkeypatch):
    _, _, proof = fixture_bundle(tmp_path, monkeypatch)
    value = ne._json(proof)
    value["verifier_sources"] = copy.deepcopy(oe.REVIEWED_VERIFIER_TUPLES[0])
    write(proof, value)
    result = oe.verify_offload_calibration(proof, tmp_path)
    assert result["passed"] and result["details"]["verifier_compatibility"] == "reviewed_original_r1_r2"
    value["verifier_sources"]["numerical_evidence.py"] = "e" * 64
    write(proof, value)
    result = oe.verify_offload_calibration(proof, tmp_path)
    assert not result["passed"] and "source binding" in " ".join(result["reasons"])
