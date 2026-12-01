"""Synthetic integrity fixtures; none of these are measured capacity results."""
import copy
import io
import json
from pathlib import Path
import tarfile

import pytest

import full_capacity_evidence as ce


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def archive(path, files):
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return ce.sha(path.read_bytes())


def fixture_bundle(root, monkeypatch, method="greedy"):
    root.mkdir(parents=True, exist_ok=True)
    samples = [{"id": f"q{i:03d}", "turns": ["question"] * (2 if i >= 477 else 1)} for i in range(600)]
    qpath = root / "questions.jsonl"
    qpath.write_bytes(b"\n".join(json.dumps(s).encode() for s in samples))
    monkeypatch.setattr(ce, "QUESTIONS", ce.sha(qpath.read_bytes()))
    turns = {s["id"]: len(s["turns"]) for s in samples}
    ids = list(turns)
    cohorts = [ids[i:i + 32] for i in range(0, 600, 32)]
    config = {"max_new_tokens": 1024, "min_pixels": 200704, "max_pixels": 1003520}
    mapping = {key: "repo/" + key for key in ce.REVISIONS}
    files = {"full_batch runs/config.json": json.dumps(config).encode(),
             "full_batch runs/checkpoint_map.json": json.dumps(mapping).encode()}
    files.update({"full_batch runs/tools/" + name: ("# " + name).encode()
                  for name in ce.COMMON | ce.DEPENDENCIES[method]})
    can_archive = root / "canonical.tgz"
    cap_archive = root / "capacity.tgz"
    hashes = {"canonical": archive(can_archive, files),
              "capacity": archive(cap_archive, {"full_batch runs/tools/diagnose_full_capacity.py": b"# diagnostic"})}
    monkeypatch.setattr(ce, "SOURCES", {key: ("commit-" + key, value) for key, value in hashes.items()})
    manifests = {role: {"project_sha": "commit-" + role, "archive_sha256": hashes[role],
                       "upstream_sha": ce.UPSTREAM, "source_directory": "/campaign/" + role} for role in hashes}
    manifest_paths = {role: write(root / (role + ".json"), value) for role, value in manifests.items()}
    env = {"python": "3.11.5", "torch": "2.7.0+cu126", "transformers": "4.51.3", "cuda": "12.6",
           "hardware": {"name": "NVIDIA RTX A6000", "memory_bytes": 50897289216,
                        "compute_capability": [8, 6], "driver": "575.57.08"},
           "cpu_threads": {"torch_intraop": 4, "torch_interop": 1, "slurm_cpus_per_task": "4"},
           "selected_gpu_uuid": "GPU-test", "backend_flags": {"example": True}}
    checkpoints = {key: {"repo_id": mapping[key], "revision": value, "status": "ready"}
                   for key, value in ce.REVISIONS.items()}
    def forward(group):
        b = len(group)
        return {"operation": {"phase": "prefill", "request_ids": group, "active_sequence_count": b,
                              "input_shape": [b, 4]},
                "shapes": {"input_ids": [b, 4], "image_grid_thw": [b, 3], "pixel_values": [b * 4, 1176],
                           "position_ids": [3, b, 4]}, "image_grid_thw": [[1, 2, 2] for _ in group]}
    report = {"schema_version": 1, "kind": "full_workload_capacity_diagnostic", "status": "observed_oom",
              "diagnostic_only": True, "performance_eligible": False, "correctness_validated": False,
              "method": method, "slurm_job_id": "123", "source_sha256": {Path(k).name: ce.sha(v) for k, v in files.items() if k.endswith(".py")},
              "driver_sha256": ce.sha(b"# diagnostic"), "canonical_source_manifest": ce.reference(manifest_paths["canonical"], root),
              "source_directory": "/campaign/canonical", "config": config, "batch_size": 32, "split": "test",
              "dtype": "bfloat16", "max_new_tokens": 1024, "warmup_count": 3, "warmup_token_limit": 16,
              "attention_implementation": "sdpa", "repetition_penalty": 1.0,
              "command": ["python", "/campaign/capacity/full_batch runs/tools/diagnose_full_capacity.py",
                          "/campaign", "/campaign/canonical", "--method", method, "--batch-size", "32"],
              "processor_config": {"padding_side": "left", "use_fast": True, "min_pixels": 200704, "max_pixels": 1003520},
              "dataset_sha256": ce.DATASET, "cohorts": cohorts, "expected_turns_by_question": turns,
              "expected_questions": 600, "expected_turns": 723, "target": checkpoints["target"],
              "checkpoint": checkpoints.get(method), "upstream": {"commit": ce.UPSTREAM, "method_source_clean": True},
              "environment": env, "backend_flags": {"before": env["backend_flags"], "effective": env["backend_flags"]},
              "stop_ids": [151643, 151645], "pad_id": 151643,
              "drafter_parameter_dtypes": ["torch.bfloat16"] if method in ce.REVISIONS else [],
              "phase": "workload", "failure_phase": "workload", "cohort_index": 1,
              "active_question_ids": cohorts[1], "records": [], "completed_questions": 32, "completed_turns": 32,
              "first_prefills": [{"phase": "warmup", "cohort_index": i, **forward(cohorts[0])} for i in range(3)]
                                + [{"phase": "workload", "cohort_index": i, **forward(cohorts[i])} for i in range(2)],
              "last_target_forward": forward(cohorts[1]), "last_operation": forward(cohorts[1])["operation"],
              "target_forward_count": 6, "error": {"type": "OutOfMemoryError", "message": "CUDA out of memory",
                        "traceback": "modeling_qwen2_5_vl.py scaled_dot_product_attention"},
              "cuda_memory": {"allocated_bytes": 100, "reserved_bytes": 200, "peak_allocated_bytes": 100, "peak_reserved_bytes": 200},
              "nvidia_smi_at_failure": "GPU-test NVIDIA RTX A6000", "started_at": 1, "finished_at": 2}
    keys = ("kind", "diagnostic_only", "performance_eligible", "method", "batch_size", "config", "dataset_sha256",
            "source_sha256", "driver_sha256", "environment")
    plan = {"identity": {key: report[key] for key in keys}, "cohorts": cohorts}
    plan_path = write(root / "run/workload/plan.json", plan)
    record = {"identity_hash": ce.digest(plan["identity"]), "diagnostic_only": True, "performance_eligible": False,
              "elapsed_s": 1.0, "questions": [{"question_id": q, "expected_turns": 1,
                    "turns": [{"request_id": q, "turn_index": 0, "new_tokens": 1, "token_ids": [151645], "finish_reason": "eos"}]}
                    for q in cohorts[0]], "trace": []}
    record_path = write(root / "run/workload/cohort_0000.json", record)
    report["records"] = [{"index": 0, **ce.reference(record_path, root / "run")}]
    report_path = write(root / "run/report.json", report)
    submission = {"job_id": "123", "submission_status": "submitted", "returncode": 0,
                  "diagnostic_only": True, "performance_eligible": False, "source": manifests["capacity"],
                  "canonical_source": manifests["canonical"], "command": ["sbatch", "--gres=gpu:A6000:1", "--cpus-per-task=4",
                  "/campaign/capacity/full_batch runs/slurm/full_capacity.sbatch", "/campaign", "/campaign/capacity",
                  "/campaign/canonical", "--method", method, "--batch-size", "32"]}
    accounting = {"job_id": "123", "commands": {"accounting": {"returncode": 0,
                        "stdout": "123|FAILED|1:0|00:01:00|cpu=4,gres/gpu:a6000=1|2026-12-01T12:00:00\n"}},
                  "reports": [{"status": "observed_oom", "sha256_at_observation": ce.reference(report_path, root)["sha256"]}]}
    paths = {"report": report_path, "plan": plan_path, "submission": write(root / "submission.json", submission),
             "accounting": write(root / "accounting.json", accounting), "canonical_manifest": manifest_paths["canonical"],
             "capacity_manifest": manifest_paths["capacity"], "canonical_archive": can_archive, "capacity_archive": cap_archive,
             "questions": qpath, "checkpoints": write(root / "checkpoints.json", checkpoints)}
    proof_path = root / "proof.json"
    ce.build_capacity_evidence(paths, root, proof_path)
    identity = {"method": method, "batch_size": 32, "stage": "full", "dataset_sha256": ce.DATASET, "config": config,
                "parameter_dtypes": ["torch.bfloat16"], "engine": "hf_qwen_ragged_cache_v2",
                "prefill_logits_policy": "last_token_except_recycling",
                "attention": "sdpa", "model_revision": checkpoints["target"]["revision"], "source": report["source_sha256"],
                "environment": env, "backend_flags": env["backend_flags"]}
    return {"root": root, "paths": paths, "proof_path": proof_path, "identity": identity}


def refresh(bundle, role, mutate):
    path = bundle["paths"][role]
    value = ce.read(path)
    mutate(value)
    write(path, value)
    proof = ce.read(bundle["proof_path"])
    proof[role] = ce.reference(path, bundle["root"])
    if role == "report":
        accounting = ce.read(bundle["paths"]["accounting"])
        accounting["reports"][0]["sha256_at_observation"] = proof[role]["sha256"]
        write(bundle["paths"]["accounting"], accounting)
        proof["accounting"] = ce.reference(bundle["paths"]["accounting"], bundle["root"])
    write(bundle["proof_path"], proof)


@pytest.mark.parametrize("method", ["greedy", "vispec", "eagle2", "recycling"])
def test_complete_protocol_failure_is_per_method_only(tmp_path, monkeypatch, method):
    bundle = fixture_bundle(tmp_path, monkeypatch, method)
    result = ce.verify_capacity_evidence(bundle["proof_path"], tmp_path, bundle["identity"])
    assert result["passed"], result
    assert result["details"]["status"] == "OOM" and not result["details"]["performance_eligible"]
    assert result["details"]["completed_questions"] == 32
    other = {**bundle["identity"], "method": "eagle" if method != "eagle" else "greedy"}
    assert not ce.verify_capacity_evidence(bundle["proof_path"], tmp_path, other)["passed"]


@pytest.mark.parametrize("field,value", [("status", "failed"), ("dtype", "float32"), ("max_new_tokens", 16),
    ("dataset_sha256", "a" * 64), ("warmup_count", 2), ("completed_questions", 64), ("expected_turns", 600)])
def test_rehashed_scope_changes_are_rejected(tmp_path, monkeypatch, field, value):
    bundle = fixture_bundle(tmp_path, monkeypatch)
    refresh(bundle, "report", lambda r: r.update({field: value}))
    assert not ce.verify_capacity_evidence(bundle["proof_path"], tmp_path)["passed"]


@pytest.mark.parametrize("change", ["serial_rows", "same_request", "wrong_image", "missing_warmup", "source_change", "order_change"])
def test_rehashed_structural_corruption_is_rejected(tmp_path, monkeypatch, change):
    bundle = fixture_bundle(tmp_path, monkeypatch)
    def mutate(r):
        if change == "serial_rows": r["last_target_forward"]["shapes"]["input_ids"][0] = 1
        if change == "same_request": r["last_target_forward"]["operation"]["request_ids"] = ["q032"] * 32
        if change == "wrong_image": r["last_target_forward"]["shapes"]["pixel_values"][0] += 4
        if change == "missing_warmup": r["first_prefills"].pop(0)
        if change == "source_change": r["source_sha256"]["engine.py"] = "a" * 64
        if change == "order_change": r["cohorts"][0].reverse()
    refresh(bundle, "report", mutate)
    assert not ce.verify_capacity_evidence(bundle["proof_path"], tmp_path)["passed"]


@pytest.mark.parametrize("state", ["RUNNING|0:0", "COMPLETED|0:0", "FAILED|0:0"])
def test_terminal_success_or_running_does_not_prove_oom(tmp_path, monkeypatch, state):
    bundle = fixture_bundle(tmp_path, monkeypatch)
    refresh(bundle, "accounting", lambda a: a["commands"]["accounting"].update(stdout=f"123|{state}|1:00|cpu=4,gres/gpu:a6000=1|2026-12-01\n"))
    assert not ce.verify_capacity_evidence(bundle["proof_path"], tmp_path)["passed"]


def test_changed_raw_record_and_claimed_proof_result_are_not_trusted(tmp_path, monkeypatch):
    bundle = fixture_bundle(tmp_path, monkeypatch)
    raw = bundle["paths"]["report"].parent / "workload/cohort_0000.json"
    value = ce.read(raw)
    value["elapsed_s"] = 2.0
    write(raw, value)
    proof = ce.read(bundle["proof_path"])
    proof["details"] = {"status": "OOM", "passed": True}
    write(bundle["proof_path"], proof)
    assert not ce.verify_capacity_evidence(bundle["proof_path"], tmp_path)["passed"]


def test_first_warmup_target_oom_is_scoped_as_warmup(tmp_path, monkeypatch):
    bundle = fixture_bundle(tmp_path, monkeypatch)
    (bundle["paths"]["plan"].parent / "cohort_0000.json").unlink()
    def mutate(r):
        r.update(phase="warmup", failure_phase="warmup", cohort_index=0,
                 completed_questions=0, completed_turns=0, records=[], target_forward_count=1)
        r["first_prefills"] = r["first_prefills"][:1]
        r["active_question_ids"] = r["cohorts"][0]
        r["last_target_forward"] = {k:v for k,v in r["first_prefills"][0].items() if k not in {"phase", "cohort_index"}}
        r["last_operation"] = r["last_target_forward"]["operation"]
    refresh(bundle, "report", mutate)
    result = ce.verify_capacity_evidence(bundle["proof_path"], tmp_path)
    assert result["passed"], result
    assert result["details"]["workload_phase"] == "warmup" and result["details"]["completed_questions"] == 0


def test_unreported_partial_artifact_is_rejected(tmp_path, monkeypatch):
    bundle = fixture_bundle(tmp_path, monkeypatch)
    write(bundle["paths"]["plan"].parent / "cohort_0001.json", {})
    assert not ce.verify_capacity_evidence(bundle["proof_path"], tmp_path)["passed"]


@pytest.mark.parametrize("resource", ["cpu=40,gres/gpu:a6000=1", "cpu=4,gres/gpu:a6000=10"])
def test_similar_allocation_token_is_not_an_exact_match(tmp_path, monkeypatch, resource):
    bundle = fixture_bundle(tmp_path, monkeypatch)
    refresh(bundle, "accounting", lambda a: a["commands"]["accounting"].update(stdout=f"123|FAILED|1:0|1:00|{resource}|2026-12-01\n"))
    assert not ce.verify_capacity_evidence(bundle["proof_path"], tmp_path)["passed"]


@pytest.mark.parametrize("field,value", [("parameter_dtypes", ["torch.float32"]), ("engine", "different"),
                                         ("prefill_logits_policy", "all_tokens")])
def test_production_memory_family_must_match(tmp_path, monkeypatch, field, value):
    bundle = fixture_bundle(tmp_path, monkeypatch)
    identity = {**bundle["identity"], field: value}
    assert not ce.verify_capacity_evidence(bundle["proof_path"], tmp_path, identity)["passed"]
