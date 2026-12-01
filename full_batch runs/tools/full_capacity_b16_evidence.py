"""Isolated B16 Recycling OOM policy for immutable capacity-r2/source-r16.

The B32 policy and existing proof bytes remain unchanged. Shared pure parsing,
archive, tensor-geometry and partial-record primitives are pinned to their
reviewed cb80ea2 source. No diagnostic timing is admitted as performance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import tarfile

import full_capacity_evidence as base
from full_capacity_evidence import (UPSTREAM, DATASET, QUESTIONS, REVISIONS, COMMON, RUNTIME,
    require, sha, digest, read, reference, load, _archive, _forward, _record)

KIND = "full_workload_recycling_b16_capacity_evidence_v1"
HELPER_SHA256 = "719f04dc2e3fb755e76c44a0dd69cc9287a81d98945fa1bcf74574aa3b8cd70e"
DEPENDENCIES = {"recycling": {"recycling_adapter.py"}}
SOURCES = {
    "canonical": ("0bbc960fd330dc44bd105fa5b3a2d77aec5bb5a8", "ec0e5d8dbcba4f0de8c48afac5904d12d974b5e7482bb78778ce0d60f35e6b34"),
    "capacity": ("4575bf8481c6ece2ea13747908e6114abdbc50a6", "1970575e60259a3bf3e8e329e6817b0e89fe622b143af3957ca8c5a01cfb6cc0"),
}


def _identity(report, identity):
    if identity is None:
        return
    method = report["method"]
    require(identity.get("method") == method and identity.get("batch_size") == 16
            and identity.get("stage") == "full" and identity.get("dataset_sha256") == DATASET,
            "Capacity proof does not belong to this full method cell")
    require(identity.get("parameter_dtypes") == ["torch.bfloat16"]
            and identity.get("engine") == "hf_qwen_ragged_cache_v2"
            and identity.get("prefill_logits_policy") == "last_token_except_recycling",
            "Capacity precision/engine/prefill family differs")
    require(identity["config"] == report["config"] and identity["attention"] == "sdpa"
            and identity["model_revision"] == report["target"]["revision"], "Capacity model/config differs")
    require(all(identity["source"].get(k) == report["source_sha256"].get(k)
                for k in COMMON | DEPENDENCIES[method]), "Capacity execution family differs")
    require(all(identity["environment"].get(k) == report["environment"].get(k) for k in RUNTIME)
            and identity["backend_flags"] == report["backend_flags"]["effective"], "Capacity hardware/runtime differs")


def replay(proof, root, identity=None):
    require(proof.get("schema_version") == 1 and proof.get("kind") == KIND
            and proof.get("checker_sha256") == sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
            and proof.get("helper_sha256") == HELPER_SHA256
            and sha(Path(base.__file__).read_bytes().replace(b"\r\n", b"\n")) == HELPER_SHA256,
            "Capacity proof/checker schema differs")
    report, path = load(proof["report"], root)
    require(report.get("schema_version") == 1 and report.get("kind") == "full_workload_capacity_diagnostic"
            and report.get("status") == "observed_oom" and report.get("diagnostic_only") is True
            and report.get("performance_eligible") is False and report.get("correctness_validated") is False,
            "Not a quarantined observed full-workload OOM")
    method, job = report["method"], report["slurm_job_id"]
    require(method in DEPENDENCIES and isinstance(job, str) and job.isdigit(), "Unsupported method/job")
    submission, _ = load(proof["submission"], root)
    accounting, _ = load(proof["accounting"], root)
    require(submission.get("job_id") == job and submission.get("submission_status") == "submitted"
            and submission.get("returncode") == 0 and submission.get("diagnostic_only") is True
            and submission.get("performance_eligible") is False, "Submission binding differs")
    cmd = submission["command"]
    require(cmd[-4:] == ["--method", method, "--batch-size", "16"]
            and "--gres=gpu:A6000:1" in cmd and "--cpus-per-task=4" in cmd,
            "Submission workload/allocation differs")
    rows = accounting["commands"]["accounting"]
    require(accounting.get("job_id") == job and rows["returncode"] == 0, "Accounting job differs")
    lines = [line.split("|") for line in rows["stdout"].splitlines() if line]
    require(len(lines) == 1 and lines[0][0] == job and lines[0][1] in {"FAILED", "OUT_OF_MEMORY"}
            and re.fullmatch(r"\d+:\d+", lines[0][2]) and lines[0][2] != "0:0" and lines[0][5] != "Unknown",
            "No matching terminal GPU failure accounting")
    resources = lines[0][4].split(",")
    require(len(resources) == len(set(resources)) and "gres/gpu:a6000=1" in resources and "cpu=4" in resources,
            "Terminal allocation differs from one A6000/four CPUs")
    observations = accounting.get("reports", [])
    require(any(row.get("sha256_at_observation") == proof["report"]["sha256"]
                and row.get("status") == "observed_oom" for row in observations), "Terminal accounting does not bind closed report")
    manifests, archives = {}, {}
    for role, (commit, archive_sha) in SOURCES.items():
        manifests[role], _ = load(proof[role + "_manifest"], root)
        manifest = manifests[role]
        require(manifest.get("project_sha") == commit and manifest.get("archive_sha256") == archive_sha
                and manifest.get("upstream_sha") == UPSTREAM, "Pinned source manifest differs")
        archives[role] = _archive(proof[role + "_archive"], root, archive_sha)
    require(submission["source"] == manifests["capacity"] and submission["canonical_source"] == manifests["canonical"],
            "Submission/source manifest disagreement")
    require(cmd[-8] == manifests["capacity"]["source_directory"] + "/full_batch runs/slurm/full_capacity.sbatch"
            and cmd[-6:-4] == [manifests["capacity"]["source_directory"], manifests["canonical"]["source_directory"]]
            and report["command"][-4:] == ["--method", method, "--batch-size", "16"]
            and report["command"][1] == manifests["capacity"]["source_directory"] + "/full_batch runs/tools/diagnose_full_capacity.py",
            "Executed command does not bind the pinned driver/runtime")
    canonical, capacity = archives["canonical"], archives["capacity"]
    actual_sources = {Path(k).name: sha(v) for k, v in canonical.items()
                      if k.startswith("full_batch runs/tools/") and k.endswith(".py")}
    require(report["source_sha256"] == actual_sources and report["driver_sha256"] == sha(capacity["full_batch runs/tools/diagnose_full_capacity.py"]),
            "Executed source hashes differ from pinned archives")
    require(report["source_directory"] == manifests["canonical"]["source_directory"]
            and report["canonical_source_manifest"]["sha256"] == proof["canonical_manifest"]["sha256"],
            "Canonical runtime manifest differs")
    config = json.loads(canonical["full_batch runs/config.json"])
    require(report["config"] == config and report["batch_size"] == 16 and report["split"] == "test"
            and report["dtype"] == "bfloat16" and report["max_new_tokens"] == config["max_new_tokens"] == 1024
            and report["warmup_count"] == 3 and report["warmup_token_limit"] == 16
            and report["attention_implementation"] == "sdpa" and report["repetition_penalty"] == 1.0,
            "Workload/precision/warmup settings changed")
    require(report["processor_config"] == {"padding_side": "left", "use_fast": True,
            "min_pixels": config["min_pixels"], "max_pixels": config["max_pixels"]}, "Processor configuration differs")
    questions, _ = load(proof["questions"], root, raw=True)
    require(sha(questions) == QUESTIONS and report["dataset_sha256"] == DATASET, "Pinned full dataset differs")
    samples = [json.loads(line) for line in questions.splitlines() if line]
    ids = [sample["id"] for sample in samples]
    turns = {sample["id"]: len(sample["turns"]) for sample in samples}
    cohorts = [ids[i:i + 16] for i in range(0, 600, 16)]
    require(len(ids) == len(set(ids)) == 600 and sum(turns.values()) == 723
            and report["cohorts"] == cohorts and report["expected_turns_by_question"] == turns
            and report["expected_questions"] == 600 and report["expected_turns"] == 723, "Full ordered cohort plan differs")
    checkpoints, _ = load(proof["checkpoints"], root)
    mapping = json.loads(canonical["full_batch runs/checkpoint_map.json"])
    for key in ["target"] + ([method] if method in REVISIONS else []):
        pinned = checkpoints[key]
        require(pinned.get("repo_id") == mapping[key] and pinned.get("revision") == REVISIONS[key]
                and pinned.get("status") == "ready", "Checkpoint pin differs")
        require(report["target" if key == "target" else "checkpoint"] == pinned, "Actual checkpoint differs")
    require(method in REVISIONS or report["checkpoint"] is None, "Unexpected draft checkpoint")
    require(report["stop_ids"] == [151643, 151645] and report["pad_id"] == 151643
            and report["drafter_parameter_dtypes"] == (["torch.bfloat16"] if method in REVISIONS else []),
            "Actual decoding/drafter precision differs")
    require(report["upstream"]["commit"] == UPSTREAM and report["upstream"]["method_source_clean"] is True,
            "Upstream not pinned and clean")
    env = report["environment"]
    require(env["hardware"] == {"name": "NVIDIA RTX A6000", "memory_bytes": 50897289216,
             "compute_capability": [8, 6], "driver": "575.57.08"}
            and env["python"] == "3.11.5" and env["torch"] == "2.7.0+cu126"
            and env["transformers"] == "4.51.3" and env["cuda"] == "12.6"
            and env["cpu_threads"] == {"torch_intraop": 4, "torch_interop": 1, "slurm_cpus_per_task": "4"},
            "Measured hardware/runtime differs")
    require(env["backend_flags"] == report["backend_flags"]["effective"]
            and report["backend_flags"]["before"] == report["backend_flags"]["effective"], "Backend arithmetic flags changed")
    plan, plan_path = load(proof["plan"], root)
    require(plan_path == path.parent / "workload/plan.json", "Report/RunStore plan location differs")
    fields = ("kind", "diagnostic_only", "performance_eligible", "method", "batch_size", "config",
              "dataset_sha256", "source_sha256", "driver_sha256", "environment")
    require(plan == {"identity": {key: report[key] for key in fields}, "cohorts": cohorts}, "RunStore plan differs")
    index = report["cohort_index"]
    phase = report["phase"]
    require(type(index) is int and phase == report["failure_phase"] and phase in {"warmup", "workload"}
            and 0 <= index < (3 if phase == "warmup" else len(cohorts)),
            "Capacity failure did not reach the specified workload protocol")
    completed_cohorts = 0 if phase == "warmup" else index
    failed_ids = cohorts[0 if phase == "warmup" else index]
    require(report["active_question_ids"] == failed_ids, "Failure cohort differs from full ordered protocol")
    require([ref["index"] for ref in report["records"]] == list(range(completed_cohorts)), "Partial cohort prefix is incomplete")
    expected_files = {f"cohort_{i:04d}.json" for i in range(completed_cohorts)}
    require({p.name for p in plan_path.parent.glob("cohort_*.json")} == expected_files,
            "Unreported or missing partial cohort artifacts")
    completed_turns, forwards, decode_traces = 0, 0, []
    for ref in report["records"]:
        require(ref["path"] == f"workload/cohort_{ref['index']:04d}.json", "Partial cohort reference path differs")
        record, _ = load(ref, root, path.parent)
        completed_turns += _record(record, plan, cohorts[ref["index"]], turns)
        forwards += len(record["trace"])
        decode_traces.append(bool(record["trace"]))
    require(report["completed_questions"] == completed_cohorts * 16 and report["completed_turns"] == completed_turns,
            "Partial completion totals differ")
    prefills = report["first_prefills"]
    warmups = [call for call in prefills if call["phase"] == "warmup"]
    require([call["cohort_index"] for call in warmups] == list(range(index + 1 if phase == "warmup" else 3)),
            "Missing production warmup sequence")
    for call in warmups:
        _forward(call, cohorts[0], full=True)
    for call in prefills:
        require(call["phase"] in {"warmup", "workload"}, "Unknown prefill phase")
        _forward(call, cohorts[0 if call["phase"] == "warmup" else call["cohort_index"]])
    workload_prefills = [call for call in prefills if call["phase"] == "workload"]
    require({call["cohort_index"] for call in workload_prefills} == set(range(index + 1 if phase == "workload" else 0)),
            "Workload prefill coverage differs")
    for cohort_index in range(index + 1 if phase == "workload" else 0):
        calls = [call for call in workload_prefills if call["cohort_index"] == cohort_index]
        cohort = cohorts[cohort_index]
        expected = [[q for q in cohort if turns[q] > turn] for turn in range(max(turns[q] for q in cohort))]
        require(len(calls) == len(expected) if cohort_index < completed_cohorts else 0 < len(calls) <= len(expected),
                "Prefill hooks omit or add conversation turns")
        for call, active_ids in zip(calls, expected):
            _forward(call, active_ids, full=True)
    shape = _forward(report["last_target_forward"], failed_ids)
    require(report["last_target_forward"]["operation"] == report["last_operation"]
            and report["target_forward_count"] >= forwards + len(warmups) + (phase == "workload"),
            "Failed target-forward accounting differs")
    error = report["error"]
    require(error["type"] == "OutOfMemoryError" and "CUDA out of memory" in error["message"]
            and "modeling_qwen2_5_vl.py" in error["traceback"], "Failure is not captured target GPU OOM")
    memory = report["cuda_memory"]
    require(all(type(v) is int and v >= 0 for v in memory.values())
            and 0 <= memory["allocated_bytes"] <= memory["reserved_bytes"] <= env["hardware"]["memory_bytes"]
            and memory["peak_allocated_bytes"] >= memory["allocated_bytes"]
            and memory["reserved_bytes"] <= memory["peak_reserved_bytes"] <= env["hardware"]["memory_bytes"],
            "CUDA memory counters inconsistent")
    require(env["selected_gpu_uuid"] in report["nvidia_smi_at_failure"]
            and report["finished_at"] > report["started_at"], "Failure hardware/time evidence missing")
    _identity(report, identity)
    return {"status": "OOM", "method": method, "batch_size": 16, "diagnostic_only": True,
            "performance_eligible": False, "correctness_validated": False, "job_id": job,
            "full_questions": 600, "full_turns": 723, "completed_questions": completed_cohorts * 16,
            "completed_turns": completed_turns, "failed_cohort_index": index,
            "partial_decode_trace_available": bool(decode_traces) and all(decode_traces),
            "workload_phase": phase, "failure_phase": report["last_operation"]["phase"], "input_shape": shape,
            "target_forward": report["last_target_forward"], "gpu": env["hardware"],
            "cuda_memory": memory, "error": error["message"], "terminal_accounting": lines[0],
            "report_sha256": proof["report"]["sha256"], "dataset_sha256": DATASET,
            "source_sha256": report["source_sha256"], "config": config,
            "target_revision": report["target"]["revision"]}


def verify_capacity_evidence(proof_path, evidence_root, identity=None):
    try:
        root, path = Path(evidence_root).resolve(), Path(proof_path).resolve()
        require(path.is_relative_to(root), "Proof outside evidence root")
        return {"passed": True, "reasons": [], "details": replay(read(path), root, identity)}
    except (ValueError, KeyError, TypeError, IndexError, OSError, AttributeError, tarfile.TarError) as error:
        return {"passed": False, "reasons": [str(error)], "details": {"performance_eligible": False}}


def build_capacity_evidence(paths, evidence_root, output):
    root, output = Path(evidence_root).resolve(), Path(output).resolve()
    require(output.is_relative_to(root), "Output outside evidence root")
    proof = {"schema_version": 1, "kind": KIND,
             "checker_sha256": sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n")), "helper_sha256": HELPER_SHA256,
             **{key: reference(value, root) for key, value in paths.items()}}
    proof["details"] = replay(proof, root)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return proof


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_root", type=Path)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, help="JSON mapping evidence roles to root-relative paths; build only")
    args = parser.parse_args(argv)
    if args.inputs:
        build_capacity_evidence({key: args.evidence_root / value for key, value in read(args.inputs).items()},
                                args.evidence_root, args.proof)
    result = verify_capacity_evidence(args.proof, args.evidence_root)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
