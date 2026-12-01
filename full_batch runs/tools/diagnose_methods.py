"""Allocated method/batch numerical comparisons; never performance or promotion evidence alone."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

from artifacts import RunStore, atomic_json, digest
from diagnose_batch import (configure_backend, first_difference, prepare_processor_inputs,
                            processor_alignment)
from run_cell import LEARNED, SUPPORTED


UPSTREAM_COMMIT = "290486861eabd746075ca776adb66175636c1fc0"
SHORT_FINAL_BATCH_POLICY = "remaining_requests_together_no_splitting_or_replacement"


def smoke_split(batch_size):
    return "test" if batch_size > 60 else "testmini"


def validate_smoke_configuration(config, batch_size, split):
    if type(batch_size) is not int or batch_size not in config.get("batch_sizes", []):
        raise ValueError("Smoke diagnostic batch size must be configured for the production sweep")
    expected_split = smoke_split(batch_size)
    if split != expected_split:
        raise ValueError(f"Production smoke B={batch_size} requires the {expected_split} split")
    expected_count = config.get("splits", {}).get(split)
    if type(expected_count) is not int or expected_count < max(batch_size, 1):
        raise ValueError("Configured smoke split cannot hold one requested batch")
    return expected_count


def select_smoke_samples(samples, config, batch_size, split):
    from run_cell import smoke_samples
    expected_count = validate_smoke_configuration(config, batch_size, split)
    if len(samples) != expected_count:
        raise ValueError(f"Smoke selection requires the complete {split} dataset ({expected_count} questions)")
    selected = smoke_samples(samples, batch_size)
    expected_selected = min(expected_count, max(6, batch_size))
    if len(selected) != expected_selected or len({sample["id"] for sample in selected}) != len(selected):
        raise ValueError("Production smoke selection has missing or duplicate questions")
    return selected


def pinned_checkpoint(manifest, mapping, method):
    entry = manifest.get(method, {})
    if (entry.get("status") != "ready" or entry.get("repo_id") != mapping.get(method)
            or not re.fullmatch(r"[0-9a-f]{40}", entry.get("revision", ""))):
        raise ValueError(f"{method} requires a ready checkpoint at its mapped, pinned revision")
    # Preserve the HF snapshot path (its weight files may point into blobs/).
    path = Path(entry.get("snapshot_path", ""))
    if path.name != entry["revision"] or not path.is_dir():
        raise ValueError(f"{method} checkpoint snapshot path does not identify its pinned revision")
    return entry


def verify_upstream(root):
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != UPSTREAM_COMMIT:
        raise ValueError(f"MMSpec revision {actual} differs from required {UPSTREAM_COMMIT}")
    changed = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all", "--", "method"], text=True)
    if changed.strip():
        raise ValueError("Pinned MMSpec method source must be clean, including untracked files")
    return {"root": str(root), "commit": actual, "method_source_clean": True}


def make_engine(method, model, pad, stops, upstream, checkpoint=None):
    """Mirror run_cell's adapters while sharing exactly one target model."""
    from engine import BatchedTarget
    from tree_engine import BatchedTreeTarget
    image_token = model.config.image_token_id
    if method in {"greedy", "pld"}:
        return BatchedTarget(model, pad, stops, image_token), None
    if method == "sam":
        from sam_adapter import UpstreamSamAdapter
        adapter = UpstreamSamAdapter(upstream, next(model.parameters()).device)
    elif method == "recycling":
        from recycling_adapter import UpstreamRecyclingAdapter
        adapter = UpstreamRecyclingAdapter(upstream, model.config.vocab_size, image_token)
    elif method == "lookahead":
        from lookahead_adapter import LookaheadAdapter
        adapter = LookaheadAdapter(upstream)
    elif method in LEARNED:
        if checkpoint is None:
            raise ValueError(f"{method} requires a pinned local drafter")
        path = checkpoint["snapshot_path"]
        if method == "medusa":
            from medusa_adapter import MedusaDrafterAdapter
            adapter = MedusaDrafterAdapter(model, path, upstream)
        elif method == "eagle3":
            from eagle3_adapter import Eagle3DrafterAdapter
            adapter = Eagle3DrafterAdapter(model, path, upstream, image_token_id=image_token, pad_id=pad)
        elif method == "msd":
            from msd_adapter import MSDDrafterAdapter
            adapter = MSDDrafterAdapter(model, path, upstream)
        else:
            from drafter_adapter import UpstreamDrafterAdapter
            adapter = UpstreamDrafterAdapter(method, model, path, upstream)
    else:
        raise ValueError(f"Unsupported diagnostic method {method}")
    engine_type = BatchedTarget if method in {"sam", "recycling"} else BatchedTreeTarget
    return engine_type(model, pad, stops, image_token, adapter=adapter), adapter


def compare_requests(left, right):
    """Compare stable request identities, preserving all first-divergence evidence."""
    a = {row["request_id"]: row for row in left}
    b = {row["request_id"]: row for row in right}
    if len(a) != len(left) or len(b) != len(right) or a.keys() != b.keys():
        raise ValueError("Diagnostic comparisons require identical unique request IDs")
    result = {}
    for key in a:
        x, y = a[key]["token_ids"], b[key]["token_ids"]
        difference = first_difference(x, y)
        result[key] = {"exact_tokens": difference is None,
                       "same_finish_reason": a[key]["finish_reason"] == b[key]["finish_reason"],
                       "first_difference_token": difference,
                       "identical_prefix_token_ids": x[:difference] if difference is not None else x,
                       "left_length": len(x), "right_length": len(y),
                       "left_finish_reason": a[key]["finish_reason"],
                       "right_finish_reason": b[key]["finish_reason"],
                       "left_tokens": x, "right_tokens": y}
    return result


def batching_proof(result, image_hashes):
    trace = result["trace"]
    shared = [call for call in trace if call["phase"] != "prefill" and len(call["request_ids"]) > 1]
    speculative = [call for call in shared if any(row.get("proposed") for row in call.get("requests", []))]
    counts = [len(call["request_ids"]) for call in trace]
    seen = {}
    early_retirement = False
    for call in trace:
        turn, count = call.get("turn_index", 0), len(call["request_ids"])
        early_retirement |= count < seen.get(turn, count)
        seen[turn] = max(count, seen.get(turn, count))
    checks = [call["projection_check"] for call in trace
              if call["phase"] == "prefill" and call.get("projection_check") is not None]
    return {"shared_target_decode_or_verify": bool(shared),
            "shared_speculative_verification": bool(speculative),
            "distinct_images_in_shared_forward": any(
                len({image_hashes[key] for key in call["request_ids"]}) > 1 for call in shared),
            "unequal_prompt_lengths": any(call["phase"] == "prefill" and
                len(set(call["prompt_lengths"])) > 1 for call in trace),
            "unequal_acceptance_in_shared_forward": any(
                len({row["accepted"] for row in call["requests"]}) > 1 for call in speculative),
            "early_retirement": early_retirement,
            "observed_active_counts": sorted(set(counts)),
            "prefill_projection_check_count": len(checks),
            "prefill_projection_checks_passed": bool(checks) and all(
                check.get("checked") and check.get("passed") for check in checks),
            "interpretation": "Observed execution coverage, not an automatic correctness gate."}


def cohort_proof(records, image_hashes, requested_batch_size=None, method=None):
    proofs = [batching_proof(record, image_hashes) for record in records]
    any_fields = ("shared_target_decode_or_verify", "shared_speculative_verification",
                  "distinct_images_in_shared_forward", "unequal_prompt_lengths",
                  "unequal_acceptance_in_shared_forward", "early_retirement")
    result = {**{field: any(proof[field] for proof in proofs) for field in any_fields},
            "observed_active_counts": sorted({count for proof in proofs for count in proof["observed_active_counts"]}),
            "prefill_projection_check_count": sum(proof["prefill_projection_check_count"] for proof in proofs),
            "prefill_projection_checks_passed": bool(proofs) and all(
                proof["prefill_projection_checks_passed"] for proof in proofs),
            "interpretation": "Per-cohort, per-turn execution coverage; diagnostic only."}
    if requested_batch_size is not None:
        calls = [call for record in records for call in record["trace"]]
        decode = [call for call in calls if call["phase"] in {"decode", "verify"}]
        def actual_requested_forward(call):
            ids = call["request_ids"]
            shape = call.get("input_shape", [])
            return (len(ids) == requested_batch_size and len(set(ids)) == len(ids)
                    and call.get("active_sequence_count") == requested_batch_size
                    and len(shape) == 2 and shape[0] == requested_batch_size)
        full = [call for call in decode if actual_requested_forward(call)]
        full_speculative = [call for call in full if any(row.get("proposed") for row in call.get("requests", []))]
        result.update(requested_batch_size=requested_batch_size,
                      observed_max_active_sequences=max((len(call["request_ids"]) for call in calls), default=0),
                      observed_max_decode_active_sequences=max((len(call["request_ids"]) for call in decode), default=0),
                      requested_batch_decode_or_verify_observed=bool(full),
                      requested_batch_speculative_verification_observed=bool(full_speculative),
                      requested_batch_coverage_passed=bool(full) and (method == "greedy" or bool(full_speculative)))
    return result


def artifact_reference(path, directory):
    return {"path": path.relative_to(directory).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def audit_factory(method, enabled, engine=None):
    if not enabled:
        return None
    if method == "recycling":
        from recycling_audit import RecyclingAudit
        return RecyclingAudit
    if method == "lookahead":
        from lookahead_audit import LookaheadAudit
        return lambda adapter, *, model, scope, sink: LookaheadAudit(
            adapter, engine=engine, scope=scope, sink=sink)
    raise ValueError(f"No diagnostic observer is available for {method}")


def validate_audit_reference(reference, directory, identity, method, label, index, group):
    """A resumed diagnostic must retain its complete, content-bound observer data."""
    def read_bound(ref):
        path = (directory / ref["path"]).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError("Diagnostic audit reference escapes its report directory")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != ref["sha256"] or len(raw) != ref["bytes"]:
            raise ValueError("Diagnostic audit artifact hash/size mismatch")
        return raw
    artifact = json.loads(read_bound(reference))
    expected = {"status": "completed", "method": method, "run_label": label, "cohort_index": index,
                "request_ids": [sample["id"] for sample in group], "identity_hash": digest(identity),
                "expected_turns_by_question": {sample["id"]: len(sample["turns"]) for sample in group}}
    if any(artifact.get(key) != value for key, value in expected.items()):
        raise ValueError("Diagnostic audit scope does not match the completed cohort")
    journal = read_bound(artifact["events_journal"])
    events = [json.loads(line) for line in journal.splitlines()]
    if events != artifact["events"] or len(events) != artifact["event_count"]:
        raise ValueError("Diagnostic audit journal differs from its finalized events")
    return artifact


def run_audited_cohort(factory, engine, processor, group, config, method, label, index,
                       folder, directory, identity, result, save):
    from run_cell import run_cohort
    audit_directory = folder / "audits"
    audit_directory.mkdir(parents=True, exist_ok=True)
    attempt = 1
    while (audit_directory / f"cohort_{index:04d}.audit-{attempt:04d}.events.jsonl").exists():
        attempt += 1
    prefix = audit_directory / f"cohort_{index:04d}.audit-{attempt:04d}"
    journal_path = prefix.with_name(prefix.name + ".events.jsonl")
    report_path = prefix.with_name(prefix.name + ".json")
    scope = f"{method}:{label}:cohort_{index:04d}"
    status, failure = "running", None
    attempts = result.setdefault("audit_attempts", [])
    attempt_index = len(attempts)
    attempts.append({"status": "running", "cohort_index": index, "attempt": attempt, "scope": scope,
                     "journal_path": journal_path.relative_to(directory).as_posix()})
    save(f"{scope}_audit_started")
    with journal_path.open("x", encoding="utf-8", newline="\n") as journal:
        def sink(event):
            journal.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
            journal.flush()
        observer = factory(engine.adapter, model=engine.model, scope=scope, sink=sink)
        try:
            with observer:
                record = run_cohort(engine, processor, group, config, method, diagnostic=True)
            status = "completed"
        except BaseException as error:
            status, failure = "failed", {"type": type(error).__name__, "message": str(error)}
            raise
        finally:
            journal.flush()
            observed = observer.report()
            artifact = {**observed, "status": status, "method": method, "run_label": label,
                        "observer_status": observed.get("status"), "event_count": len(observed["events"]),
                        "cohort_index": index, "attempt": attempt,
                        "request_ids": [sample["id"] for sample in group],
                        "max_new_tokens": config["max_new_tokens"], "stop_ids": sorted(getattr(engine, "stop_ids", [])),
                        "expected_turns_by_question": {sample["id"]: len(sample["turns"]) for sample in group},
                        "identity_hash": digest(identity), "error": failure,
                        "events_journal": artifact_reference(journal_path, directory)}
            atomic_json(report_path, artifact)
            reference = artifact_reference(report_path, directory)
            attempts[attempt_index] = {**reference, "status": status, "cohort_index": index, "attempt": attempt}
            save(f"{scope}_audit_{status}")
    record["diagnostic_audit"] = reference
    return record


def run_cohort_set(engine, processor, groups, config, method, label, directory, identity, result, save,
                   image_hashes, observer_factory=None):
    """Persist each complete original-runner cohort before beginning the next."""
    from run_cell import run_cohort
    folder = directory / "records" / method / label
    store = RunStore(folder, identity, [[sample["id"] for sample in group] for group in groups])
    plan = folder / "plan.json"
    result.update(status="running", diagnostic_only=True,
                  plan={"path": plan.relative_to(directory).as_posix(),
                        "sha256": hashlib.sha256(plan.read_bytes()).hexdigest()},
                  records=[], expected_questions=sum(len(group) for group in groups),
                  expected_turns=sum(len(sample["turns"]) for group in groups for sample in group),
                  completed_questions=0, completed_turns=0)
    requested_batch_size = identity.get("batch_size", max(map(len, groups)))
    result.update(requested_batch_size=requested_batch_size, max_new_tokens=config["max_new_tokens"],
                  short_final_batch_policy=SHORT_FINAL_BATCH_POLICY,
                  planned_cohort_sizes=[len(group) for group in groups], observed_max_active_sequences=0,
                  batching_proof=cohort_proof([], image_hashes, requested_batch_size, method))
    completed = store.completed()
    records = []
    try:
        for index, group in enumerate(groups):
            phase = f"{method}_{label}_cohort_{index:04d}"
            store.status("running", next_cohort=index, total_cohorts=len(groups), diagnostic_only=True)
            save(phase)
            if index in completed:
                record = completed[index]
                if observer_factory is not None:
                    validate_audit_reference(record["diagnostic_audit"], directory, identity,
                                             method, label, index, group)
            else:
                if observer_factory is None:
                    record = run_cohort(engine, processor, group, config, method, diagnostic=True)
                else:
                    record = run_audited_cohort(observer_factory, engine, processor, group, config, method,
                                                label, index, folder, directory, identity, result, save)
                record.update(identity_hash=digest(identity), diagnostic_only=True, method=method)
                store.save(index, record)
            records.append(record)
            path = folder / f"cohort_{index:04d}.json"
            questions = len(record["questions"])
            turns = sum(len(row["turns"]) for row in record["questions"])
            result["records"].append({"index": index, "path": path.relative_to(directory).as_posix(),
                                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                      "question_ids": [row["question_id"] for row in record["questions"]],
                                      "completed_questions": questions, "completed_turns": turns})
            if observer_factory is not None:
                result["records"][-1]["diagnostic_audit"] = record["diagnostic_audit"]
            result["completed_questions"] += questions
            result["completed_turns"] += turns
            result["batching_proof"] = cohort_proof(records, image_hashes, requested_batch_size, method)
            result["observed_max_active_sequences"] = result["batching_proof"]["observed_max_active_sequences"]
            save(phase + "_saved")
        if (result["completed_questions"] != result["expected_questions"]
                or result["completed_turns"] != result["expected_turns"]):
            raise ValueError("Smoke diagnostic cohort accounting is incomplete")
        result["status"] = "completed"
        store.status("completed", diagnostic_only=True, completed_questions=result["completed_questions"],
                     completed_turns=result["completed_turns"])
        save(f"{method}_{label}_completed")
        return records
    except BaseException as error:
        failure = error_record(error, engine)
        result.update(failure, diagnostic_only=True, dtype=identity.get("dtype"))
        store.status("failed", diagnostic_only=True, error=str(error), completed_cohorts=len(records),
                     category="diagnostic_oom" if failure["status"] == "observed_oom" else "diagnostic_failure",
                     last_operation=failure["last_operation"], dtype=identity.get("dtype"))
        save(f"{method}_{label}_failed")
        raise


def run_smoke_cohorts(args, model, processor, selected, config, manifest, mapping,
                      upstream, pad, stops, directory, report, save):
    """Use the production smoke cohort/history policy, without changing its gates."""
    import torch
    from run_cell import compare_outputs
    batch_size = getattr(args, "batch_size", 2)
    split = getattr(args, "split", None) or smoke_split(batch_size)
    population = validate_smoke_configuration(config, batch_size, split)
    if len(selected) != min(population, max(6, batch_size)):
        raise ValueError("Selected smoke question count does not match the requested production workload")
    groups = [selected[index:index + batch_size] for index in range(0, len(selected), batch_size)]
    singles = [[sample] for sample in selected]
    image_hashes = {sample["id"]: sample["image_sha256"] for sample in selected}
    effective_config = {**config, "max_new_tokens": args.max_new_tokens}
    expected_turns = {sample["id"]: len(sample["turns"]) for sample in selected}
    report.update(question_ids=[sample["id"] for sample in selected], image_sha256=image_hashes,
                  turn_index=None, requested_batch_size=batch_size, diagnostic_token_cap=args.max_new_tokens,
                  short_final_batch_policy=SHORT_FINAL_BATCH_POLICY, observed_max_active_sequences=0,
                  smoke_workload={"batch_size": batch_size, "requested_batch_size": batch_size,
                    "max_new_tokens": args.max_new_tokens, "split": split,
                    "short_final_batch_policy": SHORT_FINAL_BATCH_POLICY,
                    "cohorts": [[sample["id"] for sample in group] for group in groups],
                    "expected_questions": len(selected), "expected_turns": sum(expected_turns.values()),
                    "expected_turns_by_question": expected_turns,
                    "selection": f"run_cell.smoke_samples({split}, {batch_size})",
                    "history_policy": "run_cell.run_cohort: each path retains its own prior answers"})

    def execute_set(engine, method, label, target_groups, destination, checkpoint=None):
        identity = {"diagnostic_only": True, "diagnostic_mode": "smoke_cohorts", "method": method,
                    "batch_size": batch_size if label == "batch" else 1, "config": effective_config,
                    "dtype": args.dtype, "source_sha256": report["source_sha256"],
                    "environment": report["environment"], "backend_flags": report["backend_flags"]["effective"],
                    "target": {key: report["target"][key] for key in ("repo_id", "revision")},
                    "drafter_checkpoint": ({key: checkpoint[key] for key in ("repo_id", "revision")} if checkpoint else None),
                    "upstream_commit": UPSTREAM_COMMIT, "dataset_sha256": report["dataset_sha256"],
                    "processor_config": report["processor_config"], "expected_turns_by_question": expected_turns}
        enabled = ((method == "recycling" and getattr(args, "audit_recycling", False)) or
                   (method == "lookahead" and getattr(args, "audit_lookahead", False)))
        if enabled:
            identity["diagnostic_observers"] = [method]
            destination["diagnostic_observers"] = [method]
        def save_progress(phase):
            report["observed_max_active_sequences"] = max(report["observed_max_active_sequences"],
                                                          destination.get("observed_max_active_sequences", 0))
            save(phase)
        return run_cohort_set(engine, processor, target_groups, effective_config, method, label,
                              directory, identity, destination, save_progress, image_hashes,
                              observer_factory=audit_factory(method, enabled, engine))

    greedy, _ = make_engine("greedy", model, pad, stops, upstream)
    report["runs"].update(greedy_batch={}, greedy_serial={})
    greedy_batch = execute_set(greedy, "greedy", "batch", groups, report["runs"]["greedy_batch"])
    greedy_serial = execute_set(greedy, "greedy", "serial", singles, report["runs"]["greedy_serial"])
    report["greedy_batch_vs_serial"] = compare_outputs(greedy_batch, greedy_serial)
    report["greedy_batching_proof"] = report["runs"]["greedy_batch"]["batching_proof"]
    report["observed_max_active_sequences"] = report["greedy_batching_proof"]["observed_max_active_sequences"]
    save("greedy_comparisons_saved")
    for method in args.methods:
        item = report["methods"][method] = {"status": "running", "runs": {}}
        engine = adapter = layer = None
        try:
            save(f"{method}_loading")
            checkpoint = pinned_checkpoint(manifest, mapping, method) if method in LEARNED else None
            item["checkpoint"] = checkpoint
            engine, adapter = make_engine(method, model, pad, stops, upstream, checkpoint)
            item["adapter"] = getattr(adapter, "metadata", None)
            layer = getattr(adapter, "spec_layer", None)
            item["drafter_parameter_dtypes"] = sorted({str(p.dtype) for p in layer.parameters()}) if layer else []
            item["runs"].update(batch={}, serial={})
            actual_batch = execute_set(engine, method, "batch", groups, item["runs"]["batch"], checkpoint)
            actual_serial = execute_set(engine, method, "serial", singles, item["runs"]["serial"], checkpoint)
            item.update(status="completed", batching_proof=item["runs"]["batch"]["batching_proof"],
                        comparisons={"batch_vs_own_serial": compare_outputs(actual_batch, actual_serial),
                                     "batch_vs_greedy_batch": compare_outputs(actual_batch, greedy_batch),
                                     "own_serial_vs_greedy_serial": compare_outputs(actual_serial, greedy_serial)})
            report["observed_max_active_sequences"] = max(
                report["observed_max_active_sequences"], item["batching_proof"]["observed_max_active_sequences"])
        except Exception as error:
            item.update(error_record(error, engine), failure_phase=report["phase"])
        finally:
            if adapter is not None:
                adapter.reset()
            engine = adapter = layer = None
            gc.collect()
            torch.cuda.empty_cache()
            save(f"{method}_finished")
    report.update(status="completed" if all(item["status"] == "completed" for item in report["methods"].values())
                  else "completed_with_failures", finished_at=time.time(),
                  interpretation="Original smoke cohorts and all conversation turns executed through run_cell.run_cohort. "
                  "Timings are diagnostic only; no production precision or validation gate changed. "
                  "Later-turn differences may inherit earlier answer differences; all raw records are retained.")
    save("finished")


def run_engine(engine, inputs, request_ids, maximum, method):
    import torch
    device = next(engine.model.parameters()).device
    prepared = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = engine.generate(prepared, request_ids, maximum, method=method, diagnostic=True)
    torch.cuda.synchronize()
    return {"diagnostic_only": True, "method": method, "elapsed_s": time.perf_counter() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(), **result}


def error_record(error, engine=None):
    import torch
    return {"status": "observed_oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "failed",
            "error": {"type": type(error).__name__, "message": str(error),
                      "traceback": traceback.format_exc()},
            "last_operation": getattr(engine, "last_operation", None)}


def run(args):
    job = os.environ.get("SLURM_JOB_ID", "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", job):
        raise RuntimeError("Method diagnostic must run inside a Slurm allocation")
    if (len(args.question_ids) != 2 or len(set(args.question_ids)) != 2 or args.max_new_tokens < 1
            or not args.methods or len(set(args.methods)) != len(args.methods) or set(args.methods) - SUPPORTED):
        raise ValueError("Require two distinct questions, positive output limit, and unique supported methods")
    batch_size = getattr(args, "batch_size", 2)
    if not args.smoke_cohorts and batch_size != 2:
        raise ValueError("--batch-size applies to --smoke-cohorts; pair mode always runs exactly two requests")
    if args.smoke_cohorts and args.split != smoke_split(batch_size):
        raise ValueError(f"Production smoke B={batch_size} requires the {smoke_split(batch_size)} split")
    for method in ("recycling", "lookahead"):
        if getattr(args, f"audit_{method}", False) and (not args.smoke_cohorts or method not in args.methods):
            raise ValueError(f"--audit-{method} requires --smoke-cohorts and --methods including {method}")
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from run_cell import environment, load_samples, messages

    campaign, source = args.campaign.resolve(), args.source.resolve()
    root = source / "full_batch runs"
    if Path(__file__).resolve().parent != (root / "tools").resolve():
        raise ValueError("Execute the diagnostic from the provided source snapshot")
    directory = campaign / "results" / "diagnostics" / f"methods-job-{job}-{args.dtype}-{time.time_ns()}"
    report = {"diagnostic_only": True, "status": "running", "slurm_job_id": job,
              "command": [sys.executable, *sys.argv],
              "source": str(source), "dtype": args.dtype, "strict_accumulation": args.strict_accumulation,
              "mode": "smoke_cohorts" if args.smoke_cohorts else "two_questions",
              "requested_batch_size": batch_size, "diagnostic_token_cap": args.max_new_tokens,
              "methods_requested": args.methods, "question_ids": args.question_ids,
              "max_new_tokens": args.max_new_tokens, "attention_implementation": "sdpa",
              "repetition_penalty": 1.0, "turn_index": 0, "runs": {}, "methods": {},
              "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sorted((root / "tools").glob("*.py"))},
              "started_at": time.time()}
    if getattr(args, "audit_recycling", False) or getattr(args, "audit_lookahead", False):
        report["diagnostic_observers"] = [method for method in ("recycling", "lookahead")
                                           if getattr(args, f"audit_{method}", False)]

    def save(phase):
        report["phase"] = phase
        atomic_json(directory / "report.json", report)
        print(f"METHOD_DIAGNOSTIC_PHASE={phase} REPORT={directory / 'report.json'}", flush=True)

    save("preflight")
    try:
        config = json.loads((root / "config.json").read_text())
        mapping = json.loads((root / "checkpoint_map.json").read_text())
        manifest = json.loads((campaign / "manifests" / "checkpoints.json").read_text())
        if config["upstream_commit"] != UPSTREAM_COMMIT or mapping["target"] != config["target_model"]:
            raise ValueError("Diagnostic configuration does not match the pinned experiment")
        if args.smoke_cohorts:
            validate_smoke_configuration(config, batch_size, args.split)
        target = pinned_checkpoint(manifest, mapping, "target")
        upstream = (args.upstream_root or campaign / "assets" / "MMSpec").resolve()
        report.update(config=config, target=target, upstream=verify_upstream(upstream))
        dataset = args.dataset_root or upstream / "dataset" / "MMSpec"
        samples, fingerprint = load_samples(dataset / args.split)
        report.update(dataset_sha256=fingerprint, split=args.split)
        selected_smoke = select_smoke_samples(samples, config, batch_size, args.split) if args.smoke_cohorts else None
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one allocated CUDA GPU")
        report["backend_flags"] = configure_backend(torch, args.dtype, args.strict_accumulation)
        report["environment"] = environment()
        if (report["environment"]["transformers"] != "4.51.3"
                or not report["environment"]["torch"].startswith("2.7.0")):
            raise RuntimeError("Diagnostics require the experiment's torch 2.7.0 / transformers 4.51.3")
        save("loading_target")
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            target["snapshot_path"], local_files_only=True, torch_dtype=getattr(torch, args.dtype),
            device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
        report["target_parameter_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
        processor = AutoProcessor.from_pretrained(target["snapshot_path"], local_files_only=True, use_fast=True,
            min_pixels=config["min_pixels"], max_pixels=config["max_pixels"])
        processor.tokenizer.padding_side = "left"
        report["processor_config"] = {"padding_side": "left", "use_fast": True,
                                      "min_pixels": config["min_pixels"], "max_pixels": config["max_pixels"]}
        stops = model.generation_config.eos_token_id
        stops = set(stops if isinstance(stops, list) else [stops]) - {None}
        if processor.tokenizer.eos_token_id is not None:
            stops.add(processor.tokenizer.eos_token_id)
        pad = processor.tokenizer.pad_token_id
        report.update(stop_ids=sorted(stops), pad_id=pad)
        if args.smoke_cohorts:
            run_smoke_cohorts(args, model, processor, selected_smoke, config, manifest, mapping,
                              upstream, pad, stops, directory, report, save)
            return directory
        by_id = {str(sample["id"]): sample for sample in samples}
        selected = [by_id[key] for key in args.question_ids]
        prompts = [processor.apply_chat_template(messages(sample, [], 0), tokenize=False,
                                                add_generation_prompt=True) for sample in selected]
        batch, singles = prepare_processor_inputs(processor, prompts, [sample["image"] for sample in selected])
        image_hashes = {str(sample["id"]): sample["image_sha256"] for sample in selected}
        report.update(dataset_sha256=fingerprint, split=args.split, image_sha256=image_hashes,
                      input_shapes={key: list(value.shape) for key, value in batch.items() if hasattr(value, "shape")},
                      processor_alignment=processor_alignment(model, batch, singles, args.question_ids))
        if not all(row[field]["equal"] for row in report["processor_alignment"]
                   for field in ("input_ids", "position_ids", "pixel_values", "image_grid_thw")):
            raise ValueError("Batch/serial processor inputs are not aligned")
        greedy, _ = make_engine("greedy", model, pad, stops, upstream)
        save("greedy_batch")
        report["runs"]["greedy_batch"] = run_engine(greedy, batch, args.question_ids, args.max_new_tokens, "greedy")
        report["runs"]["greedy_serial"] = []
        for key, single in zip(args.question_ids, singles):
            save(f"greedy_serial_{key}")
            report["runs"]["greedy_serial"].append(run_engine(greedy, single, [key], args.max_new_tokens, "greedy"))
        greedy_batch = report["runs"]["greedy_batch"]["requests"]
        greedy_serial = [row for result in report["runs"]["greedy_serial"] for row in result["requests"]]
        report["greedy_batch_vs_serial"] = compare_requests(greedy_batch, greedy_serial)
        report["greedy_batching_proof"] = batching_proof(report["runs"]["greedy_batch"], image_hashes)
        for method in args.methods:
            item = report["methods"][method] = {"status": "running", "runs": {}}
            engine = adapter = None
            try:
                save(f"{method}_loading")
                checkpoint = pinned_checkpoint(manifest, mapping, method) if method in LEARNED else None
                item["checkpoint"] = checkpoint
                engine, adapter = make_engine(method, model, pad, stops, upstream, checkpoint)
                item["adapter"] = getattr(adapter, "metadata", None)
                layer = getattr(adapter, "spec_layer", None)
                item["drafter_parameter_dtypes"] = sorted({str(p.dtype) for p in layer.parameters()}) if layer else []
                save(f"{method}_batch")
                item["runs"]["batch"] = run_engine(engine, batch, args.question_ids, args.max_new_tokens, method)
                item["runs"]["serial"] = []
                for key, single in zip(args.question_ids, singles):
                    save(f"{method}_serial_{key}")
                    item["runs"]["serial"].append(run_engine(engine, single, [key], args.max_new_tokens, method))
                actual_batch = item["runs"]["batch"]["requests"]
                actual_serial = [row for result in item["runs"]["serial"] for row in result["requests"]]
                item.update(status="completed", batching_proof=batching_proof(item["runs"]["batch"], image_hashes),
                            comparisons={"batch_vs_own_serial": compare_requests(actual_batch, actual_serial),
                                         "batch_vs_greedy_batch": compare_requests(actual_batch, greedy_batch),
                                         "own_serial_vs_greedy_serial": compare_requests(actual_serial, greedy_serial)})
            except Exception as error:
                item.update(error_record(error, engine), failure_phase=report["phase"])
            finally:
                if adapter is not None:
                    adapter.reset()
                engine = adapter = layer = None
                gc.collect()
                torch.cuda.empty_cache()
                save(f"{method}_finished")
        report.update(status="completed" if all(item["status"] == "completed" for item in report["methods"].values())
                      else "completed_with_failures", finished_at=time.time(),
                      interpretation="Diagnostic comparisons only; no production precision or validation gate changed. "
                      "First-turn comparisons use identical prompts. Later turns are outside this diagnostic's scope. "
                      "A completed diagnostic can contain token differences; inspect comparisons and observed proofs.")
        save("finished")
        return directory
    except BaseException as error:
        report.update(error_record(error, locals().get("greedy")),
                      failure_phase=report["phase"], finished_at=time.time())
        save("failed")
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--methods", nargs="+", choices=sorted(SUPPORTED), default=["vispec", "eagle"])
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--strict-accumulation", action="store_true")
    parser.add_argument("--question-ids", nargs=2, default=["mmspec_401", "mmspec_236"])
    parser.add_argument("--smoke-cohorts", action="store_true",
                        help="Run production smoke selection/cohorts with all turns at --batch-size")
    parser.add_argument("--audit-recycling", action="store_true",
                        help="Observe Recycling state/logits in smoke cohorts; diagnostic timings only")
    parser.add_argument("--audit-lookahead", action="store_true",
                        help="Observe Lookahead ancestry/cache in smoke cohorts; diagnostic timings only")
    parser.add_argument("--batch-size", type=int, choices=[1, 2, 4, 8, 16, 32, 64], default=2)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--split", choices=["testmini", "test"],
                        help="Defaults to the production smoke split (test for B64, testmini otherwise)")
    args = parser.parse_args(argv)
    if args.split is None:
        args.split = smoke_split(args.batch_size) if args.smoke_cohorts else "testmini"
    return args


if __name__ == "__main__":
    output = run(parse_args())
    if json.loads((output / "report.json").read_text())["status"] != "completed":
        raise SystemExit(1)
