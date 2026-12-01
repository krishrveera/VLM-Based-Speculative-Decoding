"""Run one gated, resumable fixed-cohort cell on an authorized single CUDA GPU."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from artifacts import RunStore, atomic_json, digest, gpu_lock, summarize
from runtime import backend_flags, configure_allocated_cpu_threads

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get("VLM_SWEEP_OUTPUT_ROOT", ROOT)).resolve()
SYSTEM = "A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human's questions."
SUPPORTED = {"greedy", "pld", "vispec", "eagle", "eagle2", "eagle3", "medusa", "msd", "sam", "lookahead", "recycling"}
LEARNED = {"vispec", "eagle", "eagle2", "eagle3", "medusa", "msd"}


def selected_gpu_record(torch_uuid, nvidia_rows):
    """Torch 2.7 can omit GPU-; preserve the canonical UUID reported by NVML."""
    normalized = str(torch_uuid).strip().removeprefix("GPU-").lower()
    matches = [row for row in csv.reader(nvidia_rows, skipinitialspace=True)
               if row and row[0].strip().removeprefix("GPU-").lower() == normalized]
    if len(matches) != 1 or len(matches[0]) != 4:
        raise RuntimeError(f"Could not uniquely match CUDA UUID {torch_uuid} to nvidia-smi GPU inventory")
    return [value.strip() for value in matches[0]]


def environment():
    import torch
    configure_allocated_cpu_threads(torch)
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "transformers": importlib.metadata.version("transformers"),
            "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "gpu": subprocess.check_output([
                "nvidia-smi", "--query-gpu=uuid,name,memory.total,driver_version", "--format=csv,noheader"],
                text=True).strip().splitlines()}
    info["cpu_threads"] = {"torch_intraop": torch.get_num_threads(),
                            "torch_interop": torch.get_num_interop_threads(),
                            "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK")}
    info["backend_flags"] = backend_flags(torch)
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        selected = selected_gpu_record(prop.uuid, info["gpu"])
        info["selected_gpu_uuid"] = selected[0]
        driver = selected[3]
        info["hardware"] = {"name": prop.name, "memory_bytes": prop.total_memory,
                            "compute_capability": [prop.major, prop.minor], "driver": driver}
    return info


def load_samples(folder):
    from PIL import Image
    samples, hashes = [], []
    metadata = folder / "mmspec.jsonl"
    hashes.append(hashlib.sha256(metadata.read_bytes()).hexdigest())
    for line in metadata.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        image_path = (folder / "images" / raw["image"]).resolve()
        if not image_path.is_relative_to((folder / "images").resolve()):
            raise ValueError("Dataset image outside images directory")
        image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
        hashes.append(image_hash)
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            samples.append({**raw, "image": image, "image_sha256": image_hash,
                            "turns": raw.get("turns") or [raw["prompt"]]})
    if len({s["id"] for s in samples}) != len(samples):
        raise ValueError("Duplicate dataset question ID")
    return samples, digest(hashes)


def smoke_samples(samples, batch_size):
    # Deterministic heterogeneous cases, including every turn of a multi-turn question.
    ordered = sorted(samples, key=lambda s: (s["image"].width * s["image"].height, len(s["turns"][0]), s["id"]))
    multi = next((s for s in ordered if len(s["turns"]) > 1), None)
    if multi is None:
        raise ValueError("Smoke data must include a multi-turn question")
    selected = [ordered[0], ordered[-1], multi]
    selected += sorted(samples, key=lambda s: len(s["turns"][0]), reverse=True)[:3]
    selected += ordered
    return list({s["id"]: s for s in selected}.values())[:max(batch_size, 6)]


def messages(sample, history, turn):
    result = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}]
    for index in range(turn + 1):
        content = ([{"type": "image"}] if index == 0 else [])
        content.append({"type": "text", "text": sample["turns"][index]})
        result.append({"role": "user", "content": content})
        if index < turn:
            result.append({"role": "assistant", "content": [{"type": "text", "text": history[index]}]})
    return result


def clean_text(tokenizer, ids):
    # Same cleanup policy as pinned evaluation/utils.py, while retaining raw token IDs.
    text = tokenizer.decode(ids, spaces_between_special_tokens=False)
    for special in tokenizer.special_tokens_map.values():
        for token in special if isinstance(special, list) else [special]:
            text = text.replace(token, "")
    text = text.strip()
    return text.removeprefix("Assistant:").strip() if text.startswith("Assistant:") else text


def run_cohort(engine, processor, samples, config, method, diagnostic=False):
    import torch
    engine.synchronize()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    histories = {s["id"]: [] for s in samples}
    rows = {s["id"]: {"question_id": s["id"], "topic": s.get("topic"),
                       "image_sha256": s.get("image_sha256"),
                       "expected_turns": len(s["turns"]), "turns": []} for s in samples}
    active_hist, traces = Counter(), []
    draft_seconds, verification_seconds = [], []
    for turn in range(max(len(s["turns"]) for s in samples)):
        active = [s for s in samples if turn < len(s["turns"])]
        turn_start = time.perf_counter()
        prompts = [processor.apply_chat_template(messages(s, histories[s["id"]], turn),
                                                   add_generation_prompt=True) for s in active]
        engine.last_operation = {"phase": "processor", "active_sequence_count": len(active),
                                 "request_ids": [s["id"] for s in active], "turn_index": turn}
        inputs = processor(images=[s["image"] for s in active], text=prompts,
                           padding=True, return_tensors="pt").to(next(engine.model.parameters()).device)
        engine.synchronize()
        prepare_s = time.perf_counter() - turn_start
        generated = engine.generate(inputs, [s["id"] for s in active], config["max_new_tokens"],
                                    method=method, diagnostic=diagnostic)
        draft_seconds.append(generated.get("draft_time_s"))
        verification_seconds.append(generated.get("verification_time_s"))
        active_hist.update(generated["active_requests_per_decode_forward"])
        for entry in generated["trace"]:
            traces.append({"turn_index": turn, **entry})
        for sample, output in zip(active, generated["requests"]):
            output["text"] = clean_text(processor.tokenizer, output["token_ids"])
            output["turn_index"] = turn
            output["ttft_s"] = prepare_s + output["ttft_generate_s"]
            output["latency_s"] = prepare_s + output["latency_generate_s"]
            histories[sample["id"]].append(output["text"])
            rows[sample["id"]]["turns"].append(output)
        del inputs
    engine.synchronize()
    return {"questions": list(rows.values()), "elapsed_s": time.perf_counter() - started,
            "active_requests_per_decode_forward": dict(active_hist), "trace": traces,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0,
            "draft_time_s": sum(draft_seconds) if all(v is not None for v in draft_seconds) else None,
            "verification_time_s": sum(verification_seconds) if all(v is not None for v in verification_seconds) else None}


def compare_outputs(batched, serial):
    a = {q["question_id"]: q for r in batched for q in r["questions"]}
    b = {q["question_id"]: q for r in serial for q in r["questions"]}
    if a.keys() != b.keys():
        raise ValueError("Serial comparison question set differs")
    differences = []
    for q in a:
        if len(a[q]["turns"]) != len(b[q]["turns"]):
            raise ValueError("Serial comparison turn count differs")
        for turn, (left, right) in enumerate(zip(a[q]["turns"], b[q]["turns"])):
            x, y = left["token_ids"], right["token_ids"]
            if x != y or left["finish_reason"] != right["finish_reason"]:
                first = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
                differences.append({"question_id": q, "turn": turn, "first_difference_token": first,
                                    "batch_length": len(x), "serial_length": len(y),
                                    "batch_window": x[max(0, first - 3):first + 4],
                                    "serial_window": y[max(0, first - 3):first + 4]})
    return differences


def require_complete(path, identity, cohorts):
    status_path = path / "status.json"
    if not status_path.exists() or json.loads(status_path.read_text())["status"] != "completed":
        raise ValueError(f"Required validation has not completed: {path}")
    if not (path / "plan.json").exists():
        raise ValueError(f"Required validation has no saved workload plan: {path}")
    store = RunStore(path, identity, cohorts)
    records = completed_records(store)
    summary = summarize(records)
    status = json.loads(status_path.read_text())
    if any(status[key] != value for key, value in summary.items() if key in status):
        raise ValueError("Terminal accounting disagrees with raw cohorts")
    summary_path = path / "summary.json"
    if summary_path.exists() and json.loads(summary_path.read_text()) != summary:
        raise ValueError("Saved summary disagrees with raw cohorts")
    if identity["stage"] == "smoke":
        revalidate_smoke(store)


def completed_records(store):
    records = store.completed()
    if len(records) != len(store.cohorts):
        raise ValueError(f"Required validation is missing completed cohorts: {store.directory}")
    return [records[index] for index in range(len(store.cohorts))]


def cohort_hashes(store):
    return {f"cohort_{index:04d}.json": hashlib.sha256(
        (store.directory / f"cohort_{index:04d}.json").read_bytes()).hexdigest()
        for index in range(len(store.cohorts))}


def structural_passed(identity, validation):
    batch, method = identity["batch_size"], identity["method"]
    proof = batch == 1 or (validation["shared_decode_forward"] and
                          (method == "greedy" or validation["shared_speculative_forward"]))
    if batch == 2:
        proof = (proof and validation["distinct_images"] and validation["unequal_prompt_lengths"]
                 and validation["early_request_retirement_observed"]
                 and (method == "greedy" or validation["different_acceptance_lengths_in_shared_forward"]))
    if batch <= 2 and method != "recycling":
        proof = proof and validation["prefill_projection_checks_passed"] is True
    return bool(proof)


def smoke_validation(identity, records, serial, greedy_serial):
    """Recompute the original gate from raw evidence without rerunning inference."""
    expected_rows = [row for record in records for row in record["questions"]]
    for comparison in (serial, greedy_serial):
        if (len(comparison) != len(expected_rows)
                or any(len(record["questions"]) != 1 for record in comparison)):
            raise ValueError("Serial validation must contain each question exactly once")
        for record, expected in zip(comparison, expected_rows):
            row = record["questions"][0]
            if (not math.isfinite(record["elapsed_s"]) or record["elapsed_s"] <= 0
                    or row["question_id"] != expected["question_id"]
                    or row["expected_turns"] != expected["expected_turns"]
                    or len(row["turns"]) != expected["expected_turns"]):
                raise ValueError("Serial validation question, turn, or timing accounting differs")
            for index, turn in enumerate(row["turns"]):
                if (turn["request_id"] != row["question_id"] or turn["turn_index"] != index
                        or turn["new_tokens"] != len(turn["token_ids"]) or turn["new_tokens"] < 1
                        or turn["finish_reason"] is None):
                    raise ValueError("Serial validation token or terminal accounting differs")
    differences = compare_outputs(records, serial)
    greedy_differences = compare_outputs(serial, greedy_serial)
    unexplained = unexplained_greedy_differences(identity["method"], serial, greedy_serial, greedy_differences)
    trace = [entry for record in records for entry in record["trace"]]
    shared = [entry for entry in trace if entry["phase"] != "prefill" and len(entry["request_ids"]) > 1]
    spec_shared = [entry for entry in shared if any(row["proposed"] for row in entry["requests"])]
    image_hashes = {q["question_id"]: q["image_sha256"] for record in records for q in record["questions"]}
    early_retirement = False
    for record in records:
        seen_counts = {}
        for entry in record["trace"]:
            turn, count = entry["turn_index"], len(entry["request_ids"])
            early_retirement |= count < seen_counts.get(turn, count)
            seen_counts[turn] = max(count, seen_counts.get(turn, count))
    projection_checks = [entry["projection_check"] for entry in trace
                         if entry["phase"] == "prefill" and entry.get("projection_check") is not None]
    projection_passed = bool(projection_checks) and all(c.get("checked") and c.get("passed") for c in projection_checks)
    validation = {"token_differences": differences,
                  "same_path_method_vs_greedy_differences": greedy_differences,
                  "unexplained_method_vs_greedy_differences": unexplained,
                  "shared_decode_forward": bool(shared), "shared_speculative_forward": bool(spec_shared),
                  "distinct_images": any(len({image_hashes[q] for q in entry["request_ids"]}) > 1 for entry in shared),
                  "unequal_prompt_lengths": any(entry["phase"] == "prefill" and len(set(entry["prompt_lengths"])) > 1
                                                for entry in trace),
                  "different_acceptance_lengths_in_shared_forward": any(
                      len({row["accepted"] for row in entry["requests"]}) > 1 for entry in spec_shared),
                  "early_request_retirement_observed": early_retirement,
                  "prefill_projection_checks": projection_checks,
                  "prefill_projection_checks_passed": projection_passed if projection_checks else None,
                  "serial_records": serial, "greedy_serial_records": greedy_serial}
    validation["passed"] = not differences and not unexplained and structural_passed(identity, validation)
    return validation


def preserve_original_validation(store, validation):
    """Write once, before any numerical exception is considered."""
    completed_records(store)
    original = {**validation, "identity_hash": digest(store.identity), "cohort_hashes": cohort_hashes(store)}
    path = store.directory / "original_validation.json"
    if path.exists():
        if json.loads(path.read_text()) != original:
            raise ValueError("Refusing to overwrite immutable original smoke validation")
    else:
        atomic_json(path, original)
    return original


def bound_original_validation(store):
    path = store.directory / "original_validation.json"
    if not path.is_file():
        raise ValueError("Smoke correctness evidence has no immutable original validation")
    original = json.loads(path.read_text())
    records = completed_records(store)
    if original.get("identity_hash") != digest(store.identity) or original.get("cohort_hashes") != cohort_hashes(store):
        raise ValueError("Original validation identity or raw cohort hashes changed")
    recalculated = smoke_validation(store.identity, records, original["serial_records"], original["greedy_serial_records"])
    if any(original.get(key) != value for key, value in recalculated.items()):
        raise ValueError("Original validation disagrees with raw output or structural evidence")
    return original


def smoke_decision(identity, original, certificate_path=None, report_root=None, *, directory=None):
    """Preserve all original differences; external evidence can only add a verdict."""
    structure = structural_passed(identity, original)
    bitwise = not original["token_differences"] and not original["same_path_method_vs_greedy_differences"]
    inherited = (identity["method"] in {"sam", "pld", "recycling"}
                 and not original["token_differences"] and not original["unexplained_method_vs_greedy_differences"]
                 and bool(original["same_path_method_vs_greedy_differences"]))
    details, binding = None, None
    if certificate_path is not None and not (bitwise or inherited):
        from numerical_evidence import verify_numerical_evidence
        if report_root is None:
            raise ValueError("A numerical certificate requires --evidence-root")
        certificate_path, report_root = Path(certificate_path).resolve(strict=True), Path(report_root).resolve(strict=True)
        # Relative bindings survive an unchanged campaign transfer from HPC to
        # Windows. Evidence references inside the certificate remain confined
        # to report_root by the independent verifier.
        paths = {"certificate_path": certificate_path.relative_to(report_root).as_posix(),
                 "report_root": Path(os.path.relpath(report_root, directory or report_root)).as_posix()}
        certificate_hash = hashlib.sha256(certificate_path.read_bytes()).hexdigest()
        binding = {**paths, "paths_sha256": digest(paths), "certificate_sha256": certificate_hash}
        details = verify_numerical_evidence(identity, original, certificate_path, report_root)
        if hashlib.sha256(certificate_path.read_bytes()).hexdigest() != certificate_hash:
            raise ValueError("Numerical certificate changed during verification")
    numerical = details is not None and details.get("passed") is True
    passed = structure and (bitwise or inherited or numerical)
    status = ("exact" if bitwise else "validated_inherited" if inherited else "validated_numerical") if passed else "failed"
    return {**original, "structural_passed": structure, "bitwise_equivalent": bitwise,
            "documented_inherited_differences_checked": inherited,
            "numerical_evidence_passed": numerical, "numerical_evidence": details,
            "numerical_evidence_binding": binding, "status": status, "passed": passed}


def finish_smoke_validation(store, certificate_path=None, report_root=None):
    original = bound_original_validation(store)
    final = smoke_decision(store.identity, original, certificate_path, report_root, directory=store.directory)
    final["original_validation_sha256"] = hashlib.sha256(
        (store.directory / "original_validation.json").read_bytes()).hexdigest()
    atomic_json(store.directory / "validation.json", final)
    if not final["passed"]:
        raise RuntimeError("Smoke failed: inspect validation.json; no automatic promotion")
    return final


def revalidate_smoke(store):
    path = store.directory / "validation.json"
    if not path.is_file():
        raise ValueError("Required smoke correctness checks have not passed")
    saved = json.loads(path.read_text())
    if not (store.directory / "original_validation.json").exists():
        # Old exact-path artifacts predate immutable originals. They may retain
        # their original passing behavior, but can never acquire a token waiver.
        new_fields = {"status", "structural_passed", "bitwise_equivalent", "numerical_evidence_passed",
                      "numerical_evidence", "numerical_evidence_binding", "original_validation_sha256"}
        if (any(key in saved for key in new_fields) or saved.get("passed") is not True
                or any(saved.get(key) for key in ("token_differences", "unexplained_method_vs_greedy_differences"))):
            raise ValueError("Legacy smoke cannot claim numerical or nonexact correctness without an immutable original")
        if store.identity["batch_size"] > 1 and (not saved.get("shared_decode_forward")
                or (store.identity["method"] != "greedy" and not saved.get("shared_speculative_forward"))):
            raise ValueError("Legacy smoke lacks shared-forward correctness evidence")
        inherited = bool(saved.get("same_path_method_vs_greedy_differences"))
        if inherited and (store.identity["method"] not in {"sam", "pld", "recycling"}
                          or "serial_records" not in saved or "greedy_serial_records" not in saved):
            raise ValueError("Legacy smoke needs complete raw evidence for inherited differences")
        if "serial_records" in saved or "greedy_serial_records" in saved:
            if not {"serial_records", "greedy_serial_records"} <= saved.keys():
                raise ValueError("Legacy smoke has incomplete serial evidence")
            legacy = smoke_validation(store.identity, completed_records(store), saved["serial_records"], saved["greedy_serial_records"])
            if not legacy["passed"] or any(saved.get(key) != value for key, value in legacy.items()):
                raise ValueError("Legacy smoke disagrees with raw correctness evidence")
        return {**saved, "status": "validated_inherited" if inherited else "exact", "bitwise_equivalent": not inherited,
                "documented_inherited_differences_checked": inherited,
                "numerical_evidence_passed": False, "legacy_validation": True}
    original = bound_original_validation(store)
    expected_hash = hashlib.sha256((store.directory / "original_validation.json").read_bytes()).hexdigest()
    if saved.get("original_validation_sha256") != expected_hash:
        raise ValueError("Original validation content binding changed")
    binding = saved.get("numerical_evidence_binding") or {}
    certificate_path, report_root = None, None
    if binding:
        if Path(binding["certificate_path"]).is_absolute() or Path(binding["report_root"]).is_absolute():
            raise ValueError("Numerical evidence bindings must use portable relative paths")
        report_root = (store.directory / binding["report_root"]).resolve(strict=True)
        certificate_path = (report_root / binding["certificate_path"]).resolve(strict=True)
    recalculated = smoke_decision(store.identity, original, certificate_path, report_root, directory=store.directory)
    recalculated["original_validation_sha256"] = expected_hash
    if not recalculated["passed"] or recalculated != saved:
        raise ValueError("Saved smoke correctness or numerical evidence no longer validates")
    return saved


def validate_saved_smoke(directory, identity, cohorts):
    """Read-only shared validation API for pilot completion and offline analysis."""
    if identity.get("stage") != "smoke":
        raise ValueError("Expected a smoke identity")
    directory = Path(directory)
    if not (directory / "plan.json").is_file():
        raise ValueError("Saved smoke has no workload plan")
    store = RunStore(directory, identity, cohorts)
    completed_records(store)
    return revalidate_smoke(store)


def finish_cell(store, config_id):
    summary = summarize(completed_records(store))
    atomic_json(store.directory / "summary.json", summary)
    store.status("completed", **summary, hardware_config_id=config_id, updated_at=time.time())


def resume_saved_smoke(store, config_id, certificate_path=None, report_root=None):
    if store.identity["stage"] != "smoke" or not (store.directory / "original_validation.json").exists():
        return False
    finish_smoke_validation(store, certificate_path, report_root)
    finish_cell(store, config_id)
    return True


def selected_numerical_certificate(args, config_id):
    explicit = getattr(args, "numerical_certificate", None)
    if explicit is not None:
        return Path(explicit)
    directory = getattr(args, "numerical_certificate_dir", None)
    if directory is not None:
        path = Path(directory) / config_id / f"batch_{args.batch_size}" / f"{args.method}.json"
        return path if path.is_file() else None
    return None


def unexplained_greedy_differences(method, serial, greedy_serial, differences):
    """Require concrete evidence for inherited stops/escapes before allowing divergence."""
    if method not in {"sam", "pld", "recycling"}:
        return differences
    method_rows = {q["question_id"]: q for r in serial for q in r["questions"]}
    greedy_rows = {q["question_id"]: q for r in greedy_serial for q in r["questions"]}
    allowed = set()
    for question, row in method_rows.items():
        changed_history = False
        for index, (actual, reference) in enumerate(zip(row["turns"], greedy_rows[question]["turns"])):
            if changed_history:
                allowed.add((question, index))
                continue
            emitted, reference_ids = actual["token_ids"], reference["token_ids"]
            inherited_guard = False
            if method == "pld":
                from core import repetitive_tail
                inherited_guard = (actual["finish_reason"] == "upstream_pld_repetition_guard"
                                   and emitted == reference_ids[:len(emitted)] and repetitive_tail(emitted))
            elif method == "recycling":
                for event in actual.get("cycle_escapes", []):
                    prefix, event_index = event["generated_prefix_before_escape"], event["output_token_index"]
                    cyclic = any(len(prefix) + 1 >= 2 * n
                                 and (prefix[-50:] + [event["original_token"]])[-n:]
                                 == (prefix[-50:] + [event["original_token"]])[-2 * n:-n]
                                 for n in range(2, 21))
                    if (event_index == len(prefix) and event_index < len(reference_ids) and event_index < len(emitted)
                            and emitted[:event_index] == prefix == reference_ids[:event_index]
                            and reference_ids[event_index] == event["original_token"]
                            and emitted[event_index] == event["replacement_token"]
                            and event["replacement_token"] != event["original_token"]
                            and event.get("substituted_token_ids") == [event["replacement_token"]]
                            and event["original_token"] in event.get("suppressed_token_ids", []) and cyclic):
                        inherited_guard = True
                        break
                if not inherited_guard:
                    guard = actual.get("repetition_guard") or {}
                    repeats = any(emitted[-5 * n:] == emitted[-n:] * 5
                                  for n in range(1, min(64, len(emitted) // 5) + 1))
                    inherited_guard = (actual["finish_reason"] == "upstream_recycling_repetition_guard"
                                       and len(emitted) >= 50 and repeats
                                       and guard.get("generated_token_ids") == emitted
                                       and emitted == reference_ids[:len(emitted)])
            if inherited_guard:
                allowed.add((question, index))
                changed_history = True
                continue
            trim = actual.get("repetition_trim") if method == "sam" else None
            if not trim or not trim.get("trim_tail_tokens"):
                continue
            before = trim["before_trim_token_ids"]
            width = trim["trim_tail_tokens"]
            repeated_width = next((n for n in range(2, min(32, len(before) // 3) + 1)
                                   if before[-3 * n:] == before[-n:] * 3), 0)
            if (before == reference["token_ids"][:len(before)]
                    and width == repeated_width and repeated_width > 0
                    and actual["token_ids"] == before[:-width]
                    and actual["finish_reason"] == "upstream_sam_repetition_guard"):
                allowed.add((question, index))
                changed_history = True
    return [d for d in differences if (d["question_id"], d["turn"]) not in allowed]


def execute(args):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from engine import BatchedTarget

    config = json.loads((ROOT / "config.json").read_text())
    if args.method not in SUPPORTED:
        raise ValueError(f"{args.method} requires a substantial batching port; see upstream_audit.json")
    if args.batch_size not in config["batch_sizes"]:
        raise ValueError("Unsupported requested size")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise ValueError("--revision must be a resolved 40-character HF checkpoint commit")
    drafter = None
    if args.method in {"sam", "lookahead", "recycling"} and not args.upstream_root:
        raise ValueError(f"{args.method} requires --upstream-root for the pinned proposal implementation")
    if args.method in LEARNED:
        if not args.checkpoint_manifest or not args.upstream_root:
            raise ValueError("Learned methods require --checkpoint-manifest and --upstream-root")
        mapping = json.loads((ROOT / "checkpoint_map.json").read_text())
        manifest = json.loads(args.checkpoint_manifest.read_text())
        drafter = manifest[args.method]
        if (drafter.get("status") != "ready" or drafter.get("repo_id") != mapping[args.method]
                or not re.fullmatch(r"[0-9a-f]{40}", drafter.get("revision", ""))):
            raise ValueError("Drafter must be staged at a pinned, repository-mapped revision")
        if Path(drafter["snapshot_path"]).name != drafter["revision"]:
            raise ValueError("Drafter snapshot path does not identify its pinned revision")
    env = environment()
    if env["transformers"] != "4.51.3" or not env["torch"].startswith("2.7.0"):
        raise RuntimeError("GPU measurements require torch 2.7.0 and transformers 4.51.3")
    if not env["cuda_available"] or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one authorized CUDA GPU with CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The fixed experiment requires native BF16 support")
    split = "test" if args.stage == "full" or (args.stage == "smoke" and args.batch_size > 60) else "testmini"
    samples, dataset_hash = load_samples(args.dataset_root / split)
    dataset_cache = {split: (samples, dataset_hash)}
    if len(samples) != config["splits"][split]:
        raise ValueError(f"Expected {config['splits'][split]} samples in {split}")
    if args.stage == "smoke":
        samples = smoke_samples(samples, args.batch_size)
    # Submission/reporting edits do not change the decoding implementation.
    execution_modules = ["run_cell.py", "engine.py", "core.py", "artifacts.py",
                         "tree_engine.py", "drafter_adapter.py", "medusa_adapter.py", "sam_adapter.py",
                         "eagle3_adapter.py", "msd_adapter.py", "lookahead_adapter.py", "recycling_adapter.py",
                         "target_forward.py", "runtime.py", "numerical_evidence.py"]
    source = {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
              for name in execution_modules if (Path(__file__).parent / name).exists()}
    comparable_env = {k: env[k] for k in ["python", "torch", "transformers", "cuda", "hardware", "cpu_threads"]}
    common = {"config": config, "environment": comparable_env, "model_revision": args.revision,
              "engine": "hf_qwen_ragged_cache_v2", "source": source, "attention": "sdpa",
              "prefill_logits_policy": "last_token_except_recycling",
              "backend_flags": env["backend_flags"], "parameter_dtypes": ["torch.bfloat16"]}
    config_id = digest(common)[:16]
    numerical_certificate = selected_numerical_certificate(args, config_id)
    batch_root = OUTPUT_ROOT / f"batch_{args.batch_size}" / config_id
    directory = batch_root / args.stage / args.method
    identity = {**common, "method": args.method, "batch_size": args.batch_size,
                "stage": args.stage, "dataset_sha256": dataset_hash,
                "drafter_checkpoint": ({k: drafter[k] for k in ["repo_id", "revision"]} if drafter else None)}
    groups = [samples[i:i + args.batch_size] for i in range(0, len(samples), args.batch_size)]
    store = RunStore(directory, identity, [[s["id"] for s in group] for group in groups])
    print(f"CELL_DIRECTORY={directory}", flush=True)
    prior_status = directory / "status.json"
    try:
        def prerequisite(stage, batch_size):
            if stage != "smoke":
                prerequisite("smoke", batch_size)
            needed_split = "test" if stage == "smoke" and batch_size > 60 else "testmini"
            if needed_split not in dataset_cache:
                dataset_cache[needed_split] = load_samples(args.dataset_root / needed_split)
            needed_samples, needed_hash = dataset_cache[needed_split]
            if len(needed_samples) != config["splits"][needed_split]:
                raise ValueError(f"Invalid prerequisite dataset size: {needed_split}")
            if stage == "smoke":
                needed_samples = smoke_samples(needed_samples, batch_size)
            needed_cohorts = [[s["id"] for s in needed_samples[i:i + batch_size]]
                              for i in range(0, len(needed_samples), batch_size)]
            needed_identity = {**common, "method": args.method, "batch_size": batch_size,
                               "stage": stage, "dataset_sha256": needed_hash,
                               "drafter_checkpoint": identity["drafter_checkpoint"]}
            require_complete(OUTPUT_ROOT / f"batch_{batch_size}" / config_id / stage / args.method,
                             needed_identity, needed_cohorts)
        if args.stage != "smoke":
            prerequisite("smoke", args.batch_size)
        if args.stage == "full":
            pilot_size = min(args.batch_size, 2)
            prerequisite("testmini", pilot_size)
        if prior_status.exists() and json.loads(prior_status.read_text())["status"] == "completed":
            require_complete(directory, identity, store.cohorts)
            print(f"Already complete: {directory}", flush=True)
            return
        # Re-certify saved evidence before loading a model. Re-running serial
        # comparisons would change their timing fields and certificate digests.
        if resume_saved_smoke(store, config_id, numerical_certificate,
                              getattr(args, "evidence_root", None)):
            print(f"Validated saved smoke evidence: {directory}", flush=True)
            return
        other_pids = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True).strip()
        for line in other_pids.splitlines():
            fields = [p.strip() for p in line.split(",")]
            if len(fields) == 2 and fields[0] == env["selected_gpu_uuid"] and fields[1].isdigit() and int(fields[1]) != os.getpid():
                raise RuntimeError("Another compute process is on the selected GPU; isolate GPU before running")
        lock = Path(tempfile.gettempdir()) / ("vlmspec-" + env["selected_gpu_uuid"] + ".lock")
        with gpu_lock(lock):
            atomic_json(directory / "environment.json", {**env, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                                                        "slurm_node": os.environ.get("SLURMD_NODENAME")})
            store.status("running", pid=os.getpid(), hardware_config_id=config_id, updated_at=time.time())
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                config["target_model"], revision=args.revision, torch_dtype=torch.bfloat16,
                device_map={"": "cuda:0"}, attn_implementation="sdpa")
            actual_dtypes = sorted({str(parameter.dtype) for parameter in model.parameters()})
            if actual_dtypes != common["parameter_dtypes"]:
                raise RuntimeError(f"Loaded target parameter precision differs from identity: {actual_dtypes}")
            processor = AutoProcessor.from_pretrained(
                config["target_model"], revision=args.revision, use_fast=True,
                min_pixels=config["min_pixels"], max_pixels=config["max_pixels"])
            processor.tokenizer.padding_side = "left"
            stops = model.generation_config.eos_token_id
            stops = [stops] if isinstance(stops, int) else list(stops or [])
            if processor.tokenizer.eos_token_id is not None:
                stops.append(processor.tokenizer.eos_token_id)
            greedy_engine = BatchedTarget(model, processor.tokenizer.pad_token_id, stops, model.config.image_token_id)
            engine = greedy_engine
            if drafter is not None:
                from drafter_adapter import UpstreamDrafterAdapter
                from tree_engine import BatchedTreeTarget
                if args.method == "medusa":
                    from medusa_adapter import MedusaDrafterAdapter
                    adapter = MedusaDrafterAdapter(model, drafter["snapshot_path"], args.upstream_root)
                elif args.method == "eagle3":
                    from eagle3_adapter import Eagle3DrafterAdapter
                    adapter = Eagle3DrafterAdapter(model, drafter["snapshot_path"], args.upstream_root,
                                                   image_token_id=model.config.image_token_id,
                                                   pad_id=processor.tokenizer.pad_token_id)
                elif args.method == "msd":
                    from msd_adapter import MSDDrafterAdapter
                    adapter = MSDDrafterAdapter(model, drafter["snapshot_path"], args.upstream_root)
                else:
                    adapter = UpstreamDrafterAdapter(args.method, model, drafter["snapshot_path"], args.upstream_root)
                atomic_json(directory / "drafter.json", {**adapter.metadata, "revision": drafter["revision"]})
                engine = BatchedTreeTarget(model, processor.tokenizer.pad_token_id,
                                           stops, model.config.image_token_id, adapter)
            elif args.method == "sam":
                from sam_adapter import UpstreamSamAdapter
                adapter = UpstreamSamAdapter(args.upstream_root, next(model.parameters()).device)
                engine = BatchedTarget(model, processor.tokenizer.pad_token_id,
                                       stops, model.config.image_token_id, adapter=adapter)
                atomic_json(directory / "drafter.json", adapter.metadata)
            elif args.method == "lookahead":
                from lookahead_adapter import LookaheadAdapter
                from tree_engine import BatchedTreeTarget
                adapter = LookaheadAdapter(args.upstream_root)
                engine = BatchedTreeTarget(model, processor.tokenizer.pad_token_id,
                                           stops, model.config.image_token_id, adapter)
                atomic_json(directory / "drafter.json", adapter.metadata)
            elif args.method == "recycling":
                from recycling_adapter import UpstreamRecyclingAdapter
                adapter = UpstreamRecyclingAdapter(args.upstream_root, model.config.vocab_size,
                                                   model.config.image_token_id)
                engine = BatchedTarget(model, processor.tokenizer.pad_token_id,
                                       stops, model.config.image_token_id, adapter=adapter)
                atomic_json(directory / "drafter.json", adapter.metadata)
            for _ in range(3):
                run_cohort(engine, processor, groups[0], {**config, "max_new_tokens": 16}, args.method)
            completed = store.completed()
            for index, group in enumerate(groups):
                if index in completed:
                    continue
                record = run_cohort(engine, processor, group, config, args.method, args.stage == "smoke")
                record["identity_hash"] = digest(identity)
                store.save(index, record)
                completed[index] = record
                store.status("running", completed_cohorts=len(completed), total_cohorts=len(groups),
                             hardware_config_id=config_id, updated_at=time.time())
                print(f"{args.method} B={args.batch_size} {args.stage}: cohort {index + 1}/{len(groups)}", flush=True)
            records = [completed[i] for i in range(len(groups))]
            if args.stage == "smoke":
                serial = [run_cohort(engine, processor, [s], config, args.method) for s in samples]
                greedy_serial = ([run_cohort(greedy_engine, processor, [s], config, "greedy") for s in samples]
                                 if args.method != "greedy" else serial)
                preserve_original_validation(store, smoke_validation(identity, records, serial, greedy_serial))
                finish_smoke_validation(store, numerical_certificate,
                                         getattr(args, "evidence_root", None))
            finish_cell(store, config_id)
    except Exception as error:
        category = "observed_oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "validation_or_environment"
        memory = subprocess.run(["nvidia-smi", "-i", env["selected_gpu_uuid"],
                                 "--query-gpu=name,memory.total,memory.free,memory.used",
                                 "--format=csv,noheader"], capture_output=True, text=True)
        failed_engine = locals().get("engine")
        store.status("failed", error=str(error), category=category, memory_evidence=memory.stdout,
                     last_operation=getattr(failed_engine, "last_operation", {"phase": "model_load_or_setup"}),
                     hardware_config_id=config_id, updated_at=time.time())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="MMSpec dataset/MMSpec directory")
    parser.add_argument("--revision", required=True, help="Resolved HF model checkpoint commit")
    parser.add_argument("--method", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--stage", choices=["smoke", "testmini", "full"], required=True)
    parser.add_argument("--checkpoint-manifest", type=Path, help="Resolved local checkpoint manifest")
    parser.add_argument("--upstream-root", type=Path, help="Clean checkout of pinned MMSpec source")
    parser.add_argument("--numerical-certificate", type=Path, default=os.environ.get("VLM_NUMERICAL_CERTIFICATE"),
                        help="Existing content-bound numerical certificate; never generated by this runner")
    parser.add_argument("--numerical-certificate-dir", type=Path, default=os.environ.get("VLM_NUMERICAL_CERTIFICATE_DIR"),
                        help="Look up CONFIG_ID/batch_B/METHOD.json unless an explicit certificate is supplied")
    parser.add_argument("--evidence-root", type=Path, default=os.environ.get("VLM_EVIDENCE_ROOT"),
                        help="Root containing all immutable reports referenced by the numerical certificate")
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
