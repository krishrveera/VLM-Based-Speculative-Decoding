"""Read-only, content-bound numerical validation at explicitly witnessed batches.

Certificate schema 1 (``fp32_full_smoke_v1``) contains method, batch_sizes,
production_identity_sha256, original_validation_sha256, production_plan and
production_records references, fp32_smoke, two bf16_oracles and two matching
fp32_oracles references. Recycling and Lookahead additionally require a
bf16_method_smoke reference and observer_verifier_sha256. Both method precisions
must include complete content-bound observer sidecars and event journals. The
BF16 observed outputs and method decisions must match the original production
and singleton evidence exactly; observer timings never become performance data.
References are {path: <relative to report_root>, sha256: <file-byte digest>}.
For B32, and B16 Recycling, fp32_offload_calibration may explicitly bind a decoder-
weight residency reference for its actually calibrated method group. Its quarantine status,
full raw checks, and independent calibration/lifecycle replay remain mandatory;
the measured BF16 production path is not offloaded or rewritten by this gate.
Nested diagnostic references are relative to their report directory. All paths
must resolve inside report_root. This is integrity/provenance checking, not a
digital signature or a claim that arbitrary JSON cannot be fabricated.

No statuses, reports, token differences, or runtime settings are modified. A
certificate authorizes only its exact production identity/validation payload.
It does not establish bitwise equivalence or certify unseen batch sizes.
"""
import hashlib
import json
import math
from pathlib import Path
import re


POLICY = "fp32_full_smoke_v1"
UPSTREAM = "290486861eabd746075ca776adb66175636c1fc0"
ALLOWED_BATCHES = {1, 2, 4, 8, 16, 32, 64}
SHORT_FINAL_BATCH_POLICY = "remaining_requests_together_no_splitting_or_replacement"
COMMON = {"run_cell.py", "core.py", "artifacts.py", "target_forward.py", "engine.py", "runtime.py"}
METHOD_DEPENDENCIES = {
    "greedy": set(), "pld": set(), "sam": {"sam_adapter.py"},
    "vispec": {"tree_engine.py", "drafter_adapter.py"},
    "eagle": {"tree_engine.py", "drafter_adapter.py"},
    "eagle2": {"tree_engine.py", "drafter_adapter.py"},
    "eagle3": {"tree_engine.py", "drafter_adapter.py", "eagle3_adapter.py"},
    "medusa": {"tree_engine.py", "drafter_adapter.py", "medusa_adapter.py"},
    "msd": {"tree_engine.py", "drafter_adapter.py", "msd_adapter.py"},
    "lookahead": {"tree_engine.py", "lookahead_adapter.py"},
    "recycling": {"recycling_adapter.py"},
}
SUPPORTED = set(METHOD_DEPENDENCIES)
LEARNED = {"vispec", "eagle", "eagle2", "eagle3", "medusa", "msd"}
INHERITED_GUARDS = {"pld": "upstream_pld_repetition_guard", "sam": "upstream_sam_repetition_guard",
                    "recycling": "upstream_recycling_repetition_guard"}
AUDITED_METHODS = {"recycling", "lookahead"}
BLOCKED_METHODS = {}
OFFLOAD_REPORT_FIELDS = {"reference_memory_policy", "reference_sources", "offload_checks", "calibration_proof",
                         "short_calibration", "external_validation_required", "certificate_eligible",
                         "calibration_group", "reference_calibration_group", "reference_producer_sources"}
LEGACY_FIELDS = (
    "token_differences", "same_path_method_vs_greedy_differences",
    "unexplained_method_vs_greedy_differences", "shared_decode_forward",
    "shared_speculative_forward", "distinct_images", "unequal_prompt_lengths",
    "different_acceptance_lengths_in_shared_forward", "early_request_retirement_observed",
    "prefill_projection_checks", "prefill_projection_checks_passed", "serial_records",
    "greedy_serial_records", "passed",
)
ORACLE_PAIRS = {frozenset(("mmspec_401", "mmspec_236")),
                frozenset(("mmspec_459", "mmspec_565"))}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def legacy_validation(validation):
    """Exclude later certificate fields to avoid self-referential digests."""
    _require(all(key in validation for key in LEGACY_FIELDS), "Incomplete original validation payload")
    return {key: validation[key] for key in LEGACY_FIELDS}


def execution_dependencies(method):
    _require(method not in BLOCKED_METHODS, BLOCKED_METHODS.get(method, ""))
    _require(method in SUPPORTED, f"Numerical exception unsupported for {method}")
    return COMMON | METHOD_DEPENDENCIES[method]


def _parse_json(value):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(value, object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON {value}")))


def _json(path):
    return _parse_json(path.read_text(encoding="utf-8"))


def _path(path, root, base=None):
    candidate = Path(path)
    _require(not candidate.is_absolute() and ".." not in candidate.parts, "Evidence path must be relative and confined")
    resolved = ((base or root) / candidate).resolve()
    _require(resolved.is_relative_to(root) and resolved.is_file(), "Evidence file missing or outside report root")
    return resolved


def _load(reference, root, base=None):
    _require(isinstance(reference, dict) and re.fullmatch(r"[a-f0-9]{64}", reference.get("sha256", "")),
             "Evidence reference lacks SHA256")
    path = _path(reference["path"], root, base)
    _require(hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"], f"Evidence hash mismatch: {path.name}")
    return _json(path), path


def _reference(path, root):
    path = Path(path).resolve()
    _require(path.is_relative_to(root) and path.is_file(), "Evidence file missing or outside report root")
    return {"path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _observer_verifier_source(method):
    path = Path(__file__).with_name(f"{method}_evidence.py")
    # Pure validation code has no performance effect. Bind its portable source
    # separately from production execution modules; normalize checkout EOLs.
    return {path.name: hashlib.sha256(path.read_text(encoding="utf-8").replace("\r\n", "\n").encode()).hexdigest()}


def _source_eol_hashes(path):
    """Bind exact reviewed bytes and their LF/CRLF checkout representations."""
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return {hashlib.sha256(value).hexdigest() for value in (raw, lf, lf.replace(b"\n", b"\r\n"))}


# Reviewed Recycling observer implementations with the same event schema and
# finite-value predicate. The second bounds each isfinite temporary to 1 Mi
# elements; neither changes model arithmetic, logits, or adapter state. Keep
# these exact content hashes independent of whatever file is in this checkout.
REVIEWED_RECYCLING_OBSERVER_HASHES = frozenset({
    # Original source-r15 observer, LF and CRLF respectively.
    "d51b3919ab784f88b491c7147b6bcad704abcc2020519d9f00a6b4b337c96604",
    "d8fb5167ed1fefa3e9e9e7c1ff7db7a9c022c742d0dff8016dfdf3c7b9406216",
    # Reviewed bounded finite-value scan, LF and CRLF respectively.
    "69faa624a5419ce261b3004e6d64d0a03a77295643204d9563e35d6cfedfc412",
    "0cbb77903af6fe18babe38919e9254e9d793ada11f5cc843b44c896e78e8bf67",
})


def _audit_cohort(reference, record, report, report_path, root, identity, planned, method, index, cohort, turns):
    _require(record.get("diagnostic_audit") == reference.get("diagnostic_audit") and reference.get("diagnostic_audit"),
             "Mandatory observer sidecar missing or mismatched in raw cohort/reference")
    bound = reference["diagnostic_audit"]
    audit, audit_path = _load(bound, root, report_path.parent)
    _require(type(bound.get("bytes")) is int and bound["bytes"] == audit_path.stat().st_size,
             "Observer sidecar byte count mismatch")
    label = "serial" if planned["batch_size"] == 1 else "batch"
    expected = {"schema_version": 1, "status": "completed", "diagnostic_only": True,
                "method": method, "run_label": label, "cohort_index": index, "request_ids": cohort,
                "scope": f"{method}:{label}:cohort_{index:04d}", "identity_hash": _digest(planned),
                "max_new_tokens": 1024, "stop_ids": report["stop_ids"],
                "expected_turns_by_question": {key: turns[key] for key in cohort}}
    _require(all(audit.get(key) == value for key, value in expected.items()), "Observer sidecar scope/identity/status mismatch")
    audit_module, adapter_module = f"{method}_audit.py", f"{method}_adapter.py"
    source_key = "audit_source_sha256" if method == "recycling" else "source_sha256"
    producer_hash = report.get("source_sha256", {}).get(audit_module)
    _require(isinstance(producer_hash, str) and re.fullmatch(r"[a-f0-9]{64}", producer_hash)
             and audit.get(source_key) == producer_hash, "Observer producer source hash mismatch")
    producer = Path(__file__).with_name(audit_module)
    reviewed_hashes = (REVIEWED_RECYCLING_OBSERVER_HASHES if method == "recycling"
                       else _source_eol_hashes(producer))
    _require(producer_hash in reviewed_hashes,
             "Observer producer differs from the reviewed source")
    if method == "recycling":
        _require(audit.get("adapter_source_sha256") == identity["source"][adapter_module], "Observed adapter source mismatch")
    else:
        _require(audit.get("observer_status") == "completed" and audit.get("passed") is True
                 and audit.get("algorithm_changed") is False, "Lookahead observer retained a failure or algorithm change")
    _require(audit.get("adapter_metadata") == report["methods"][method].get("adapter"), "Observer adapter metadata mismatch")
    metadata = audit["adapter_metadata"]
    _require(metadata.get("method") == method and metadata.get("upstream_commit") == UPSTREAM,
             "Observed method/upstream metadata mismatch")
    journal_ref = audit["events_journal"]
    journal_path = _path(journal_ref["path"], root, report_path.parent)
    raw = journal_path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == journal_ref.get("sha256") and len(raw) == journal_ref.get("bytes"),
             "Observer event journal hash/size mismatch")
    events = [_parse_json(line) for line in raw.decode("utf-8").splitlines()]
    _require(events == audit.get("events") and len(events) == audit.get("event_count")
             and all(event.get("scope") == expected["scope"] for event in events), "Observer event journal differs from scoped audit")
    precision = f"torch.{report['dtype']}"
    if method == "recycling":
        captured = [event["logits_dtype"] for event in events if "logits_dtype" in event]
        parameters = audit["parameters"]
        _require(parameters.get("matrix_top_k") == metadata.get("matrix_top_k") == 8
                 and parameters.get("draft_len") == metadata.get("draft_len") == 10,
                 "Recycling observer parameters differ from the pinned run configuration")
    else:
        _require(metadata.get("decoding_length") == 64 and metadata.get("branch_length") == 12,
                 "Lookahead observer parameters differ from the pinned run configuration")
        captured = [item["dtype"] for event in events for key in ("expected_cache_layers", "observed_cache_layers")
                    for pair in (event.get(key) or []) for item in pair]
    _require(captured and all(value == precision for value in captured), "Observer tensor precision differs from its report")
    if method == "recycling":
        from recycling_evidence import verify_recycling_audit
        result = verify_recycling_audit(audit, record)
    else:
        from lookahead_evidence import verify_lookahead_audit
        result = verify_lookahead_audit(audit, record)
    _require(result.get("passed") is True, f"{method} observer replay failed: {result.get('reasons', result.get('error'))}")
    return result


def _pin(value):
    _require(isinstance(value, dict) and isinstance(value.get("repo_id"), str)
             and re.fullmatch(r"[a-f0-9]{40}", value.get("revision", "")), "Invalid pinned checkpoint")
    return {key: value[key] for key in ("repo_id", "revision")}


def _processor(identity):
    config = identity["config"]
    return {"padding_side": "left", "use_fast": True,
            "min_pixels": config["min_pixels"], "max_pixels": config["max_pixels"]}


def _provenance(report, identity, method, dtype):
    _require(report.get("status") == "completed" and report.get("diagnostic_only") is True,
             "Independent diagnostic is not completed")
    _require(report.get("dtype") == dtype, "Diagnostic dtype mismatch")
    actual = report.get("target_parameter_dtypes", report.get("actual_parameter_dtypes"))
    _require(actual == [f"torch.{dtype}"], "Actual target parameter dtype missing or mismatched")
    target = {"repo_id": identity["config"]["target_model"], "revision": identity["model_revision"]}
    _require(_pin(report["target"]) == _pin(target), "Target checkpoint mismatch")
    _require(report.get("config") == identity["config"], "Diagnostic experiment/processor config mismatch")
    _require(report.get("processor_config") == _processor(identity), "Processor settings mismatch")
    _require(report.get("dataset_sha256") == identity["dataset_sha256"], "Dataset fingerprint mismatch")
    if identity["batch_size"] > 2:
        expected_split = "test" if identity["batch_size"] == 64 else "testmini"
        _require(report.get("split") == expected_split, "Diagnostic split differs from requested production smoke")
    _require(report.get("attention_implementation") == identity["attention"] == "sdpa",
             "Attention implementation mismatch")
    _require(report.get("repetition_penalty") == 1.0 and identity["config"]["temperature"] == 0,
             "Decoding settings mismatch")
    for key in ("python", "torch", "transformers", "cuda", "hardware", "cpu_threads"):
        _require(report.get("environment", {}).get(key) == identity["environment"].get(key)
                 and key in identity["environment"], f"Runtime/hardware mismatch: {key}")
    _require(identity["config"]["upstream_commit"] == UPSTREAM, "Production upstream revision mismatch")
    if method != "greedy":
        _require(report.get("upstream", {}).get("commit") == UPSTREAM
                 and report["upstream"].get("method_source_clean") is True, "Upstream source not pinned and clean")
    for name in execution_dependencies(method):
        expected = identity["source"].get(name)
        _require(isinstance(expected, str) and re.fullmatch(r"[a-f0-9]{64}", expected)
                 and report.get("source_sha256", {}).get(name) == expected, f"Execution source mismatch: {name}")
    effective = report.get("backend_flags", {}).get("effective", {})
    production = identity["backend_flags"]
    _require(set(effective) == set(production), "Backend flags missing or unmatched")
    for key, value in production.items():
        expected = False if dtype == "float32" and key in {"cuda_matmul.allow_tf32", "cudnn.allow_tf32"} else value
        _require(effective[key] == expected, f"Backend flag mismatch: {key}")
    if dtype == "float32":
        _require(effective.get("cuda_matmul.allow_tf32") is False and effective.get("cudnn.allow_tf32") is False,
                 "FP32 witness must disable both TF32 settings")


def _guard_event(method, turn):
    """Independently replay the pinned PLD/SAM terminal operation from raw IDs."""
    if method not in INHERITED_GUARDS or turn.get("finish_reason") != INHERITED_GUARDS[method]:
        return None
    tokens = turn["token_ids"]
    if method == "recycling":
        guard = turn.get("repetition_guard") or {}
        width = next((n for n in range(1, min(64, len(tokens) // 5) + 1)
                      if tokens[-n * 5:] == tokens[-n:] * 5), 0) if len(tokens) >= 50 else 0
        expected = {"generated_token_ids": tokens, "ngram_min": 1, "ngram_max": 64,
                    "min_repeats": 5, "min_generated_tokens": 50}
        return ({"kind": "recycling_repetition_stop", "ngram_width": width, "repeat_times": 5}
                if width and all(guard.get(key) == value for key, value in expected.items()) else None)
    if method == "pld":
        if len(tokens) < 64:
            return None
        width = next((n for n in range(1, min(32, len(tokens) // 12) + 1)
                      if tokens[-n * 12:] == tokens[-n:] * 12), 0)
        return {"kind": "pld_repetition_stop", "ngram_width": width, "repeat_times": 12} if width else None
    trim = turn.get("repetition_trim")
    if not isinstance(trim, dict):
        return None
    before, width = trim.get("before_trim_token_ids"), trim.get("trim_tail_tokens")
    if (not isinstance(before, list) or not before or any(type(token) is not int or token < 0 for token in before)
            or type(width) is not int or width < 1):
        return None
    shortest = next((n for n in range(2, min(32, len(before) // 3) + 1)
                     if before[-3 * n:] == before[-n:] * 3), 0)
    removed = trim.get("trimmed_accepted_by_round")
    if (width != shortest or trim.get("repeat_times") != 3 or tokens != before[:-width]
            or trim.get("trimmed_token_ids") != before[-width:]
            or type(trim.get("round_index")) is not int or trim["round_index"] < 0
            or not isinstance(removed, dict)
            or any(not str(index).isdigit() or int(index) > trim["round_index"]
                   or type(count) is not int or count < 0 for index, count in removed.items())
            or sum(removed.values()) > width):
        return None
    return {"kind": "sam_repetition_trim", "ngram_width": width, "repeat_times": 3,
            "before_trim_tokens": len(before), "removed_accepted_tokens": sum(removed.values())}


def _recycling_prefix_escape(turn, reference):
    """Locate the first greedy-prefix escape; full score replay is required separately."""
    emitted, greedy = turn["token_ids"], reference["token_ids"]
    for event in turn.get("cycle_escapes", []):
        index, prefix = event.get("output_token_index"), event.get("generated_prefix_before_escape")
        original, replacement = event.get("original_token"), event.get("replacement_token")
        if (type(index) is not int or not isinstance(prefix, list) or index != len(prefix)
                or not 0 <= index < min(len(emitted), len(greedy))):
            continue
        cyclic = any((prefix[-50:] + [original])[-2 * n:] == (prefix[-50:] + [original])[-n:] * 2
                     for n in range(2, min(20, (len(prefix[-50:]) + 1) // 2) + 1))
        if (prefix == emitted[:index] == greedy[:index] and original == greedy[index]
                and replacement == emitted[index] and replacement != original
                and event.get("substituted_token_ids") == [replacement]
                and original in event.get("suppressed_token_ids", []) and cyclic):
            return {"kind": "recycling_cycle_escape", "output_token_index": index,
                    "original_token": original, "replacement_token": replacement,
                    "round_index": event.get("round_index")}
    return None


def _inherited_differences(method, actual, greedy, differences):
    """Explain only independently replayed guard prefixes and their later history."""
    if method not in INHERITED_GUARDS:
        return differences, []
    refs = {row["question_id"]: row for record in greedy for row in record["questions"]}
    changed = {(row["question_id"], row["turn"]) for row in differences}
    explained, evidence = set(), []
    for record in actual:
        for row in record["questions"]:
            key, origin = row["question_id"], None
            for index, (turn, reference) in enumerate(zip(row["turns"], refs[key]["turns"])):
                if origin is not None:
                    if (key, index) in changed:
                        explained.add((key, index))
                        evidence.append({"question_id": key, "turn": index, "kind": "changed_conversation_history",
                                         "originating_guard_turn": origin})
                    continue
                event = _guard_event(method, turn)
                escape = _recycling_prefix_escape(turn, reference) if method == "recycling" else None
                prefix = (turn["repetition_trim"]["before_trim_token_ids"] if method == "sam" and event
                          else turn["token_ids"])
                if escape or event and prefix == reference["token_ids"][:len(prefix)]:
                    origin = index
                    if (key, index) in changed:
                        explained.add((key, index))
                        evidence.append({"question_id": key, "turn": index, **(escape or event)})
    return [row for row in differences if (row["question_id"], row["turn"]) not in explained], evidence


def _records(records, cohorts, turns, maximum, identity_hash=None, method="greedy"):
    _require(len(records) == len(cohorts), "Missing or extra cohort records")
    rows = []
    for record, cohort in zip(records, cohorts):
        _require([row["question_id"] for row in record["questions"]] == cohort, "Cohort question order mismatch")
        if identity_hash:
            _require(record.get("identity_hash") == identity_hash, "Raw record identity mismatch")
        _require(isinstance(record.get("elapsed_s"), (int, float)) and math.isfinite(record["elapsed_s"])
                 and record["elapsed_s"] > 0, "Invalid recorded workload duration")
        for row in record["questions"]:
            key = row["question_id"]
            _require(row.get("expected_turns") == turns[key] and len(row["turns"]) == turns[key], "Incomplete turn accounting")
            for index, turn in enumerate(row["turns"]):
                _require(type(turn.get("turn_index")) is int and turn["turn_index"] == index
                         and turn.get("request_id") == key, "Turn identity/order mismatch")
                tokens = turn["token_ids"]
                _require(isinstance(tokens, list) and 0 < len(tokens) <= maximum
                         and all(type(token) is int and token >= 0 for token in tokens)
                         and turn.get("new_tokens") == len(tokens), "Invalid token accounting")
                _require(turn.get("finish_reason") in {"eos", "length"} or _guard_event(method, turn) is not None,
                         "Unexplained or unreplayable inherited finish reason")
                _require(turn["finish_reason"] != "length" or len(tokens) == maximum, "Truncated output before configured limit")
            rows.append(row)
    _require(len(rows) == len(turns) and {row["question_id"] for row in rows} == set(turns), "Question accounting mismatch")
    return rows


def _differences(left, right):
    a = {row["question_id"]: row for record in left for row in record["questions"]}
    b = {row["question_id"]: row for record in right for row in record["questions"]}
    _require(a.keys() == b.keys(), "Comparison question sets differ")
    result = []
    for key in a:
        _require(len(a[key]["turns"]) == len(b[key]["turns"]), "Comparison turn counts differ")
        for index, (x, y) in enumerate(zip(a[key]["turns"], b[key]["turns"])):
            left_ids, right_ids = x["token_ids"], y["token_ids"]
            if left_ids != right_ids or x["finish_reason"] != y["finish_reason"]:
                first = next((i for i, (u, v) in enumerate(zip(left_ids, right_ids)) if u != v), min(len(left_ids), len(right_ids)))
                result.append({"question_id": key, "turn": index, "first_difference_token": first,
                               "batch_length": len(left_ids), "serial_length": len(right_ids),
                               "batch_window": left_ids[max(0, first - 3):first + 4],
                               "serial_window": right_ids[max(0, first - 3):first + 4]})
    return result


def _terminal_rows(rows, stop_ids, maximum, method="greedy"):
    _require(isinstance(stop_ids, list) and stop_ids and len(stop_ids) == len(set(stop_ids))
             and all(type(token) is int and token >= 0 for token in stop_ids), "Missing or invalid EOS IDs")
    for row in rows:
        tokens = row["token_ids"]
        _require(tokens and len(tokens) <= maximum and not any(token in stop_ids for token in tokens[:-1]),
                 "Output continued after EOS or exceeded its cap")
        event = _guard_event(method, row)
        if event:
            before = row["repetition_trim"]["before_trim_token_ids"] if method == "sam" else tokens
            _require(len(before) <= maximum and not any(token in stop_ids for token in before),
                     "Inherited guard crossed EOS or the output cap")
            _require(method == "sam" or len(tokens) < maximum, "Repetition stop cannot override the output cap")
            continue
        _require((row["finish_reason"] == "eos" and tokens[-1] in stop_ids)
                 or (row["finish_reason"] == "length" and len(tokens) == maximum and tokens[-1] not in stop_ids),
                 "Terminal accounting disagrees with output tokens")


def _normal_structure(validation, method, batch_size):
    checks = validation.get("prefill_projection_checks", [])
    if method == "recycling":
        _require(not checks and validation.get("prefill_projection_checks_passed") is None,
                 "Recycling must preserve full prompt logits; last-token projection audit is inappropriate")
    elif batch_size <= 2:
        _require(validation.get("prefill_projection_checks_passed") is True, "Projection structural gate failed")
        _require(checks, "Missing projection evidence")
    # Large-B prefill intentionally avoids materializing the full vocabulary head
    # solely for auditing. Validate every available <=2-row audit; independent
    # FP32 singleton runs below still require complete projection checks.
    _require(all(c.get("checked") is True and c.get("passed") is True for c in checks), "Projection structural gate failed")
    if batch_size >= 2:
        required = ["shared_decode_forward", "distinct_images", "unequal_prompt_lengths", "early_request_retirement_observed"]
        if method != "greedy":
            required += ["shared_speculative_forward", "different_acceptance_lengths_in_shared_forward"]
        _require(all(validation.get(key) is True for key in required), "Normal structural gate failed")


def _requested_batch_proof(records, method, requested, *, required=False):
    calls = [call for record in records for call in record["trace"]]
    decode = [call for call in calls if call["phase"] in {"decode", "verify"}]
    def real_forward(call):
        ids, shape = call["request_ids"], call.get("input_shape")
        return (len(ids) == requested and len(set(ids)) == requested
                and call.get("active_sequence_count") == requested
                and isinstance(shape, list) and len(shape) == 2 and shape[0] == requested
                and type(shape[1]) is int and shape[1] > 0)
    full = [call for call in decode if real_forward(call)]
    speculative = [call for call in full if any(row.get("proposed") for row in call["requests"])]
    result = {"requested_batch_size": requested,
              "observed_max_active_sequences": max((len(call["request_ids"]) for call in calls), default=0),
              "observed_max_decode_active_sequences": max((len(call["request_ids"]) for call in decode), default=0),
              "requested_batch_decode_or_verify_observed": bool(full),
              "requested_batch_speculative_verification_observed": bool(speculative),
              "requested_batch_coverage_passed": bool(full) and (method == "greedy" or bool(speculative))}
    if required:
        _require(result["requested_batch_coverage_passed"],
                 "No actual requested-size target decode/speculative verification; smaller forwards do not cover this batch")
    return result


def _observed_structure(records, method, batch_size):
    trace = [entry for record in records for entry in record["trace"]]
    image_hashes = {row["question_id"]: row["image_sha256"] for record in records for row in record["questions"]}
    shared, speculative, retirement = [], [], False
    for record in records:
        row_ids = {row["question_id"] for row in record["questions"]}
        counts, live, prefills = {}, {}, set()
        expected_by_turn = {turn: [row["question_id"] for row in record["questions"] if turn < row["expected_turns"]]
                            for turn in range(max(row["expected_turns"] for row in record["questions"]))}
        for entry in record["trace"]:
            ids = entry["request_ids"]
            _require(ids and len(ids) == len(set(ids)) and set(ids) <= row_ids, "Trace request ownership mismatch")
            count, turn = len(ids), entry["turn_index"]
            if batch_size > 2:
                _require(type(turn) is int and turn in expected_by_turn and entry["phase"] in {"prefill", "decode", "verify"},
                         "Trace phase/turn is outside its recorded workload")
                shape = entry.get("input_shape")
                _require(entry.get("active_sequence_count") == count and isinstance(shape, list) and len(shape) == 2
                         and shape[0] == count and type(shape[1]) is int and shape[1] > 0,
                         "Trace active batch does not match target tensor")
                if entry["phase"] == "prefill":
                    _require(turn not in prefills and ids == expected_by_turn[turn],
                             "Prefill omitted, split, reordered, or duplicated requests")
                    prefills.add(turn)
                else:
                    _require(turn in live and ids == [key for key in live[turn] if key in ids],
                             "Decode request was reordered, resurrected, or lacked prefill")
                live[turn] = ids
            retirement |= count < counts.get(turn, count)
            counts[turn] = max(count, counts.get(turn, count))
            if entry["phase"] != "prefill":
                _require(entry.get("active_sequence_count") == count and entry["input_shape"][0] == count,
                         "Trace active batch does not match target tensor")
                _require([r["request_id"] for r in entry["requests"]] == ids, "Trace detail request order mismatch")
                if count > 1:
                    shared.append(entry)
                    if any(row["proposed"] for row in entry["requests"]):
                        speculative.append(entry)
        if batch_size > 2:
            _require(prefills == set(expected_by_turn), "Trace is missing a conversation-turn prefill")
    checks = [entry["projection_check"] for entry in trace if entry["phase"] == "prefill" and entry.get("projection_check") is not None]
    flags = {"shared_decode_forward": bool(shared), "shared_speculative_forward": bool(speculative),
             "distinct_images": any(len({image_hashes[key] for key in entry["request_ids"]}) > 1 for entry in shared),
             "unequal_prompt_lengths": any(entry["phase"] == "prefill" and len(set(entry["prompt_lengths"])) > 1 for entry in trace),
             "different_acceptance_lengths_in_shared_forward": any(len({row["accepted"] for row in entry["requests"]}) > 1 for entry in speculative),
             "early_request_retirement_observed": retirement, "prefill_projection_checks": checks,
             "prefill_projection_checks_passed": (bool(checks) and all(c.get("checked") is True and c.get("passed") is True for c in checks))
             if checks or batch_size <= 2 and method != "recycling" else None}
    _normal_structure(flags, method, batch_size)
    if batch_size > 2:
        _requested_batch_proof(records, method, batch_size, required=True)
    return flags


def _diagnostic_run(run, report, report_path, root, expected_cohorts, turns, identity, method, checkpoint):
    _require(run.get("status") == "completed", "Diagnostic run incomplete")
    for prefix in ("expected", "completed"):
        _require(run.get(f"{prefix}_questions") == len(turns) and run.get(f"{prefix}_turns") == sum(turns.values()),
                 "Diagnostic run lacks complete requested-workload question/turn coverage")
    requested = max(map(len, expected_cohorts))
    if identity["batch_size"] > 2:
        _require(run.get("requested_batch_size") == requested and run.get("max_new_tokens") == 1024
                 and run.get("short_final_batch_policy") == SHORT_FINAL_BATCH_POLICY,
                 "Diagnostic run batch/cap/short-final policy mismatch")
    plan, _ = _load(run["plan"], root, report_path.parent)
    _require(plan.get("cohorts") == expected_cohorts, "Diagnostic cohort plan mismatch")
    planned = plan["identity"]
    expected = {"diagnostic_only": True, "diagnostic_mode": "smoke_cohorts", "method": method,
                "batch_size": max(map(len, expected_cohorts)), "config": identity["config"], "dtype": report["dtype"],
                "target": {"repo_id": identity["config"]["target_model"], "revision": identity["model_revision"]},
                "drafter_checkpoint": checkpoint, "upstream_commit": UPSTREAM,
                "dataset_sha256": identity["dataset_sha256"], "processor_config": _processor(identity),
                "expected_turns_by_question": turns}
    for key, value in expected.items():
        _require(planned.get(key) == value, f"Diagnostic planned identity mismatch: {key}")
    if method in AUDITED_METHODS:
        _require(planned.get("diagnostic_observers") == [method] and run.get("diagnostic_observers") == [method]
                 and method in report.get("diagnostic_observers", []), "Mandatory observer is not declared in diagnostic identity")
    for key, value in (("environment", report["environment"]), ("source_sha256", report["source_sha256"]),
                       ("backend_flags", report["backend_flags"]["effective"])):
        _require(planned.get(key) == value, f"Diagnostic plan/report provenance mismatch: {key}")
    references = run["records"]
    _require([ref.get("index") for ref in references] == list(range(len(expected_cohorts))), "Diagnostic record indices missing or duplicated")
    records = [_load(ref, root, report_path.parent)[0] for ref in references]
    _records(records, expected_cohorts, turns, 1024, _digest(planned), method)
    _terminal_rows([turn for record in records for row in record["questions"] for turn in row["turns"]],
                   report["stop_ids"], 1024, method)
    observer_results = []
    for index, (ref, record) in enumerate(zip(references, records)):
        _require(ref.get("question_ids") == [row["question_id"] for row in record["questions"]]
                 and ref.get("completed_questions") == len(record["questions"])
                 and ref.get("completed_turns") == sum(len(row["turns"]) for row in record["questions"]),
                 "Diagnostic record reference accounting mismatch")
        if method in AUDITED_METHODS:
            observer_results.append(_audit_cohort(ref, record, report, report_path, root, identity, planned, method, index,
                                                  expected_cohorts[index], turns))
    if method == "lookahead":
        _require(sum(item["details"]["observed_post_gather_checks"] for item in observer_results) > 0,
                 "Lookahead evidence has no observed continuing-request cache gather")
    _observed_structure(records, method, max(map(len, expected_cohorts)))
    if identity["batch_size"] > 2:
        observed = _requested_batch_proof(records, method, requested, required=requested > 2)
        _require(all(run.get("batching_proof", {}).get(key) == value for key, value in observed.items()),
                 "Reported batch occupancy disagrees with raw target forwards")
    return records


def _smoke_report_workload(report, identity, turns, reference_cohorts, precision="FP32"):
    _require(report.get("mode") == "smoke_cohorts" and report.get("max_new_tokens") == 1024,
             f"{precision} evidence must be full-length original smoke, not a short diagnostic")
    reference_batch = max(map(len, reference_cohorts))
    expected_work = {"batch_size": reference_batch, "cohorts": reference_cohorts, "expected_questions": len(turns),
                     "expected_turns": sum(turns.values()), "expected_turns_by_question": turns}
    if identity["batch_size"] > 2:
        expected_work.update(requested_batch_size=identity["batch_size"], max_new_tokens=1024,
                             split="test" if identity["batch_size"] == 64 else "testmini",
                             short_final_batch_policy=SHORT_FINAL_BATCH_POLICY)
        _require(report.get("requested_batch_size") == identity["batch_size"]
                 and report.get("diagnostic_token_cap") == 1024
                 and report.get("short_final_batch_policy") == SHORT_FINAL_BATCH_POLICY,
                 f"{precision} report does not cover the requested batch/cap/short-final policy")
    _require(all(report.get("smoke_workload", {}).get(key) == value for key, value in expected_work.items()),
             f"{precision} smoke workload differs")
    single = [[key] for cohort in reference_cohorts for key in cohort]
    _require(report.get("question_ids") == [key for cohort in reference_cohorts for key in cohort], f"{precision} question order mismatch")
    return single


def _fp32(report, path, root, identity, turns, reference_cohorts):
    method = identity["method"]
    _provenance(report, identity, method, "float32")
    single = _smoke_report_workload(report, identity, turns, reference_cohorts)
    greedy_b = _diagnostic_run(report["runs"]["greedy_batch"], report, path, root, reference_cohorts, turns, identity, "greedy", None)
    greedy_s = _diagnostic_run(report["runs"]["greedy_serial"], report, path, root, single, turns, identity, "greedy", None)
    _require(not _differences(greedy_b, greedy_s) and report.get("greedy_batch_vs_serial") == [], "FP32 greedy output differs")
    if method == "greedy":
        return
    item = report["methods"][method]
    _require(item.get("status") == "completed", "FP32 requested method incomplete")
    if method in LEARNED:
        checkpoint = _pin(identity["drafter_checkpoint"])
        _require(_pin(item["checkpoint"]) == checkpoint, "Drafter checkpoint mismatch")
        _require(item.get("drafter_parameter_dtypes") == ["torch.float32"], "FP32 drafter parameters have mixed/wrong dtype")
    else:
        checkpoint = None
        _require(identity["drafter_checkpoint"] is None and item.get("checkpoint") is None,
                 "Checkpoint-free method must not declare learned drafter weights")
        _require(item.get("drafter_parameter_dtypes") == [], "Checkpoint-free method must declare no drafter parameter dtypes")
    batched = _diagnostic_run(item["runs"]["batch"], report, path, root, reference_cohorts, turns, identity, method, checkpoint)
    serial = _diagnostic_run(item["runs"]["serial"], report, path, root, single, turns, identity, method, checkpoint)
    inherited = {}
    for name, left, right in (("batch_vs_own_serial", batched, serial), ("batch_vs_greedy_batch", batched, greedy_b),
                              ("own_serial_vs_greedy_serial", serial, greedy_s)):
        differences = _differences(left, right)
        _require(item["comparisons"].get(name) == differences, f"FP32 method equality/report mismatch: {name}")
        unexplained, events = (_inherited_differences(method, left, right, differences)
                               if name != "batch_vs_own_serial" else (differences, []))
        _require(not unexplained, f"FP32 method equality failed: {name}; no waiver for unproven algorithmic divergence")
        if method in INHERITED_GUARDS:
            inherited[name] = events
    return inherited if method in INHERITED_GUARDS else None


def _fp32_certificate_reference(report, path, root, identity, turns, cohorts, certificate):
    """An explicitly calibrated residency witness must still pass every FP32 check.

    Calibration is checked only here, never inside _fp32, because the independent
    calibration verifier itself uses _fp32 to replay its original resident pair.
    The persisted report stays quarantined; only this local view changes status.
    """
    marked = (bool(OFFLOAD_REPORT_FIELDS.intersection(report))
              or report.get("kind") == "decoder_offload_reference"
              or report.get("status") == "completed_external_validation_required")
    # Also detect partially stripped metadata. Plans are independently hashed;
    # their residency fields cannot silently become an ordinary resident witness.
    runs = [report["runs"][name] for name in ("greedy_batch", "greedy_serial")]
    if identity["method"] != "greedy":
        runs.extend(report["methods"][identity["method"]]["runs"][name] for name in ("batch", "serial"))
    for run in runs:
        plan, _ = _load(run["plan"], root, path.parent)
        marked = marked or any(key in plan["identity"] for key in (
            "reference_memory_policy", "reference_memory_phase", "reference_calibration_group", "reference_producer_sources"))
    reference = certificate.get("fp32_offload_calibration")
    _require(not (OFFLOAD_REPORT_FIELDS | {"reference_memory_phase"}).intersection(identity),
             "Reference offload must not alter the measured production residency identity")
    if not marked:
        _require(reference is None, "Offload calibration supplied for an ordinary resident FP32 report")
        return _fp32(report, path, root, identity, turns, cohorts), None
    _require((identity["batch_size"] == 32 and identity["method"] in SUPPORTED)
             or (identity["batch_size"] == 16 and identity["method"] == "recycling"),
             "Offloaded FP32 references are supported only for B32 methods or B16 Recycling with explicit calibration")
    _require(reference is not None, "Offloaded FP32 evidence requires an explicit calibrated-proof reference")
    # Resolve/rehash the explicit certificate reference before asking the pure
    # verifier to replay both its original calibration and this larger witness.
    _load(reference, root)
    from offload_evidence import verify_offload_reference
    checked = verify_offload_reference(report, path, root, identity, turns, cohorts, reference)
    _require(checked.get("passed") is True,
             "Offloaded FP32 reference failed independent replay: " + "; ".join(checked.get("reasons", [])))
    inherited = _fp32({**report, "status": "completed"}, path, root, identity, turns, cohorts)
    return inherited, {"calibration_reference": reference, "details": checked["details"],
                       "raw_report_status": report.get("status"),
                       "measured_production_residency_unchanged": True}


def _execution_signature(records):
    fields = ("request_id", "turn_index", "token_ids", "new_tokens", "finish_reason", "text",
              "accepted_draft_tokens", "verification_rounds", "acceptance_lengths", "proposed_lengths",
              "repetition_trim", "cycle_escapes", "repetition_guard", "raw_acceptance_lengths", "raw_accepted_draft_tokens")
    return [{"question_id": row["question_id"], "expected_turns": row["expected_turns"],
             "image_sha256": row.get("image_sha256"),
             "turns": [{key: turn.get(key) for key in fields} for turn in row["turns"]]}
            for record in records for row in record["questions"]]


def _bf16_method(report, path, root, identity, turns, reference_cohorts, production, original):
    """Bind observed BF16 state decisions to the actual measured-path outputs."""
    method = identity["method"]
    _provenance(report, identity, method, "bfloat16")
    single = _smoke_report_workload(report, identity, turns, reference_cohorts, "BF16")
    item = report["methods"][method]
    _require(item.get("status") == "completed" and item.get("checkpoint") is None
             and item.get("drafter_parameter_dtypes") == [] and identity["drafter_checkpoint"] is None,
             "BF16 observed method/checkpoint state incomplete or mismatched")
    greedy_b = _diagnostic_run(report["runs"]["greedy_batch"], report, path, root, reference_cohorts, turns, identity, "greedy", None)
    greedy_s = _diagnostic_run(report["runs"]["greedy_serial"], report, path, root, single, turns, identity, "greedy", None)
    batched = _diagnostic_run(item["runs"]["batch"], report, path, root, reference_cohorts, turns, identity, method, None)
    serial = _diagnostic_run(item["runs"]["serial"], report, path, root, single, turns, identity, method, None)
    _require(report.get("greedy_batch_vs_serial") == _differences(greedy_b, greedy_s), "BF16 greedy diagnostic differences mismatch")
    for name, left, right in (("batch_vs_own_serial", batched, serial), ("batch_vs_greedy_batch", batched, greedy_b),
                              ("own_serial_vs_greedy_serial", serial, greedy_s)):
        _require(item["comparisons"].get(name) == _differences(left, right), f"BF16 observed comparison mismatch: {name}")
    for label, actual, observed in (("production", production, serial if identity["batch_size"] == 1 else batched),
                                    ("own singleton", original["serial_records"], serial),
                                    ("greedy singleton", original["greedy_serial_records"], greedy_s)):
        _require(_execution_signature(actual) == _execution_signature(observed),
                 f"BF16 observed {label} outputs/history/decisions differ from original performance evidence")


def _request_map(run, expected):
    rows = run["requests"]
    _require(len(rows) == len(expected) and [row["request_id"] for row in rows] == expected, "Oracle request accounting mismatch")
    result = {}
    for row in rows:
        tokens = row["token_ids"]
        _require(tokens and row.get("new_tokens") == len(tokens) and row.get("finish_reason") in {"eos", "length"},
                 "Oracle output unfinished or miscounted")
        result[row["request_id"]] = (tokens, row["finish_reason"])
    return result


def _same_geometry(left, right):
    # A row permutation changes physical numerical layout even at the same shape.
    return (left.get("request_ids") == right.get("request_ids") and
            all(key in left and key in right and left[key] == right[key]
                for key in ("input_shape", "attention_shape", "position_shape")))


def _isolation(comparison):
    count = 0
    geometry_changed = False
    steps = comparison.get("steps", [])
    _require([row.get("step") for row in steps] == list(range(len(steps))), "Isolation steps incomplete")
    for row in steps:
        geometry = row.get("forward_geometry", {})
        same = _same_geometry(geometry.get("left", {}), geometry.get("right", {}))
        if not same:
            geometry_changed = True
            continue
        if row.get("identical_emitted_prefix") is not True:
            _require(geometry_changed, "Request changed before any geometry change")
            continue
        _require(row.get("logit_delta", {}).get("equal") is True, "Request-isolation logits changed at identical prefix/geometry")
        count += 1
    _require(count >= 2, "Insufficient same-geometry isolation evidence")
    return count


def _comparison_evidence(comparison, left, right, *, exact=False):
    """Check saved comparisons against raw output, retaining numerical deltas."""
    first = next((index for index, (a, b) in enumerate(zip(left, right)) if a != b),
                 None if len(left) == len(right) else min(len(left), len(right)))
    _require(comparison.get("left_tokens") == left and comparison.get("right_tokens") == right
             and comparison.get("exact_tokens") is (first is None)
             and comparison.get("first_difference_token") == first, "Oracle comparison disagrees with raw tokens")
    _require(not exact or first is None, "FP32 isolation/row-swap tokens differ")
    steps = comparison.get("steps", [])
    _require([row.get("step") for row in steps] == list(range(min(len(left), len(right)))),
             "Oracle per-prefix logit evidence incomplete")
    maxima, rms = [], []
    for row in steps:
        step = row["step"]
        same_prefix = left[:step] == right[:step]
        _require(row.get("identical_emitted_prefix") is same_prefix, "Oracle prefix flag disagrees with raw tokens")
        delta = row.get("logit_delta", {})
        _require(delta.get("nonfinite_mismatches") == 0, "Nonfinite oracle logit evidence")
        for field in ("max_abs_delta", "rms_delta"):
            value = delta.get(field)
            _require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                     "Missing/nonfinite oracle logit delta")
        if same_prefix:
            maxima.append(delta["max_abs_delta"])
            rms.append(delta["rms_delta"])
    _require(maxima, "Oracle lacks identical-prefix logits")
    return {"exact_tokens": first is None, "first_difference_token": first,
            "same_prefix_steps": len(maxima), "max_same_prefix_logit_delta": max(maxima),
            "max_same_prefix_rms_delta": max(rms)}


def _oracle(report, identity, stop_ids, dtype):
    _provenance(report, identity, "greedy", dtype)
    ids = report["question_ids"]
    _require(frozenset(ids) in ORACLE_PAIRS and len(ids) == 2 and report.get("turn_index") == 0,
             "Unexpected independent oracle workload")
    _require(report.get("max_new_tokens", 0) >= 224 and report.get("isolation_check") is True,
             "Oracle is short or lacks isolation checks")
    alignment = report["processor_alignment"]
    _require([row["request_id"] for row in alignment] == ids and all(
        row.get(key, {}).get("equal") is True for row in alignment
        for key in ("input_ids", "position_ids", "pixel_values", "image_grid_thw")), "Oracle preprocessing is not aligned")
    runs = report["runs"]
    baseline = _request_map(runs["engine_batch"], ids)
    for layout in ("batch", "serial"):
        a, b = runs[f"engine_{layout}"], runs[f"hf_{layout}"]
        if layout == "batch":
            _require(_request_map(a, ids) == _request_map(b, ids), "Independent HF batch parity failed")
            _terminal_rows(a["requests"] + b["requests"], stop_ids, report["max_new_tokens"])
        else:
            _require(len(a) == len(b) == 2, "Oracle singleton runs missing")
            for key, left, right in zip(ids, a, b):
                _require(_request_map(left, [key]) == _request_map(right, [key]), "Independent HF singleton parity failed")
                _terminal_rows(left["requests"] + right["requests"], stop_ids, report["max_new_tokens"])
    if dtype == "float32":
        serial = {key: _request_map(run, [key])[key] for key, run in zip(ids, runs["engine_serial"])}
        _require(baseline == serial, "FP32 batch/serial token parity failed")
    counts = [len(row["request_ids"]) for row in runs["engine_batch"]["trace"]]
    _require(2 in counts and any(n == 1 and 2 in counts[:i] for i, n in enumerate(counts)), "Oracle never exercised retirement")
    isolation = report["isolation"]
    change = isolation["pixel_perturbation"]
    _require(all(change.get(key, {}).get("equal") is True for key in
                 ("first_image_unchanged", "input_ids_unchanged", "attention_mask_unchanged"))
             and change.get("second_image_change", {}).get("equal") is False, "Oracle perturbation did not isolate request two")
    perturbed = _request_map(isolation["perturbed_run"], ids)
    swapped = _request_map(isolation["swapped_run"], list(reversed(ids)))
    _terminal_rows(isolation["perturbed_run"]["requests"] + isolation["swapped_run"]["requests"],
                   stop_ids, report["max_new_tokens"])
    swapped_alignment = isolation["swapped_processor_alignment"]
    _require([row["request_id"] for row in swapped_alignment] == list(reversed(ids)) and all(
        row.get(key, {}).get("equal") is True for row in swapped_alignment
        for key in ("input_ids", "position_ids", "pixel_values", "image_grid_thw")),
        "Oracle swapped preprocessing is not aligned")
    companion = _comparison_evidence(isolation["unchanged_first_request"], baseline[ids[0]][0], perturbed[ids[0]][0],
                                     exact=dtype == "float32")
    if dtype == "float32":
        _require(baseline[ids[0]] == perturbed[ids[0]], "FP32 unchanged-companion termination differs")
    count = _isolation(isolation["unchanged_first_request"])
    _require(set(isolation["row_swap"]) == set(ids), "Oracle row-swap coverage missing")
    swap_evidence = {}
    for key, comparison in isolation["row_swap"].items():
        swap_evidence[key] = _comparison_evidence(comparison, baseline[key][0], swapped[key][0], exact=dtype == "float32")
        if dtype == "float32":
            _require(baseline[key] == swapped[key], "FP32 row-swap termination differs")
    # BF16 permutations are explicitly measured; only ordered same-row companion
    # comparisons above assert bitwise logits. FP32 paired witnesses independently
    # establish token stability under row swaps; no general logit tolerance exists.
    return frozenset(ids), {"dtype": dtype, "question_ids": ids, "max_new_tokens": report["max_new_tokens"],
                           "input_shapes": report["input_shapes"], "same_geometry_steps": count,
                           "unchanged_companion": companion, "row_swap": swap_evidence}


def _verify(identity, validation, certificate, root):
    method, batch = identity["method"], identity["batch_size"]
    execution_dependencies(method)
    _require(type(batch) is int and batch in ALLOWED_BATCHES and batch in identity["config"]["batch_sizes"]
             and identity.get("stage") == "smoke", "Evidence requires a configured requested-batch smoke workload")
    _require(identity["config"]["dtype"] == "bfloat16" and identity["config"]["max_new_tokens"] == 1024,
             "Production workload must retain BF16 and 1024-token cap")
    _require(identity.get("parameter_dtypes") == ["torch.bfloat16"], "Actual production parameter dtype missing/mismatched")
    _require(isinstance(identity.get("backend_flags"), dict) and identity["backend_flags"], "Production backend flags missing")
    _require(certificate.get("schema_version") == 1 and certificate.get("policy") == POLICY, "Unknown certificate schema/policy")
    _require(certificate.get("method") == method and certificate.get("batch_sizes") == [batch], "Certificate method/batch scope mismatch")
    _require(certificate.get("production_identity_sha256") == _digest(identity), "Production identity binding mismatch")
    _require(certificate.get("original_validation_sha256") == _digest(legacy_validation(validation)), "Original validation binding mismatch")
    if method in AUDITED_METHODS:
        _require("bf16_method_smoke" in certificate, f"{method} requires a full BF16 observed-method smoke report")
        _require(certificate.get("observer_verifier_sha256") == _observer_verifier_source(method),
                 "Observer replay helper source binding mismatch")
    else:
        _require("bf16_method_smoke" not in certificate and "observer_verifier_sha256" not in certificate,
                 "Unexpected unverified observer evidence for this method")
    _normal_structure(validation, method, batch)
    plan, _ = _load(certificate["production_plan"], root)
    _require(plan.get("identity") == identity, "Production plan identity mismatch")
    cohorts = plan["cohorts"]
    if "identity_hash" in validation:
        _require(validation["identity_hash"] == _digest(identity), "Original validation identity binding mismatch")
    if "cohort_hashes" in validation:
        bound = validation["cohort_hashes"]
        names = [f"cohort_{index:04d}.json" for index in range(len(cohorts))]
        references = certificate["production_records"]
        _require(isinstance(bound, dict) and set(bound) == set(names) and len(references) == len(names)
                 and all(bound[name] == reference.get("sha256") for name, reference in zip(names, references)),
                 "Certificate production records differ from original cohort byte bindings")
    ids = [key for cohort in cohorts for key in cohort]
    expected_questions = max(6, batch)
    expected_split = "test" if batch == 64 else "testmini"
    _require(type(identity["config"]["splits"].get(expected_split)) is int
             and identity["config"]["splits"][expected_split] >= expected_questions,
             "Configured dataset cannot hold the requested smoke workload")
    _require(len(ids) == expected_questions and len(set(ids)) == expected_questions
             and cohorts == [ids[index:index + batch] for index in range(0, len(ids), batch)],
             "Production smoke plan incomplete, reordered, or split below requested batch")
    if batch > 2:
        _require(identity["config"].get("policy") == "fixed_cohort_no_replacement", "Unsupported production batching policy")
    serial, greedy_serial = validation["serial_records"], validation["greedy_serial_records"]
    turns = {row["question_id"]: row["expected_turns"] for record in serial for row in record["questions"]}
    _require(set(turns) == set(ids) and all(type(n) is int and n > 0 for n in turns.values())
             and (sum(turns.values()) == 9 if batch <= 2 else any(n > 1 for n in turns.values())),
             "Production smoke lacks its complete question/turn workload")
    reference_batch = 2 if batch <= 2 else batch
    single = [[key] for key in ids]
    reference_cohorts = [ids[index:index + reference_batch] for index in range(0, len(ids), reference_batch)]
    _records(serial, single, turns, 1024, method=method)
    _records(greedy_serial, single, turns, 1024)
    records = [_load(ref, root)[0] for ref in certificate["production_records"]]
    _records(records, cohorts, turns, 1024, _digest(identity), method)
    observed = _observed_structure(records, method, batch)
    _require(all(validation[key] == value for key, value in observed.items()), "Saved structural gates disagree with raw trace")
    differences, greedy_differences = _differences(records, serial), _differences(serial, greedy_serial)
    unexplained, bf16_inherited = _inherited_differences(method, serial, greedy_serial, greedy_differences)
    _require(differences == validation["token_differences"] and greedy_differences == validation["same_path_method_vs_greedy_differences"]
             and unexplained == validation["unexplained_method_vs_greedy_differences"], "Saved BF16 output differences do not match raw records")
    fp32, fp32_path = _load(certificate["fp32_smoke"], root)
    fp32_inherited, offload_evidence = _fp32_certificate_reference(
        fp32, fp32_path, root, identity, turns, reference_cohorts, certificate)
    if method in AUDITED_METHODS:
        observed_bf16, observed_path = _load(certificate["bf16_method_smoke"], root)
        _require(all(observed_bf16.get(key) == fp32.get(key) for key in ("stop_ids", "pad_id")),
                 "Observed BF16/FP32 tokenizer stop or padding configuration differs")
        _bf16_method(observed_bf16, observed_path, root, identity, turns, reference_cohorts, records, validation)
    _terminal_rows([turn for record in records + serial for row in record["questions"] for turn in row["turns"]],
                   fp32["stop_ids"], 1024, method)
    _terminal_rows([turn for record in greedy_serial for row in record["questions"] for turn in row["turns"]],
                   fp32["stop_ids"], 1024)
    all_evidence = {}
    for dtype, key in (("bfloat16", "bf16_oracles"), ("float32", "fp32_oracles")):
        oracles = certificate[key]
        label = "BF16" if dtype == "bfloat16" else "FP32"
        _require(len(oracles) == 2, f"Two independent {label} oracle reports are required")
        evidence = {}
        for reference in oracles:
            pair, details = _oracle(_load(reference, root)[0], identity, fp32["stop_ids"], dtype)
            _require(pair not in evidence, "Duplicate oracle pair")
            evidence[pair] = details
        _require(set(evidence) == ORACLE_PAIRS, f"Independent {label} oracle coverage incomplete")
        all_evidence[dtype] = evidence
    for pair in ORACLE_PAIRS:
        low, high = all_evidence["bfloat16"][pair], all_evidence["float32"][pair]
        _require(all(low[key] == high[key] for key in ("question_ids", "max_new_tokens", "input_shapes")),
                 "BF16/FP32 oracle workload/layout mismatch")
    result = {"passed": True, "classification": "validated_numerical", "policy": POLICY,
            "bitwise_equivalent": not differences and not greedy_differences,
            "token_difference_count": len(differences), "method_vs_greedy_difference_count": len(greedy_differences),
            "certificate_sha256": _digest(certificate), "fp32_report_sha256": certificate["fp32_smoke"]["sha256"],
            "bf16_oracle_sha256": [ref["sha256"] for ref in certificate["bf16_oracles"]],
            "fp32_oracle_sha256": [ref["sha256"] for ref in certificate["fp32_oracles"]],
            "oracle_diagnostics": {dtype: list(evidence.values()) for dtype, evidence in all_evidence.items()},
            "isolation_same_geometry_steps": [row["same_geometry_steps"] for row in all_evidence["bfloat16"].values()],
            "reasons": []}
    # Preserve the exact first-three result schema: saved runner validation is
    # rechecked by equality, and existing certificates must remain usable.
    if method in INHERITED_GUARDS:
        result["inherited_event_evidence"] = {"bf16_own_serial_vs_greedy": bf16_inherited, "fp32": fp32_inherited}
    if offload_evidence is not None:
        result["fp32_reference_memory_evidence"] = offload_evidence
    if method in AUDITED_METHODS:
        result["observer_evidence"] = {"passed": True, "bf16_method_report_sha256": certificate["bf16_method_smoke"]["sha256"],
                                       "observer_verifier_sha256": certificate["observer_verifier_sha256"],
                                       "production_outputs_history_and_decisions_matched": True}
    if batch > 2:
        result["workload_coverage"] = {"requested_batch_size": batch, "completed_questions": len(turns),
                                       "completed_turns": sum(turns.values()), "cohorts": cohorts,
                                       "dataset_split": expected_split, "fp32_requested_batch_validated": True,
                                       "singleton_projection_audits_passed": True if method != "recycling" else None,
                                       "short_final_batch_policy": SHORT_FINAL_BATCH_POLICY}
        if method == "recycling":
            result["workload_coverage"]["full_prompt_logits_observer_passed"] = True
    return result


def verify_numerical_evidence(identity, original_validation, certificate_path, report_root):
    """Return fail-closed details; never mutate a run, report, or supplied mapping."""
    try:
        root = Path(report_root).resolve()
        certificate = certificate_path if isinstance(certificate_path, dict) else _json(Path(certificate_path))
        return _verify(identity, original_validation, certificate, root)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, ImportError) as error:
        return {"passed": False, "classification": "unvalidated", "policy": POLICY,
                "reasons": [f"{type(error).__name__}: {error}"]}


def build_certificate(identity, original_validation, report_root, *, production_plan,
                      production_records, fp32_smoke, bf16_oracles, fp32_oracles, bf16_method_smoke=None,
                      fp32_offload_calibration=None):
    """Build deterministic references only after validating all existing evidence."""
    root = Path(report_root).resolve()
    certificate = {"schema_version": 1, "policy": POLICY, "method": identity["method"],
                   "batch_sizes": [identity["batch_size"]], "production_identity_sha256": _digest(identity),
                   "original_validation_sha256": _digest(legacy_validation(original_validation)),
                   "production_plan": _reference(production_plan, root),
                   "production_records": [_reference(path, root) for path in production_records],
                   "fp32_smoke": _reference(fp32_smoke, root),
                   "bf16_oracles": [_reference(path, root) for path in bf16_oracles],
                   "fp32_oracles": [_reference(path, root) for path in fp32_oracles]}
    if bf16_method_smoke is not None:
        _require(identity["method"] in AUDITED_METHODS, "BF16 observed-method reference is not supported for this method")
        certificate["bf16_method_smoke"] = _reference(bf16_method_smoke, root)
        certificate["observer_verifier_sha256"] = _observer_verifier_source(identity["method"])
    if fp32_offload_calibration is not None:
        certificate["fp32_offload_calibration"] = _reference(fp32_offload_calibration, root)
    result = verify_numerical_evidence(identity, original_validation, certificate, root)
    _require(result["passed"], "; ".join(result["reasons"]))
    return certificate
