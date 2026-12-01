"""Read-only proof of requested-batch target forwards in production smoke files.

This is an additional structural/accounting check, not a numerical certificate
or a replacement for validate_saved_smoke. It neither runs inference nor changes
run status. Content hashes bind the proof to exactly the inspected artifacts.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys


UPSTREAM = "290486861eabd746075ca776adb66175636c1fc0"
METHODS = {"greedy", "vispec", "eagle", "eagle2", "eagle3", "medusa", "msd", "pld", "sam", "lookahead", "recycling"}
LEARNED = {"vispec", "eagle", "eagle2", "eagle3", "medusa", "msd"}
COMMON = {"run_cell.py", "core.py", "engine.py", "artifacts.py", "runtime.py", "target_forward.py"}
GUARDS = {"pld": "upstream_pld_repetition_guard", "sam": "upstream_sam_repetition_guard",
          "recycling": "upstream_recycling_repetition_guard"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(value, size=64):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{%d}" % size, value) is not None


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def tokens(value):
    return isinstance(value, list) and bool(value) and all(integer(item) for item in value)


def untrimmed_output(row):
    if row["finish_reason"] != GUARDS["sam"]:
        return row["token_ids"]
    trim = row.get("repetition_trim") or {}
    before, width = trim.get("before_trim_token_ids"), trim.get("trim_tail_tokens")
    require(tokens(before) and integer(width, 1) and width < len(before)
            and before[:-width] == row["token_ids"], "Missing or inconsistent final SAM trim accounting")
    return before


def read_bound(path, root, references):
    resolved = path.resolve(strict=True)
    require(resolved.is_relative_to(root) and resolved.is_file(), "Artifact escaped its smoke directory")
    raw = resolved.read_bytes()
    references[path.name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "Duplicate JSON field: " + key)
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON " + value)))


def validate_identity(identity):
    method, batch, config = identity["method"], identity["batch_size"], identity["config"]
    require(method in METHODS and type(batch) is int and batch in {1, 2, 4, 8, 16, 32, 64}, "Unknown method or requested batch")
    require(identity.get("stage") == "smoke" and identity.get("diagnostic_only") is not True, "Production smoke artifacts required")
    require(identity.get("engine") == "hf_qwen_ragged_cache_v2" and identity.get("attention") == "sdpa", "Unexpected target engine")
    require(config.get("upstream_commit") == UPSTREAM and config.get("target_model") == "Qwen/Qwen2.5-VL-7B-Instruct",
            "Target/upstream provenance mismatch")
    require(config.get("policy") == "fixed_cohort_no_replacement" and batch in config.get("batch_sizes", [])
            and method in config.get("methods", []), "Unconfigured method/batch/cohort policy")
    require(config.get("max_new_tokens") == 1024 and config.get("dtype") == "bfloat16"
            and config.get("temperature") == 0 and config.get("repetition_penalty") == 1.0
            and identity.get("parameter_dtypes") == ["torch.bfloat16"], "Production workload/precision changed")
    require(sha(identity.get("model_revision"), 40) and sha(identity.get("dataset_sha256")), "Missing pinned target/dataset digest")
    pin = identity.get("drafter_checkpoint")
    require((isinstance(pin, dict) and bool(pin.get("repo_id")) and sha(pin.get("revision"), 40))
            if method in LEARNED else pin is None, "Invalid drafter checkpoint provenance")
    source = identity.get("source", {})
    required = COMMON.copy()
    if method in {"vispec", "eagle", "eagle2", "eagle3", "medusa", "msd", "lookahead"}:
        required.add("tree_engine.py")
    if method in LEARNED:
        required.add("drafter_adapter.py")
    if method in {"eagle3", "medusa", "msd", "lookahead", "recycling", "sam"}:
        required.add(method + "_adapter.py")
    require(required <= source.keys() and all(sha(value) for value in source.values()), "Missing or invalid execution source hashes")
    environment = identity["environment"]
    require(all(environment.get(key) for key in ("python", "torch", "transformers", "cuda", "hardware", "cpu_threads"))
            and isinstance(identity.get("backend_flags"), dict) and identity["backend_flags"], "Missing hardware/runtime provenance")
    return method, batch, config["max_new_tokens"]


def inspect_record(record, cohort, identity_hash, method, maximum):
    require(record.get("identity_hash") == identity_hash, "Cohort identity hash differs from plan")
    elapsed = record.get("elapsed_s")
    require(type(elapsed) in {int, float} and math.isfinite(elapsed) and elapsed > 0, "Invalid cohort wall time")
    questions = record["questions"]
    require([q.get("question_id") for q in questions] == cohort, "Raw question order differs from cohort plan")
    turns, expected = {}, {}
    for question in questions:
        key, count = question["question_id"], question.get("expected_turns")
        require(integer(count, 1) and len(question["turns"]) == count and sha(question.get("image_sha256")),
                "Missing question turns or image provenance")
        expected[key] = count
        for index, row in enumerate(question["turns"]):
            require(row.get("request_id") == key and type(row.get("turn_index")) is int and row["turn_index"] == index,
                    "Turn identity/index mismatch")
            require(tokens(row.get("token_ids")) and integer(row.get("new_tokens"), 1) and row["new_tokens"] == len(row["token_ids"])
                    and len(row["token_ids"]) <= maximum, "Invalid output token accounting")
            require(row.get("finish_reason") in {"eos", "length", GUARDS.get(method)} - {None}, "Unknown terminal reason")
            require(row["finish_reason"] != "length" or len(row["token_ids"]) == maximum, "Premature length termination")
            require(len(untrimmed_output(row)) <= maximum, "Untrimmed output exceeds configured token cap")
            turns[index, key] = row
    trace = record["trace"]
    require(isinstance(trace, list) and trace, "Missing target-forward trace")
    cursor, histogram, proofs = 0, Counter(), []
    for turn in range(max(expected.values())):
        group = [key for key in cohort if expected[key] > turn]
        require(cursor < len(trace), "Missing conversation-turn prefill")
        prefill = trace[cursor]
        require(prefill.get("phase") == "prefill" and type(prefill.get("turn_index")) is int
                and prefill["turn_index"] == turn and prefill.get("request_ids") == group,
                "Prefill requests were split, reordered, duplicated, or omitted")
        shape = prefill.get("input_shape")
        require(integer(prefill.get("active_sequence_count"), 1) and prefill["active_sequence_count"] == len(group)
                and isinstance(shape, list) and len(shape) == 2 and all(integer(n, 1) for n in shape)
                and shape[0] == len(group), "Prefill batch is not the actual target tensor batch")
        lengths = prefill.get("prompt_lengths")
        require(isinstance(lengths, list) and len(lengths) == len(group)
                and all(integer(value, 1) for value in lengths) and max(lengths) == shape[1], "Invalid padded prompt lengths")
        prompt_lengths = dict(zip(group, lengths))
        outputs = {key: [turns[turn, key]["token_ids"][0]] for key in group}
        rounds = Counter()
        current = [key for key in group if len(untrimmed_output(turns[turn, key])) > 1]
        initial_live = list(current)
        cursor += 1
        calls, full_calls, speculative_calls = 0, [], []
        while cursor < len(trace) and trace[cursor].get("phase") != "prefill":
            call = trace[cursor]
            ids, shape, rows = call.get("request_ids"), call.get("input_shape"), call.get("requests")
            require(call.get("phase") == ("decode" if method == "greedy" else "verify")
                    and type(call.get("turn_index")) is int and call["turn_index"] == turn, "Unexpected target phase/turn")
            require(isinstance(ids, list) and ids and len(ids) == len(set(ids)) and ids == current,
                    "Target requests were split, reordered, resurrected, or replaced with candidate/client IDs")
            require(integer(call.get("active_sequence_count"), 1) and call["active_sequence_count"] == len(ids)
                    and isinstance(shape, list) and len(shape) == 2 and all(integer(n, 1) for n in shape)
                    and shape[0] == len(ids), "Target active requests differ from tensor batch")
            require(isinstance(rows, list) and [row.get("request_id") for row in rows] == ids, "Target row/request ownership differs")
            for key in ("attention_shape", "position_shape"):
                value = call.get(key)
                if value is not None:
                    require((len(value) in {2, 4} and value[0] == len(ids)) if key == "attention_shape"
                            else value == [3, len(ids), shape[1]], "Target attention/position batch geometry differs")
            query_widths = []
            any_proposal = False
            retired = set()
            for row_index, row in enumerate(rows):
                key, raw = row["request_id"], turns[turn, row["request_id"]]
                require(row.get("batch_row") == row_index, "Physical target row does not match request order")
                query = row.get("query_tokens")
                require(integer(query, 1) and query <= shape[1], "Invalid per-request target query length")
                query_widths.append(query)
                proposal = row.get("proposed")
                require(not isinstance(proposal, list) or all(integer(token) for token in proposal), "Invalid proposal token IDs")
                proposed = len(proposal) if isinstance(proposal, list) else proposal
                require(integer(proposed) and proposed + 1 == query and (method != "greedy" or proposed == 0),
                        "Candidate count does not match request query width")
                any_proposal |= proposed > 0
                require(integer(row.get("accepted")) and row["accepted"] <= proposed, "Invalid accepted draft count")
                require(integer(row.get("past_tokens"), 1)
                        and row["past_tokens"] == prompt_lengths[key] + len(outputs[key]) - 1,
                        "Per-request logical cache length differs from its committed prefix")
                require(tokens(row.get("committed")), "Missing committed target tokens")
                outputs[key] += row["committed"]
                trim = row.get("repetition_trim")
                if trim:
                    width = trim.get("trim_tail_tokens")
                    require(method == "sam" and integer(width, 1) and width < len(outputs[key])
                            and trim.get("before_trim_token_ids") == outputs[key] and raw.get("repetition_trim") == trim,
                            "Invalid recorded SAM output trim")
                    outputs[key] = outputs[key][:-width]
                reference = raw["token_ids"] if trim else untrimmed_output(raw)
                require(outputs[key] == reference[:len(outputs[key])], "Forward commits differ from saved output tokens")
                ended = outputs[key] == raw["token_ids"] and (raw["finish_reason"] != GUARDS["sam"] or bool(trim))
                terminal = row.get("finish_reason")
                # PLD/Recycling test their inherited tail guard between forwards.
                require(terminal == (raw["finish_reason"] if ended else None)
                        or (ended and terminal is None and raw["finish_reason"] == GUARDS.get(method)
                            and method in {"pld", "recycling"}), "Trace retirement differs from saved terminal accounting")
                rounds[key] += 1
                if ended:
                    retired.add(key)
            require(max(query_widths) == shape[1], "Padded query width differs from actual request queries")
            histogram[str(len(ids))] += 1
            calls += 1
            if ids == group:
                full_calls.append(cursor)
                if any_proposal:
                    speculative_calls.append(cursor)
            current = [key for key in current if key not in retired]
            cursor += 1
        require(not current, "Conversation turn ended before all active requests completed")
        for key in group:
            row = turns[turn, key]
            require(outputs[key] == row["token_ids"], "Incomplete per-request committed output")
            if row.get("verification_rounds") is not None:
                require(row["verification_rounds"] == rounds[key], "Verification-round accounting differs from target trace")
        # Every runnable row must share its first forward, including short final
        # cohorts and later conversation turns. Prefill EOS is explicit, never a
        # fabricated decode. The run-level requested-B condition remains below.
        proofs.append({"turn_index": turn, "question_ids": group, "prefill_batch": len(group),
                       "initial_decode_requests": initial_live, "decode_or_verify_forwards": calls,
                       "full_turn_batch_forward_indices": full_calls[:1],
                       "full_turn_speculative_forward_indices": speculative_calls[:1]})
    require(cursor == len(trace), "Extra target events beyond expected conversation turns")
    require(record.get("active_requests_per_decode_forward") == dict(histogram), "Reported occupancy differs from actual target forwards")
    return proofs, len(turns), sum(len(row["token_ids"]) for row in turns.values())


def check_requested_batch(directory, *, expected_identity_sha256=None, expected_plan_sha256=None):
    directory = Path(directory).resolve()
    report = {"schema_version": 1, "check": "requested_batch_target_forward_v1", "passed": False,
              "scope": "batch ownership and saved accounting only; existing smoke correctness gate remains mandatory",
              "directory": str(directory), "checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "checker_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "artifacts": {}, "reasons": []}
    try:
        refs = report["artifacts"]
        plan = read_bound(directory / "plan.json", directory, refs)
        identity, cohorts = plan["identity"], plan["cohorts"]
        method, batch, maximum = validate_identity(identity)
        identity_hash = digest(identity)
        require(expected_identity_sha256 is None or identity_hash == expected_identity_sha256, "Expected identity binding mismatch")
        require(expected_plan_sha256 is None or refs["plan.json"]["sha256"] == expected_plan_sha256, "Expected plan byte binding mismatch")
        require(isinstance(cohorts, list) and all(isinstance(group, list) and group for group in cohorts), "Invalid cohort plan")
        ids = [key for group in cohorts for key in group]
        require(all(isinstance(key, str) and key for key in ids) and len(set(ids)) == len(ids) == max(6, batch),
                "Incomplete, duplicate, or non-question smoke identities")
        require(cohorts == [ids[index:index + batch] for index in range(0, len(ids), batch)],
                "Cohort plan split below requested batch or changed its short final cohort")
        names = [f"cohort_{index:04d}.json" for index in range(len(cohorts))]
        require(sorted(path.name for path in directory.glob("cohort_*.json")) == names, "Missing or unexpected complete cohort files")
        report.update(method=method, requested_batch_size=batch, identity_sha256=identity_hash,
                      provenance={key: identity[key] for key in ("engine", "model_revision", "drafter_checkpoint",
                          "dataset_sha256", "source", "environment", "backend_flags", "parameter_dtypes")}, cohorts=[])
        total_turns = total_tokens = requested_forwards = requested_speculative = 0
        for index, (name, group) in enumerate(zip(names, cohorts)):
            record = read_bound(directory / name, directory, refs)
            proofs, turns, emitted = inspect_record(record, group, identity_hash, method, maximum)
            total_turns += turns
            total_tokens += emitted
            requested_forwards += sum(bool(row["full_turn_batch_forward_indices"]) for row in proofs if len(row["question_ids"]) == batch)
            requested_speculative += sum(bool(row["full_turn_speculative_forward_indices"]) for row in proofs if len(row["question_ids"]) == batch)
            report["cohorts"].append({"index": index, "actual_cohort_size": len(group), "short_final_batch": len(group) < batch,
                                      "turns": proofs})
        require(batch == 1 or requested_forwards > 0, "No target decode/verification forward with exactly the requested distinct questions")
        require(total_turns > len(ids), "Smoke evidence omitted multi-turn conversation cases")
        require(method == "greedy" or batch == 1 or requested_speculative > 0,
                "No speculative proposal verified in an actual requested-size target forward")
        for name in ("status.json", "validation.json", "original_validation.json"):
            if (directory / name).exists():
                value = read_bound(directory / name, directory, refs)
                if name == "original_validation.json":
                    require(value.get("identity_hash") == identity_hash and value.get("cohort_hashes") ==
                            {name: refs[name]["sha256"] for name in names}, "Immutable original validation/cohort byte binding differs")
                else:
                    report[name.removesuffix(".json")] = {key: value[key] for key in ("status", "passed", "category") if key in value}
        report.update(passed=True, completed_questions=len(ids), completed_turns=total_turns, generated_tokens=total_tokens,
                      requested_size_turns_witnessed=requested_forwards, requested_size_speculative_turns_witnessed=requested_speculative)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        report["reasons"] = [str(error)]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Saved production smoke cell directory")
    parser.add_argument("--expected-identity-sha256")
    parser.add_argument("--expected-plan-sha256")
    parser.add_argument("--output", type=Path, help="Optional proof output; no input artifact may be overwritten")
    args = parser.parse_args(argv)
    result = check_requested_batch(args.directory, expected_identity_sha256=args.expected_identity_sha256,
                                   expected_plan_sha256=args.expected_plan_sha256)
    payload = json.dumps(result, sort_keys=True, allow_nan=False)
    if args.output:
        output = args.output.resolve()
        require(not output.is_relative_to(args.directory.resolve()) and output != Path(__file__).resolve(),
                "Proof output must remain outside the input smoke directory and checker source")
        output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
