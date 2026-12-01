"""Pure replay of bound diagnostic Lookahead records; no inference imports.

The caller owns source, file digest, journal, scope and workload bindings. This
module independently reconstructs used ancestry and checks the complete ordered
cache chain against raw target traces and per-turn outputs. A terminal row has
no gathered cache: it is never counted as a successful gather observation.
"""
import hashlib
import json
import re


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _tokens(value, label):
    _require(isinstance(value, list) and value and all(_integer(item) for item in value),
             f"{label}: expected nonempty integer token list")
    return value


def _layers(value, length, template=None):
    _require(isinstance(value, list) and value, "Missing all-layer cache manifest")
    if template is not None:
        _require(len(value) == len(template), "Cache manifest omitted or added a target layer")
    for layer_index, pair in enumerate(value):
        _require(isinstance(pair, list) and len(pair) == 2, "Every cache layer must contain K and V")
        for kind, item in enumerate(pair):
            _require(isinstance(item, dict), "Malformed cache tensor manifest")
            shape = item.get("shape")
            _require(isinstance(shape, list) and len(shape) == 4
                     and all(_integer(n, 1) for n in shape) and shape[0] == 1 and shape[2] == length,
                     "Cache logical shape differs from the committed prefix")
            _require(item.get("dtype") in {"torch.float32", "torch.bfloat16"}, "Unexpected cache precision")
            _require(isinstance(item.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", item["sha256"]),
                     "Missing exact cache tensor hash")
            if template is not None:
                prior = template[layer_index][kind]
                _require(item["dtype"] == prior["dtype"] and shape[:2] + shape[3:] == prior["shape"][:2] + prior["shape"][3:],
                         "Cache heads, channels or precision changed during the request")
        _require(pair[0]["shape"] == pair[1]["shape"] and pair[0]["dtype"] == pair[1]["dtype"],
                 "Key/value geometry differs")
    return value


def _ancestry(event):
    tokens = _tokens(event["tree_tokens"], "Proposal")
    count = len(tokens)
    mask, depths = event["tree_mask"], event["tree_depths"]
    _require(isinstance(mask, list) and len(mask) == count and all(
        isinstance(row, list) and len(row) == count and all(
            (type(value) is bool or type(value) is int) and value in (0, 1) for value in row) for row in mask),
        "Proposal ancestry mask is not binary/square")
    _require(isinstance(depths, list) and len(depths) == count and all(_integer(n) for n in depths),
             "Proposal depths are invalid")
    chains, parents = [], []
    for node, row in enumerate(mask):
        visible = [index for index, allowed in enumerate(row) if allowed]
        chain = sorted(visible, key=lambda index: depths[index])
        _require(chain and chain[0] == 0 and chain[-1] == node
                 and [depths[index] for index in chain] == list(range(len(chain))),
                 f"Proposal node {node} lacks unique root-to-node ancestry")
        for offset, ancestor in enumerate(chain):
            _require({index for index, allowed in enumerate(mask[ancestor]) if allowed} == set(chain[:offset + 1]),
                     f"Proposal node {node} has inconsistent parent ancestry")
        chains.append(chain)
        parents.append(chain[-2] if len(chain) > 1 else -1)
    _require(event["tree_parents"] == parents, "Recorded proposal parents differ from its mask")
    retrieve = event["retrieve_indices"]
    _require(isinstance(retrieve, list) and retrieve, "Missing proposal retrieval paths")
    seen = set()
    for path in retrieve:
        _require(isinstance(path, list) and path and all(type(node) is int for node in path),
                 "Invalid proposal retrieval path")
        selected = [node for node in path if node != -1]
        _require(selected and path == selected + [-1] * (len(path) - len(selected))
                 and 0 <= selected[-1] < count and selected == chains[selected[-1]],
                 "Proposal retrieval path disagrees with mask ancestry")
        seen.update(selected)
    _require(seen == set(range(count)), "Proposal retrieval paths omit tree nodes")
    predictions = _tokens(event["predictions"], "Predictions")
    _require(len(predictions) == count, "Missing target predictions for proposal nodes")
    # Independently replay the released storage-order verifier. Do not silently
    # replace it with a longest-path algorithm, even when that would be valid.
    accepted = 0
    while accepted + 1 < count and tokens[accepted + 1] == predictions[accepted]:
        accepted += 1
    emitted = tokens[1:accepted + 1] + [predictions[accepted]]
    selected = list(range(len(emitted)))
    _require(isinstance(event["selected_path"], list) and all(_integer(node) for node in event["selected_path"])
             and _integer(event["accepted_draft_tokens"])
             and event["emitted_tokens"] == emitted and event["accepted_draft_tokens"] == accepted
             and event["selected_path"] == selected, "Recorded verifier differs from released storage-order algorithm")
    committed = _tokens(event["committed_tokens"], "Committed output")
    _require(len(committed) <= len(emitted) and committed == emitted[:len(committed)],
             "Committed output is not the emitted prefix")
    kept = selected[:len(committed)]
    _require(event["cached_path"] == kept, "Recorded cached query indices differ from committed prefix")
    for offset, node in enumerate(kept):
        _require(chains[node] == kept[:offset + 1],
                 f"Used node {node} traverses a sibling: ancestry {chains[node]}, committed path {kept[:offset + 1]}")
        _require(predictions[node] == committed[offset], "Committed token differs from used query logits")
        if offset:
            _require(tokens[node] == committed[offset - 1], "Used query token differs from its committed predecessor")
    _require(event.get("ancestry_valid") is True and event.get("target_geometry_matches_proposal") is True,
             "Missing observed ancestry/target geometry checks")
    return tokens, committed, accepted, kept


def _verify(audit, record):
    _require(audit.get("schema_version") == 1 and audit.get("audit") == "lookahead_ancestry_and_logical_kv",
             "Unsupported Lookahead audit schema")
    _require(audit.get("passed") is True and audit.get("status") == "completed"
             and audit.get("algorithm_changed") is False and audit.get("diagnostic_only") is True,
             "Lookahead audit did not complete unchanged")
    _require(audit.get("observer_status", "completed") == "completed", "Lookahead observer failed")
    events, traces, questions = audit["events"], record["trace"], record["questions"]
    _require(isinstance(events, list) and events and isinstance(traces, list) and traces
             and isinstance(questions, list) and questions, "Missing raw/audit evidence")
    _require(not any(event.get("kind") in {"failure", "generation_interrupted"} for event in events),
             "Permanent Lookahead failure or interrupted generation was recorded")
    question_ids = [question["question_id"] for question in questions]
    _require(len(set(question_ids)) == len(question_ids), "Duplicate raw question")
    turns, expected = {}, {}
    for question in questions:
        key, rows = question["question_id"], question["turns"]
        _require(_integer(question["expected_turns"], 1) and len(rows) == question["expected_turns"],
                 "Incomplete raw question turns")
        expected[key] = question["expected_turns"]
        for index, row in enumerate(rows):
            _require(row["turn_index"] == index and row["request_id"] == key, "Raw turn identity/order mismatch")
            tokens = _tokens(row["token_ids"], "Raw turn output")
            _require(row["new_tokens"] == len(tokens) and row["finish_reason"] in {"eos", "length"},
                     "Raw turn output accounting or finish reason invalid")
            turns[index, key] = row
    if "request_ids" in audit:
        _require(audit["request_ids"] == question_ids and audit["expected_turns_by_question"] == expected,
                 "Audit/raw cohort scope mismatch")
    generations = max(expected.values())
    _require([trace["turn_index"] for trace in traces] == sorted(trace["turn_index"] for trace in traces)
             and {trace["turn_index"] for trace in traces} == set(range(generations)),
             "Raw target generations are missing, extra, or reordered")
    cursor, verification_count, cache_count, retirement_count, gathered_count = 0, 0, 0, 0, 0
    layer_count = None

    def take(kind, generation, request_id=None):
        nonlocal cursor
        _require(cursor < len(events), f"Missing {kind} event")
        event = events[cursor]
        cursor += 1
        _require(event.get("kind") == kind and event.get("generation") == generation
                 and event.get("diagnostic_only") is True and event.get("scope") == audit.get("scope"),
                 f"Expected ordered {kind} event for generation {generation}")
        if request_id is not None:
            _require(event.get("request_id") == request_id, f"{kind} request/physical-row mapping differs")
        return event

    for generation in range(generations):
        calls = [trace for trace in traces if trace["turn_index"] == generation]
        active = [key for key in question_ids if expected[key] > generation]
        prefill = calls[0]
        _require(prefill["phase"] == "prefill" and prefill["request_ids"] == active
                 and prefill["active_sequence_count"] == len(active)
                 and prefill["input_shape"][0] == len(active), "Raw generation prefill cohort differs")
        states = {}
        for row, key in enumerate(active):
            event = take("prefill_source", generation, key)
            prompt = _tokens(event["prompt_token_ids"], "Prompt")
            length = len(prompt)
            _require(event["batch_row"] == row and event["prompt_tokens"] == length
                     and event["prompt_sha256"] == _digest(prompt)
                     and prefill["prompt_lengths"][row] == length and length <= prefill["input_shape"][1],
                     "Prefill prompt/hash/physical row differs")
            _require(_integer(event["next_position"], 1), "Missing multimodal next position")
            layers = _layers(event["expected_cache_layers"], length)
            if layer_count is None:
                layer_count = len(layers)
            _require(len(layers) == layer_count, "Target layer count differs across requests/generations")
            raw = turns[generation, key]
            states[key] = {"prompt": prompt, "output": raw["token_ids"][:1], "layers": layers,
                           "source_round": -1, "round": 0, "accepted": [], "proposed": [], "retired": False}
        for key in active:
            if len(turns[generation, key]["token_ids"]) == 1:
                take("prefill_retired_no_verification", generation, key)
                states[key]["retired"] = True
                retirement_count += 1
        for call in calls[1:]:
            active = [key for key in active if not states[key]["retired"]]
            _require(active and call["phase"] == "verify" and call["request_ids"] == active
                     and call["active_sequence_count"] == len(active)
                     and [row["request_id"] for row in call["requests"]] == active,
                     "Raw verification cohort/retirement/row mapping differs")
            width = call["input_shape"][1]
            past_width = max(len(states[key]["prompt"]) + len(states[key]["output"]) - 1 for key in active)
            _require(_integer(width, 1) and call["input_shape"] == [len(active), width]
                     and call["attention_shape"] == [len(active), 1, width, past_width + width]
                     and call["position_shape"] == [3, len(active), width], "Raw target batch geometry is inconsistent")
            for row, key in enumerate(active):
                state = states[key]
                event = take("cache_check", generation, key)
                length = len(state["prompt"]) + len(state["output"]) - 1
                _require(event["round_index"] == state["round"] and event["batch_row"] == row
                         and event["past_tokens"] == length and event["past_width"] == past_width
                         and event["source_round_index"] == state["source_round"], "Cache check source/round/row differs")
                _require(event["comparison"] == "all_layers_packed_logical_kv_vs_source_prefix_and_kept_queries",
                         "Cache comparison does not cover the complete logical KV")
                actual = _layers(event["observed_cache_layers"], length, state["layers"])
                _require(event["bitwise_equal"] is True and event["expected_cache_layers"] == state["layers"]
                         and actual == state["layers"], "Gathered/packed all-layer KV hash chain differs")
                cache_count += 1
                gathered_count += int(state["source_round"] >= 0)
            for row, key in enumerate(active):
                state, raw_trace = states[key], call["requests"][row]
                event = take("verification", generation, key)
                context = state["prompt"] + state["output"]
                count = len(event["tree_tokens"])
                _require(event["round_index"] == state["round"] and event["batch_row"] == row
                         and event["past_tokens"] == len(context) - 1 and event["past_width"] == past_width
                         and event["query_tokens"] == count and count <= width
                         and event["context_length"] == len(context) and event["context_sha256"] == _digest(context),
                         "Verification context/round/physical-row differs from committed history")
                _require(event["target_input_shape"] == call["input_shape"]
                         and event["target_attention_shape"] == call["attention_shape"]
                         and event["target_position_shape"] == call["position_shape"], "Audit/raw target geometry differs")
                tokens, committed, accepted, kept = _ancestry(event)
                _require(tokens[0] == context[-1], "Proposal root differs from pending request token")
                for name in ("batch_row", "past_tokens", "query_tokens", "tree_tokens", "tree_depths", "selected_path", "cached_path"):
                    _require(raw_trace[name] == event[name], f"Raw target trace differs from audit {name}")
                _require(raw_trace["committed"] == committed and raw_trace["proposed"] == count - 1
                         and raw_trace["accepted"] == min(accepted, len(committed)), "Raw target token accounting differs")
                _require(type(event["finished"]) is bool, "Missing request retirement observation")
                finished = event["finished"]
                state["output"].extend(committed)
                raw = turns[generation, key]
                _require(state["output"] == raw["token_ids"][:len(state["output"])]
                         and len(state["output"]) <= len(raw["token_ids"]), "Committed output differs from raw per-turn tokens")
                _require(finished == (len(state["output"]) == len(raw["token_ids"]))
                         and raw_trace["finish_reason"] == (raw["finish_reason"] if finished else None),
                         "Retirement differs from complete raw output")
                if finished:
                    _require(event["cache_status"] == "retired_no_gather" and event["expected_cache_layers"] is None,
                             "Retired request fabricated a final gather or omitted explicit retirement")
                    retirement_count += 1
                else:
                    _require(len(committed) == len(event["emitted_tokens"])
                             and event["cache_status"] == "awaiting_next_forward_check",
                             "Continuing request omitted committed output or next-forward cache proof")
                    state["layers"] = _layers(event["expected_cache_layers"], len(context) - 1 + len(kept), state["layers"])
                state["retired"], state["source_round"] = finished, state["round"]
                state["round"] += 1
                state["accepted"].append(min(accepted, len(committed)))
                state["proposed"].append(count - 1)
                verification_count += 1
            _require(width == max(row["query_tokens"] for row in call["requests"]), "Raw query padding exceeds actual proposal width")
        for key, state in states.items():
            raw = turns[generation, key]
            _require(state["retired"] and state["output"] == raw["token_ids"], "Request ended with missing verification or pending gather")
            _require(raw["verification_rounds"] == state["round"] and raw["acceptance_lengths"] == state["accepted"]
                     and raw["proposed_lengths"] == state["proposed"]
                     and raw["accepted_draft_tokens"] == sum(state["accepted"]), "Raw turn proposal/acceptance totals differ")
        completion = take("generation_completed", generation)
        _require(completion["request_ids"] == [key for key in question_ids if expected[key] > generation],
                 "Generation completion request set differs")
    _require(cursor == len(events), "Extra events after complete raw generations")
    _require(audit["completed_generations"] == generations and audit["verification_rounds"] == verification_count
             and audit["cache_checks"] == cache_count and audit.get("event_count", len(events)) == len(events),
             "Audit summary counts disagree with replay")
    return {"questions": len(questions), "turns": len(turns), "generations": generations,
            "verification_rounds": verification_count, "cache_checks": cache_count,
            "observed_post_gather_checks": gathered_count, "explicit_retirements_without_gather": retirement_count,
            "target_cache_layers": layer_count, "events": len(events)}


def verify_lookahead_audit(audit, record):
    """Replay already-bound JSON; return a failure instead of accepting claims."""
    try:
        return {"passed": True, "reasons": [], "details": _verify(audit, record)}
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
        return {"passed": False, "reasons": [f"Lookahead audit replay: {error}"], "details": {}}
