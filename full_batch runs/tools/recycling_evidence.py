"""Pure replay of a content-bound Recycling observer sidecar and raw cohort.

No Torch, model, filesystem, or accelerator access. The caller verifies source,
artifact, journal, and identity bindings. Captured raw-logit hashes/top-k rows
remain observations from that bound source; this replay checks their structural
consistency and independently reconstructs state, proposals, and escape choices.
"""
import hashlib
import json
import math
import re
import struct


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _cycle(tokens, low=2, high=20):
    return any(len(tokens) >= 2 * n and tokens[-n:] == tokens[-2 * n:-n]
               for n in range(low, high + 1))


def _guard(tokens):
    return len(tokens) >= 50 and any(tokens[-5 * n:] == tokens[-n:] * 5
            for n in range(1, min(64, len(tokens) // 5) + 1))


def _argmax(proof, suppressed, vocab):
    _require(proof["vocab_size"] == vocab and proof["shape"] == [vocab], "Escape vocabulary/row shape differs")
    _require(proof["finite_count"] == vocab and proof["nan_count"] == 0 and _sha(proof["raw_logits_sha256"]),
             "Escape logit row lacks finite/raw-hash evidence")
    candidates = proof["candidates"]
    ids = [item["token_id"] for item in candidates]
    _require(len(ids) >= min(vocab, 21) and len(set(ids)) == len(ids)
             and all(type(token) is int and 0 <= token < vocab for token in ids)
             and len(ids) + proof["omitted_count"] == vocab, "Incomplete or invalid ranked candidates")
    ranked = [(float(item["score"]), item["token_id"]) for item in candidates]
    _require(all(math.isfinite(score) for score, _ in ranked)
             and ranked == sorted(ranked, key=lambda pair: (-pair[0], pair[1])), "Invalid score/tie ordering")
    winner = min(((float("-inf") if token in suppressed else score, token) for score, token in ranked),
                 key=lambda pair: (-pair[0], pair[1]))
    if proof["omitted_count"]:
        boundary = proof["omitted_boundary"]
        score, token = float(boundary["max_score"]), boundary["lowest_token_id_at_max"]
        _require(math.isfinite(score) and type(token) is int and 0 <= token < vocab and token not in ids,
                 "Invalid omitted-score boundary")
        _require(winner[0] > score or (winner[0] == score and winner[1] < token),
                 "An omitted candidate can win after suppression")
    else:
        _require(proof["omitted_boundary"] is None, "Unexpected omitted-score boundary")
    return winner[1]


def _verify_tokens(event, history, vocab):
    draft, predictions = event["draft_tokens"], event["argmax_token_ids"]
    _require(len(predictions) == len(draft) + 1, "Missing verification prediction")
    accepted = 0
    while accepted < len(draft) and draft[accepted] == predictions[accepted]:
        accepted += 1
    base = draft[:accepted] + [predictions[accepted]]
    safe, escape = [], None
    for position, token in enumerate(base):
        if not _cycle(history[-50:] + safe + [token]):
            safe.append(token)
            continue
        _require(event["escape_verification_row"] == position, "Wrong first cyclic verification row")
        proof = event["escape_logits"]
        _require(proof["dtype"] == event["logits_dtype"], "Escape row precision differs")
        suppressed = []
        candidate = _argmax(proof, suppressed, vocab)
        _require(candidate == predictions[position], "Ranked raw argmax differs from prediction")
        if not draft:
            for _ in range(20):
                if not _cycle(history[-50:] + safe + [candidate]):
                    break
                suppressed.append(candidate)
                candidate = _argmax(proof, suppressed, vocab)
        else:
            for _ in range(20):
                candidate = _argmax(proof, suppressed, vocab)
                if not _cycle(history[-50:] + safe + [candidate]):
                    break
                suppressed.append(candidate)
        escape = {"phase": "post_acceptance" if draft else "fallback", "output_offset": position,
                  "original_token": token, "replacement_token": candidate, "suppressed_token_ids": suppressed}
        _require(event["generated_prefix_before_escape"] == history + safe, "Escape prefix differs from reconstructed history")
        safe.append(candidate)
        break
    expected = {"tokens": safe, "raw_accepted_draft_tokens": accepted,
                "accepted_draft_tokens": min(accepted, len(safe) - 1) if escape else accepted,
                "cycle_escape": escape}
    _require(event["result"] == expected, "Recorded verification/escape differs from independent replay")
    return expected


class _Replay:
    def __init__(self, audit, record):
        self.audit, self.record = audit, record
        self.parameters = audit["parameters"]
        self.vocab, self.topk = self.parameters["vocab_size"], self.parameters["matrix_top_k"]
        self.draft_len, self.image = self.parameters["draft_len"], self.parameters["image_token_id"]
        _require(type(self.vocab) is int and type(self.topk) is int and 1 <= self.topk <= self.vocab
                 and type(self.draft_len) is int and self.draft_len > 0, "Invalid adapter parameters")
        self.maximum, self.stops = audit["max_new_tokens"], set(audit["stop_ids"])
        _require(type(self.maximum) is int and self.maximum > 0, "Invalid output limit")
        self.ids = audit["request_ids"]
        _require(len(set(self.ids)) == len(self.ids) and self.ids, "Duplicate/empty cohort request IDs")
        questions = record["questions"]
        _require([row["question_id"] for row in questions] == self.ids, "Audit/raw question order differs")
        self.raw = {}
        for row in questions:
            key = row["question_id"]
            _require(len(row["turns"]) == audit["expected_turns_by_question"][key] == row["expected_turns"],
                     "Question turn count differs")
            for index, turn in enumerate(row["turns"]):
                _require(turn["request_id"] == key and turn["turn_index"] == index, "Raw turn identity differs")
                self.raw[index, key] = turn
        self.generations = max(index for index, _ in self.raw) + 1
        self.prefills, self.trace_rows = {}, {}
        for call in record["trace"]:
            turn = call.get("turn_index", 0)
            if call["phase"] == "prefill":
                _require(turn not in self.prefills, "Duplicate target prefill for a turn")
                self.prefills[turn] = call
            elif call["phase"] == "verify":
                _require(call["active_sequence_count"] == len(call["request_ids"]) == call["input_shape"][0],
                         "Target verification active count/shape differs")
                _require([row["request_id"] for row in call["requests"]] == call["request_ids"], "Verification row IDs differ")
                for row in call["requests"]:
                    self.trace_rows.setdefault((turn, row["request_id"]), []).append(row)
        _require(set(self.prefills) == set(range(self.generations)), "Missing/extra target prefill turns")
        self.states, self.outputs, self.completed = {}, {}, set()
        self.generation, self.prefill = -1, None
        self.details = {"generations": self.generations, "questions": len(self.ids), "turns": len(self.raw),
                        "seed_count": 0, "verification_count": 0, "escape_count": 0,
                        "adjacency_updates": 0, "events_checked": 0}

    def _ids(self, values):
        _require(isinstance(values, list) and all(type(token) is int and 0 <= token < self.vocab for token in values),
                 "Invalid vocabulary token IDs")

    def _snapshot(self, actual):
        _require(set(actual) == set(self.states), "Live request set changed unexpectedly")
        identities, storages = set(), set()
        for key, state in self.states.items():
            saved = actual[key]
            _require(saved["adjacency_sha256"] == state["adjacency_sha256"]
                     and saved["history_sha256"] == _digest(state["history"])
                     and saved["history_length"] == len(state["history"]), "Request adjacency/history snapshot differs")
            for field, seen in (("state_identity", identities), ("adjacency_storage_identity", storages)):
                value = saved[field]
                _require(_sha(value) and value not in seen, "Request state/storage aliases another live request")
                seen.add(value)
                if field in state:
                    _require(state[field] == value, "Live request state/storage identity changed")
                else:
                    state[field] = value

    def _logits(self, event, shape):
        _require(event["logits_shape"] == shape and event["logits_numel"] == math.prod(shape), "Raw logit shape/coverage differs")
        _require(event["logits_dtype"] in {"torch.float32", "torch.bfloat16"}
                 and event["all_logits_finite"] is True and _sha(event["raw_logits_sha256"]),
                 "Missing finite raw-logit evidence")
        if event["operation"] != "prefill":
            _require(event["raw_logits_sha256_before"] == event["raw_logits_sha256"]
                     and event["input_logits_unchanged"] is True, "Adapter changed raw target logits")

    def _update(self, event, key, token_ids):
        update, state = event["adjacency_update"], self.states[key]
        last = {token: index for index, token in enumerate(token_ids)}
        _require(update["duplicate_policy"] == "last occurrence wins"
                 and update["input_token_count"] == len(token_ids) and update["unique_input_tokens"] == len(last),
                 "Adjacency update token coverage differs")
        _require([row["token_id"] for row in update["rows"]] == list(last), "Adjacency update rows omit/reorder a token")
        for row in update["rows"]:
            token, topk = row["token_id"], row["topk_token_ids"]
            self._ids(topk)
            _require(row["last_input_position"] == last[token] and len(topk) == self.topk
                     and len(set(topk)) == self.topk, "Adjacency last-position/top-k differs")
            offset = token * self.topk * 8
            state["adjacency"][offset:offset + self.topk * 8] = struct.pack("<" + "q" * self.topk, *topk)
        state["adjacency_sha256"] = hashlib.sha256(state["adjacency"]).hexdigest()
        _require(update["actual_adjacency_sha256"] == update["expected_adjacency_sha256"] == state["adjacency_sha256"],
                 "Complete adjacency digest differs from reconstructed top-k rows")
        self.details["adjacency_updates"] += 1

    def _finish(self, key):
        out, raw = self.outputs[key], self.raw[self.generation, key]
        expected = {"token_ids": out["history"], "new_tokens": len(out["history"]), "finish_reason": out["finish"],
                    "accepted_draft_tokens": sum(out["accepted"]), "verification_rounds": len(out["accepted"]),
                    "acceptance_lengths": out["accepted"], "proposed_lengths": out["proposed"],
                    "raw_acceptance_lengths": out["raw_accepted"], "raw_accepted_draft_tokens": sum(out["raw_accepted"]),
                    "cycle_escapes": out["escapes"], "repetition_guard": out["guard"]}
        _require(out["finish"] is not None, "Request released before it finished")
        _require(all(raw.get(field) == value for field, value in expected.items()), "Raw turn output/accounting differs from replay")
        _require(len(self.trace_rows.get((self.generation, key), [])) == len(out["accepted"]), "Verification trace round count differs")
        self.completed.add((self.generation, key))

    def _terminal(self, history):
        return "eos" if history[-1] in self.stops else "length" if len(history) >= self.maximum else None

    def event(self, event):
        op, key = event["operation"], event.get("request_id")
        _require(event["event_index"] == self.details["events_checked"] and event["scope"] == self.audit["scope"],
                 "Event order/scope differs")
        if op == "reset":
            _require(not self.states and (self.generation < 0 or self.prefill is not None), "Reset discarded unfinished request state")
            if self.generation >= 0:
                _require(all((self.generation, q) in self.completed for q in self.outputs), "Reset precedes complete turn accounting")
            self.generation += 1
            _require(self.generation < self.generations and event["generation"] == self.generation, "Reset/turn generation differs")
            self.outputs, self.prefill = {}, None
        else:
            _require(event["generation"] == self.generation and self.generation >= 0, "Event belongs to wrong generation")
            if op == "prefill":
                self._prefill_event(event)
            else:
                _require(self.prefill is not None and key in self.outputs, "Request operation precedes its prefill")
                self._snapshot(event["isolation"]["before"])
                self._request_event(event, key)
                self._snapshot(event["isolation"]["after"])
        self.details["events_checked"] += 1

    def _prefill_event(self, event):
        _require(self.prefill is None and not self.states, "Duplicate/in-place target prefill")
        expected_ids = [key for key in self.ids if (self.generation, key) in self.raw]
        trace = self.prefills[self.generation]
        shape = event["input_shape"]
        _require(trace["request_ids"] == expected_ids and trace["input_shape"] == shape
                 and trace["active_sequence_count"] == len(expected_ids) == shape[0], "Prefill request/shape binding differs")
        self._logits(event, shape + [self.vocab])
        _require(len(event["rows"]) == len(expected_ids), "Prefill omitted a request row")
        for index, (key, row) in enumerate(zip(expected_ids, event["rows"])):
            prompt, first = row["prompt_ids"], row["first_token"]
            self._ids(prompt)
            self._ids([first])
            _require(prompt and row["left_padding_valid"] is True and row["offset"] >= 0
                     and row["offset"] + len(prompt) == shape[1]
                     and trace["prompt_lengths"][index] == len(prompt), "Unpadded prefill length/offset differs")
            self.outputs[key] = {"history": [first], "finish": self._terminal([first]), "accepted": [],
                                 "raw_accepted": [], "proposed": [], "escapes": [], "guard": None,
                                 "prompt": prompt, "prefill_row": index}
            if self.outputs[key]["finish"]:
                self._finish(key)
        self.prefill = event

    def _request_event(self, event, key):
        op, out = event["operation"], self.outputs[key]
        _require(event["round_index"] == len(out["accepted"]) + (op == "commit"),
                 "Adapter round index differs")
        if op == "seed":
            _require(key not in self.states and not out["finish"] and len(out["history"]) == 1, "Unexpected/repeated seed")
            prompt, align = event["prompt_token_ids"], event["prefill_alignment"]
            _require(prompt == out["prompt"] and event["prompt_ids_sha256"] == _digest(prompt)
                     and event["prompt_token_count"] == len(prompt) and event["first_token"] == out["history"][0], "Seed prompt/first token differs")
            row, shape = out["prefill_row"], self.prefill["input_shape"]
            _require(align["available"] is True and align["candidate_rows"] == [row] and align["target_row"] == row
                     and align["target_input_shape"] == shape and align["target_logits_shape"] == shape + [self.vocab]
                     and align["unpadded_offset"] == self.prefill["rows"][row]["offset"]
                     and align["unpadded_token_count"] == len(prompt) and align["left_padding_valid"] is True,
                     "Seed is not the unique complete unpadded target row")
            self._logits(event, [len(prompt), self.vocab])
            matrix = bytearray(self.vocab * self.topk * 8)
            self.states[key] = {"history": out["history"], "adjacency": matrix,
                                "adjacency_sha256": hashlib.sha256(matrix).hexdigest(), "proposal": None, "pending": None}
            self._update(event, key, prompt)
            self.details["seed_count"] += 1
            return
        _require(key in self.states, "Operation targets a released/unseeded request")
        state = self.states[key]
        if op == "should_stop":
            stop = _guard(state["history"])
            _require(event["stop"] == stop and state["pending"] is None, "Repetition guard differs or runs before commit")
            if stop:
                out["finish"] = "upstream_recycling_repetition_guard"
                out["guard"] = {"generated_token_ids": list(out["history"]), "ngram_min": 1,
                                "ngram_max": 64, "min_repeats": 5, "min_generated_tokens": 50}
        elif op == "propose":
            _require(not out["finish"] and state["pending"] is None and state["proposal"] is None, "Proposal lifecycle differs")
            _require(not _guard(out["history"]), "Proposal bypasses the inherited repetition guard")
            current, expected = state["history"][-1], []
            recent = state["history"][-self.draft_len * 5:]
            for _ in range(self.draft_len):
                token = struct.unpack_from("<q", state["adjacency"], current * self.topk * 8)[0]
                if token in (0, self.image) or _cycle(recent + expected + [token], 1, 10):
                    break
                expected.append(token)
                current = token
            _require(event["proposed_token_ids"] == expected, "Adjacency-chain proposal differs")
            state["proposal"] = expected
        elif op == "verify":
            _require(not out["finish"] and state["pending"] is None and state["proposal"] is not None,
                     "Verification has no unique pending proposal")
            draft = event["draft_tokens"]
            _require(draft == state["proposal"] and event["query_token_ids"] == [state["history"][-1]] + draft,
                     "Verification query differs from pending proposal")
            self._ids(draft)
            self._ids(event["argmax_token_ids"])
            self._logits(event, [len(draft) + 1, self.vocab])
            _require(event["generated_length_before"] == len(out["history"])
                     and event["generated_context_before"] == out["history"][-50:]
                     and event["generated_history_sha256"] == _digest(out["history"]), "Verification history differs")
            self._update(event, key, [out["history"][-1]] + draft)
            state["pending"] = _verify_tokens(event, out["history"], self.vocab)
            self.details["verification_count"] += 1
            self.details["escape_count"] += state["pending"]["cycle_escape"] is not None
        elif op == "commit":
            pending = state["pending"]
            _require(pending is not None and not out["finish"], "Commit has no verification result")
            before, emitted, finish = list(out["history"]), [], None
            for token in pending["tokens"]:
                emitted.append(token)
                finish = self._terminal(before + emitted)
                if finish:
                    break
            _require(event["emitted_token_ids"] == emitted, "Commit is not exact EOS/length-truncated prefix")
            round_index = len(out["accepted"])
            escape = pending["cycle_escape"]
            if escape and escape["output_offset"] < len(emitted):
                offset = escape["output_offset"]
                escape = {**escape, "round_index": round_index, "output_token_index": len(before) + offset,
                          "generated_prefix_before_escape": before + pending["tokens"][:offset],
                          "substituted_token_ids": [escape["replacement_token"]]}
                out["escapes"].append(escape)
            else:
                escape = None
            accepted = min(pending["accepted_draft_tokens"], len(emitted))
            trace = self.trace_rows[self.generation, key][round_index]
            _require(trace["proposed"] == state["proposal"] and trace["query_tokens"] == len(state["proposal"]) + 1
                     and trace["committed"] == emitted and trace["accepted"] == accepted
                     and trace["raw_accepted"] == pending["raw_accepted_draft_tokens"]
                     and trace["finish_reason"] == finish and trace.get("cycle_escape") == escape,
                     "Target verification trace differs from replayed commit")
            out["history"].extend(emitted)
            out["finish"] = finish
            out["accepted"].append(accepted)
            out["raw_accepted"].append(pending["raw_accepted_draft_tokens"])
            out["proposed"].append(len(state["proposal"]))
            state["proposal"], state["pending"] = None, None
        elif op == "release":
            _require(state["pending"] is None and state["proposal"] is None, "Release discards an uncommitted proposal")
            self._finish(key)
            del self.states[key]
        else:
            raise ValueError(f"Unknown Recycling audit operation {op}")

    def run(self):
        _require(self.audit.get("diagnostic_only") is True and self.audit.get("status") == "completed"
                 and self.audit.get("method") == "recycling", "Audit is not a complete Recycling diagnostic")
        _require(len(self.audit["events"]) == self.audit["event_count"], "Audit event count differs")
        for event in self.audit["events"]:
            self.event(event)
        _require(self.generation + 1 == self.generations and not self.states
                 and self.completed == set(self.raw), "Incomplete generation/request lifecycle")
        return self.details


def verify_recycling_audit(audit, record):
    """Return independently replayed correctness; never accept summary booleans."""
    replay = None
    try:
        replay = _Replay(audit, record)
        return {"passed": True, "reasons": [], "details": replay.run()}
    except (ValueError, KeyError, TypeError, IndexError, struct.error, OverflowError) as error:
        return {"passed": False, "reasons": [str(error)],
                "details": dict(replay.details) if replay is not None else {}}
