"""Opt-in Recycling evidence collection; never a benchmark or promotion gate.

This context inspects the existing adapter without replacing its algorithm. CPU
copies and synchronization deliberately make its timings unsuitable for metrics.
Use ``with RecyclingAudit(adapter, model=target, scope=label) as audit`` and save
``audit.report()`` beside the diagnostic trace. A ``sink(event)`` callback can
persist each event before the next inference step. Production files are unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch


def _hash(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def _tensor_hash(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


def all_logits_finite(value, max_elements=1 << 20):
    """Evaluate the original all-finite predicate with bounded temporaries.

    ``narrow`` creates views even for strided input. Splitting views rather than
    flattening avoids a full-sized contiguous copy, and each isfinite operation
    sees at most max_elements values. This observer-only scan changes neither
    logits nor the adapter's computations; it may synchronize more often.
    """
    if type(max_elements) is not int or max_elements < 1:
        raise ValueError("The finiteness scan needs a positive element bound")
    pending = [value.detach()]
    while pending:
        part = pending.pop()
        if part.numel() <= max_elements:
            if not bool(torch.isfinite(part).all()):
                return False
            continue
        axis = max(range(part.ndim), key=lambda index: part.shape[index])
        midpoint = part.shape[axis] // 2
        pending.append(part.narrow(axis, midpoint, part.shape[axis] - midpoint))
        pending.append(part.narrow(axis, 0, midpoint))
    return True


def _cycle(tokens, low=2, high=20):
    return any(len(tokens) >= 2 * n and tokens[-n:] == tokens[-2 * n:-n]
               for n in range(low, high + 1))


def _number(value):
    value = float(value)
    return value if math.isfinite(value) else str(value)


def ranked_logit_proof(row, limit=21):
    """Keep every possible winner across at most 20 suppressions, including ties."""
    scores = row.detach().cpu().double()
    if scores.ndim != 1 or limit < 21:
        raise ValueError("Escape proof requires one vocabulary row and at least 21 candidates")
    order = torch.argsort(scores, descending=True, stable=True)
    kept, omitted = order[:limit], order[limit:]
    boundary = None
    if len(omitted):
        highest = scores[omitted[0]]
        tied = omitted[scores[omitted] == highest]
        boundary = {"max_score": _number(highest),
                    "lowest_token_id_at_max": int(tied.min()) if len(tied) else None}
    return {"vocab_size": len(scores), "dtype": str(row.dtype), "shape": list(row.shape),
            "raw_logits_sha256": _tensor_hash(row),
            "finite_count": int(torch.isfinite(scores).sum()),
            "nan_count": int(torch.isnan(scores).sum()),
            "candidates": [{"token_id": int(i), "score": _number(scores[i])} for i in kept],
            "omitted_count": len(omitted), "omitted_boundary": boundary,
            "tie_rule": "maximum score, then lowest vocabulary token ID"}


def _ranked_argmax(proof, suppressed):
    vocab = proof["vocab_size"]
    candidates = proof["candidates"]
    ids = [item["token_id"] for item in candidates]
    if (type(vocab) is not int or vocab < 1 or len(set(ids)) != len(ids)
            or any(type(i) is not int or not 0 <= i < vocab for i in ids)
            or len(ids) < min(vocab, 21)
            or len(ids) + proof["omitted_count"] != vocab or proof["nan_count"]):
        raise ValueError("Malformed ranked-logit evidence")
    values = [(float(item["score"]), item["token_id"]) for item in candidates]
    if values != sorted(values, key=lambda pair: (-pair[0], pair[1])):
        raise ValueError("Ranked candidates violate score/tie ordering")
    scored = [(float("-inf") if token in suppressed else score, token) for score, token in values]
    winner_score, winner_id = min(scored, key=lambda pair: (-pair[0], pair[1]))
    if proof["omitted_count"]:
        bound = proof["omitted_boundary"]
        boundary_score = float(bound["max_score"])
        boundary_id = bound["lowest_token_id_at_max"]
        if (boundary_id is None or not 0 <= boundary_id < vocab or boundary_id in ids
                or winner_score < boundary_score
                or (winner_score == boundary_score and winner_id > boundary_id)):
            raise ValueError("An omitted logit could beat the recorded candidate")
    elif proof["omitted_boundary"] is not None:
        raise ValueError("Unexpected omitted boundary")
    return winner_id


def replay_verification(event):
    """Pure replay of emitted tokens, ordered suppressions, and accepted prefixes.

    This validates the captured evidence, not its provenance: callers must bind
    the artifact to a trusted diagnostic source/trace before using it elsewhere.
    """
    try:
        draft, predictions = event["draft_tokens"], event["argmax_token_ids"]
        if len(predictions) != len(draft) + 1:
            raise ValueError("Verification did not preserve all query positions")
        accepted = 0
        while accepted < len(draft) and draft[accepted] == predictions[accepted]:
            accepted += 1
        base = draft[:accepted] + [predictions[accepted]]
        context = event["generated_context_before"][-50:]
        safe, escape = [], None
        for position, token in enumerate(base):
            if not _cycle(context + safe + [token]):
                safe.append(token)
                continue
            proof = event["escape_logits"]
            if event["escape_verification_row"] != position:
                raise ValueError("Wrong verification row for first cyclic token")
            suppressed = []
            candidate = _ranked_argmax(proof, suppressed)
            if candidate != predictions[position]:
                raise ValueError("Raw ranked argmax differs from verification prediction")
            if not draft:
                for _ in range(20):
                    if not _cycle(context + safe + [candidate]):
                        break
                    suppressed.append(candidate)
                    candidate = _ranked_argmax(proof, suppressed)
            else:
                for _ in range(20):
                    candidate = _ranked_argmax(proof, suppressed)
                    if not _cycle(context + safe + [candidate]):
                        break
                    suppressed.append(candidate)
            escape = {"phase": "post_acceptance" if draft else "fallback",
                      "output_offset": position, "original_token": token,
                      "replacement_token": candidate, "suppressed_token_ids": suppressed}
            safe.append(candidate)
            break
        committed_acceptance = min(accepted, len(safe) - 1) if escape else accepted
        actual = event["result"]
        checks = {"tokens": actual["tokens"] == safe,
                  "raw_acceptance": actual["raw_accepted_draft_tokens"] == accepted,
                  "committed_acceptance": actual["accepted_draft_tokens"] == committed_acceptance,
                  "ordered_escape": actual["cycle_escape"] == escape}
        if escape:
            prefix = event["generated_prefix_before_escape"]
            checks["escape_prefix"] = (len(prefix) == event["generated_length_before"] + escape["output_offset"]
                                        and prefix[-len(context + safe[:-1]):] == context + safe[:-1]
                                        and _hash(prefix[:event["generated_length_before"]]) ==
                                        event["generated_history_sha256"])
        return {"passed": all(checks.values()), "checks": checks,
                "expected_tokens": safe, "expected_escape": escape}
    except (KeyError, TypeError, ValueError, IndexError) as error:
        return {"passed": False, "error": str(error)}


class RecyclingAudit:
    """Temporarily observe one adapter instance, restoring all methods on exit."""

    METHODS = ("reset", "seed", "verify", "commit", "propose", "release", "should_stop")

    def __init__(self, adapter, *, model=None, scope="diagnostic", sink=None):
        if getattr(adapter, "method", None) != "recycling":
            raise ValueError("RecyclingAudit requires the Recycling adapter")
        self.adapter, self.model, self.scope, self.sink = adapter, model, str(scope), sink
        self.events, self.generation, self.rounds = [], -1, {}
        self._prefill, self._prefill_used = None, set()
        self._original, self._hook = {}, None
        self._active = False

    def _emit(self, event):
        event.update(event_index=len(self.events), scope=self.scope, generation=self.generation)
        self.events.append(event)
        if self.sink is not None:
            self.sink(event)

    def _snapshot(self):
        return {key: {"adjacency": state.adjacency.detach().cpu().clone(),
                      "history": list(state.generated), "state_id": id(state),
                      "storage_id": state.adjacency.untyped_storage().data_ptr()}
                for key, state in self.adapter._requests.items()}

    @staticmethod
    def _summary(states):
        return {key: {"adjacency_sha256": _tensor_hash(state["adjacency"]),
                      "history_sha256": _hash(state["history"]), "history_length": len(state["history"]),
                      "state_identity": _hash(str(state["state_id"])),
                      "adjacency_storage_identity": _hash(str(state["storage_id"]))}
                for key, state in states.items()}

    def _isolation(self, before, after, request_id):
        unchanged = all(key in after and state["history"] == after[key]["history"]
                        and torch.equal(state["adjacency"], after[key]["adjacency"])
                        for key, state in before.items() if key != request_id)
        unexpected = set(after) - set(before) - {request_id}
        distinct = all(len({state[field] for state in after.values()}) == len(after)
                       for field in ("state_id", "storage_id"))
        return {"other_requests_unchanged": unchanged and not unexpected,
                "distinct_live_states_and_adjacency_storage": distinct,
                "before": self._summary(before), "after": self._summary(after)}

    def _forward(self, module, args, kwargs, output):
        if kwargs.get("past_key_values") is not None:
            return
        ids = kwargs.get("input_ids", args[0] if args else None)
        mask = kwargs.get("attention_mask")
        if ids is None or mask is None or ids.ndim != 2 or mask.ndim != 2:
            self._prefill = None
            return
        ids, mask = ids.detach().cpu(), mask.detach().cpu().bool()
        self._prefill_used = set()
        self._prefill = {"input_shape": list(ids.shape), "logits_shape": list(output.logits.shape),
                         "rows": [{"prompt_ids": ids[row][mask[row]].tolist(),
                                   "first_token": int(output.logits[row, -1].argmax()),
                                   "offset": int((~mask[row]).sum()),
                                   "left_padding_valid": bool(mask[row, -1]) and
                                   mask[row].tolist() == ([False] * int((~mask[row]).sum()) +
                                                         [True] * int(mask[row].sum()))}
                                  for row in range(ids.shape[0])]}
        self._emit({"operation": "prefill", **self._prefill,
                    "logits_dtype": str(output.logits.dtype),
                    "raw_logits_sha256": _tensor_hash(output.logits),
                    "logits_numel": output.logits.numel(),
                    "all_logits_finite": all_logits_finite(output.logits)})

    def _seed_alignment(self, prompt, logits):
        if self._prefill is None:
            return {"available": False, "passed": False, "reason": "Target prefill observer not attached/available"}
        candidates = [index for index, row in enumerate(self._prefill["rows"])
                      if index not in self._prefill_used and row["prompt_ids"] == prompt]
        result = {"available": True, "candidate_rows": candidates,
                  "target_input_shape": self._prefill["input_shape"],
                  "target_logits_shape": self._prefill["logits_shape"], "passed": False}
        if len(candidates) == 1:
            index = candidates[0]
            self._prefill_used.add(index)
            row = self._prefill["rows"][index]
            result.update(target_row=index, unpadded_offset=row["offset"],
                          unpadded_token_count=len(prompt), left_padding_valid=row["left_padding_valid"],
                          passed=row["left_padding_valid"] and
                          self._prefill["logits_shape"] == self._prefill["input_shape"] + [self.adapter.vocab_size]
                          and list(logits.shape) == [len(prompt), self.adapter.vocab_size])
        return result

    def _updates(self, before, after, request_id, token_ids, logits):
        topk = logits.detach().topk(self.adapter.matrix_top_k, dim=-1).indices.cpu()
        previous = before[request_id]["adjacency"] if request_id in before else torch.zeros_like(after[request_id]["adjacency"])
        expected = previous.clone()
        last = {int(token): index for index, token in enumerate(token_ids)}
        updates = []
        for token, index in last.items():
            expected[token] = topk[index]
            updates.append({"token_id": token, "last_input_position": index,
                            "topk_token_ids": topk[index].tolist()})
        return {"duplicate_policy": "last occurrence wins", "input_token_count": len(token_ids),
                "unique_input_tokens": len(last), "rows": updates,
                "expected_adjacency_sha256": _tensor_hash(expected),
                "actual_adjacency_sha256": _tensor_hash(after[request_id]["adjacency"]),
                "passed": torch.equal(expected, after[request_id]["adjacency"])}

    def _call(self, name, *args, **kwargs):
        # Existing methods are called once, with their unchanged arguments.
        import inspect
        bound = inspect.signature(self._original[name]).bind(*args, **kwargs)
        values = bound.arguments
        request_id = values.get("request_id")
        before = self._snapshot()
        raw_logits = values.get("logits", values.get("prefill_logits"))
        raw_hash_before = _tensor_hash(raw_logits) if raw_logits is not None else None
        result = self._original[name](*args, **kwargs)
        after = self._snapshot()
        event = {"operation": name, "request_id": request_id,
                 "round_index": self.rounds.get(request_id, 0),
                 "isolation": self._isolation(before, after, request_id)}
        if raw_logits is not None:
            event.update(raw_logits_sha256_before=raw_hash_before,
                         input_logits_unchanged=raw_hash_before == _tensor_hash(raw_logits),
                         logits_numel=raw_logits.numel(),
                         all_logits_finite=all_logits_finite(raw_logits))
        if name == "reset":
            self.generation += 1
            self.rounds.clear()
            self._prefill, self._prefill_used = None, set()
            event["reset_empty"] = not after
            event["isolation"] = {"expected_all_requests_released": not after}
        elif name == "seed":
            prompt, logits = list(values["prompt_ids"]), values["prefill_logits"]
            event.update(prompt_token_ids=prompt, prompt_ids_sha256=_hash(prompt), prompt_token_count=len(prompt),
                         logits_shape=list(logits.shape), logits_dtype=str(logits.dtype),
                         raw_logits_sha256=_tensor_hash(logits), first_token=int(values["first_token"]),
                         prefill_alignment=self._seed_alignment(prompt, logits),
                         adjacency_update=self._updates(before, after, request_id, prompt, logits),
                         history_seeded=after[request_id]["history"] == [int(values["first_token"])])
            self.rounds[request_id] = 0
        elif name == "verify":
            draft, logits = list(values["draft_tokens"]), values["logits"]
            generated = before[request_id]["history"]
            event.update(draft_tokens=draft, query_token_ids=[generated[-1]] + draft,
                         logits_shape=list(logits.shape), logits_dtype=str(logits.dtype),
                         raw_logits_sha256=_tensor_hash(logits),
                         argmax_token_ids=logits.argmax(-1).tolist(),
                         generated_length_before=len(generated), generated_context_before=generated[-50:],
                         generated_history_sha256=_hash(generated),
                         history_unchanged=after[request_id]["history"] == generated,
                         adjacency_update=self._updates(before, after, request_id, [generated[-1]] + draft, logits),
                         result={"tokens": list(result.tokens), "accepted_draft_tokens": result.accepted_draft_tokens,
                                 "raw_accepted_draft_tokens": result.raw_accepted_draft_tokens,
                                 "cycle_escape": result.cycle_escape})
            if result.cycle_escape is not None:
                offset = result.cycle_escape["output_offset"]
                event.update(escape_verification_row=offset, escape_logits=ranked_logit_proof(logits[offset]),
                             generated_prefix_before_escape=generated + list(result.tokens[:offset]))
            event["independent_replay"] = replay_verification(event)
            self.rounds[request_id] = self.rounds.get(request_id, 0) + 1
        elif name == "commit":
            tokens = [int(token) for token in values["emitted_tokens"]]
            event.update(emitted_token_ids=tokens,
                         history_append_exact=after[request_id]["history"] == before[request_id]["history"] + tokens,
                         own_adjacency_unchanged=torch.equal(before[request_id]["adjacency"], after[request_id]["adjacency"]))
        elif name == "propose":
            state, expected = before[request_id], []
            current = state["history"][-1]
            recent = state["history"][-self.adapter.draft_len * 5:]
            for _ in range(self.adapter.draft_len):
                token = int(state["adjacency"][current, 0])
                if token in (0, self.adapter.image_token_id) or _cycle(recent + expected + [token], 1, 10):
                    break
                expected.append(token)
                current = token
            event.update(proposed_token_ids=list(result), independent_proposal=expected,
                         proposal_matches=list(result) == expected,
                         own_state_unchanged=self._summary(before).get(request_id) == self._summary(after).get(request_id))
        elif name == "should_stop":
            tokens = before[request_id]["history"]
            expected = len(tokens) >= 50 and any(tokens[-5 * n:] == tokens[-n:] * 5
                        for n in range(1, min(64, len(tokens) // 5) + 1))
            event.update(stop=bool(result), independent_stop=expected, stop_matches=bool(result) == expected,
                         own_state_unchanged=self._summary(before).get(request_id) == self._summary(after).get(request_id))
        elif name == "release":
            event["request_released"] = request_id not in after
        self._emit(event)
        return result

    def __enter__(self):
        if self._active or any(name in self.adapter.__dict__ for name in self.METHODS):
            raise ValueError("Adapter audit cannot nest or replace existing instance overrides")
        self._active = True
        try:
            for name in self.METHODS:
                self._original[name] = getattr(self.adapter, name)
                setattr(self.adapter, name, lambda *args, _name=name, **kwargs: self._call(_name, *args, **kwargs))
            if self.model is not None:
                self._hook = self.model.register_forward_hook(self._forward, with_kwargs=True)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exception):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        for name in self._original:
            delattr(self.adapter, name)
        self._original.clear()
        self._active = False

    def report(self):
        import inspect
        source = Path(__file__)
        adapter_source = Path(inspect.getfile(type(self.adapter)))
        seeds = [event for event in self.events if event["operation"] == "seed"]
        verified = [event for event in self.events if event["operation"] == "verify"]
        isolated = [event["isolation"] for event in self.events if "isolation" in event and event["operation"] != "reset"]
        checks = {"seed_count": len(seeds), "verification_count": len(verified),
                  "escape_count": sum(event["result"]["cycle_escape"] is not None for event in verified),
                  "prefill_alignment_passed": bool(seeds) and all(event["prefill_alignment"]["passed"] for event in seeds),
                  "adjacency_updates_passed": bool(seeds) and all(event["adjacency_update"]["passed"] for event in seeds + verified),
                  "request_isolation_passed": bool(isolated) and all(value["other_requests_unchanged"] and
                        value["distinct_live_states_and_adjacency_storage"] for value in isolated),
                  "verification_replay_passed": bool(verified) and all(event["independent_replay"]["passed"] for event in verified),
                  "raw_logits_finite": bool(seeds) and all(event["all_logits_finite"] for event in seeds + verified),
                  "input_logits_unchanged": all(event.get("input_logits_unchanged", True) for event in self.events)}
        return {"schema_version": 1, "kind": "recycling_adapter_diagnostic_audit",
                "diagnostic_only": True, "performance_measurements": False,
                "scope": self.scope, "adapter_metadata": dict(getattr(self.adapter, "metadata", {})),
                "parameters": {key: getattr(self.adapter, key) for key in
                               ("vocab_size", "matrix_top_k", "draft_len", "image_token_id")},
                "audit_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "adapter_source_sha256": hashlib.sha256(adapter_source.read_bytes()).hexdigest(),
                "checks": checks,
                "event_count": len(self.events), "events": self.events,
                "limitations": ["Observer copies/synchronizes tensors; timings are diagnostic only.",
                                "This evidence is not a numerical certificate or performance gate.",
                                "Rank replay is independently checked; raw-logit provenance remains bound to this diagnostic.",
                                "Identical prompt IDs can make prefill row identity ambiguous; the observer reports that explicitly."]}
