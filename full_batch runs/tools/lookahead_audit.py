"""Diagnostic observations of released Lookahead ancestry and logical KV.

The adapter's proposal, storage-order verifier, and commit implementation run
unchanged. An invalid *used* path fails with a minimal reproduction; this audit
never substitutes a tree verifier. CPU snapshots and synchronization make all
observed timings diagnostic only. No engine/module globals are patched.
"""
from collections import deque
import hashlib
import json
from pathlib import Path

import torch


class LookaheadAuditError(ValueError):
    def __init__(self, message, reproduction):
        super().__init__(message)
        self.reproduction = reproduction


def derive_parents(tokens, mask, depths):
    """Independently reconstruct the unique ancestry represented by each row."""
    count = len(tokens)
    if not count or len(depths) != count or len(mask) != count or any(len(row) != count for row in mask):
        raise ValueError("Inconsistent proposal mask/token/depth shapes")
    if any(value not in (0, 1, False, True) for row in mask for value in row):
        raise ValueError("Proposal ancestry mask is not binary")
    parents = []
    for node, row in enumerate(mask):
        visible = {index for index, value in enumerate(row) if value}
        chain = sorted(visible, key=lambda index: depths[index])
        if (not chain or chain[0] != 0 or chain[-1] != node
                or [depths[index] for index in chain] != list(range(len(chain)))
                or depths[node] != len(chain) - 1):
            raise ValueError(f"Node {node} has no unique root-to-node ancestry")
        for offset, ancestor in enumerate(chain):
            if {index for index, value in enumerate(mask[ancestor]) if value} != set(chain[:offset + 1]):
                raise ValueError(f"Node {node} contains inconsistent ancestor {ancestor}")
        parents.append(chain[-2] if len(chain) > 1 else -1)
    return parents


def validate_committed_path(tokens, mask, depths, predictions, selected, committed):
    """Check precisely the query nodes whose logits/KV were actually used."""
    derive_parents(tokens, mask, depths)
    if not committed or len(selected) < len(committed):
        raise ValueError("Committed output has no corresponding selected query prefix")
    kept = selected[:len(committed)]
    if kept[0] != 0 or len(set(kept)) != len(kept):
        raise ValueError("Used query prefix must start at root and contain unique nodes")
    for offset, node in enumerate(kept):
        if type(node) is not int or not 0 <= node < len(tokens):
            raise ValueError(f"Used query node {node} is outside the proposal")
        visible = [index for index, value in enumerate(mask[node]) if value]
        if set(visible) != set(kept[:offset + 1]) or depths[node] != offset:
            raise ValueError(f"Used node {node} sees ancestors {visible}, expected committed chain {kept[:offset + 1]}")
        if committed[offset] != predictions[node]:
            raise ValueError(f"Committed token {offset} differs from its selected query prediction")
        if offset + 1 < len(kept) and tokens[kept[offset + 1]] != committed[offset]:
            raise ValueError(f"Used query node {kept[offset + 1]} is not the preceding committed token")
    return kept


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _tensor_parts(parts):
    """Hash a logical token-axis concatenation without retaining another KV."""
    first = parts[0]
    if first.ndim != 4 or first.shape[0] != 1 or any(
            part.ndim != 4 or part.shape[:2] != first.shape[:2] or part.shape[-1] != first.shape[-1]
            or part.dtype != first.dtype for part in parts):
        raise ValueError("Expected compatible single-request four-dimensional KV tensors")
    shape = [1, first.shape[1], sum(part.shape[-2] for part in parts), first.shape[-1]]
    metadata = {"shape": shape, "dtype": str(first.dtype)}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    # Standard KV order is batch/head/token/channel. Hash each head's pieces
    # in concatenation order, so gathered and packed tensors compare exactly.
    for head in range(first.shape[1]):
        for part in parts:
            data = part[0, head].detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
            digest.update(data)
    return {**metadata, "sha256": digest.hexdigest()}


def cache_manifest(cache, row, start, end, selected=None):
    """All layers, both K and V, including exact dtype and logical shape."""
    from engine import legacy
    layers = []
    for pair in legacy(cache):
        values = []
        for tensor in pair:
            parts = [tensor[row:row + 1, :, start:end]]
            if selected is not None:
                index = torch.as_tensor(selected, device=tensor.device, dtype=torch.long) + end
                parts.append(tensor[row:row + 1].index_select(-2, index))
            values.append(_tensor_parts(parts))
        if len(values) != 2:
            raise ValueError("Expected exactly key and value tensors per layer")
        layers.append(values)
    if not layers:
        raise ValueError("Target returned no cache layers")
    return layers


class LookaheadAudit:
    """Use ``with LookaheadAudit(adapter, engine=engine, scope=label)``.

    ``sink`` receives every complete JSON-serializable event, suitable for a
    durable JSONL writer. ``report()`` retains the same events and source hashes.
    Cache checks observe the next forward's packed logical rows: this validates
    gather plus packing jointly, without global hooks or a second model forward.
    """
    def __init__(self, adapter, *, engine, scope, sink=None):
        if getattr(adapter, "method", None) != "lookahead" or engine.adapter is not adapter:
            raise ValueError("LookaheadAudit requires the engine's actual Lookahead adapter")
        self.adapter, self.engine, self.scope, self.sink = adapter, engine, scope, sink
        self.events, self.failures, self.restores = [], [], []
        self.generation, self.completed_generations = -1, 0
        self.pending = deque()
        self.verifying = {}
        self.expected_cache = {}
        self.positions = {}
        self.rounds = {}
        self.context = None
        self.current_cache = None
        self.current_past_width = None
        self.current_remaining = set()
        self.active = False

    def _emit(self, kind, **fields):
        event = {"kind": kind, "scope": self.scope, "generation": self.generation,
                 "diagnostic_only": True, **fields}
        self.events.append(event)
        if self.sink is not None:
            self.sink(event)
        return event

    def _fail(self, message, record=None, **extra):
        reproduction = {key: value for key, value in (record or {}).items() if key != "source_cache"}
        reproduction.update(extra)
        event = self._emit("failure", reason=message, reproduction=reproduction)
        self.failures.append(event)
        raise LookaheadAuditError(message, reproduction)

    def _patch(self, owner, name, wrapper):
        exists, previous = name in owner.__dict__, owner.__dict__.get(name)
        self.restores.append((owner, name, exists, previous))
        setattr(owner, name, wrapper)

    def __enter__(self):
        if self.active or getattr(self.engine, "_lookahead_audit_active", False):
            raise ValueError("Lookahead audit contexts cannot overlap on one engine")
        self.active = True
        original_generate, original_forward = self.engine.generate, self.engine._forward
        original_propose, original_verify = self.adapter.propose, self.adapter.verify
        original_commit, original_release, original_reset = self.adapter.commit, self.adapter.release, self.adapter.reset

        def reset():
            result = original_reset()
            self.generation += 1
            self.pending.clear()
            self.verifying.clear()
            self.expected_cache.clear()
            self.positions.clear()
            self.rounds.clear()
            self.current_cache = None
            self.current_remaining.clear()
            return result

        def generate(inputs, request_ids, *args, **kwargs):
            if self.context is not None:
                raise ValueError("Lookahead diagnostic generation cannot overlap")
            self.context = {"request_ids": list(request_ids),
                            "input_ids": inputs["input_ids"], "attention_mask": inputs["attention_mask"]}
            failed_before = len(self.failures)
            try:
                result = original_generate(inputs, request_ids, *args, **kwargs)
                if self.pending or self.verifying or self.expected_cache:
                    self._fail("Generation ended with an omitted proposal, commit, or pending cache check",
                               pending_requests=list(self.expected_cache))
                self.completed_generations += 1
                self._emit("generation_completed", request_ids=list(request_ids))
                return result
            except BaseException as error:
                if len(self.failures) == failed_before:
                    self._emit("generation_interrupted", error_type=type(error).__name__, error=str(error),
                               pending_cache_requests=list(self.expected_cache))
                raise
            finally:
                self.context = None
                self.current_cache = None
                self.current_remaining.clear()

        def propose(request_id, hidden, full_ids, *args, **kwargs):
            proposal = original_propose(request_id, hidden, full_ids, *args, **kwargs)
            tokens, retrieve, mask, depths = proposal
            values = tokens.reshape(-1).tolist()
            record = {"request_id": request_id, "round_index": self.rounds.get(request_id, 0),
                      "context_token_ids": full_ids[0].tolist(), "tree_tokens": values,
                      "tree_mask": mask.reshape(len(values), len(values)).tolist(),
                      "tree_depths": depths.reshape(-1).tolist(), "retrieve_indices": retrieve.tolist()}
            try:
                record["tree_parents"] = derive_parents(values, record["tree_mask"], record["tree_depths"])
            except ValueError as error:
                self._fail(str(error), record)
            self.pending.append(record)
            return proposal

        def forward(**kwargs):
            attention = kwargs["attention_mask"]
            if attention.ndim == 4:
                self._before_verification(kwargs)
            result = original_forward(**kwargs)
            output = result[0]
            if attention.ndim == 2:
                self._prefill_source(kwargs, output.past_key_values)
            else:
                self.current_cache = output.past_key_values
                self.current_remaining = {record["request_id"] for record in self.pending}
            return result

        def verify(tree, predictions):
            result = original_verify(tree, predictions)
            if not self.pending:
                self._fail("Verification has no matching proposal")
            record = self.pending.popleft()
            if (tree.tokens.tolist() != record["tree_tokens"] or tree.mask.tolist() != record["tree_mask"]
                    or tree.positions.tolist() != record["tree_depths"]):
                self._fail("Verified tree differs from the captured proposal", record)
            emitted, accepted, selected = result
            record.update(predictions=list(predictions[:len(record["tree_tokens"])]),
                          emitted_tokens=list(emitted), accepted_draft_tokens=accepted, selected_path=list(selected))
            self.verifying[record["request_id"]] = record
            return result

        def commit(request_id, tokens, finished):
            record = self.verifying.pop(request_id, None)
            if record is None:
                self._fail("Committed output has no matching verification", request_id=request_id)
            if list(tokens) != record["emitted_tokens"][:len(tokens)]:
                self._fail("Committed output is not the verifier's EOS/length-truncated prefix", record)
            try:
                kept = validate_committed_path(record["tree_tokens"], record["tree_mask"], record["tree_depths"],
                                               record["predictions"], record["selected_path"], list(tokens))
            except ValueError as error:
                self._fail(str(error), record, committed_tokens=list(tokens), finished=finished,
                           cached_path=record["selected_path"][:len(tokens)])
            # The unchanged commit runs only after proving that the used query
            # prefix is valid; failures are diagnostics, never a replacement path.
            result = original_commit(request_id, tokens, finished)
            expectation = None
            if not finished:
                row, length, width = record["batch_row"], record["past_tokens"], self.current_past_width
                expectation = cache_manifest(self.current_cache, row, width - length, width, kept)
                self.expected_cache[request_id] = {"source_round_index": record["round_index"], "layers": expectation}
            else:
                self.expected_cache.pop(request_id, None)
            self.positions[request_id] += len(tokens)
            self.rounds[request_id] = record["round_index"] + 1
            public = {key: value for key, value in record.items() if key != "context_token_ids"}
            self._emit("verification", **public, context_length=len(record["context_token_ids"]),
                       context_sha256=_digest(record["context_token_ids"]), committed_tokens=list(tokens),
                       cached_path=kept, finished=bool(finished), ancestry_valid=True,
                       cache_status="retired_no_gather" if finished else "awaiting_next_forward_check",
                       expected_cache_layers=expectation)
            self.current_remaining.remove(request_id)
            if not self.current_remaining:
                self.current_cache = None
            return result

        def release(request_id):
            expected = self.expected_cache.pop(request_id, None)
            if expected is not None:
                # A prefill EOS retires without ever performing a verification.
                if expected["source_round_index"] != -1:
                    self._fail("Request retired with an omitted post-verification cache check", request_id=request_id)
                self._emit("prefill_retired_no_verification", request_id=request_id)
            return original_release(request_id)

        for owner, name, wrapper in ((self.engine, "_lookahead_audit_active", True),
                                    (self.engine, "generate", generate), (self.engine, "_forward", forward),
                                    (self.adapter, "reset", reset), (self.adapter, "propose", propose),
                                    (self.adapter, "verify", verify), (self.adapter, "commit", commit),
                                    (self.adapter, "release", release)):
            self._patch(owner, name, wrapper)
        return self

    def _prefill_source(self, kwargs, cache):
        if self.context is None:
            self._fail("Target prefill is outside a captured generation")
        width = kwargs["input_ids"].shape[1]
        for row, request_id in enumerate(self.context["request_ids"]):
            valid = kwargs["attention_mask"][row].bool()
            length = int(valid.sum())
            layers = cache_manifest(cache, row, width - length, width)
            self.expected_cache[request_id] = {"source_round_index": -1, "layers": layers}
            self.positions[request_id] = int(kwargs["position_ids"][:, row, valid].max()) + 1
            self._emit("prefill_source", request_id=request_id, batch_row=row, prompt_tokens=length,
                       prompt_token_ids=kwargs["input_ids"][row, valid].tolist(),
                       prompt_sha256=_digest(kwargs["input_ids"][row, valid].tolist()),
                       next_position=self.positions[request_id], expected_cache_layers=layers)

    def _before_verification(self, kwargs):
        records = list(self.pending)
        mask, ids, positions = kwargs["attention_mask"], kwargs["input_ids"], kwargs["position_ids"]
        width, past_width = ids.shape[1], mask.shape[-1] - ids.shape[1]
        if ids.shape[0] != len(records):
            self._fail("Target forward row count differs from pending requests")
        self.current_past_width = past_width
        for row, record in enumerate(records):
            request_id, tokens = record["request_id"], record["tree_tokens"]
            length, count = len(record["context_token_ids"]) - 1, len(tokens)
            record.update(batch_row=row, past_tokens=length, query_tokens=count,
                          target_input_shape=list(ids.shape), target_attention_shape=list(mask.shape),
                          target_position_shape=list(positions.shape), past_width=past_width)
            if length < 0 or length > past_width or count > width:
                self._fail("Logical past/query lengths exceed the actual target geometry", record)
            expected = self.expected_cache.pop(request_id, None)
            if expected is None:
                self._fail("Target request has no prior logical-cache source", record)
            actual = cache_manifest(kwargs["past_key_values"], row, past_width - length, past_width)
            equal = actual == expected["layers"]
            self._emit("cache_check", request_id=request_id, round_index=record["round_index"], batch_row=row,
                       past_tokens=length, past_width=past_width, source_round_index=expected["source_round_index"],
                       comparison="all_layers_packed_logical_kv_vs_source_prefix_and_kept_queries",
                       expected_cache_layers=expected["layers"], observed_cache_layers=actual, bitwise_equal=equal)
            if not equal:
                self._fail("Packed logical KV differs from its prior source prefix and kept queries", record)
            actual_tree = mask[row, 0, :count, past_width:past_width + count] == 0
            expected_tree = torch.tensor(record["tree_mask"], device=mask.device, dtype=torch.bool)
            expected_pos = torch.tensor(record["tree_depths"], device=positions.device) + self.positions[request_id]
            blocked = torch.finfo(mask.dtype).min
            if (ids[row, :count].tolist() != tokens or not torch.equal(actual_tree, expected_tree)
                    or not torch.equal(positions[:, row, :count], expected_pos.expand(3, -1))
                    or not bool((mask[row, 0, :count, past_width:past_width + count][~expected_tree] == blocked).all())
                    or not bool((mask[row, 0, :count, :past_width - length] == blocked).all())
                    or not bool((mask[row, 0, :count, past_width - length:past_width] == 0).all())
                    or not bool((mask[row, 0, :count, past_width + count:past_width + width] == blocked).all())):
                self._fail("Actual target tree mask, row tokens, padding, or positions differ from proposal ancestry", record)
            record["target_geometry_matches_proposal"] = True

    def __exit__(self, kind, error, tb):
        for owner, name, existed, previous in reversed(self.restores):
            if existed:
                setattr(owner, name, previous)
            else:
                delattr(owner, name)
        self.restores.clear()
        self.current_cache = None
        self.context = None
        self.active = False
        return False

    def report(self):
        source = Path(__file__)
        interrupted = any(event["kind"] == "generation_interrupted" for event in self.events)
        verified = [event for event in self.events if event["kind"] == "verification"]
        checks = [event for event in self.events if event["kind"] == "cache_check"]
        passed = not self.failures and not interrupted and self.completed_generations > 0
        return {"schema_version": 1, "audit": "lookahead_ancestry_and_logical_kv", "scope": self.scope,
                "diagnostic_only": True, "passed": passed, "status": "completed" if passed else "failed",
                "algorithm_changed": False, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "adapter_metadata": self.adapter.metadata, "completed_generations": self.completed_generations,
                "verification_rounds": len(verified), "cache_checks": len(checks),
                "cache_scope": "all_layers_next_forward_logical_kv; finished requests explicitly retire without gathering",
                "timing_semantics": "diagnostic_only_includes_CPU_snapshots_and_synchronization",
                "events": self.events}
