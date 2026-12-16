"""Shared target tree verification with request-local drafter and KV state.

The drafter preserves the pinned upstream topK proposal algorithm. Drafting is
per request; every active request participates in one target verification call.
This HF port uses explicit mRoPE positions and additive tree masks, not the
upstream batch-one custom cache. Cache packing/gathering is measured work.
"""
import time
from collections import Counter
from dataclasses import dataclass

import torch

from core import RequestState
from engine import extract_cache, legacy, pack_caches
from target_forward import last_token_logits


@dataclass
class TreeProposal:
    tokens: torch.Tensor
    paths: list[list[int]]
    mask: torch.Tensor
    positions: torch.Tensor


def normalize_tree(proposal, pending_token, device):
    """Validate upstream root/path conventions before trusting tree attention."""
    tokens, retrieve, mask, positions = proposal
    tokens = tokens.to(device=device, dtype=torch.long).reshape(-1)
    positions = positions.to(device=device, dtype=torch.long).reshape(-1)
    n = tokens.numel()
    if not n or positions.numel() != n or mask.numel() != n * n:
        raise ValueError("Inconsistent tree tensor shapes")
    raw_mask = mask.reshape(n, n)
    if not bool(((raw_mask == 0) | (raw_mask == 1)).all()):
        raise ValueError("Upstream tree mask must be binary, not additive")
    mask = raw_mask.to(device=device, dtype=torch.bool)
    if int(tokens[0]) != pending_token or int(positions[0]) != 0:
        raise ValueError("Tree root must be the request's pending token at depth zero")
    if retrieve.ndim != 2 or not retrieve.shape[0]:
        raise ValueError("Expected nonempty tree retrieval paths")
    paths = []
    seen = set()
    depths = positions.tolist()
    allowed = mask.tolist()
    for raw in retrieve.tolist():
        path = []
        padded = False
        for node in raw:
            if node == -1:
                padded = True
                continue
            if padded or node < 0 or node >= n or node in path:
                raise ValueError("Invalid tree path or non-trailing padding")
            path.append(node)
        if not path or path[0] != 0:
            raise ValueError("Every tree path must start at root zero")
        for depth, node in enumerate(path):
            if depths[node] != depth or {j for j, yes in enumerate(allowed[node]) if yes} != set(path[:depth + 1]):
                raise ValueError("Tree mask/positions disagree with path ancestry")
        seen.update(path)
        paths.append(path)
    if seen != set(range(n)):
        raise ValueError("Tree paths must cover all proposed nodes")
    return TreeProposal(tokens, paths, mask, positions)


def choose_path(tree, predictions):
    """Pinned greedy posterior: longest accepted child prefix, first path on ties."""
    token_ids = tree.tokens.tolist()
    best, longest = tree.paths[0], -1
    for path in tree.paths:
        accepted = 0
        for parent, child in zip(path, path[1:]):
            if token_ids[child] != predictions[parent]:
                break
            accepted += 1
        if accepted > longest:
            best, longest = path, accepted
    selected = best[:longest + 1]
    emitted = [token_ids[node] for node in selected[1:]] + [predictions[selected[-1]]]
    return emitted, longest, selected


def gather_path_cache(cache, row, past_width, past_length, selected):
    """Compact past and selected tree nodes; siblings never enter request KV."""
    source = legacy(cache)
    layers = []
    for pair in source:
        layers.append(tuple(torch.cat((tensor[row:row + 1, :, past_width - past_length:past_width],
                                      tensor[row:row + 1].index_select(
            -2, torch.as_tensor(selected, device=tensor.device) + past_width)), dim=-2)
            for tensor in pair))
    return tuple(layers)


class BatchedTreeTarget:
    def __init__(self, model, pad_id, stop_ids, image_token_id, adapter, tree_budget=None):
        if getattr(model.config, "_attn_implementation", None) == "flash_attention_2":
            raise ValueError("Tree attention requires HF eager or SDPA, not FlashAttention2")
        if tree_budget is not None and not hasattr(adapter, "set_tree_nodes"):
            raise ValueError("Load-adaptive tree budget needs an adapter with set_tree_nodes "
                             "(EAGLE-1, EAGLE-2 or ViSpec)")
        if tree_budget is not None and tree_budget.max_nodes > adapter.tree_node_capacity:
            raise ValueError("Tree budget max_nodes exceeds the drafter's candidate capacity")
        self.model = model.eval()
        self.pad_id = pad_id
        self.stop_ids = set(stop_ids)
        self.image_token_id = image_token_id
        self.adapter = adapter
        # Optional load_adaptive policy (TreeBudgetPolicy or TableTreePolicy); None keeps the fixed upstream tree.
        self.tree_budget = tree_budget
        self.last_operation = None

    def synchronize(self):
        parameter = next(self.model.parameters())
        if parameter.is_cuda:
            torch.cuda.synchronize(parameter.device)

    def _forward(self, **kwargs):
        # Qwen's decoder sees the actual image/text merged embeddings. Capturing
        # these and final hidden state avoids retaining all intermediate layers.
        captured = {}
        early_features = getattr(self.adapter, "target_feature_mode", None) == "eagle3_first_three"

        def before(module, args, kw):
            captured["embeds"] = kw["inputs_embeds"]

        def after(module, args, output):
            captured["hidden"] = output.last_hidden_state

        def layer_after(index):
            def capture(module, args, output):
                captured[index] = output[0]
            return capture

        pre = self.model.model.register_forward_pre_hook(before, with_kwargs=True)
        post = self.model.model.register_forward_hook(after)
        feature_hooks = []
        if early_features:
            if len(self.model.model.layers) < 2:
                pre.remove()
                post.remove()
                raise ValueError("EAGLE-3 needs at least two target decoder layers")
            feature_hooks = [self.model.model.layers[i].register_forward_hook(layer_after(i)) for i in range(2)]
        try:
            output = self.model(**kwargs, use_cache=True, return_dict=True,
                                output_hidden_states=False)
        finally:
            pre.remove()
            post.remove()
            for hook in feature_hooks:
                hook.remove()
        if early_features:
            # HF hidden_states[2] is normalized final output only for two-layer
            # test models; on the 28-layer target it is decoder layer1 output.
            second = captured["hidden"] if len(self.model.model.layers) == 2 else captured[1]
            features = torch.cat((captured["embeds"], captured[0], second), dim=-1)
            features.masked_fill_((kwargs["input_ids"] == self.image_token_id).unsqueeze(-1), 0)
            captured["hidden"] = features
        return output, captured["hidden"], captured["embeds"]

    @torch.inference_mode()
    def generate(self, inputs, request_ids, max_new_tokens, method="vispec", diagnostic=False):
        if self.tree_budget is None:
            return self._generate(inputs, request_ids, max_new_tokens, method, diagnostic)
        default = self.adapter.tree_nodes()
        try:
            return self._generate(inputs, request_ids, max_new_tokens, method, diagnostic)
        finally:
            # Never leak a load-dependent size into a later fixed-tree call.
            self.adapter.set_tree_nodes(default)

    def _generate(self, inputs, request_ids, max_new_tokens, method, diagnostic):
        if method not in {"vispec", "eagle", "eagle2", "medusa", "eagle3", "msd", "lookahead"}:
            raise ValueError(f"No validated tree adapter for {method}")
        if getattr(self.adapter, "method", method) != method:
            raise ValueError("Requested method does not match the loaded drafter adapter")
        if max_new_tokens < 1 or not request_ids or len(set(request_ids)) != len(request_ids):
            raise ValueError("Positive output limit and nonempty unique request IDs required")
        ids, attention = inputs["input_ids"], inputs["attention_mask"]
        if ids.ndim != 2 or ids.shape != attention.shape or ids.shape[0] != len(request_ids):
            raise ValueError("Expected one prompt and attention mask per request")
        if not bool(attention[:, -1].all()) or bool((attention[:, 1:] < attention[:, :-1]).any()):
            raise ValueError("Expected contiguous left-padded prompts")
        self.adapter.reset()
        self.synchronize()
        start = time.perf_counter()
        now = lambda: time.perf_counter() - start
        states = [RequestState(q, ids[i][attention[i].bool()].tolist(), max_new_tokens,
                               self.stop_ids.copy()) for i, q in enumerate(request_ids)]
        trace, occupancy = [], Counter()
        # (active requests, draft nodes per request) -> decode rounds
        budget_rounds = Counter()
        draft_time, verification_time = 0.0, 0.0
        positions, _ = self.model.get_rope_index(
            ids, image_grid_thw=inputs.get("image_grid_thw"),
            video_grid_thw=inputs.get("video_grid_thw"),
            second_per_grid_ts=inputs.get("second_per_grid_ts"), attention_mask=attention)
        self.last_operation = {"phase": "prefill", "input_shape": list(ids.shape),
                               "request_ids": list(request_ids), "active_sequence_count": len(request_ids)}
        projection_check = {} if diagnostic and len(request_ids) <= 2 else None
        with last_token_logits(self.model, check=projection_check):
            out, hidden, embeds = self._forward(**inputs, position_ids=positions)
        first = out.logits[:, -1].argmax(-1).tolist()
        self.synchronize()
        stamp = now()
        caches, next_positions, draft_hidden, prefill_embeds, image_masks = {}, {}, {}, {}, {}
        for row, state in enumerate(states):
            length = int(attention[row].sum())
            offset = ids.shape[1] - length
            state.commit([first[row]], stamp)
            next_positions[row] = int(positions[:, row, attention[row].bool()].max()) + 1
            if state.finish_reason is None:
                caches[row] = extract_cache(out.past_key_values, row, offset, ids.shape[1])
                draft_hidden[row] = hidden[row:row + 1, offset:].clone()
                prefill_embeds[row] = embeds[row:row + 1, offset:].clone()
                image_masks[row] = ids[row:row + 1, offset:] == self.image_token_id
            else:
                self.adapter.release(state.request_id)
        if diagnostic:
            trace.append({"phase": "prefill", "request_ids": list(request_ids),
                          "active_sequence_count": len(states), "input_shape": list(ids.shape),
                          "image_token_counts": (ids == self.image_token_id).sum(-1).tolist(),
                          "image_grid_thw": inputs["image_grid_thw"].tolist() if "image_grid_thw" in inputs else None,
                          "projection_check": projection_check,
                          "prompt_lengths": [len(s.prompt_ids) for s in states]})
        del out, hidden, embeds
        active = list(caches)
        while active:
            self.last_operation = {"phase": "draft", "active_sequence_count": len(active),
                                   "request_ids": [states[i].request_id for i in active]}
            if self.tree_budget is not None:
                nodes = self.tree_budget.nodes_for(len(active))
                self.adapter.set_tree_nodes(nodes)
                budget_rounds[(len(active), nodes)] += 1
            self.synchronize()
            draft_start = time.perf_counter()
            trees = []
            for i in active:
                state = states[i]
                full_ids = ids.new_tensor([state.prompt_ids + state.generated])
                proposal = self.adapter.propose(
                    state.request_id, draft_hidden.pop(i), full_ids,
                    inputs_embeds=prefill_embeds.pop(i, None), image_mask=image_masks.pop(i, None))
                trees.append(normalize_tree(proposal, state.generated[-1], ids.device))
            self.synchronize()
            draft_time += time.perf_counter() - draft_start
            self.last_operation["phase"] = "cache_pack"
            cache, lengths, past_width = pack_caches([caches[i] for i in active])
            width = max(t.tokens.numel() for t in trees)
            batch_ids = ids.new_full((len(active), width), self.pad_id)
            dtype = next(self.model.parameters()).dtype
            mask = torch.full((len(active), 1, width, past_width + width),
                              torch.finfo(dtype).min, dtype=dtype, device=ids.device)
            pos = ids.new_zeros((3, len(active), width))
            for row, (i, tree) in enumerate(zip(active, trees)):
                n = tree.tokens.numel()
                batch_ids[row, :n] = tree.tokens
                # Padded query rows may attend valid past; their outputs are ignored.
                # This avoids fully masked SDPA rows without exposing padded KV to real nodes.
                mask[row, 0, :, past_width - lengths[row]:past_width] = 0
                mask[row, 0, :n, past_width:past_width + n].masked_fill_(tree.mask, 0)
                pos[:, row, :n] = tree.positions + next_positions[i]
            occupancy[len(active)] += 1
            self.synchronize()
            verify_start = time.perf_counter()
            self.last_operation.update(phase="verify", input_shape=list(batch_ids.shape),
                                       attention_shape=list(mask.shape), position_shape=list(pos.shape))
            out, hidden, embeds = self._forward(
                input_ids=batch_ids, attention_mask=mask, position_ids=pos,
                cache_position=torch.arange(past_width, past_width + width, device=ids.device),
                past_key_values=cache)
            predictions = out.logits.argmax(-1).tolist()
            self.synchronize()
            verification_time += time.perf_counter() - verify_start
            stamp = now()
            details = []
            for row, (i, tree) in enumerate(zip(active, trees)):
                state = states[i]
                verifier = getattr(self.adapter, "verify", choose_path)
                tokens, accepted, selected = verifier(tree, predictions[row])
                committed = state.commit(tokens, stamp)
                if hasattr(self.adapter, "commit"):
                    self.adapter.commit(state.request_id, tokens[:committed], state.finish_reason is not None)
                state.accepted.append(min(accepted, committed))
                state.proposed.append(tree.tokens.numel() - 1)
                # Root was committed before this round. The newest emitted token
                # remains pending, so exactly `committed` selected inputs enter KV.
                kept = selected[:committed]
                next_positions[i] += committed
                if state.finish_reason is None:
                    caches[i] = gather_path_cache(out.past_key_values, row, past_width, lengths[row], kept)
                    index = torch.as_tensor(kept, device=hidden.device)
                    draft_hidden[i] = hidden[row:row + 1].index_select(1, index).clone()
                else:
                    del caches[i]
                    self.adapter.release(state.request_id)
                if diagnostic:
                    details.append({"request_id": state.request_id, "batch_row": row,
                                    "past_tokens": lengths[row], "query_tokens": tree.tokens.numel(),
                                    "tree_tokens": tree.tokens.tolist(), "tree_depths": tree.positions.tolist(),
                                    "selected_path": selected, "cached_path": kept,
                                    "proposed": tree.tokens.numel() - 1, "accepted": state.accepted[-1],
                                    "committed": tokens[:committed], "finish_reason": state.finish_reason})
            if diagnostic:
                trace.append({"phase": "verify", "request_ids": [states[i].request_id for i in active],
                              "active_sequence_count": len(active), "input_shape": list(batch_ids.shape),
                              "attention_shape": list(mask.shape), "position_shape": list(pos.shape),
                              "requests": details})
            del out, hidden, embeds, cache, trees, proposal
            active = list(caches)
        self.synchronize()
        elapsed = now()
        rows = [{"request_id": s.request_id, "token_ids": s.generated,
                 "new_tokens": len(s.generated), "finish_reason": s.finish_reason,
                 "accepted_draft_tokens": sum(s.accepted), "verification_rounds": len(s.accepted),
                 "acceptance_lengths": s.accepted, "proposed_lengths": s.proposed,
                 "ttft_generate_s": s.first_token_s, "latency_generate_s": s.finished_s,
                 "tpot_s": ((s.finished_s - s.first_token_s) / (len(s.generated) - 1)
                            if len(s.generated) > 1 else None)} for s in states]
        result = {"requests": rows, "generate_elapsed_s": elapsed,
                  "active_requests_per_decode_forward": dict(occupancy), "trace": trace,
                  "draft_time_s": draft_time, "verification_time_s": verification_time}
        if self.tree_budget is not None:
            result["tree_budget"] = {
                **self.tree_budget.metadata(),
                "rounds": [{"active_requests": a, "draft_nodes_per_request": n, "rounds": c}
                           for (a, n), c in sorted(budget_rounds.items())],
            }
        return result
