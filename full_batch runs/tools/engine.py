"""Batched Qwen target forwards with independently compacted request KV caches.

Greedy, PLD, SAM, and Recycling use this target execution path. This is a correctness-first
HF port, not the upstream custom-cache engine. Packing/cloning caches costs time
and memory and is included in wall time; no claim of optimal serving performance.
"""
import time
from collections import Counter

import torch
from transformers.cache_utils import DynamicCache

from core import RequestState, prompt_lookup, repetitive_tail, verify_greedy
from target_forward import last_token_logits


def legacy(cache):
    return cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache


def pack_caches(caches):
    """Left-pad prior KV; valid cached tokens end at the same physical position."""
    lengths = [cache[0][0].shape[-2] for cache in caches]
    width = max(lengths)
    layers = []
    for layer in range(len(caches[0])):
        pair = []
        for kind in range(2):
            source = caches[0][layer][kind]
            packed = source.new_zeros((len(caches), source.shape[1], width, source.shape[3]))
            for row, cache in enumerate(caches):
                packed[row:row + 1, :, width - lengths[row]:, :] = cache[layer][kind]
            pair.append(packed)
        layers.append(tuple(pair))
    return DynamicCache.from_legacy_cache(tuple(layers)), lengths, width


def extract_cache(cache, row, start, end):
    # Clone so an individual request does not retain the entire batched allocation.
    return tuple(tuple(t[row:row + 1, :, start:end, :].clone() for t in pair)
                 for pair in legacy(cache))


class BatchedTarget:
    def __init__(self, model, pad_id, stop_ids, image_token_id, adapter=None):
        self.model = model.eval()
        self.pad_id = pad_id
        self.stop_ids = set(stop_ids)
        self.image_token_id = image_token_id
        self.adapter = adapter
        self.last_operation = None

    def synchronize(self):
        if next(self.model.parameters()).is_cuda:
            torch.cuda.synchronize(next(self.model.parameters()).device)

    @torch.inference_mode()
    def generate(self, inputs, request_ids, max_new_tokens, method="greedy", diagnostic=False):
        if method not in {"greedy", "pld", "sam", "recycling"}:
            raise ValueError(f"No validated batch adapter for {method}")
        if method in {"sam", "recycling"}:
            if getattr(self.adapter, "method", None) != method:
                raise ValueError(f"{method} requires its matching request-local upstream adapter")
            self.adapter.reset()
        if max_new_tokens < 1 or len(set(request_ids)) != len(request_ids):
            raise ValueError("Positive output limit and unique request IDs required")
        ids, attention = inputs["input_ids"], inputs["attention_mask"]
        if ids.shape[0] != len(request_ids) or not bool(attention[:, -1].all()):
            raise ValueError("Expected left-padded prompts, one per request")
        self.synchronize()
        start = time.perf_counter()
        now = lambda: time.perf_counter() - start
        states = [RequestState(q, ids[i][attention[i].bool()].tolist(), max_new_tokens,
                               self.stop_ids.copy()) for i, q in enumerate(request_ids)]
        trace, active_hist, repetition_trims = [], Counter(), {}
        cycle_escapes, repetition_guards, raw_acceptance = {}, {}, {}
        positions, _ = self.model.get_rope_index(
            ids, image_grid_thw=inputs.get("image_grid_thw"), attention_mask=attention)
        self.last_operation = {"phase": "prefill", "input_shape": list(ids.shape),
                               "request_ids": list(request_ids), "active_sequence_count": len(request_ids)}
        projection_check = {} if diagnostic and len(request_ids) <= 2 and method != "recycling" else None
        with last_token_logits(self.model, enabled=(method != "recycling"), check=projection_check):
            out = self.model(**inputs, position_ids=positions, use_cache=True, return_dict=True)
        first = out.logits[:, -1].argmax(-1).tolist()
        self.synchronize()
        stamp = now()
        caches, next_positions = {}, {}
        for row, state in enumerate(states):
            length = int(attention[row].sum())
            caches[row] = extract_cache(out.past_key_values, row, ids.shape[1] - length, ids.shape[1])
            next_positions[row] = int(positions[:, row, attention[row].bool()].max()) + 1
            state.commit([first[row]], stamp)
            if method == "sam" and state.finish_reason is None:
                self.adapter.seed(state.request_id, state.prompt_ids, first[row])
            elif method == "recycling" and state.finish_reason is None:
                offset = ids.shape[1] - length
                self.last_operation = {"phase": "recycling_seed", "input_shape": [1, length],
                                       "request_ids": [state.request_id], "active_sequence_count": 1}
                self.adapter.seed(state.request_id, state.prompt_ids,
                                  out.logits[row, offset:], first[row])
        if diagnostic:
            trace.append({"phase": "prefill", "request_ids": request_ids,
                          "active_sequence_count": len(request_ids),
                          "input_shape": list(ids.shape),
                          "image_token_counts": (ids == self.image_token_id).sum(-1).tolist(),
                          "image_grid_thw": inputs["image_grid_thw"].tolist() if "image_grid_thw" in inputs else None,
                          "projection_check": projection_check,
                          "prompt_lengths": [len(s.prompt_ids) for s in states]})
        del out
        active = [i for i, s in enumerate(states) if s.finish_reason is None]
        caches = {i: caches[i] for i in active}
        while active:
            if method in {"pld", "recycling"}:
                for i in active:
                    stop = (self.adapter.should_stop(states[i].request_id) if method == "recycling"
                            else repetitive_tail(states[i].generated))
                    if stop:
                        states[i].finish_reason = f"upstream_{method}_repetition_guard"
                        states[i].finished_s = now()
                        caches.pop(i, None)
                        if method == "recycling":
                            repetition_guards[i] = {"generated_token_ids": list(states[i].generated),
                                                    "ngram_min": 1, "ngram_max": 64,
                                                    "min_repeats": 5, "min_generated_tokens": 50}
                            self.adapter.release(states[i].request_id)
                active = [i for i in active if states[i].finish_reason is None]
                if not active:
                    break
            self.last_operation = {"phase": "draft", "active_sequence_count": len(active),
                                   "request_ids": [states[i].request_id for i in active]}
            if method in {"sam", "recycling"}:
                drafts = [self.adapter.propose(states[i].request_id) for i in active]
            else:
                drafts = [prompt_lookup(states[i].prompt_ids + states[i].generated, self.image_token_id)
                          if method == "pld" else [] for i in active]
            # Recycling refreshes adjacency from all forwarded draft positions,
            # so preserve its full proposal even when the output limit is near.
            if method != "recycling":
                drafts = [d[:max_new_tokens - len(states[i].generated)] for i, d in zip(active, drafts)]
            queries = [[states[i].generated[-1]] + d for i, d in zip(active, drafts)]
            self.last_operation = {"phase": "cache_pack", "active_sequence_count": len(active),
                                   "request_ids": [states[i].request_id for i in active],
                                   "query_lengths": list(map(len, queries))}
            cache, lengths, past_width = pack_caches([caches[i] for i in active])
            width = max(map(len, queries))
            batch_ids = ids.new_full((len(active), width), self.pad_id)
            mask = attention.new_zeros((len(active), past_width + width))
            pos = ids.new_zeros((3, len(active), width))
            for row, (i, query) in enumerate(zip(active, queries)):
                batch_ids[row, :len(query)] = ids.new_tensor(query)
                mask[row, past_width - lengths[row]:past_width + len(query)] = 1
                pos[:, row, :] = torch.arange(width, device=ids.device) + next_positions[i]
            active_hist[len(active)] += 1
            # One target call contains every active request. cache_position is physical;
            # explicit per-request mRoPE positions are logical and independent of padding.
            self.last_operation.update(phase="verify" if method != "greedy" else "decode",
                                       input_shape=list(batch_ids.shape), attention_shape=list(mask.shape))
            out = self.model(input_ids=batch_ids, attention_mask=mask, position_ids=pos,
                             cache_position=torch.arange(past_width, past_width + width, device=ids.device),
                             past_key_values=cache, use_cache=True, return_dict=True)
            predictions = out.logits.argmax(-1).tolist() if method != "recycling" else None
            self.synchronize()
            stamp = now()
            details = []
            for row, i in enumerate(active):
                state = states[i]
                escape_info = None
                if method == "recycling":
                    result = self.adapter.verify(state.request_id, drafts[row], out.logits[row, :len(queries[row])])
                    tokens, accepted = result.tokens, result.accepted_draft_tokens
                    raw_acceptance.setdefault(i, []).append(result.raw_accepted_draft_tokens)
                    if result.cycle_escape is not None:
                        offset = result.cycle_escape["output_offset"]
                        escape_info = {**result.cycle_escape, "round_index": len(state.accepted),
                                       "output_token_index": len(state.generated) + offset,
                                       "generated_prefix_before_escape": state.generated + tokens[:offset],
                                       "substituted_token_ids": [result.cycle_escape["replacement_token"]]}
                    self.synchronize()
                    stamp = now()
                else:
                    verify = self.adapter.verify if method == "sam" else verify_greedy
                    tokens, accepted = verify(drafts[row], predictions[row][:len(queries[row])])
                committed = state.commit(tokens, stamp)
                # Accepted draft tokens actually emitted; excludes correction and anything after EOS.
                state.accepted.append(min(accepted, committed))
                state.proposed.append(len(drafts[row]))
                if method == "recycling":
                    self.adapter.commit(state.request_id, tokens[:committed])
                    if escape_info is not None and escape_info["output_offset"] < committed:
                        cycle_escapes.setdefault(i, []).append(escape_info)
                    else:
                        escape_info = None
                    if state.finish_reason is not None:
                        self.adapter.release(state.request_id)
                trim_info = None
                if method == "sam":
                    result = self.adapter.commit(state.request_id, tokens[:committed], state.accepted[-1])
                    if result.round_index != len(state.accepted) - 1:
                        raise ValueError("SAM automaton and target verification rounds diverged")
                    if result.trim_tail_tokens:
                        expected = state.generated[:-result.trim_tail_tokens]
                        if tuple(expected) != result.generated_token_ids:
                            raise ValueError("SAM trim is inconsistent with committed target tokens")
                        trim_info = {"round_index": result.round_index,
                                     "trim_tail_tokens": result.trim_tail_tokens,
                                     "trimmed_token_ids": list(result.trimmed_token_ids),
                                     "trimmed_accepted_by_round": result.trimmed_accepted_by_round,
                                     "before_trim_token_ids": list(state.generated),
                                     "finish_reason_before_trim": state.finish_reason,
                                     "repeat_times": 3}
                        for previous_round, removed in result.trimmed_accepted_by_round.items():
                            if not 0 <= previous_round < len(state.accepted) or state.accepted[previous_round] < removed:
                                raise ValueError("SAM accepted-token rollback exceeds recorded acceptance")
                            state.accepted[previous_round] -= removed
                        state.generated[:] = result.generated_token_ids
                        state.finish_reason = result.finish_reason
                        state.finished_s = stamp
                        repetition_trims[i] = trim_info
                    elif tuple(state.generated) != result.generated_token_ids:
                        raise ValueError("SAM automaton and target emitted histories diverged")
                    if state.finish_reason is not None:
                        self.adapter.release(state.request_id)
                # The last emitted token remains pending. Retain old cache + committed inputs.
                if state.finish_reason is None:
                    caches[i] = extract_cache(out.past_key_values, row, past_width - lengths[row],
                                              past_width + committed)
                else:
                    caches.pop(i, None)
                next_positions[i] += committed
                if diagnostic:
                    details.append({"request_id": state.request_id, "batch_row": row,
                                    "past_tokens": lengths[row], "query_tokens": len(queries[row]),
                                    "proposed": drafts[row], "accepted": state.accepted[-1],
                                    "committed": tokens[:committed], "finish_reason": state.finish_reason,
                                    "repetition_trim": trim_info, "cycle_escape": escape_info,
                                    "raw_accepted": raw_acceptance[i][-1] if method == "recycling" else None})
            if diagnostic:
                trace.append({"phase": "verify" if method != "greedy" else "decode",
                              "active_sequence_count": len(active),
                              "request_ids": [states[i].request_id for i in active],
                              "input_shape": list(batch_ids.shape), "attention_shape": list(mask.shape),
                              "position_shape": list(pos.shape), "requests": details})
            del out, cache
            active = [i for i in active if states[i].finish_reason is None]
            caches = {i: caches[i] for i in active}
        self.synchronize()
        elapsed = now()
        rows = [{"request_id": s.request_id, "token_ids": s.generated,
                 "new_tokens": len(s.generated), "finish_reason": s.finish_reason,
                 "accepted_draft_tokens": sum(s.accepted) if method != "greedy" else None,
                 "verification_rounds": len(s.accepted) if method != "greedy" else None,
                 "acceptance_lengths": s.accepted if method != "greedy" else None,
                 "proposed_lengths": s.proposed if method != "greedy" else None,
                 "repetition_trim": repetition_trims.get(i),
                 "cycle_escapes": cycle_escapes.get(i, []),
                 "repetition_guard": repetition_guards.get(i),
                 "raw_acceptance_lengths": raw_acceptance.get(i) if method == "recycling" else None,
                 "raw_accepted_draft_tokens": sum(raw_acceptance.get(i, [])) if method == "recycling" else None,
                 "ttft_generate_s": s.first_token_s, "latency_generate_s": s.finished_s,
                 "tpot_s": ((s.finished_s - s.first_token_s) / (len(s.generated) - 1)
                            if len(s.generated) > 1 else None)} for i, s in enumerate(states)]
        return {"requests": rows, "generate_elapsed_s": elapsed,
                "active_requests_per_decode_forward": dict(active_hist), "trace": trace,
                "draft_time_s": None, "verification_time_s": None}
