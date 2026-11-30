"""Batched Qwen target forwards with independently compacted request KV caches.

Greedy and PLD use exactly this target execution path. This is a correctness-first
HF port, not the upstream custom-cache engine. Packing/cloning caches costs time
and memory and is included in wall time; no claim of optimal serving performance.
"""
import time
from collections import Counter

import torch
from transformers.cache_utils import DynamicCache

from core import RequestState, prompt_lookup, repetitive_tail, verify_greedy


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
    def __init__(self, model, pad_id, stop_ids, image_token_id):
        self.model = model.eval()
        self.pad_id = pad_id
        self.stop_ids = set(stop_ids)
        self.image_token_id = image_token_id

    def synchronize(self):
        if next(self.model.parameters()).is_cuda:
            torch.cuda.synchronize(next(self.model.parameters()).device)

    @torch.inference_mode()
    def generate(self, inputs, request_ids, max_new_tokens, method="greedy", diagnostic=False):
        if method not in {"greedy", "pld"}:
            raise ValueError(f"No validated batch adapter for {method}")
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
        trace, active_hist = [], Counter()
        positions, _ = self.model.get_rope_index(
            ids, image_grid_thw=inputs.get("image_grid_thw"), attention_mask=attention)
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
        if diagnostic:
            trace.append({"phase": "prefill", "request_ids": request_ids,
                          "input_shape": list(ids.shape),
                          "prompt_lengths": [len(s.prompt_ids) for s in states]})
        del out
        active = [i for i, s in enumerate(states) if s.finish_reason is None]
        caches = {i: caches[i] for i in active}
        while active:
            if method == "pld":
                for i in active:
                    if repetitive_tail(states[i].generated):
                        states[i].finish_reason = "upstream_pld_repetition_guard"
                        states[i].finished_s = now()
                active = [i for i in active if states[i].finish_reason is None]
                if not active:
                    break
            drafts = [prompt_lookup(states[i].prompt_ids + states[i].generated, self.image_token_id)
                      if method == "pld" else [] for i in active]
            # Do not propose more tokens than can be committed, but allow EOS in a draft.
            drafts = [d[:max_new_tokens - len(states[i].generated)] for i, d in zip(active, drafts)]
            queries = [[states[i].generated[-1]] + d for i, d in zip(active, drafts)]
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
            out = self.model(input_ids=batch_ids, attention_mask=mask, position_ids=pos,
                             cache_position=torch.arange(past_width, past_width + width, device=ids.device),
                             past_key_values=cache, use_cache=True, return_dict=True)
            predictions = out.logits.argmax(-1).tolist()
            self.synchronize()
            stamp = now()
            details = []
            for row, i in enumerate(active):
                state = states[i]
                tokens, accepted = verify_greedy(drafts[row], predictions[row][:len(queries[row])])
                committed = state.commit(tokens, stamp)
                # Accepted draft tokens actually emitted; excludes correction and anything after EOS.
                state.accepted.append(min(accepted, committed))
                state.proposed.append(len(drafts[row]))
                # The last emitted token remains pending. Retain old cache + committed inputs.
                caches[i] = extract_cache(out.past_key_values, row, past_width - lengths[row],
                                          past_width + committed)
                next_positions[i] += committed
                if diagnostic:
                    details.append({"request_id": state.request_id, "batch_row": row,
                                    "past_tokens": lengths[row], "query_tokens": len(queries[row]),
                                    "proposed": drafts[row], "accepted": state.accepted[-1],
                                    "committed": tokens[:committed], "finish_reason": state.finish_reason})
            if diagnostic:
                trace.append({"phase": "verify" if method == "pld" else "decode",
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
                 "ttft_generate_s": s.first_token_s, "latency_generate_s": s.finished_s,
                 "tpot_s": ((s.finished_s - s.first_token_s) / (len(s.generated) - 1)
                            if len(s.generated) > 1 else None)} for s in states]
        return {"requests": rows, "generate_elapsed_s": elapsed,
                "active_requests_per_decode_forward": dict(active_hist), "trace": trace,
                "draft_time_s": None, "verification_time_s": None}
