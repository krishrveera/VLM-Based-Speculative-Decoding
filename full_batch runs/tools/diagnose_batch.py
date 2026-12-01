"""Allocated batch-versus-serial numerical diagnostics, never performance results."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import traceback

from artifacts import atomic_json


def first_difference(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return None if len(left) == len(right) else min(len(left), len(right))


def trim_at_stop(tokens, stop_ids):
    result = []
    for token in tokens:
        result.append(int(token))
        if int(token) in stop_ids:
            break
    return result


def tensor_delta(left, right):
    import torch
    result = {"left_shape": list(left.shape), "right_shape": list(right.shape),
              "left_dtype": str(left.dtype), "right_dtype": str(right.dtype), "equal": False}
    if left.shape != right.shape:
        return result
    left, right = left.detach().cpu(), right.detach().cpu()
    result["equal"] = bool(torch.equal(left, right))
    a, b = left.to(torch.float64), right.to(torch.float64)
    finite = torch.isfinite(a) & torch.isfinite(b)
    delta = (a[finite] - b[finite]).abs()
    result.update(elements=left.numel(), different_elements=int((left != right).sum()),
                  nonfinite_mismatches=int(((~finite) & (a != b)).sum()),
                  max_abs_delta=float(delta.max()) if delta.numel() else None,
                  mean_abs_delta=float(delta.mean()) if delta.numel() else None,
                  rms_delta=float(delta.square().mean().sqrt()) if delta.numel() else None)
    return result


def score_summary(scores):
    import torch
    scores = scores.detach().float().cpu()
    values, indices = scores.topk(min(5, scores.numel()))
    values = [float(value) for value in values]
    margin = values[0] - values[1] if len(values) > 1 else None
    return {"top_token_ids": indices.tolist(),
            "top_logits": [value if math.isfinite(value) else None for value in values],
            "top1_top2_margin": margin if margin is not None and math.isfinite(margin) else None,
            "logit_dtype_for_analysis": str(scores.dtype)}


def compare_output(left, right, left_scores, right_scores):
    difference = first_difference(left, right)
    result = {"exact_tokens": difference is None, "first_difference_token": difference,
              "left_tokens": left, "right_tokens": right}
    # At the first differing emitted token all earlier emitted IDs agree. Thus
    # these cached-forward logits compare the same textual prefix, without an
    # unrelated teacher-forced recomputation or any gate tolerance.
    if difference is not None and difference < len(left_scores) and difference < len(right_scores):
        a, b = left_scores[difference], right_scores[difference]
        result["identical_prefix_first_divergence"] = {
            "prefix_token_ids": left[:difference], "left": score_summary(a), "right": score_summary(b),
            "logit_delta": tensor_delta(a, b),
            "left_chosen_token": left[difference] if difference < len(left) else None,
            "right_chosen_token": right[difference] if difference < len(right) else None}
    if left_scores and right_scores:
        result["first_step"] = {"left": score_summary(left_scores[0]), "right": score_summary(right_scores[0]),
                                "logit_delta": tensor_delta(left_scores[0], right_scores[0])}
    return result


def backend_flags(torch):
    result = {"float32_matmul_precision": torch.get_float32_matmul_precision(),
              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    for name, owner in (("cuda_matmul", torch.backends.cuda.matmul), ("cudnn", torch.backends.cudnn)):
        for field in ("allow_tf32", "allow_bf16_reduced_precision_reduction", "allow_fp16_reduced_precision_reduction",
                      "allow_fp16_accumulation", "deterministic", "benchmark"):
            if hasattr(owner, field):
                result[f"{name}.{field}"] = getattr(owner, field)
    for name in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled"):
        if hasattr(torch.backends.cuda, name):
            result[name] = getattr(torch.backends.cuda, name)()
    return result


def configure_backend(torch, dtype, strict):
    before = backend_flags(torch)
    if strict:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if strict or dtype == "float32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return {"before": before, "effective": backend_flags(torch)}


def processor_alignment(model, batch, singles, request_ids):
    batch_positions, _ = model.get_rope_index(batch["input_ids"], image_grid_thw=batch.get("image_grid_thw"),
                                             attention_mask=batch["attention_mask"])
    result, pixel_offset, grid_offset = [], 0, 0
    for row, (key, single) in enumerate(zip(request_ids, singles)):
        positions, _ = model.get_rope_index(single["input_ids"], image_grid_thw=single.get("image_grid_thw"),
                                           attention_mask=single["attention_mask"])
        valid = batch["attention_mask"][row].bool()
        single_valid = single["attention_mask"][0].bool()
        pixels = single["pixel_values"].shape[0]
        grids = single["image_grid_thw"].shape[0]
        result.append({"request_id": key, "prompt_tokens": int(valid.sum()),
            "input_ids": tensor_delta(batch["input_ids"][row, valid], single["input_ids"][0, single_valid]),
            "position_ids": tensor_delta(batch_positions[:, row, valid], positions[:, 0, single_valid]),
            "pixel_values": tensor_delta(batch["pixel_values"][pixel_offset:pixel_offset + pixels], single["pixel_values"]),
            "image_grid_thw": tensor_delta(batch["image_grid_thw"][grid_offset:grid_offset + grids], single["image_grid_thw"]),
            "batch_position_max": int(batch_positions[:, row, valid].max()),
            "serial_position_max": int(positions[:, 0, single_valid].max()),
            "batch_padding_tokens": int((~valid).sum())})
        pixel_offset += pixels
        grid_offset += grids
    if pixel_offset != batch["pixel_values"].shape[0] or grid_offset != batch["image_grid_thw"].shape[0]:
        raise ValueError("Unassigned batch image patches/grids")
    return result


def _cuda_inputs(inputs, model):
    device = next(model.parameters()).device
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}


def prepare_processor_inputs(processor, prompts, images):
    # Qwen's processor expands image markers by mutating the supplied text list.
    # Keep the original prompt strings for independent serial and reordered runs.
    batch = processor(text=list(prompts), images=list(images), padding=True, return_tensors="pt")
    singles = [processor(text=[prompt], images=[image], padding=True, return_tensors="pt")
               for prompt, image in zip(prompts, images)]
    return batch, singles


def _memory(torch):
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def kv_tail_samples(cache):
    """Small ownership evidence only: first head/eight dimensions in edge layers."""
    from engine import legacy
    layers = legacy(cache)
    return {str(index): {"key": layers[index][0][:, 0, -1, :8].detach().float().cpu(),
                         "value": layers[index][1][:, 0, -1, :8].detach().float().cpu()}
            for index in sorted({0, len(layers) - 1})}


def engine_run(model, inputs, ids, maximum, pad_id, stops, replay_capture=None, replay_steps=()):
    import torch
    from engine import BatchedTarget
    captured = []

    def capture(module, args, kwargs, output):
        step = len(captured)
        if replay_capture is not None and step in replay_steps:
            replay_capture["calls"][step]["kv_tail"] = kv_tail_samples(output.past_key_values)
        captured.append(output.logits[:, -1].detach().float().cpu())

    def capture_decoder(module, args, kwargs):
        step = len(captured)
        if step == 0:
            replay_capture["prefill_embeds"] = kwargs["inputs_embeds"].detach().cpu().clone()
            replay_capture["prefill_positions"] = kwargs["position_ids"].detach().cpu().clone()
        if step in replay_steps:
            position = kwargs["position_ids"]
            cache_position = kwargs.get("cache_position")
            replay_capture["calls"][step] = {
                "input_shape": list(kwargs["inputs_embeds"].shape[:2]),
                "attention_shape": list(kwargs["attention_mask"].shape),
                "valid_key_counts": kwargs["attention_mask"].sum(-1).tolist(),
                "last_logical_positions": position[:, :, -1].detach().cpu().tolist(),
                "cache_position_range": ([int(cache_position[0]), int(cache_position[-1])]
                                         if cache_position is not None else None)}

    decoder_hook = None
    if replay_capture is not None:
        replay_capture["calls"] = {}
        decoder_hook = model.model.register_forward_pre_hook(capture_decoder, with_kwargs=True)
    hook = model.register_forward_hook(capture, with_kwargs=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        result = BatchedTarget(model, pad_id, stops, model.config.image_token_id).generate(
            _cuda_inputs(inputs, model), ids, maximum, method="greedy", diagnostic=True)
    finally:
        hook.remove()
        if decoder_hook is not None:
            decoder_hook.remove()
    torch.cuda.synchronize()
    scores = {key: [] for key in ids}
    if len(captured) != len(result["trace"]):
        raise ValueError("Target score captures and engine forward trace are misaligned")
    for step, (logits, call) in enumerate(zip(captured, result["trace"])):
        if replay_capture is not None and step in replay_capture["calls"]:
            replay_capture["calls"][step]["request_ids"] = list(call["request_ids"])
        for row, key in enumerate(call["request_ids"]):
            scores[key].append(logits[row])
    public = {"implementation": "BatchedTarget", "diagnostic_only": True,
              "elapsed_s": time.perf_counter() - start, **_memory(torch), "requests": result["requests"],
              "trace": result["trace"], "score_margins": {key: [score_summary(s) for s in values] for key, values in scores.items()}}
    return public, scores


def perturb_second_image(batch, singles):
    """Scramble only request two's patch order while preserving every shape."""
    import torch
    if len(singles) != 2:
        raise ValueError("Isolation perturbation requires two requests")
    offset = singles[0]["pixel_values"].shape[0]
    altered = dict(batch)
    altered["pixel_values"] = batch["pixel_values"].clone()
    original = batch["pixel_values"][offset:]
    replacement = original.flip(0)
    operation = "reverse_request_two_patch_order"
    if torch.equal(original, replacement):
        replacement = -original + 1
        operation = "negate_request_two_pixels_and_add_one"
    altered["pixel_values"][offset:] = replacement
    return altered, {"operation": operation, "pixel_boundary": offset,
                     "first_image_unchanged": tensor_delta(batch["pixel_values"][:offset], altered["pixel_values"][:offset]),
                     "second_image_change": tensor_delta(original, replacement),
                     "input_ids_unchanged": tensor_delta(batch["input_ids"], altered["input_ids"]),
                     "attention_mask_unchanged": tensor_delta(batch["attention_mask"], altered["attention_mask"])}


def stepwise_comparison(left_tokens, right_tokens, left_scores, right_scores, left_trace=(), right_trace=()):
    result = compare_output(left_tokens, right_tokens, left_scores, right_scores)
    result["steps"] = [{"step": step, "identical_emitted_prefix": left_tokens[:step] == right_tokens[:step],
                        "logit_delta": tensor_delta(left, right),
                        "left_margin": score_summary(left), "right_margin": score_summary(right)}
                       for step, (left, right) in enumerate(zip(left_scores, right_scores))]
    for row in result["steps"]:
        step = row["step"]
        if step < len(left_trace) and step < len(right_trace):
            row["forward_geometry"] = {side: {key: trace[step].get(key) for key in (
                "request_ids", "input_shape", "attention_shape", "position_shape")}
                for side, trace in (("left", left_trace), ("right", right_trace))}
    return result


def isolation_checks(model, batch, singles, swapped, ids, maximum, pad, stops, baseline, baseline_scores):
    altered, change = perturb_second_image(batch, singles)
    perturbed, perturbed_scores = engine_run(model, altered, ids, maximum, pad, stops)
    reordered, reordered_scores = engine_run(model, swapped, list(reversed(ids)), maximum, pad, stops)
    base_tokens = {row["request_id"]: row["token_ids"] for row in baseline["requests"]}
    altered_tokens = {row["request_id"]: row["token_ids"] for row in perturbed["requests"]}
    swapped_tokens = {row["request_id"]: row["token_ids"] for row in reordered["requests"]}
    return {"diagnostic_only": True, "pixel_perturbation": change,
            "unchanged_first_request": stepwise_comparison(base_tokens[ids[0]], altered_tokens[ids[0]],
                baseline_scores[ids[0]], perturbed_scores[ids[0]], baseline["trace"], perturbed["trace"]),
            "perturbed_processor_alignment": processor_alignment(model, altered, singles, ids),
            "swapped_processor_alignment": processor_alignment(model, swapped, list(reversed(singles)), list(reversed(ids))),
            "row_swap": {key: stepwise_comparison(base_tokens[key], swapped_tokens[key],
                baseline_scores[key], reordered_scores[key], baseline["trace"], reordered["trace"]) for key in ids},
            "perturbed_run": perturbed, "swapped_run": reordered,
            "interpretation": "Compare identical-prefix logits together with forward shapes/active counts; request retirement can change numerical geometry."}


def _full_prefix_recompute(model, batch, capture, indices, prefixes, pad):
    """Reuse exact cached-prefill visual embeddings; allocate only current replay KV."""
    import torch
    from target_forward import last_token_logits
    device = next(model.parameters()).device
    sequences, positions = [], []
    with torch.inference_mode():
        for row, prefix in zip(indices, prefixes):
            valid = batch["attention_mask"][row].bool()
            base = capture["prefill_embeds"][row, valid].to(device)
            base_positions = capture["prefill_positions"][:, row, valid].to(device)
            added = model.get_input_embeddings()(torch.tensor(prefix, dtype=torch.long, device=device))
            sequences.append(torch.cat((base, added), dim=0))
            new_positions = torch.arange(len(prefix), device=device) + int(base_positions.max()) + 1
            positions.append(torch.cat((base_positions, new_positions[None].expand(3, -1)), dim=-1))
        width = max(sequence.shape[0] for sequence in sequences)
        pad_embedding = model.get_input_embeddings()(torch.tensor(pad, dtype=torch.long, device=device))
        embeds = pad_embedding[None, None].expand(len(indices), width, -1).clone()
        mask = torch.zeros((len(indices), width), dtype=torch.long, device=device)
        pos = torch.ones((3, len(indices), width), dtype=torch.long, device=device)
        for row, (sequence, logical) in enumerate(zip(sequences, positions)):
            embeds[row, -sequence.shape[0]:] = sequence
            mask[row, -sequence.shape[0]:] = 1
            pos[:, row, -sequence.shape[0]:] = logical
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with last_token_logits(model):
            output = model(inputs_embeds=embeds, attention_mask=mask, position_ids=pos,
                           cache_position=torch.arange(width, device=device), use_cache=True,
                           return_dict=True, output_hidden_states=False)
        logits = output.logits[:, -1].detach().float().cpu()
        samples = kv_tail_samples(output.past_key_values)
        torch.cuda.synchronize()
        metadata = {"input_shape": list(embeds.shape[:2]), "valid_key_counts": mask.sum(-1).tolist(),
                    "last_logical_positions": pos[:, :, -1].tolist(), "elapsed_s": time.perf_counter() - start,
                    **_memory(torch)}
        del output
    return logits, samples, metadata


def replay_prefixes(model, batch, ids, tokens, baseline_scores, capture, steps, pad):
    results = []
    for step in sorted(set(steps)):
        if step not in capture["calls"]:
            results.append({"step": step, "status": "not_active", "reason": "No target forward at requested generation step"})
            continue
        cached = capture["calls"][step]
        active = cached["request_ids"]
        indices = [ids.index(key) for key in active]
        prefixes = [tokens[key][:step] for key in active]
        logits, samples, metadata = _full_prefix_recompute(model, batch, capture, indices, prefixes, pad)
        entry = {"step": step, "status": "replayed", "active_request_ids": active,
                 "cached_forward": {key: value for key, value in cached.items() if key != "kv_tail"},
                 "batched_recompute": metadata, "requests": {}}
        for row, (key, index, prefix) in enumerate(zip(active, indices, prefixes)):
            serial, serial_samples, serial_metadata = _full_prefix_recompute(model, batch, capture, [index], [prefix], pad)
            kv = {}
            for layer in cached["kv_tail"]:
                kv[layer] = {}
                for kind in ("key", "value"):
                    original = cached["kv_tail"][layer][kind][row]
                    kv[layer][kind] = {"cached_values": original.tolist(),
                                      "batched_recompute_values": samples[layer][kind][row].tolist(),
                                      "serial_recompute_values": serial_samples[layer][kind][0].tolist(),
                                      "cached_vs_batched": tensor_delta(original, samples[layer][kind][row]),
                                      "cached_vs_serial": tensor_delta(original, serial_samples[layer][kind][0])}
            entry["requests"][key] = {"prefix_token_ids": prefix, "cached_margin": score_summary(baseline_scores[key][step]),
                "batched_recompute_margin": score_summary(logits[row]), "serial_recompute_margin": score_summary(serial[0]),
                "cached_vs_batched_logits": tensor_delta(baseline_scores[key][step], logits[row]),
                "cached_vs_serial_logits": tensor_delta(baseline_scores[key][step], serial[0]),
                "batched_vs_serial_logits": tensor_delta(logits[row], serial[0]),
                "serial_recompute": serial_metadata, "kv_tail_samples": kv}
        results.append(entry)
    return {"diagnostic_only": True, "prefix_source": "Exact engine-batch emitted tokens before the chosen prediction",
            "visual_source": "Actual captured merged prefill embeddings; vision encoder is not rerun",
            "kv_evidence_scope": "Tail token, first head, first eight dimensions in first/last layers only; not a whole-cache equality claim",
            "steps": results}


def hf_run(model, inputs, ids, maximum, pad_id, stops):
    import torch
    # Clearing cached deltas between independent calls makes the run boundary
    # explicit; HF recomputes them on each prefill as well.
    model.rope_deltas = None
    kwargs = {"max_new_tokens": maximum, "do_sample": False, "num_beams": 1,
              "repetition_penalty": 1.0, "pad_token_id": pad_id, "eos_token_id": sorted(stops),
              "return_dict_in_generate": True, "output_scores": True, "use_cache": True}
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**_cuda_inputs(inputs, model), **kwargs)
    torch.cuda.synchronize()
    elapsed, memory = time.perf_counter() - start, _memory(torch)
    sequences = output.sequences[:, inputs["input_ids"].shape[1]:].tolist()
    all_scores = [score.detach().float().cpu() for score in output.scores]
    requests, scores = [], {}
    for row, key in enumerate(ids):
        tokens = trim_at_stop(sequences[row], stops)
        requests.append({"request_id": key, "token_ids": tokens, "new_tokens": len(tokens),
                         "finish_reason": "eos" if tokens and tokens[-1] in stops else "length"})
        scores[key] = [score[row] for score in all_scores[:len(tokens)]]
    public = {"implementation": "HF_model.generate", "diagnostic_only": True, "elapsed_s": elapsed,
              **memory, "generation_arguments": kwargs, "requests": requests,
              "score_margins": {key: [score_summary(s) for s in values] for key, values in scores.items()}}
    del output
    return public, scores


def run(args):
    job = os.environ.get("SLURM_JOB_ID", "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", job):
        raise RuntimeError("Diagnostic must run inside a Slurm allocation")
    if len(args.question_ids) != 2 or len(set(args.question_ids)) != 2 or args.max_new_tokens < 1:
        raise ValueError("Exactly two distinct questions and a positive output limit are required")
    replay_steps = sorted(set(args.replay_steps or []))
    if any(step < 0 for step in replay_steps):
        raise ValueError("Replay steps must be nonnegative zero-based generation indices")
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from run_cell import environment, load_samples, messages

    campaign, source = args.campaign.resolve(), args.source.resolve()
    root = source / "full_batch runs"
    config = json.loads((root / "config.json").read_text())
    target = json.loads((campaign / "manifests" / "checkpoints.json").read_text())["target"]
    if target.get("status") != "ready" or target["repo_id"] != config["target_model"] or not re.fullmatch(r"[0-9a-f]{40}", target["revision"]):
        raise ValueError("Pinned ready target checkpoint required")
    directory = campaign / "results" / "diagnostics" / f"job-{job}-{args.dtype}-strict{int(args.strict_accumulation)}-{time.time_ns()}"
    report = {"diagnostic_only": True, "status": "running", "slurm_job_id": job, "source": str(source),
              "dtype": args.dtype, "strict_accumulation": args.strict_accumulation, "target": target,
              "question_ids": args.question_ids, "max_new_tokens": args.max_new_tokens,
              "isolation_check": args.isolation_check, "replay_steps": replay_steps,
              "attention_implementation": "sdpa", "repetition_penalty": 1.0, "config": config,
              "backend_environment": {key: os.environ.get(key) for key in (
                  "NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG",
                  "PYTORCH_CUDA_ALLOC_CONF", "CUDA_VISIBLE_DEVICES")},
              "source_sha256": {name: hashlib.sha256((root / "tools" / name).read_bytes()).hexdigest()
                                for name in ("diagnose_batch.py", "engine.py", "target_forward.py", "run_cell.py")},
              "runs": {}, "started_at": time.time()}

    def save(phase):
        report["phase"] = phase
        atomic_json(directory / "report.json", report)
        print(f"DIAGNOSTIC_PHASE={phase} REPORT={directory / 'report.json'}", flush=True)

    save("environment")
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one allocated CUDA GPU")
        report["backend_flags"] = configure_backend(torch, args.dtype, args.strict_accumulation)
        report["environment"] = environment()
        save("loading_target")
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            target["repo_id"], revision=target["revision"], local_files_only=True,
            torch_dtype=getattr(torch, args.dtype), device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
        report["actual_parameter_dtypes"] = sorted({str(parameter.dtype) for parameter in model.parameters()})
        report["generation_config"] = model.generation_config.to_dict()
        processor = AutoProcessor.from_pretrained(target["repo_id"], revision=target["revision"], local_files_only=True,
            use_fast=True, min_pixels=config["min_pixels"], max_pixels=config["max_pixels"])
        processor.tokenizer.padding_side = "left"
        dataset_root = args.dataset_root or campaign / "assets" / "MMSpec" / "dataset" / "MMSpec"
        samples, fingerprint = load_samples(dataset_root / args.split)
        by_id = {str(sample["id"]): sample for sample in samples}
        selected = [by_id[key] for key in args.question_ids]
        prompts = [processor.apply_chat_template(messages(sample, [], 0), tokenize=False,
                                                add_generation_prompt=True) for sample in selected]
        batch, singles = prepare_processor_inputs(processor, prompts, [s["image"] for s in selected])
        report["dataset_sha256"] = fingerprint
        report["split"] = args.split
        report["turn_index"] = 0
        report["input_shapes"] = {key: list(value.shape) for key, value in batch.items() if hasattr(value, "shape")}
        report["processor_alignment"] = processor_alignment(model, batch, singles, args.question_ids)
        save("vision_features")
        with torch.inference_mode():
            cuda_batch = _cuda_inputs(batch, model)
            vision_batch = model.visual(cuda_batch["pixel_values"].to(model.visual.dtype),
                                        grid_thw=cuda_batch["image_grid_thw"]).detach().cpu()
            del cuda_batch
            offset, comparisons = 0, []
            for key, single in zip(args.question_ids, singles):
                cuda_single = _cuda_inputs(single, model)
                vision_single = model.visual(cuda_single["pixel_values"].to(model.visual.dtype),
                                             grid_thw=cuda_single["image_grid_thw"]).detach().cpu()
                comparisons.append({"request_id": key, **tensor_delta(
                    vision_batch[offset:offset + vision_single.shape[0]], vision_single)})
                offset += vision_single.shape[0]
                del cuda_single, vision_single
            report["vision_feature_deltas"] = comparisons
            del vision_batch
        stops = model.generation_config.eos_token_id
        stops = set(stops if isinstance(stops, list) else [stops]) - {None}
        if processor.tokenizer.eos_token_id is not None:
            stops.add(processor.tokenizer.eos_token_id)
        pad = processor.tokenizer.pad_token_id
        report["stop_ids"], report["pad_id"] = sorted(stops), pad
        scores, tokens = {}, {}
        replay_capture = {} if replay_steps else None
        for name, implementation in (("engine", engine_run), ("hf", hf_run)):
            save(f"{name}_batch")
            extra = {"replay_capture": replay_capture, "replay_steps": replay_steps} if name == "engine" else {}
            public, captured = implementation(model, batch, args.question_ids, args.max_new_tokens, pad, stops, **extra)
            report["runs"][f"{name}_batch"] = public
            scores[f"{name}_batch"] = captured
            tokens[f"{name}_batch"] = {r["request_id"]: r["token_ids"] for r in public["requests"]}
            scores[f"{name}_serial"], tokens[f"{name}_serial"] = {}, {}
            report["runs"][f"{name}_serial"] = []
            for key, single in zip(args.question_ids, singles):
                save(f"{name}_serial_{key}")
                public, captured = implementation(model, single, [key], args.max_new_tokens, pad, stops)
                report["runs"][f"{name}_serial"].append(public)
                scores[f"{name}_serial"].update(captured)
                tokens[f"{name}_serial"][key] = public["requests"][0]["token_ids"]
        report["comparisons"] = {}
        for left, right in (("engine_batch", "engine_serial"), ("hf_batch", "hf_serial"),
                            ("engine_batch", "hf_batch"), ("engine_serial", "hf_serial")):
            report["comparisons"][f"{left}_vs_{right}"] = {key: compare_output(
                tokens[left][key], tokens[right][key], scores[left][key], scores[right][key]) for key in args.question_ids}
        if args.isolation_check:
            save("request_isolation")
            swapped, _ = prepare_processor_inputs(processor, list(reversed(prompts)),
                                                   [sample["image"] for sample in reversed(selected)])
            report["isolation"] = isolation_checks(model, batch, singles, swapped, args.question_ids,
                args.max_new_tokens, pad, stops, report["runs"]["engine_batch"], scores["engine_batch"])
        if replay_steps:
            save("cached_prefix_replay")
            report["prefix_replay"] = replay_prefixes(model, batch, args.question_ids, tokens["engine_batch"],
                                                      scores["engine_batch"], replay_capture, replay_steps, pad)
        report.update(status="completed", finished_at=time.time(),
                      interpretation="Diagnostic evidence only. No batching gate or production precision setting was changed.")
        save("completed")
        return directory
    except BaseException as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error),
                                              "traceback": traceback.format_exc()}, finished_at=time.time())
        atomic_json(directory / "report.json", report)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--strict-accumulation", action="store_true")
    parser.add_argument("--question-ids", nargs=2, default=["mmspec_401", "mmspec_236"])
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--isolation-check", action="store_true",
                        help="Perturb only request two's pixels and swap logical request rows/images")
    parser.add_argument("--replay-steps", nargs="+", type=int,
                        help="Zero-based emitted-token indices for exact-prefix cached/full recomputation diagnostics")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--split", choices=["testmini", "test"], default="testmini")
    run(parser.parse_args())
