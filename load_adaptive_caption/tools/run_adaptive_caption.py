"""Image captioning on MMSpec: greedy vs fixed draft tree vs load-adaptive tree.

Tests Uni-LaSpec's load-adaptive verification (arXiv:2611.01617, Sec. III-D;
see load_adaptive.py) on MMSpec's captioning questions with the existing
EAGLE-1 or ViSpec drafter. Reuses run_cell's dataset loader, prompts and
cohort runner, so timing covers the same span as Setting B (processor and
vision through detokenization). This is an exploratory driver: it does not
write Setting B's evidence/validation records.

Step 1, measure the verifier cost curve and its knee W* (Eq. 17):
  python tools/run_adaptive_caption.py profile --revision <sha> --rows 16 \
      --context 1024 --epsilon 0.1 --out results/adaptive_caption

Step 1b, calibrate tree size per load on held-out questions (end-to-end
tokens/s, so drafting cost counts; the Eq. 17 rule only sees verification):
  python tools/run_adaptive_caption.py calibrate ... --split testmini --out results/adaptive_caption

Step 2, run the modes at each batch size (measured uses calibration.json;
questions that appear in the calibration split are excluded):
  python tools/run_adaptive_caption.py run --dataset-root <MMSpec>/dataset/MMSpec \
      --revision <sha> --method eagle --drafter-path <snapshot dir> \
      --upstream-root <MMSpec checkout at 2904868> --step-budget <W*> \
      --batch-sizes 1 2 4 8 16 --out results/adaptive_caption
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

# This folder's tools (patched tree_engine / drafter_adapter) come first; the rest of
# the engine (run_cell, engine, core, ...) and config.json come unchanged from Setting B.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "full_batch runs"
sys.path[:0] = [str(HERE), str(ROOT / "tools")]


def load_target(config, revision):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config["target_model"], revision=revision, torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa")
    processor = AutoProcessor.from_pretrained(
        config["target_model"], revision=revision, use_fast=True,
        min_pixels=config["min_pixels"], max_pixels=config["max_pixels"])
    processor.tokenizer.padding_side = "left"
    stops = model.generation_config.eos_token_id
    stops = [stops] if isinstance(stops, int) else list(stops or [])
    if processor.tokenizer.eos_token_id is not None:
        stops.append(processor.tokenizer.eos_token_id)
    return model, processor, stops


def task_samples(dataset_root, split, task, limit):
    from run_cell import load_samples
    samples, _ = load_samples(Path(dataset_root) / split)
    chosen = [s for s in samples if s.get("topic") == task]
    if not chosen:
        topics = sorted({str(s.get("topic")) for s in samples})
        raise ValueError(f"No {task!r} questions in {split}; topics: {topics}")
    return chosen[:limit] if limit else chosen


def profile(args, config):
    """C_ver(W): one target forward of `n` new tokens on each of `rows` cached rows."""
    import torch
    from load_adaptive import knee_width
    model, _, _ = load_target(config, args.revision)
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(0)
    # Text-only tokens: verify cost depends on KV length and positions, not on
    # whether the cached prefix came from image patches.
    ids = torch.randint(1000, 20000, (args.rows, args.context), generator=gen).to(device)
    costs, detail = {}, []
    with torch.inference_mode():
        cache = model(input_ids=ids, use_cache=True).past_key_values
        for n in args.tokens_per_row:
            query = torch.randint(1000, 20000, (args.rows, n), generator=gen).to(device)
            position = torch.arange(args.context, args.context + n, device=device)
            times = []
            for repeat in range(args.repeats + args.warmup):
                torch.cuda.synchronize()
                start = time.perf_counter()
                model(input_ids=query, past_key_values=cache, use_cache=True, cache_position=position)
                torch.cuda.synchronize()
                if repeat >= args.warmup:
                    times.append(time.perf_counter() - start)
                cache.crop(args.context)
            width = args.rows * n
            costs[width] = statistics.median(times)
            detail.append({"rows": args.rows, "tokens_per_row": n, "width": width,
                           "median_s": costs[width], "times_s": times})
            print(f"W={width:5d} ({args.rows} x {n:3d}) median {costs[width] * 1e3:.2f} ms", flush=True)
    knee = knee_width(costs, epsilon=args.epsilon, reference=args.reference)
    out = {"rows": args.rows, "context": args.context, "epsilon": args.epsilon,
           "reference_width": args.reference, "knee_width": knee, "costs": detail,
           "gpu": torch.cuda.get_device_name(0)}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "verify_profile.json").write_text(json.dumps(out, indent=1))
    print(f"KNEE W* = {knee} (epsilon {args.epsilon}, reference {args.reference})")


def calibrate(args, config):
    """Tokens/s for each constant tree size at each batch size; best size per batch."""
    from drafter_adapter import UpstreamDrafterAdapter
    from load_adaptive import TableTreePolicy
    from tree_engine import BatchedTreeTarget
    base = task_samples(args.dataset_root, args.split, args.task, 0)
    model, processor, stops = load_target(config, args.revision)
    pad, image = processor.tokenizer.pad_token_id, model.config.image_token_id
    adapter = UpstreamDrafterAdapter(args.method, model, args.drafter_path, args.upstream_root)
    sizes = [n for n in args.sizes if n <= adapter.default_tree_nodes]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, table = [], []
    for batch in args.batch_sizes:
        need = batch * args.cohorts  # cycle the few calibration questions, with distinct ids
        samples = [{**base[i % len(base)], "id": f"{base[i % len(base)]['id']}#c{i}"} for i in range(need)]
        best = None
        for n in sizes:
            engine = BatchedTreeTarget(model, pad, stops, image, adapter,
                                       tree_budget=TableTreePolicy.constant(n, adapter.default_tree_nodes))
            r = run_mode(engine, processor, samples, batch, config, args.method, args.max_new_tokens)
            row = {"batch_size": batch, "nodes": n, "tokens_per_s": r["tokens_per_s"],
                   "accepted_per_round": r["accepted_per_round"], "draft_time_s": r["draft_time_s"],
                   "verification_time_s": r["verification_time_s"]}
            rows.append(row)
            print(json.dumps(row), flush=True)
            if best is None or row["tokens_per_s"] > best["tokens_per_s"]:
                best = row
        table.append([batch, best["nodes"]])
    if table[0][0] != 1:
        table.insert(0, [1, table[0][1]])
    result = {"split": args.split, "task": args.task, "questions": [s["id"] for s in base],
              "method": args.method, "max_new_tokens": args.max_new_tokens, "cohorts": args.cohorts,
              "rows": rows, "table": table}
    (out / "calibration.json").write_text(json.dumps(result, indent=1))
    print("TABLE", json.dumps(table))


def run_mode(engine, processor, samples, batch, config, method, max_new_tokens):
    from run_cell import run_cohort
    groups = [samples[i:i + batch] for i in range(0, len(samples), batch)]
    run_cohort(engine, processor, groups[0], {**config, "max_new_tokens": 16}, method)  # warm-up
    cohorts = [run_cohort(engine, processor, g, {**config, "max_new_tokens": max_new_tokens}, method)
               for g in groups]
    turns = [t for c in cohorts for q in c["questions"] for t in q["turns"]]
    tokens = sum(t["new_tokens"] for t in turns)
    elapsed = sum(c["elapsed_s"] for c in cohorts)
    accepted = sum(t["accepted_draft_tokens"] or 0 for t in turns)
    rounds = sum(t["verification_rounds"] or 0 for t in turns)
    proposed = [p for t in turns for p in t.get("proposed_lengths") or []]
    return {"batch_size": batch, "questions": len(samples), "new_tokens": tokens,
            "elapsed_s": elapsed, "tokens_per_s": tokens / elapsed if elapsed else None,
            "accepted_per_round": accepted / rounds if rounds else None,
            "mean_draft_nodes": statistics.mean(proposed) if proposed else None,
            "draft_time_s": sum(c["draft_time_s"] or 0 for c in cohorts),
            "verification_time_s": sum(c["verification_time_s"] or 0 for c in cohorts),
            "peak_gpu_allocated_bytes": max(c["peak_gpu_allocated_bytes"] or 0 for c in cohorts),
            "cohorts": cohorts}


def token_ids(result):
    return {(q["question_id"], t["turn_index"]): t["token_ids"]
            for c in result["cohorts"] for q in c["questions"] for t in q["turns"]}


def run(args, config):
    from drafter_adapter import UpstreamDrafterAdapter
    from engine import BatchedTarget
    from load_adaptive import TableTreePolicy, TreeBudgetPolicy
    from tree_engine import BatchedTreeTarget
    samples = task_samples(args.dataset_root, args.split, args.task, 0)
    held_out = set()
    if args.exclude_split:
        held_out = {s["id"] for s in task_samples(args.dataset_root, args.exclude_split, args.task, 0)}
        samples = [s for s in samples if s["id"] not in held_out]
    samples = samples[:args.limit] if args.limit else samples
    print(f"excluded {len(held_out)} calibration questions", flush=True)
    print(f"{len(samples)} {args.task!r} questions from {args.split}", flush=True)
    model, processor, stops = load_target(config, args.revision)
    pad, image = processor.tokenizer.pad_token_id, model.config.image_token_id
    engines = {"greedy": (BatchedTarget(model, pad, stops, image), "greedy")}
    if {"fixed", "adaptive", "measured", "small"} & set(args.modes):
        adapter = UpstreamDrafterAdapter(args.method, model, args.drafter_path, args.upstream_root)
        engines["fixed"] = (BatchedTreeTarget(model, pad, stops, image, adapter), args.method)
        if "adaptive" in args.modes:
            if args.step_budget is None:
                raise SystemExit("--step-budget is required for adaptive mode (from the profile step)")
            policy = TreeBudgetPolicy(step_budget=args.step_budget,
                                      max_nodes=adapter.default_tree_nodes, min_nodes=args.min_nodes)
            engines["adaptive"] = (BatchedTreeTarget(model, pad, stops, image, adapter,
                                                     tree_budget=policy), args.method)
        if "measured" in args.modes:
            cal = json.loads(Path(args.table).read_text())
            policy = TableTreePolicy(tuple(tuple(e) for e in cal["table"]), adapter.default_tree_nodes)
            engines["measured"] = (BatchedTreeTarget(model, pad, stops, image, adapter,
                                                     tree_budget=policy), args.method)
        if "small" in args.modes:
            policy = TableTreePolicy.constant(args.small_nodes, adapter.default_tree_nodes)
            engines["small"] = (BatchedTreeTarget(model, pad, stops, image, adapter,
                                                  tree_budget=policy), args.method)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for batch in args.batch_sizes:
        base = None
        for mode in ["greedy"] + [m for m in args.modes if m != "greedy"]:
            engine, method = engines[mode]
            result = run_mode(engine, processor, samples, batch, config, method, args.max_new_tokens)
            result.update(mode=mode, method=None if mode == "greedy" else args.method,
                          step_budget=args.step_budget if mode == "adaptive" else None,
                          excluded_questions=sorted(held_out))
            if mode == "greedy":
                base = result
            ids, ref = token_ids(result), token_ids(base)
            result["speedup_vs_greedy"] = result["tokens_per_s"] / base["tokens_per_s"]
            result["exact_match_vs_greedy"] = sum(ids[k] == ref.get(k) for k in ids) / len(ids)
            (out / f"{mode}_b{batch}.json").write_text(json.dumps(result))
            row = {k: result[k] for k in ["mode", "batch_size", "tokens_per_s", "speedup_vs_greedy",
                                          "accepted_per_round", "mean_draft_nodes", "exact_match_vs_greedy"]}
            summary.append(row)
            print(json.dumps(row), flush=True)
            (out / "summary.json").write_text(json.dumps(summary, indent=1))  # kept current after every cell


def main():
    config = json.loads((ROOT / "config.json").read_text())
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("profile")
    p.add_argument("--revision", required=True)
    p.add_argument("--rows", type=int, default=16)
    p.add_argument("--context", type=int, default=1024, help="cached tokens per row (prompt length)")
    p.add_argument("--tokens-per-row", type=int, nargs="+", default=[1, 2, 4, 8, 16, 24, 30])
    p.add_argument("--reference", type=int, default=16)
    p.add_argument("--epsilon", type=float, required=True)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset-root", required=True)
    r.add_argument("--split", default="test")
    r.add_argument("--task", default="image captioning")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--revision", required=True)
    r.add_argument("--method", choices=["eagle", "eagle2", "vispec"], default="eagle")
    r.add_argument("--drafter-path")
    r.add_argument("--upstream-root")
    r.add_argument("--modes", nargs="+", choices=["greedy", "fixed", "adaptive", "measured", "small"],
                   default=["greedy", "fixed", "adaptive"])
    r.add_argument("--step-budget", type=int)
    r.add_argument("--table", help="calibration.json from the calibrate step (measured mode)")
    r.add_argument("--small-nodes", type=int, default=3, help="tree size for the constant small control")
    r.add_argument("--exclude-split", help="drop questions that appear in this split (the calibration split)")
    r.add_argument("--min-nodes", type=int, default=1)
    r.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    r.add_argument("--max-new-tokens", type=int, default=config["max_new_tokens"])
    r.add_argument("--out", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--dataset-root", required=True)
    c.add_argument("--split", default="testmini")
    c.add_argument("--task", default="image captioning")
    c.add_argument("--revision", required=True)
    c.add_argument("--method", choices=["eagle", "eagle2", "vispec"], default="eagle")
    c.add_argument("--drafter-path", required=True)
    c.add_argument("--upstream-root", required=True)
    c.add_argument("--sizes", type=int, nargs="+", default=[3, 7, 15, 29])
    c.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    c.add_argument("--cohorts", type=int, default=2)
    c.add_argument("--max-new-tokens", type=int, default=256)
    c.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.command == "calibrate":
        calibrate(args, config)
    elif args.command == "profile":
        if args.reference % args.rows:
            ap.error("--reference must be a multiple of --rows (reference width = rows x tokens)")
        profile(args, config)
    else:
        if "measured" in args.modes and not args.table:
            ap.error("measured mode needs --table (from the calibrate step)")
        if {"fixed", "adaptive", "measured", "small"} & set(args.modes) and not (args.drafter_path and args.upstream_root):
            ap.error("fixed/adaptive modes need --drafter-path and --upstream-root")
        run(args, config)


if __name__ == "__main__":
    main()
