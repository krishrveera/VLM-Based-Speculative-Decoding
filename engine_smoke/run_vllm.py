"""vLLM smoke test: does a speculative method start with images, match greedy,
and what acceptance does it reach on MMSpec first-turn prompts?

Each config runs twice: one request at a time (batch 1), then all prompts in a
single call so the engine batches them continuously.

usage: python run_vllm.py --config eagle3 --prompts prompts.json --out result.json
"""
import argparse
import json
import os
import time
import traceback

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1280 * 28 * 28

CONFIGS = {
    "greedy": None,
    "eagle3": {
        "method": "eagle3",
        "model": "Rayzl/qwen2.5-vl-7b-eagle3-sgl",
        "num_speculative_tokens": 3,
    },
    # MMSpec's EAGLE-1 draft; its config.json lacks model_type, so a local
    # copy adds "model_type": "llama" (weights untouched)
    "eagle1": {
        "method": "eagle",
        "model": os.path.expanduser("~/smoke/drafts/eagle1-vllm"),
        "num_speculative_tokens": 3,
    },
    "ngram": {
        "method": "ngram",
        "num_speculative_tokens": 5,
        "prompt_lookup_max": 4,
        "prompt_lookup_min": 2,
    },
    "suffix": {"method": "suffix"},
}
SPEC_COUNTERS = (
    "vllm:spec_decode_num_drafts",
    "vllm:spec_decode_num_draft_tokens",
    "vllm:spec_decode_num_accepted_tokens",
)


def spec_counters(llm):
    values = {}
    names = []
    for m in llm.get_metrics():
        if "spec" in m.name:
            names.append(m.name)
        if m.name in SPEC_COUNTERS:
            values[m.name] = getattr(m, "value", None)
    return values, sorted(set(names))


def delta(after, before):
    return {k: (after.get(k) or 0) - (before.get(k) or 0) for k in SPEC_COUNTERS}


def summarize(outputs, wall_s, counters):
    tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    drafts = counters["vllm:spec_decode_num_drafts"]
    accepted = counters["vllm:spec_decode_num_accepted_tokens"]
    return {
        "wall_s": wall_s,
        "output_tokens": tokens,
        "tokens_per_s": tokens / wall_s if wall_s else None,
        "counters": counters,
        "accepted_per_step": accepted / drafts if drafts else None,
        "samples": [
            {
                "prompt_tokens": len(o.prompt_token_ids),
                "token_ids": list(o.outputs[0].token_ids),
                "finish_reason": o.outputs[0].finish_reason,
                "text": o.outputs[0].text[:4000],
            }
            for o in outputs
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    args = ap.parse_args()

    from PIL import Image
    from vllm import LLM, SamplingParams

    rows = json.load(open(args.prompts))
    inputs = [
        {"prompt": r["prompt"], "multi_modal_data": {"image": Image.open(r["image"]).convert("RGB")}}
        for r in rows
    ]
    spec = CONFIGS[args.config]
    result = {"engine": "vllm", "config": args.config, "spec": spec, "ids": [r["id"] for r in rows]}

    t0 = time.time()
    try:
        llm = LLM(
            model=MODEL,
            dtype="bfloat16",
            max_model_len=8192,
            gpu_memory_utilization=0.85,
            limit_mm_per_prompt={"image": 1},
            mm_processor_kwargs={"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
            enable_prefix_caching=False,
            disable_log_stats=False,
            seed=0,
            speculative_config=spec,
        )
    except Exception:
        result.update(start_ok=False, error=traceback.format_exc()[-4000:])
        json.dump(result, open(args.out, "w"), indent=1)
        return
    result.update(start_ok=True, startup_s=time.time() - t0)

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    try:
        llm.generate(inputs[:2], sp, use_tqdm=False)  # warmup

        before, names = spec_counters(llm)
        result["spec_metric_names"] = names
        t = time.time()
        seq = [llm.generate([x], sp, use_tqdm=False)[0] for x in inputs]
        seq_s = time.time() - t
        mid, _ = spec_counters(llm)
        result["sequential"] = summarize(seq, seq_s, delta(mid, before))

        t = time.time()
        batch = llm.generate(inputs, sp, use_tqdm=False)
        batch_s = time.time() - t
        after, _ = spec_counters(llm)
        result["all_at_once"] = summarize(batch, batch_s, delta(after, mid))
        result["run_ok"] = True
    except Exception:
        result.update(run_ok=False, error=traceback.format_exc()[-4000:])
    json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
