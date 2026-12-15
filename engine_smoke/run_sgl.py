"""SGLang smoke test, same protocol as run_vllm.py.

usage: python run_sgl.py --config eagle3 --prompts prompts.json --out result.json
"""
import argparse
import json
import os
import time
import traceback

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
EAGLE1_LOCAL = os.path.expanduser("~/smoke/drafts/eagle1-sglang")

CONFIGS = {
    "greedy": {},
    "eagle3": {
        "speculative_algorithm": "EAGLE3",
        "speculative_draft_model_path": "Rayzl/qwen2.5-vl-7b-eagle3-sgl",
        "speculative_num_steps": 3,
        "speculative_eagle_topk": 1,
        "speculative_num_draft_tokens": 4,
    },
    # settings from the draft's model card (tree drafting); 24-token trees for
    # 60 concurrent requests OOM at the default 0.8 static fraction, so use the
    # card's 0.7 to leave room for verification activations
    "eagle3_tree": {
        "speculative_algorithm": "EAGLE3",
        "speculative_draft_model_path": "Rayzl/qwen2.5-vl-7b-eagle3-sgl",
        "speculative_num_steps": 4,
        "speculative_eagle_topk": 6,
        "speculative_num_draft_tokens": 24,
        "mem_fraction_static": 0.7,
    },
    # MMSpec's EAGLE-1 draft with its architecture renamed for SGLang
    "eagle1": {
        "speculative_algorithm": "EAGLE",
        "speculative_draft_model_path": EAGLE1_LOCAL,
        "speculative_num_steps": 3,
        "speculative_eagle_topk": 1,
        "speculative_num_draft_tokens": 4,
    },
    "ngram": {"speculative_algorithm": "NGRAM"},
}


def summarize(outputs, wall_s):
    tokens = sum(o["meta_info"]["completion_tokens"] for o in outputs)
    verify = sum(o["meta_info"].get("spec_verify_ct", 0) or 0 for o in outputs)
    return {
        "wall_s": wall_s,
        "output_tokens": tokens,
        "tokens_per_s": tokens / wall_s if wall_s else None,
        "verify_steps": verify,
        # tokens committed per verification step include the bonus token
        "accepted_per_step": (tokens / verify - 1) if verify else None,
        "samples": [
            {
                "prompt_tokens": o["meta_info"].get("prompt_tokens"),
                "token_ids": o.get("output_ids"),
                "finish_reason": str(o["meta_info"].get("finish_reason")),
                "text": o["text"][:4000],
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

    import sglang as sgl

    rows = json.load(open(args.prompts))
    prompts = [r["prompt"] for r in rows]
    images = [r["image"] for r in rows]
    cfg = CONFIGS[args.config]
    result = {"engine": "sglang", "config": args.config, "spec": cfg, "ids": [r["id"] for r in rows]}

    kwargs = dict(
        model_path=MODEL,
        dtype="bfloat16",
        context_length=8192,
        mem_fraction_static=0.8,
        disable_radix_cache=True,
        chunked_prefill_size=-1,
        random_seed=0,
        log_level="error",
    )
    kwargs.update(cfg)
    t0 = time.time()
    try:
        engine = sgl.Engine(**kwargs)
    except Exception:
        result.update(start_ok=False, error=traceback.format_exc()[-4000:])
        json.dump(result, open(args.out, "w"), indent=1)
        return
    result.update(start_ok=True, startup_s=time.time() - t0)

    sp = {"temperature": 0.0, "max_new_tokens": args.max_tokens}
    try:
        engine.generate(prompt=prompts[:2], image_data=images[:2], sampling_params=sp)  # warmup
        t = time.time()
        seq = [engine.generate(prompt=p, image_data=i, sampling_params=sp) for p, i in zip(prompts, images)]
        result["sequential"] = summarize(seq, time.time() - t)
        # persist batch-1 results now: an engine crash under load kills this process
        json.dump(dict(result, run_ok=False, error="all_at_once not finished"), open(args.out, "w"), indent=1)
        t = time.time()
        batch = engine.generate(prompt=prompts, image_data=images, sampling_params=sp)
        result["all_at_once"] = summarize(batch, time.time() - t)
        result["run_ok"] = True
    except Exception:
        result.update(run_ok=False, error=traceback.format_exc()[-4000:])
    finally:
        try:
            engine.shutdown()
        except Exception:
            pass
    json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
