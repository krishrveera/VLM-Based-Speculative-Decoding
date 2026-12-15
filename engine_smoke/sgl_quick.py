"""Minimal SGLang check: start the engine and answer two image prompts."""
import json
import sys
import time

if __name__ == "__main__":
    import sglang as sgl

    rows = json.load(open(sys.argv[1]))[:2]
    extra = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    t = time.time()
    engine = sgl.Engine(
        model_path="Qwen/Qwen2.5-VL-7B-Instruct",
        dtype="bfloat16",
        context_length=8192,
        mem_fraction_static=0.8,
        disable_radix_cache=True,
        chunked_prefill_size=-1,
        random_seed=0,
        log_level="error",
        **extra,
    )
    print(f"STARTED in {time.time() - t:.0f}s", flush=True)
    outs = engine.generate(
        prompt=[r["prompt"] for r in rows],
        image_data=[r["image"] for r in rows],
        sampling_params={"temperature": 0.0, "max_new_tokens": 64},
    )
    for o in outs:
        m = o["meta_info"]
        print("OUT", m.get("prompt_tokens"), m.get("completion_tokens"), m.get("spec_verify_ct"),
              repr(o["text"][:80]), flush=True)
    engine.shutdown()
    print("QUICK_OK", flush=True)
