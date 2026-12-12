"""Build first-turn MMSpec prompts for engine smoke tests.

Reproduces MMSpec's Qwen2.5-VL prompt (system text, image, question) and
pre-resizes every image to the processor's 256-1280 visual-token range, so
every engine receives identical pixels and identical visual token counts.

usage: python prep_prompts.py <mmspec split dir> <out dir>
"""
import ast
import json
import os
import sys

from PIL import Image
from transformers import AutoProcessor

try:
    from qwen_vl_utils import smart_resize
except ImportError:
    from qwen_vl_utils.vision_process import smart_resize

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1280 * 28 * 28
SYSTEM = (
    "A chat between a curious human and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the human's questions."
)


def main(split_dir, out_dir):
    proc = AutoProcessor.from_pretrained(
        MODEL, use_fast=True, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    rows = []
    with open(os.path.join(split_dir, "mmspec.jsonl")) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            turns = d["turns"] if isinstance(d["turns"], list) else ast.literal_eval(d["turns"])
            img = Image.open(os.path.join(split_dir, "images", d["image"])).convert("RGB")
            h, w = smart_resize(
                img.height, img.width, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
            )
            img = img.resize((w, h), Image.BICUBIC)
            path = os.path.join(out_dir, "images", f"{d['id']}.png")
            img.save(path)
            messages = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": turns[0]}]},
            ]
            prompt = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            n_tokens = len(proc(images=[img], text=prompt, return_tensors="pt")["input_ids"][0])
            rows.append(
                {
                    "id": d["id"],
                    "category": d["category"],
                    "num_turns": len(turns),
                    "prompt": prompt,
                    "image": path,
                    "height": h,
                    "width": w,
                    "hf_prompt_tokens": n_tokens,
                }
            )
    with open(os.path.join(out_dir, "prompts.json"), "w") as f:
        json.dump(rows, f, indent=1)
    mean_tokens = sum(r["hf_prompt_tokens"] for r in rows) / len(rows)
    print(f"{len(rows)} prompts written; mean prompt tokens {mean_tokens:.0f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
