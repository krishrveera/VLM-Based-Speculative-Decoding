"""Build serving workloads from an MMSpec split at fixed image-resolution settings.

Each session is one MMSpec question with all of its turns. Images are resized
once here (Qwen2.5-VL smart_resize, 28-pixel grid) so every engine and method
receives identical pixels and an identical number of visual tokens:

  default  MMSpec's own processor range, 256-1280 visual tokens per image
  low      about 256 visual tokens per image
  high     about 1280 visual tokens per image
  xhigh    about 4096 visual tokens per image

usage: python prep_workload.py <mmspec split dir> <out dir> [setting ...]
"""
import ast
import json
import os
import sys

from PIL import Image

try:
    from qwen_vl_utils import smart_resize
except ImportError:
    from qwen_vl_utils.vision_process import smart_resize

PATCH = 28 * 28
SETTINGS = {
    "default": (256 * PATCH, 1280 * PATCH),
    "low": (256 * PATCH, 256 * PATCH),
    "high": (1280 * PATCH, 1280 * PATCH),
    "xhigh": (4096 * PATCH, 4096 * PATCH),
}


def main(split_dir, out_dir, settings):
    rows = [json.loads(l) for l in open(os.path.join(split_dir, "mmspec.jsonl")) if l.strip()]
    for name in settings:
        lo, hi = SETTINGS[name]
        img_dir = os.path.join(out_dir, "images", name)
        os.makedirs(img_dir, exist_ok=True)
        sessions, tokens = [], []
        for d in rows:
            turns = d["turns"] if isinstance(d["turns"], list) else ast.literal_eval(d["turns"])
            img = Image.open(os.path.join(split_dir, "images", d["image"])).convert("RGB")
            h, w = smart_resize(img.height, img.width, factor=28, min_pixels=lo, max_pixels=hi)
            path = os.path.join(img_dir, f"{d['id']}.png")
            if not os.path.exists(path):
                img.resize((w, h), Image.BICUBIC).save(path)
            n_visual = (h // 28) * (w // 28)
            tokens.append(n_visual)
            sessions.append(
                {
                    "id": d["id"],
                    "task": d.get("topic") or d.get("category"),
                    "category": d.get("category"),
                    "turns": turns,
                    "image": path,
                    "height": h,
                    "width": w,
                    "visual_tokens": n_visual,
                }
            )
        out = os.path.join(out_dir, f"workload_{name}.json")
        json.dump(sessions, open(out, "w"), indent=1)
        n_turns = sum(len(s["turns"]) for s in sessions)
        print(f"{name}: {len(sessions)} sessions, {n_turns} turns, visual tokens "
              f"mean {sum(tokens) / len(tokens):.0f} min {min(tokens)} max {max(tokens)} -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or ["default", "low", "high", "xhigh"])
