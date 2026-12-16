"""Prepare only the MMSpec test captions used by the pilot, on a local CPU."""

import argparse
import ast
import hashlib
import io
import json
import math
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
REV = "290486861eabd746075ca776adb66175636c1fc0"
URL = f"https://raw.githubusercontent.com/killthefullmoon/MMSpec/{REV}/dataset/MMSpec/test/"
SEED = 42
FACTOR = 28
MIN, MAX = 256 * FACTOR**2, 1280 * FACTOR**2


def resize_grid(width, height):
    """serving_bench/prep_workload.py default, equivalent to qwen-vl-utils 0.0.11
    smart_resize without importing torch or torchvision on the staging host.
    """
    dims = (width, height)
    if max(dims) / min(dims) > 200:
        raise ValueError("Unsupported aspect ratio")
    grid = [max(1, round(d / FACTOR)) * FACTOR for d in dims]
    if math.prod(grid) < MIN:
        scale = math.sqrt(MIN / math.prod(dims))
        grid = [math.ceil(d * scale / FACTOR) * FACTOR for d in dims]
    elif math.prod(grid) > MAX:
        scale = math.sqrt(math.prod(dims) / MAX)
        grid = [math.floor(d / scale / FACTOR) * FACTOR for d in dims]
    return tuple(grid)


def sample(rows):
    ids, images, eligible = set(), set(), []
    for row in rows:
        if (row.get("topic") or row["category"]) != "image captioning":
            continue
        key, name = row["id"], row["image"]
        if key in ids or name in images:
            continue
        turns = row["turns"]
        if isinstance(turns, str):
            turns = ast.literal_eval(turns)
        if len(turns) != 1 or not isinstance(turns[0], str):
            raise ValueError(f"Expected a single caption prompt for {key}")
        if Path(name).name != name or not key.replace("_", "").isalnum():
            raise ValueError("Expected plain MMSpec IDs and image filenames")
        ids.add(key)
        images.add(name)
        eligible.append((key, turns[0], name))
    if len(eligible) < 3:
        raise ValueError("Need two warmups and at least one measured caption")
    return random.Random(SEED).sample(eligible, min(34, len(eligible)))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(root=None, out=HERE / "data"):
    """Use an existing test split or fetch the selected files at the pinned SHA."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def read(name):
        if root is not None:
            return (Path(root) / name).read_bytes()
        with urllib.request.urlopen(URL + name, timeout=30) as response:
            return response.read()

    def stage(item):
        key, prompt, name = item
        with Image.open(io.BytesIO(read("images/" + name))) as source:
            rgb = source.convert("RGB").resize(resize_grid(*source.size), Image.Resampling.BICUBIC)
        image = key + ".png"
        rgb.save(out / image)
        return {"id": key, "prompt": prompt, "image": image}, {
            "id": key, "prompt_sha256": digest(prompt.encode()),
            "rgb_sha256": digest(rgb.tobytes()), "width": rgb.width, "height": rgb.height,
        }

    selected = sample(json.loads(line) for line in read("mmspec.jsonl").splitlines() if line.strip())
    with ThreadPoolExecutor(max_workers=4) as pool:
        requests, records = zip(*pool.map(stage, selected))
    if len(set(r["rgb_sha256"] for r in records)) != len(records):
        raise ValueError("Repeated image pixels detected")
    (out / "requests.json").write_text(json.dumps(requests, indent=2) + "\n", encoding="utf-8")
    return {
        "mmspec_revision": REV, "split": "test", "seed": SEED, "factor": FACTOR,
        "min_pixels": MIN, "max_pixels": MAX, "warmup": list(records[:2]),
        "measured": list(records[2:]),
    }


def validate(out=HERE / "data"):
    """Offline check of the exact request order, prompts and pixels before upload."""
    out = Path(out)
    manifest = json.loads((HERE / "manifest.json").read_bytes())
    requests = json.loads((out / "requests.json").read_bytes())
    for row, ref in zip(requests, manifest["warmup"] + manifest["measured"], strict=True):
        if (row["id"] != ref["id"] or row["image"] != ref["id"] + ".png"
                or digest(row["prompt"].encode()) != ref["prompt_sha256"]):
            raise ValueError(f"Request mismatch for {ref['id']}")
        with Image.open(out / row["image"]) as image:
            if (image.size != (ref["width"], ref["height"]) or image.mode != "RGB"
                    or digest(image.tobytes()) != ref["rgb_sha256"]):
                raise ValueError(f"Image mismatch for {ref['id']}")
    return requests


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Local MMSpec dataset/MMSpec/test directory")
    parser.add_argument("--check", action="store_true", help="Validate staged requests offline")
    args = parser.parse_args()
    if not args.check:
        built = prepare(args.root)
        path = HERE / "manifest.json"
        if path.exists() and built != json.loads(path.read_bytes()):
            raise ValueError("Prepared workload differs from the pinned manifest")
        if not path.exists():
            path.write_text(json.dumps(built, indent=2) + "\n", encoding="utf-8")
    print(f"Verified 2 warmups and {len(validate()) - 2} measured MMSpec captions")
