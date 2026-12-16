"""CPU-only Modal staging. No GPUs are defined in this app."""
import hashlib
import json
import time
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

import modal

# Official v1.0.0-cu130 build. Keep CUDA headers and nvcc available for JIT.
IMAGE = "lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97"
MODELS = {
    "target": ("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5"),
    "draft": ("Rayzl/qwen2.5-vl-7b-eagle3-sgl", "38d2bc0a460b6be04a33d489ba647c0fd6f36830"),
}
ROOT = Path("/assets")
HERE = Path(__file__).parent
app = modal.App("specepd-stage")
assets = modal.Volume.from_name("specepd-assets-v1", create_if_missing=True)
image = modal.Image.from_registry(IMAGE, setup_dockerfile_commands=["ENTRYPOINT []"])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def versions():
    out = {}
    for name in ("sglang", "torch", "transformers", "sglang-kernel", "mooncake-transfer-engine-cuda13",
                 "sglang-router", "flashinfer-python", "huggingface-hub", "pillow", "aiohttp"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


prep_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface-hub==1.8.0", "safetensors==0.7.0", "numpy==2.3.5")


@app.function(image=prep_image, cpu=(2, 4), memory=(8192, 16384), timeout=900,
              volumes={ROOT: assets}, retries=0, min_containers=0, max_containers=1,
              scaledown_window=5)
def stage(files, manifest_hash):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    start = time.monotonic()
    info = dict(image=IMAGE, manifest_sha256=manifest_hash, models={})
    print(info, flush=True)
    for role, (repo, revision) in MODELS.items():
        folder = ROOT / revision
        # local_dir keeps HF file metadata for interrupted CPU downloads.
        print("Checking", repo, revision, flush=True)
        snapshot_download(repo_id=repo, revision=revision, local_dir=folder,
                          allow_patterns=["*.safetensors", "*.json", "merges.txt"], max_workers=5)
        assets.commit()
        names = (set(json.loads((folder / "model.safetensors.index.json").read_bytes())
                     ["weight_map"].values()) if role == "target" else {"model.safetensors"})
        for name in names:
            with safe_open(folder / name, framework="numpy") as f:
                if not f.keys():
                    raise RuntimeError("Empty shard")
        info["models"][role] = dict(repo=repo, revision=revision, shards={
            name: (folder / name).stat().st_size for name in sorted(names)},
            config_sha256=sha(folder / "config.json"))
    target = ROOT / MODELS["target"][1]
    info["tokenizer"] = json.loads((target / "tokenizer_config.json").read_bytes()).get("tokenizer_class")
    info["processor_config"] = json.loads((target / "preprocessor_config.json").read_bytes())
    info["chat_template_sha256"] = sha(target / "chat_template.json")
    info["tokenizer_sha256"] = sha(target / "tokenizer.json")
    data = ROOT / manifest_hash
    data.mkdir(exist_ok=True)
    for name, content in files.items():
        if Path(name).name != name:
            raise ValueError(name)
        (data / name).write_bytes(content)
    info["elapsed_s"] = round(time.monotonic() - start, 2)
    (data / "ready.json").write_text(json.dumps(info, indent=2))
    assets.commit()
    return info


@app.local_entrypoint()
def main(credits: float = 0):
    import workload
    if not 1 <= credits < float("inf"):
        raise ValueError("Provide verified free credits via --credits before CPU staging")
    requests = workload.validate()
    files = {n: (HERE / "data" / n).read_bytes()
             for n in ["requests.json", *(r["image"] for r in requests)]}
    print("CPU preparation only. Reserve $1 for image, staging, short-term storage and egress.")
    print(json.dumps(stage.remote(files, sha(HERE / "manifest.json")), indent=2))
