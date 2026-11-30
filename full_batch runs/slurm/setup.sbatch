#!/usr/bin/env bash
# Submit with inspected account/QoS and exactly one GPU. No setup on login node.
#SBATCH --job-name=specvlm-setup
#SBATCH --ntasks=1
set -Eeuo pipefail
campaign=${1:?campaign directory}
source_root=${2:?immutable source snapshot}
test -n "${SLURM_JOB_ID:-}" || exit 2
module load anaconda/2023.09
unset PYTHONPATH
export HF_HOME="$campaign/assets/hf"
export PIP_CACHE_DIR="$campaign/assets/pip"
export TMPDIR="$campaign/tmp"
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$TMPDIR" "$campaign/manifests"
nvidia-smi
if [ ! -x "$campaign/env/bin/python" ]; then
  python -m venv "$campaign/env"
fi
py="$campaign/env/bin/python"
"$py" -m pip install --upgrade pip
"$py" -m pip install -r "$source_root/full_batch runs/requirements.txt"
"$py" -c 'import torch,transformers; from transformers import Qwen2_5_VLForConditionalGeneration; print(torch.__version__,transformers.__version__,torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
"$py" -m pip freeze > "$campaign/manifests/pip-freeze.txt"
upstream="$campaign/assets/MMSpec"
if [ ! -d "$upstream/.git" ]; then
  git clone --filter=blob:none --no-checkout https://github.com/killthefullmoon/MMSpec.git "$upstream"
fi
git -C "$upstream" checkout 290486861eabd746075ca776adb66175636c1fc0
MMSPEC_UPSTREAM_ROOT="$upstream" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$py" -m pytest "$source_root/full_batch runs/tests" -q \
  --junitxml="$campaign/manifests/setup-tests.xml"
"$py" "$source_root/full_batch runs/tools/audit_upstream.py" "$upstream" \
  --out "$campaign/manifests/upstream-audit.json"
"$py" "$source_root/full_batch runs/tools/stage_assets.py" "$campaign" --methods target vispec eagle eagle2
# Exercise the real staged processor and GPU identity API before a long pilot.
# This does not load target weights or count as a GPU inference benchmark.
"$py" - "$campaign" "$source_root" <<'PY'
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor

campaign, source = map(Path, sys.argv[1:])
sys.path.insert(0, str(source / "full_batch runs" / "tools"))
from artifacts import atomic_json
from run_cell import environment, messages

config = json.loads((source / "full_batch runs" / "config.json").read_text())
target = json.loads((campaign / "manifests" / "checkpoints.json").read_text())["target"]
assert target["status"] == "ready" and target["repo_id"] == config["target_model"]
env = environment()
assert env["torch"].startswith("2.7.0") and env["transformers"] == "4.51.3", env
assert env["cuda_available"] and torch.cuda.device_count() == 1, env
assert torch.cuda.is_bf16_supported(), "Benchmark requires native BF16 support"
processor = AutoProcessor.from_pretrained(
    target["repo_id"], revision=target["revision"], local_files_only=True, use_fast=True,
    min_pixels=config["min_pixels"], max_pixels=config["max_pixels"])
processor.tokenizer.padding_side = "left"
images = [Image.new("RGB", (448, 448), "red"), Image.new("RGB", (560, 448), "blue")]
questions = ["Describe this image.", "Describe the image and explain which color fills most of it."]
prompts = [processor.apply_chat_template(messages({"turns": [q]}, [], 0),
            tokenize=False, add_generation_prompt=True) for q in questions]
assert all(isinstance(prompt, str) for prompt in prompts)
inputs = processor(images=images, text=prompts, padding=True, return_tensors="pt")
assert inputs["input_ids"].shape[0] == 2 and inputs["image_grid_thw"].shape[0] == 2
assert bool(inputs["attention_mask"][:, -1].all())
image_token = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
expected = inputs["image_grid_thw"].prod(-1) // processor.image_processor.merge_size ** 2
assert torch.equal((inputs["input_ids"] == image_token).sum(-1), expected)
atomic_json(campaign / "manifests" / "setup-preflight.json", {
    "passed": True, "slurm_job_id": os.environ["SLURM_JOB_ID"], "environment": env,
    "target_revision": target["revision"], "processor_class": type(processor).__name__,
    "input_shape": list(inputs["input_ids"].shape),
    "image_grid_thw": inputs["image_grid_thw"].tolist(),
    "prompt_lengths": inputs["attention_mask"].sum(-1).tolist()})
print("PROCESSOR_ENVIRONMENT_PREFLIGHT_PASSED", flush=True)
PY
printf 'SETUP_READY\n'
