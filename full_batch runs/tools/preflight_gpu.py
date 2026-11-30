"""Allocated GPU/environment and real vision-processor checks before model load."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from artifacts import atomic_json


def run(campaign, source):
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        raise RuntimeError("GPU preflight must run in a Slurm allocation")
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    sys.path.insert(0, str(source / "full_batch runs" / "tools"))
    from run_cell import environment, messages

    config = json.loads((source / "full_batch runs" / "config.json").read_text())
    target = json.loads((campaign / "manifests" / "checkpoints.json").read_text())["target"]
    assert target["status"] == "ready" and target["repo_id"] == config["target_model"]
    env = environment()
    assert env["torch"].startswith("2.7.0") and env["transformers"] == "4.51.3", env
    assert env["cuda_available"] and torch.cuda.device_count() == 1, env
    assert env["selected_gpu_uuid"], "Missing GPU UUID"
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
    atomic_json(campaign / "manifests" / f"setup-preflight-{job}.json", {
        "passed": True, "checked_at": time.time(), "slurm_job_id": job, "environment": env,
        "target_revision": target["revision"], "processor_class": type(processor).__name__,
        "input_shape": list(inputs["input_ids"].shape), "image_grid_thw": inputs["image_grid_thw"].tolist(),
        "prompt_lengths": inputs["attention_mask"].sum(-1).tolist()})
    print("PROCESSOR_ENVIRONMENT_PREFLIGHT_PASSED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    run(args.campaign, args.source)
