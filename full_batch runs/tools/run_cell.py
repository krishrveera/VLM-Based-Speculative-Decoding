"""Run one gated, resumable fixed-cohort cell on an authorized single CUDA GPU."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from artifacts import RunStore, atomic_json, digest, gpu_lock, summarize

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get("VLM_SWEEP_OUTPUT_ROOT", ROOT)).resolve()
SYSTEM = "A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human's questions."
SUPPORTED = {"greedy", "pld"}


def environment():
    import torch
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "transformers": importlib.metadata.version("transformers"),
            "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "gpu": subprocess.check_output([
                "nvidia-smi", "--query-gpu=uuid,name,memory.total,driver_version", "--format=csv,noheader"],
                text=True).strip().splitlines()}
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        info["selected_gpu_uuid"] = str(prop.uuid)
        driver = subprocess.check_output(["nvidia-smi", "-i", str(prop.uuid),
                                          "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
        info["hardware"] = {"name": prop.name, "memory_bytes": prop.total_memory,
                            "compute_capability": [prop.major, prop.minor], "driver": driver}
    return info


def load_samples(folder):
    from PIL import Image
    samples, hashes = [], []
    metadata = folder / "mmspec.jsonl"
    hashes.append(hashlib.sha256(metadata.read_bytes()).hexdigest())
    for line in metadata.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        image_path = (folder / "images" / raw["image"]).resolve()
        if not image_path.is_relative_to((folder / "images").resolve()):
            raise ValueError("Dataset image outside images directory")
        hashes.append(hashlib.sha256(image_path.read_bytes()).hexdigest())
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            samples.append({**raw, "image": image,
                            "turns": raw.get("turns") or [raw["prompt"]]})
    if len({s["id"] for s in samples}) != len(samples):
        raise ValueError("Duplicate dataset question ID")
    return samples, digest(hashes)


def smoke_samples(samples, batch_size):
    # Deterministic heterogeneous cases, including every turn of a multi-turn question.
    ordered = sorted(samples, key=lambda s: (s["image"].width * s["image"].height, len(s["turns"][0]), s["id"]))
    multi = next((s for s in ordered if len(s["turns"]) > 1), None)
    if multi is None:
        raise ValueError("Smoke data must include a multi-turn question")
    selected = [ordered[0], ordered[-1], multi]
    selected += sorted(samples, key=lambda s: len(s["turns"][0]), reverse=True)[:3]
    selected += ordered
    return list({s["id"]: s for s in selected}.values())[:max(batch_size, 6)]


def messages(sample, history, turn):
    result = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}]
    for index in range(turn + 1):
        content = ([{"type": "image"}] if index == 0 else [])
        content.append({"type": "text", "text": sample["turns"][index]})
        result.append({"role": "user", "content": content})
        if index < turn:
            result.append({"role": "assistant", "content": [{"type": "text", "text": history[index]}]})
    return result


def clean_text(tokenizer, ids):
    # Same cleanup policy as pinned evaluation/utils.py, while retaining raw token IDs.
    text = tokenizer.decode(ids, spaces_between_special_tokens=False)
    for special in tokenizer.special_tokens_map.values():
        for token in special if isinstance(special, list) else [special]:
            text = text.replace(token, "")
    text = text.strip()
    return text.removeprefix("Assistant:").strip() if text.startswith("Assistant:") else text


def run_cohort(engine, processor, samples, config, method, diagnostic=False):
    import torch
    engine.synchronize()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    histories = {s["id"]: [] for s in samples}
    rows = {s["id"]: {"question_id": s["id"], "topic": s.get("topic"),
                       "expected_turns": len(s["turns"]), "turns": []} for s in samples}
    active_hist, traces = Counter(), []
    for turn in range(max(len(s["turns"]) for s in samples)):
        active = [s for s in samples if turn < len(s["turns"])]
        turn_start = time.perf_counter()
        prompts = [processor.apply_chat_template(messages(s, histories[s["id"]], turn),
                                                   add_generation_prompt=True) for s in active]
        inputs = processor(images=[s["image"] for s in active], text=prompts,
                           padding=True, return_tensors="pt").to(next(engine.model.parameters()).device)
        engine.synchronize()
        prepare_s = time.perf_counter() - turn_start
        generated = engine.generate(inputs, [s["id"] for s in active], config["max_new_tokens"],
                                    method=method, diagnostic=diagnostic)
        active_hist.update(generated["active_requests_per_decode_forward"])
        for entry in generated["trace"]:
            traces.append({"turn_index": turn, **entry})
        for sample, output in zip(active, generated["requests"]):
            output["text"] = clean_text(processor.tokenizer, output["token_ids"])
            output["turn_index"] = turn
            output["ttft_s"] = prepare_s + output["ttft_generate_s"]
            output["latency_s"] = prepare_s + output["latency_generate_s"]
            histories[sample["id"]].append(output["text"])
            rows[sample["id"]]["turns"].append(output)
        del inputs
    engine.synchronize()
    return {"questions": list(rows.values()), "elapsed_s": time.perf_counter() - started,
            "active_requests_per_decode_forward": dict(active_hist), "trace": traces,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0,
            "draft_time_s": None, "verification_time_s": None}


def compare_outputs(batched, serial):
    a = {q["question_id"]: q for r in batched for q in r["questions"]}
    b = {q["question_id"]: q for r in serial for q in r["questions"]}
    if a.keys() != b.keys():
        raise ValueError("Serial comparison question set differs")
    differences = []
    for q in a:
        if len(a[q]["turns"]) != len(b[q]["turns"]):
            raise ValueError("Serial comparison turn count differs")
        for turn, (left, right) in enumerate(zip(a[q]["turns"], b[q]["turns"])):
            x, y = left["token_ids"], right["token_ids"]
            if x != y or left["finish_reason"] != right["finish_reason"]:
                first = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
                differences.append({"question_id": q, "turn": turn, "first_difference_token": first,
                                    "batch_length": len(x), "serial_length": len(y),
                                    "batch_window": x[max(0, first - 3):first + 4],
                                    "serial_window": y[max(0, first - 3):first + 4]})
    return differences


def require_complete(path):
    status_path = path / "status.json"
    if not status_path.exists() or json.loads(status_path.read_text())["status"] != "completed":
        raise ValueError(f"Required validation has not completed: {path}")


def execute(args):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from engine import BatchedTarget

    config = json.loads((ROOT / "config.json").read_text())
    if args.method not in SUPPORTED:
        raise ValueError(f"{args.method} requires a substantial batching port; see upstream_audit.json")
    if args.batch_size not in config["batch_sizes"]:
        raise ValueError("Unsupported requested size")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise ValueError("--revision must be a resolved 40-character HF checkpoint commit")
    env = environment()
    if env["transformers"] != "4.51.3" or not env["torch"].startswith("2.7.0"):
        raise RuntimeError("GPU measurements require torch 2.7.0 and transformers 4.51.3")
    if not env["cuda_available"] or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one authorized CUDA GPU with CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The fixed experiment requires native BF16 support")
    split = "test" if args.stage == "full" or (args.stage == "smoke" and args.batch_size > 60) else "testmini"
    samples, dataset_hash = load_samples(args.dataset_root / split)
    if len(samples) != config["splits"][split]:
        raise ValueError(f"Expected {config['splits'][split]} samples in {split}")
    if args.stage == "smoke":
        samples = smoke_samples(samples, args.batch_size)
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
    comparable_env = {k: env[k] for k in ["python", "torch", "transformers", "cuda", "hardware"]}
    common = {"config": config, "environment": comparable_env, "model_revision": args.revision,
              "engine": "hf_qwen_ragged_cache_v1", "source": source, "attention": "sdpa"}
    config_id = digest(common)[:16]
    batch_root = OUTPUT_ROOT / f"batch_{args.batch_size}" / config_id
    directory = batch_root / args.stage / args.method
    identity = {**common, "method": args.method, "batch_size": args.batch_size,
                "stage": args.stage, "dataset_sha256": dataset_hash}
    groups = [samples[i:i + args.batch_size] for i in range(0, len(samples), args.batch_size)]
    store = RunStore(directory, identity, [[s["id"] for s in group] for group in groups])
    print(f"CELL_DIRECTORY={directory}", flush=True)
    prior_status = directory / "status.json"
    if prior_status.exists() and json.loads(prior_status.read_text())["status"] == "completed":
        existing = store.completed()
        if len(existing) != len(groups):
            raise ValueError("Completed run is missing cohorts")
        print(f"Already complete: {directory}", flush=True)
        return
    try:
        if args.stage != "smoke":
            require_complete(batch_root / "smoke" / args.method)
        if args.stage == "full":
            pilot_size = min(args.batch_size, 2)
            require_complete(OUTPUT_ROOT / f"batch_{pilot_size}" / config_id / "testmini" / args.method)
        other_pids = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True).strip()
        for line in other_pids.splitlines():
            fields = [p.strip() for p in line.split(",")]
            if len(fields) == 2 and fields[0] == env["selected_gpu_uuid"] and fields[1].isdigit() and int(fields[1]) != os.getpid():
                raise RuntimeError("Another compute process is on the selected GPU; isolate GPU before running")
        lock = Path(tempfile.gettempdir()) / ("vlmspec-" + env["selected_gpu_uuid"] + ".lock")
        with gpu_lock(lock):
            atomic_json(directory / "environment.json", {**env, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                                                        "slurm_node": os.environ.get("SLURMD_NODENAME")})
            store.status("running", pid=os.getpid(), hardware_config_id=config_id, updated_at=time.time())
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                config["target_model"], revision=args.revision, torch_dtype=torch.bfloat16,
                device_map={"": "cuda:0"}, attn_implementation="sdpa")
            processor = AutoProcessor.from_pretrained(
                config["target_model"], revision=args.revision, use_fast=True,
                min_pixels=config["min_pixels"], max_pixels=config["max_pixels"])
            processor.tokenizer.padding_side = "left"
            stops = model.generation_config.eos_token_id
            stops = [stops] if isinstance(stops, int) else list(stops or [])
            if processor.tokenizer.eos_token_id is not None:
                stops.append(processor.tokenizer.eos_token_id)
            engine = BatchedTarget(model, processor.tokenizer.pad_token_id, stops, model.config.image_token_id)
            for _ in range(3):
                run_cohort(engine, processor, groups[0], {**config, "max_new_tokens": 16}, args.method)
            completed = store.completed()
            for index, group in enumerate(groups):
                if index in completed:
                    continue
                record = run_cohort(engine, processor, group, config, args.method, args.stage == "smoke")
                record["identity_hash"] = digest(identity)
                store.save(index, record)
                completed[index] = record
                store.status("running", completed_cohorts=len(completed), total_cohorts=len(groups),
                             hardware_config_id=config_id, updated_at=time.time())
                print(f"{args.method} B={args.batch_size} {args.stage}: cohort {index + 1}/{len(groups)}", flush=True)
            records = [completed[i] for i in range(len(groups))]
            if args.stage == "smoke":
                serial = [run_cohort(engine, processor, [s], config, args.method) for s in samples]
                differences = compare_outputs(records, serial)
                greedy_serial = ([run_cohort(engine, processor, [s], config, "greedy") for s in samples]
                                 if args.method != "greedy" else serial)
                greedy_differences = compare_outputs(serial, greedy_serial)
                trace = [entry for record in records for entry in record["trace"]]
                shared = [entry for entry in trace if entry["phase"] != "prefill" and len(entry["request_ids"]) > 1]
                spec_shared = [entry for entry in shared if any(r["proposed"] for r in entry["requests"])]
                # No-draft PLD fallbacks alone are insufficient speculative batching proof.
                proof = args.batch_size == 1 or (bool(shared) and (args.method == "greedy" or bool(spec_shared)))
                atomic_json(directory / "validation.json", {"token_differences": differences,
                            "same_path_method_vs_greedy_differences": greedy_differences,
                            "shared_decode_forward": bool(shared), "shared_speculative_forward": bool(spec_shared),
                            "serial_records": serial, "greedy_serial_records": greedy_serial,
                            "passed": not differences and not greedy_differences and proof})
                if differences or greedy_differences or not proof:
                    raise RuntimeError("Smoke failed: inspect validation.json; no automatic promotion")
            summary = summarize(records)
            atomic_json(directory / "summary.json", summary)
            store.status("completed", **summary, hardware_config_id=config_id, updated_at=time.time())
    except Exception as error:
        category = "observed_oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "validation_or_environment"
        memory = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used",
                                 "--format=csv,noheader"], capture_output=True, text=True)
        store.status("failed", error=str(error), category=category, memory_evidence=memory.stdout,
                     hardware_config_id=config_id, updated_at=time.time())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="MMSpec dataset/MMSpec directory")
    parser.add_argument("--revision", required=True, help="Resolved HF model checkpoint commit")
    parser.add_argument("--method", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--stage", choices=["smoke", "testmini", "full"], required=True)
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
