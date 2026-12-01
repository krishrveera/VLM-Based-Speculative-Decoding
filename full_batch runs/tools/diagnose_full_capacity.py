"""Actual full-test workload capacity, quarantined from performance admission.

Use the immutable benchmark's engine, full sample order, three warmups, token
limit and per-request histories. This diagnostic never calls or modifies its
correctness gates. Even a complete run is not a performance result.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


METHODS = ("greedy", "vispec", "eagle", "eagle2", "eagle3", "medusa", "msd", "pld", "sam", "recycling")
DATASET_SHA256 = "92125389a997e21305b214ee58fad7809f4b8812b35731be77753f49324d5093"


def load_canonical(source):
    root = Path(source).resolve() / "full_batch runs/tools"
    for name in ("run_cell", "engine", "tree_engine", "core", "artifacts", "runtime"):
        existing = sys.modules.get(name)
        if existing is not None and Path(existing.__file__).resolve().parent != root:
            raise ValueError("Use a fresh process for the selected immutable runtime")
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("capacity_canonical", root / "diagnose_methods.py")
    canonical = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(canonical)
    return canonical, root


def full_groups(samples, config, batch_size, method="greedy"):
    if (not (batch_size == 32 or (batch_size == 16 and method == "recycling"))
            or batch_size not in config["batch_sizes"]
            or config["max_new_tokens"] != 1024 or config["splits"]["test"] != 600):
        raise ValueError("Capacity workload requires unchanged full-test B32 or B16 Recycling protocol")
    if (len(samples) != 600 or len({sample["id"] for sample in samples}) != 600
            or sum(len(sample["turns"]) for sample in samples) != 723):
        raise ValueError("Capacity workload must contain exactly 600 distinct questions and 723 turns")
    return [samples[index:index + batch_size] for index in range(0, len(samples), batch_size)]


def execute_workload(engine, processor, groups, config, method, run_cohort, save_record, save_phase):
    # Match run_cell.execute exactly: full first cohort, three 16-token warmups.
    for index in range(3):
        save_phase("warmup", index, groups[0])
        run_cohort(engine, processor, groups[0], {**config, "max_new_tokens": 16}, method)
    for index, group in enumerate(groups):
        save_phase("workload", index, group)
        record = run_cohort(engine, processor, group, config, method, False)
        save_record(index, record)


def run(args):
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdigit():
        raise RuntimeError("Full capacity diagnostics must run inside a Slurm allocation")
    campaign, source = args.campaign.resolve(), args.source.resolve()
    canonical, tools_root = load_canonical(source)
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from artifacts import RunStore, atomic_json, digest, gpu_lock
    from run_cell import environment, load_samples, run_cohort
    from submit_slurm import verify_source

    directory = campaign / "results/diagnostics" / f"full-capacity-job-{job}-{args.method}-{time.time_ns()}"
    report = {"schema_version": 1, "kind": "full_workload_capacity_diagnostic",
              "diagnostic_only": True, "performance_eligible": False, "correctness_validated": False,
              "status": "running", "phase": "preflight", "slurm_job_id": job,
              "command": [sys.executable, *sys.argv], "method": args.method, "batch_size": args.batch_size,
              "split": "test", "max_new_tokens": 1024, "warmup_token_limit": 16, "warmup_count": 3,
              "dtype": "bfloat16", "attention_implementation": "sdpa", "repetition_penalty": 1.0,
              "source_directory": str(source), "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tools_root.glob("*.py")},
              "started_at": time.time(), "completed_questions": 0, "completed_turns": 0,
              "records": [], "target_forward_count": 0, "first_prefills": []}
    engine = None
    handle = None

    def save():
        atomic_json(directory / "report.json", report)
        print(f"FULL_CAPACITY_PHASE={report['phase']} REPORT={directory / 'report.json'}", flush=True)

    save()
    try:
        info_path = campaign / "manifests" / (source.name + ".json")
        info = json.loads(info_path.read_text())
        verify_source(campaign, source, info)
        report["canonical_source_manifest"] = {"path": str(info_path.relative_to(campaign)),
                                                "sha256": hashlib.sha256(info_path.read_bytes()).hexdigest()}
        config = json.loads((source / "full_batch runs/config.json").read_text())
        mapping = json.loads((source / "full_batch runs/checkpoint_map.json").read_text())
        manifest = json.loads((campaign / "manifests/checkpoints.json").read_text())
        upstream = campaign / "assets/MMSpec"
        report["upstream"] = canonical.verify_upstream(upstream)
        target = canonical.pinned_checkpoint(manifest, mapping, "target")
        checkpoint = canonical.pinned_checkpoint(manifest, mapping, args.method) if args.method in canonical.LEARNED else None
        samples, fingerprint = load_samples(upstream / "dataset/MMSpec/test")
        if fingerprint != DATASET_SHA256:
            raise ValueError("Full MMSpec dataset content differs from the campaign")
        groups = full_groups(samples, config, args.batch_size, args.method)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("Capacity diagnostic requires exactly one allocated CUDA GPU")
        flags = canonical.configure_backend(torch, "bfloat16", False)
        env = environment()
        if (env["hardware"]["name"] != "NVIDIA RTX A6000" or env["transformers"] != "4.51.3"
                or not env["torch"].startswith("2.7.0") or env["cpu_threads"]["torch_intraop"] != 4):
            raise ValueError("Capacity runtime differs from the A6000 benchmark")
        report.update(config=config, target=target, checkpoint=checkpoint, environment=env,
                      backend_flags=flags, dataset_sha256=fingerprint,
                      cohorts=[[sample["id"] for sample in group] for group in groups],
                      expected_questions=600, expected_turns=723,
                      expected_turns_by_question={sample["id"]: len(sample["turns"]) for sample in samples})
        processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                              "--format=csv,noheader,nounits"], text=True)
        for line in processes.splitlines():
            fields = [value.strip() for value in line.split(",")]
            if (len(fields) == 2 and fields[0] == env["selected_gpu_uuid"] and fields[1].isdigit()
                    and int(fields[1]) != os.getpid()):
                raise ValueError("Another compute process is on the diagnostic GPU")
        identity = {key: report[key] for key in ("kind", "diagnostic_only", "performance_eligible", "method",
                    "batch_size", "config", "dataset_sha256", "source_sha256", "driver_sha256", "environment")}
        store = RunStore(directory / "workload", identity, report["cohorts"])
        lock = Path(tempfile.gettempdir()) / ("vlmspec-" + env["selected_gpu_uuid"] + ".lock")
        with gpu_lock(lock):
            report["phase"] = "loading_target"
            save()
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                target["snapshot_path"], local_files_only=True, torch_dtype=torch.bfloat16,
                device_map={"": "cuda:0"}, attn_implementation="sdpa")
            if {str(value.dtype) for value in model.parameters()} != {"torch.bfloat16"}:
                raise ValueError("Target parameters differ from production BF16")
            processor = AutoProcessor.from_pretrained(target["snapshot_path"], local_files_only=True,
                use_fast=True, min_pixels=config["min_pixels"], max_pixels=config["max_pixels"])
            processor.tokenizer.padding_side = "left"
            report["processor_config"] = {"padding_side": "left", "use_fast": True,
                                          "min_pixels": config["min_pixels"], "max_pixels": config["max_pixels"]}
            stops = model.generation_config.eos_token_id
            stops = [stops] if isinstance(stops, int) else list(stops or [])
            if processor.tokenizer.eos_token_id is not None:
                stops.append(processor.tokenizer.eos_token_id)
            engine, adapter = canonical.make_engine(args.method, model, processor.tokenizer.pad_token_id,
                                                    stops, upstream, checkpoint)
            layer = getattr(adapter, "spec_layer", None)
            report.update(adapter=getattr(adapter, "metadata", None), stop_ids=sorted(set(stops)),
                          pad_id=processor.tokenizer.pad_token_id,
                          drafter_parameter_dtypes=sorted({str(p.dtype) for p in layer.parameters()}) if layer else [])

            def before_target(module, positional, kwargs):
                if positional:
                    raise ValueError("Expected the benchmark's named target inputs")
                call = {"operation": dict(engine.last_operation),
                        "shapes": {key: list(value.shape) for key, value in kwargs.items()
                                   if isinstance(value, torch.Tensor)}}
                if "image_grid_thw" in kwargs and kwargs["image_grid_thw"] is not None:
                    call["image_grid_thw"] = kwargs["image_grid_thw"].detach().cpu().tolist()
                report["last_target_forward"] = call
                report["target_forward_count"] += 1
                if engine.last_operation.get("phase") == "prefill":
                    report["first_prefills"].append({"phase": report["phase"], "cohort_index": report["cohort_index"], **call})

            handle = model.register_forward_pre_hook(before_target, with_kwargs=True)

            def phase(name, index, group):
                report.update(phase=name, cohort_index=index, active_question_ids=[sample["id"] for sample in group])
                save()

            def record(index, result):
                result.update(diagnostic_only=True, performance_eligible=False, identity_hash=digest(identity))
                store.save(index, result)
                path = directory / "workload" / f"cohort_{index:04d}.json"
                report["records"].append({"index": index, "path": path.relative_to(directory).as_posix(),
                                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
                report["completed_questions"] += len(result["questions"])
                report["completed_turns"] += sum(len(row["turns"]) for row in result["questions"])
                save()

            execute_workload(engine, processor, groups, config, args.method, run_cohort, record, phase)
            if report["completed_questions"] != 600 or report["completed_turns"] != 723:
                raise ValueError("Full capacity output coverage is incomplete")
            report.update(status="completed_diagnostic_only", phase="finished", finished_at=time.time())
            save()
        return directory
    except BaseException as error:
        report.update(canonical.error_record(error, engine), failure_phase=report["phase"], finished_at=time.time())
        if torch.cuda.is_available():
            report["cuda_memory"] = {"allocated_bytes": torch.cuda.memory_allocated(),
                                     "reserved_bytes": torch.cuda.memory_reserved(),
                                     "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                     "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
            gpu_uuid = report.get("environment", {}).get("selected_gpu_uuid")
            if gpu_uuid:
                report["nvidia_smi_at_failure"] = subprocess.run(
                    ["nvidia-smi", "-i", gpu_uuid, "--query-gpu=uuid,name,memory.total,memory.free,memory.used",
                     "--format=csv,noheader"], text=True, capture_output=True).stdout
        save()
        raise
    finally:
        if handle is not None:
            handle.remove()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--batch-size", type=int, choices=[16, 32], default=32)
    args = parser.parse_args(argv)
    if args.batch_size == 16 and args.method != "recycling":
        parser.error("Batch 16 capacity diagnostics are scoped to Recycling")
    return args


if __name__ == "__main__":
    run(parse_args())
