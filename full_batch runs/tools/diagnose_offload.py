"""Separate FP32 offload references; never ordinary numerical certificates.

The canonical runner, batching engine, adapters and math are imported from an
explicit immutable source snapshot. Only selected decoder weight residency is
changed. Every successful report requires an additional external proof and has
a status deliberately rejected by the archived ordinary certificate consumer.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

from offload_runtime import DecoderWeightOffload, ForwardWitness, file_hash


SUCCESS = "completed_external_validation_required"
RUNTIME_KEYS = ("python", "torch", "transformers", "cuda", "hardware", "cpu_threads")
TIMING_FIELDS = {"ttft_generate_s", "latency_generate_s", "tpot_s"}
CALIBRATION_GROUPS = {"first3": ["vispec", "eagle"], "eagle23": ["eagle2", "eagle3"],
                      "heads": ["medusa", "msd"], "lookup": ["pld", "sam"],
                      "recycling": ["recycling"]}
BOUNDED_RECYCLING_OBSERVER_HASHES = {
    "69faa624a5419ce261b3004e6d64d0a03a77295643204d9563e35d6cfedfc412",
    "0cbb77903af6fe18babe38919e9254e9d793ada11f5cc843b44c896e78e8bf67",
}


def reference(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Reference must be a file inside the evidence root")
    return {"path": path.relative_to(root).as_posix(), "sha256": file_hash(path),
            "bytes": path.stat().st_size}


def load_canonical(source):
    root = Path(source).resolve() / "full_batch runs" / "tools"
    for name in ("engine", "tree_engine", "run_cell", "core", "artifacts", "runtime", "recycling_audit"):
        existing = sys.modules.get(name)
        if existing is not None and Path(existing.__file__).resolve().parent != root:
            raise ValueError("Start a fresh process; another canonical engine is already imported")
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("specvlm_offload_canonical", root / "diagnose_methods.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, root


def validate_group_source(canonical, tools_root, group):
    """Reject unsupported or unbounded audited paths before loading a target."""
    if group not in CALIBRATION_GROUPS:
        raise ValueError("Unknown method calibration group")
    if any(method not in canonical.SUPPORTED for method in CALIBRATION_GROUPS[group]):
        raise ValueError("Canonical source does not implement every requested method")
    if group == "recycling":
        import inspect
        path = (tools_root / "recycling_audit.py").resolve()
        if file_hash(path) not in BOUNDED_RECYCLING_OBSERVER_HASHES:
            raise ValueError("Recycling requires the exact reviewed bounded observer from source-r16")
        observer = canonical.audit_factory("recycling", True)
        if Path(inspect.getfile(observer)).resolve() != path:
            raise ValueError("Recycling observer imports escaped the selected canonical source")


@contextmanager
def bind_reference_identity(canonical, offload, group=None, sources=None):
    """Add explicit residency to diagnostic plans without editing runner files."""
    original = canonical.run_cohort_set

    def bound(engine, processor, groups, config, method, label, directory, identity,
              result, save, image_hashes, observer_factory=None):
        phase = {"scope": f"{method}_{label}", "method": method, "label": label,
                 "mode": "offloaded" if label == "batch" else "resident"}
        identity = {**identity, "reference_memory_policy": offload.policy, "reference_memory_phase": phase}
        if group is not None:
            identity.update(reference_calibration_group=group, reference_producer_sources=sources)
        with offload.phase(**phase):
            records = original(engine, processor, groups, config, method, label, directory,
                               identity, result, save, image_hashes, observer_factory=observer_factory)
        save(f"{method}_{label}_residency_verified")
        return records

    canonical.run_cohort_set = bound
    try:
        yield
    finally:
        canonical.run_cohort_set = original


def short_runs(canonical, model, processor, selected, upstream, pad, stops, maximum):
    from run_cell import messages
    pair = selected[:2]
    prompts = [processor.apply_chat_template(messages(sample, [], 0),
                                             tokenize=False, add_generation_prompt=True) for sample in pair]
    batch, singles = canonical.prepare_processor_inputs(processor, prompts, [sample["image"] for sample in pair])
    requests = [sample["id"] for sample in pair]
    cases = [("batch", requests, batch)] + [("serial:" + key, [key], single)
                                          for key, single in zip(requests, singles)]
    results = []
    for label, ids, inputs in cases:
        prepared = {key: value.to("cuda:0") if hasattr(value, "to") else value for key, value in inputs.items()}
        engine, _ = canonical.make_engine("greedy", model, pad, stops, upstream)
        with ForwardWitness(model) as witness:
            output = engine.generate(prepared, ids, maximum, method="greedy", diagnostic=True)
        results.append({"label": label, "request_ids": ids, "calls": witness.calls,
                        "requests": [{key: value for key, value in row.items() if key not in TIMING_FIELDS}
                                     for row in output["requests"]]})
    return {"runs": results}


def check_prior_calibration(path, campaign, verified_reference=None, group="first3"):
    # Keep the current pure verifier separate from the explicitly archived
    # inference imports. Importing it here would mix its numerical_evidence
    # dependency with the archived runner's module namespace.
    import subprocess
    path, campaign = Path(path).resolve(), Path(campaign).resolve()
    if not path.is_relative_to(campaign):
        raise ValueError("Calibration proof must remain inside the evidence root")
    proof_bytes = path.read_bytes()
    verifier = "offload_methods_evidence.py"
    checked = subprocess.run([sys.executable, str(Path(__file__).with_name(verifier)),
                              str(campaign), "--proof", str(path)],
                             check=False, capture_output=True, text=True)
    try:
        result = json.loads(checked.stdout)
    except json.JSONDecodeError as error:
        raise ValueError(f"Offload calibration verifier did not return JSON: {checked.stderr}") from error
    if checked.returncode != 0 or not result.get("passed"):
        raise ValueError(f"Offload calibration proof failed: {result.get('reasons')}")
    if path.read_bytes() != proof_bytes:
        raise ValueError("Calibration proof changed during independent replay")
    proof = json.loads(proof_bytes)
    bound = proof["calibration_report"]
    report_path = (campaign / bound["path"]).resolve()
    if not report_path.is_relative_to(campaign):
        raise ValueError("Calibration report escaped the evidence root")
    report_bytes = report_path.read_bytes()
    if hashlib.sha256(report_bytes).hexdigest() != bound["sha256"]:
        raise ValueError("Calibration report binding changed")
    report = json.loads(report_bytes)
    if (report.get("calibration_group") != group
            or report.get("methods_requested") != CALIBRATION_GROUPS[group]):
        raise ValueError("Calibration proof does not cover the complete selected method group")
    if verified_reference is not None:
        verified_reference.update(path=path.relative_to(campaign).as_posix(),
                                  sha256=hashlib.sha256(proof_bytes).hexdigest(), bytes=len(proof_bytes))
    return report


def matching_reference(prior, report):
    for key in ("reference_memory_policy", "reference_sources", "source_sha256", "processor_config",
                "config", "backend_flags", "dataset_sha256", "stop_ids", "pad_id",
                "attention_implementation", "repetition_penalty", "calibration_group", "diagnostic_observers"):
        if prior.get(key) != report.get(key):
            raise ValueError(f"Calibrated reference changed: {key}")
    for key in RUNTIME_KEYS:
        if prior["environment"].get(key) != report["environment"].get(key):
            raise ValueError(f"Calibrated runtime changed: {key}")
    for key in ("repo_id", "revision"):
        if prior["target"].get(key) != report["target"].get(key):
            raise ValueError(f"Calibrated target changed: {key}")


def run(args):
    campaign, source = args.campaign.resolve(), args.source.resolve()
    canonical, tools_root = load_canonical(source)
    validate_group_source(canonical, tools_root, args.calibration_group)
    verified_proof = {}
    prior = check_prior_calibration(args.calibration_proof.resolve(), campaign, verified_proof,
                                    args.calibration_group) if args.calibration_proof else None
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from artifacts import atomic_json, gpu_lock
    from run_cell import environment, load_samples
    from offload_runtime import file_hash

    job = os.environ.get("SLURM_JOB_ID", "local")
    directory = campaign / "results" / "diagnostics" / f"offload-job-{job}-float32-{time.time_ns()}"
    report = {"schema_version": 1, "kind": "decoder_offload_reference", "status": "running",
              "diagnostic_only": True, "certificate_eligible": False, "external_validation_required": True,
              "slurm_job_id": job, "command": [sys.executable, *sys.argv], "source": str(source),
              "dtype": "float32", "strict_accumulation": False, "mode": "smoke_cohorts",
              "requested_batch_size": args.batch_size, "diagnostic_token_cap": 1024,
              "methods_requested": args.methods, "max_new_tokens": 1024, "turn_index": None,
              "calibration_group": args.calibration_group,
              "diagnostic_observers": ["recycling"] if args.audit_recycling else [],
              "attention_implementation": "sdpa", "repetition_penalty": 1.0,
              "runs": {}, "methods": {}, "started_at": time.time(),
              "source_sha256": {path.name: file_hash(path) for path in sorted(tools_root.glob("*.py"))},
              "reference_sources": {name: file_hash(Path(__file__).with_name(name))
                                    for name in ("diagnose_offload.py", "offload_runtime.py")},
              "allocation_environment": {key: os.environ.get(key) for key in (
                  "SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_JOB_CPUS_PER_NODE", "SLURM_CPUS_PER_TASK",
                  "SLURM_MEM_PER_NODE", "SLURM_STEP_GPUS", "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES",
                  "PYTORCH_CUDA_ALLOC_CONF")}}
    offload = None

    def save(phase):
        report["phase"] = phase
        if report["status"] == "completed":
            report["status"] = SUCCESS
        if offload is not None:
            report["offload_checks"] = offload.report()
        atomic_json(directory / "report.json", report)
        print(f"OFFLOAD_REFERENCE_PHASE={phase} REPORT={directory / 'report.json'}", flush=True)

    save("preflight")
    try:
        config = json.loads((source / "full_batch runs/config.json").read_text())
        mapping = json.loads((source / "full_batch runs/checkpoint_map.json").read_text())
        manifest = json.loads((campaign / "manifests/checkpoints.json").read_text())
        canonical.validate_smoke_configuration(config, args.batch_size, args.split)
        target = canonical.pinned_checkpoint(manifest, mapping, "target")
        upstream = (args.upstream_root or campaign / "assets/MMSpec").resolve()
        report.update(config=config, target=target, upstream=canonical.verify_upstream(upstream))
        dataset = args.dataset_root or upstream / "dataset/MMSpec"
        samples, fingerprint = load_samples(dataset / args.split)
        selected = canonical.select_smoke_samples(samples, config, args.batch_size, args.split)
        report.update(dataset_sha256=fingerprint, split=args.split)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("The offload reference requires exactly one allocated CUDA GPU")
        report["backend_flags"] = canonical.configure_backend(torch, "float32", False)
        report["environment"] = environment()
        env = report["environment"]
        if (env["transformers"] != "4.51.3" or not env["torch"].startswith("2.7.0")
                or env["hardware"]["name"] != "NVIDIA RTX A6000"
                or env["cpu_threads"]["torch_intraop"] != 4 or env["cpu_threads"]["torch_interop"] != 1):
            raise RuntimeError("Reference runtime must match the A6000 resident FP32 witnesses")
        if args.calibration_proof:
            report["calibration_proof"] = verified_proof
        import subprocess
        processes = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True)
        for line in processes.splitlines():
            fields = [value.strip() for value in line.split(",")]
            if (len(fields) == 2 and fields[0] == env["selected_gpu_uuid"]
                    and fields[1].isdigit() and int(fields[1]) != os.getpid()):
                raise RuntimeError("Another compute process is on the reference GPU")
        lock = Path(__import__("tempfile").gettempdir()) / ("vlmspec-" + env["selected_gpu_uuid"] + ".lock")
        with gpu_lock(lock):
            save("loading_target")
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                target["snapshot_path"], local_files_only=True, torch_dtype=torch.float32,
                device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
            report["target_parameter_dtypes"] = sorted({str(value.dtype) for value in model.parameters()})
            processor = AutoProcessor.from_pretrained(target["snapshot_path"], local_files_only=True,
                use_fast=True, min_pixels=config["min_pixels"], max_pixels=config["max_pixels"])
            processor.tokenizer.padding_side = "left"
            report["processor_config"] = {"padding_side": "left", "use_fast": True,
                                           "min_pixels": config["min_pixels"], "max_pixels": config["max_pixels"]}
            stops = model.generation_config.eos_token_id
            stops = set(stops if isinstance(stops, list) else [stops]) - {None}
            if processor.tokenizer.eos_token_id is not None:
                stops.add(processor.tokenizer.eos_token_id)
            pad = processor.tokenizer.pad_token_id
            report.update(stop_ids=sorted(stops), pad_id=pad)
            offload = DecoderWeightOffload(model, args.offload_layers)
            report["reference_memory_policy"] = offload.policy
            if prior is not None:
                matching_reference(prior, report)
            short = None
            if args.calibrate:
                save("short_resident_reference")
                short = {"schema_version": 1, "kind": "resident_vs_decoder_offload_forward_v1",
                         "status": "running", "question_ids": [s["id"] for s in selected[:2]],
                         "max_new_tokens": 16, "dtype": "float32", **{key: report[key] for key in (
                             "source_sha256", "environment", "backend_flags", "target", "processor_config",
                             "dataset_sha256", "reference_sources", "reference_memory_policy", "config",
                             "upstream", "stop_ids", "pad_id", "attention_implementation", "repetition_penalty",
                             "calibration_group", "diagnostic_observers")}}
                short["resident"] = short_runs(canonical, model, processor, selected, upstream, pad, stops, 16)
                atomic_json(directory / "short_calibration.json", short)
            if short is not None:
                save("short_offloaded_reference")
                with offload.phase("short_offloaded", "greedy", "short", "offloaded"):
                    short["offloaded"] = short_runs(canonical, model, processor, selected, upstream, pad, stops, 16)
                short.update(status="completed", passed=short["resident"] == short["offloaded"],
                             offload_checks=offload.report(check_weights=True))
                atomic_json(directory / "short_calibration.json", short)
                report["short_calibration"] = reference(directory / "short_calibration.json", directory)
                if not short["passed"] or not short["offload_checks"]["passed"]:
                    raise ValueError("Resident/offloaded short logits, KV or lifecycle differ")
            save("reference_ready")
            with bind_reference_identity(canonical, offload, args.calibration_group, report["reference_sources"]):
                canonical.run_smoke_cohorts(args, model, processor, selected, config, manifest, mapping,
                                            upstream, pad, stops, directory, report, save)
            report["offload_checks"] = offload.report(check_weights=True)
            if report["status"] != SUCCESS or not report["offload_checks"]["passed"]:
                raise ValueError("Offload reference did not finish every requested path and lifecycle check")
            report["interpretation"] = ("Diagnostic-only decoder-weight offload reference. Target arithmetic, full "
                "request batches and KV remain on CUDA. Explicit external calibration/admission proof is mandatory; "
                "this status is rejected by the ordinary r15 numerical certificate consumer. No performance result.")
            report["phase"] = "finished_external_validation_required"
            atomic_json(directory / "report.json", report)
            return directory
    except BaseException as error:
        import traceback
        report.update(status="observed_oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "failed",
                      failure_phase=report["phase"], finished_at=time.time(),
                      error={"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
        try:
            if offload is not None:
                report["offload_checks"] = offload.report()
        except BaseException as check_error:
            report["offload_check_error"] = str(check_error)
        atomic_json(directory / "report.json", report)
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--calibration-group", choices=list(CALIBRATION_GROUPS), default="first3")
    parser.add_argument("--methods", nargs="+", choices=[method for group in CALIBRATION_GROUPS.values() for method in group])
    parser.add_argument("--batch-size", type=int, choices=[2, 16, 32], default=2)
    parser.add_argument("--max-new-tokens", type=int, choices=[1024], default=1024)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--calibration-proof", type=Path)
    parser.add_argument("--offload-layers", nargs="+", type=int, default=[24, 25, 26, 27])
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    args = parser.parse_args(argv)
    group = CALIBRATION_GROUPS[args.calibration_group]
    args.methods = args.methods or group.copy()
    if len(set(args.methods)) != len(args.methods):
        parser.error("Duplicate methods are not allowed")
    if any(method not in group for method in args.methods):
        parser.error("Methods must belong to the explicitly selected calibration group")
    if args.calibrate:
        if args.batch_size != 2 or set(args.methods) != set(group) or args.calibration_proof:
            parser.error("Calibration requires B2 with every method in its group and no prior proof")
        args.methods = group.copy()  # Match the immutable calibration phase order.
    elif args.batch_size == 2 or args.calibration_proof is None:
        parser.error("Larger references require an explicit independently verified calibration proof")
    args.dtype, args.strict_accumulation = "float32", False
    args.audit_recycling = args.calibration_group == "recycling"
    args.audit_lookahead = False
    args.smoke_cohorts = True
    args.split = "testmini"
    return args


if __name__ == "__main__":
    result = run(parse_args())
    print(f"OFFLOAD_REFERENCE_REPORT={result / 'report.json'}", flush=True)
