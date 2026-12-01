"""Pure replay of diagnostic-only decoder offload calibration evidence.

This is deliberately separate from numerical_evidence's performance gate. A
passing proof calibrates one residency policy against the two archived B2 FP32
witnesses; it admits neither a larger witness nor a measured performance cell.
Every invocation rereads all bound inputs. Cached ``passed`` claims are ignored.
Content hashes provide integrity, not digital signatures or a defense against
replacement of both trusted source code and its entire evidence collection.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numerical_evidence as ne


POLICY = "decoder_offload_calibration_v1"
SUCCESS = "completed_external_validation_required"
METHODS = ("vispec", "eagle")
# Frozen reference-offload-r1/r2 verifier pair, reviewed before adding the
# separate B32 admission plumbing. Accept this exact tuple, never independent
# per-file allowlists that could authorize an unreviewed mixed implementation.
REVIEWED_VERIFIER_TUPLES = ({
    "offload_evidence.py": "63c16539f55cc0288e3bf0a03e91304ab0fb1aa59017f81a2dee7da976aae03b",
    "numerical_evidence.py": "dac1c2a6b13f5f724f3402b4f5cb5b1bee82cc6785bfc021b0af06019626b794",
},)
# Paired producer revisions: only checkout EOL differs within these two r2
# representations. Do not accept the Cartesian product of per-file hashes.
REVIEWED_PRODUCER_TUPLES = (
    {"diagnose_offload.py": "626be27dedf2578591ade7e33b64bbe82312312ebb6ab86b8b8cc466db083a0c",
     "offload_runtime.py": "360826fe076347fa5091871a0907c195baf30649effec2c1cc4f67841e76e037"},
    {"diagnose_offload.py": "e8cf76b94656ff94e7ed0c03c32606a4d257065aefcbb852ef8006e6e9ea417f",
     "offload_runtime.py": "3171fc48c0e0792350928f6bffde961cfbe93d54ec9a0cedcae942559f9df018"},
)
RESIDENT_ANCHORS = {
    "vispec": {"job_id": "14200183", "sha256": "1bb25e196c32e9c87a0bf62ac6846d1ab9f325bf055b56e08a6ad144b672e52b"},
    "eagle": {"job_id": "14200184", "sha256": "d304d2089a2d643f4dcf53e12ec97901c8ef9b56871077323aa1e6792044ef7f"},
}
IDS = ["mmspec_459", "mmspec_565", "mmspec_509", "mmspec_437", "mmspec_401", "mmspec_236"]
TURNS = dict(zip(IDS, (1, 2, 3, 1, 1, 1)))
COHORTS = [IDS[index:index + 2] for index in range(0, 6, 2)]
RUNTIME_KEYS = ("python", "torch", "transformers", "cuda", "hardware", "cpu_threads")
REFERENCE_MODULES = {"diagnose_offload.py", "offload_runtime.py"}
# Exact reviewed Accelerate 1.6.0 wheel sources, allowing checkout EOL only.
ACCELERATE_SOURCES = {
    "hooks.py": {"958b58488a8442764e226823d943139e040f91c4031074b6925c1a935a070fac",
                 "9e6ce11cbb8ea3c1b2e7ad4e132ab1a92ff498045ffb1363ca3c4023e40dad77"},
    "big_modeling.py": {"20c880b62b99429c12ca4da342ca180b6b96cdf4544a90a0ec5893852be37cac",
                        "25da31f57ae0f8c8904ccd24d163012dd5d33179e9547d51cfb4fed195b11a3d"},
}
TURN_TIMINGS = {"ttft_generate_s", "latency_generate_s", "tpot_s", "ttft_s", "latency_s"}
RECORD_MEASUREMENTS = {"elapsed_s", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes",
                       "draft_time_s", "verification_time_s", "identity_hash"}
HASH = re.compile(r"[a-f0-9]{64}")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verifier_sources():
    return {path.name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for path in (Path(__file__), Path(ne.__file__))}


def reviewed_producer_tuples():
    raw = {name: Path(__file__).with_name(name).read_bytes() for name in REFERENCE_MODULES}
    lf = {name: value.replace(b"\r\n", b"\n") for name, value in raw.items()}
    crlf = {name: value.replace(b"\n", b"\r\n") for name, value in lf.items()}
    return (*REVIEWED_PRODUCER_TUPLES,
            *({name: hashlib.sha256(value).hexdigest() for name, value in variant.items()}
              for variant in (raw, lf, crlf)))


def _tensor(value, *, dtype=None, device=None, shape=None):
    require(isinstance(value, dict), "Missing tensor descriptor")
    dimensions, strides = value.get("shape"), value.get("stride")
    require(isinstance(dimensions, list) and all(type(n) is int and n >= 0 for n in dimensions)
            and isinstance(strides, list) and len(strides) == len(dimensions)
            and all(type(n) is int and n >= 0 for n in strides), "Invalid tensor shape/stride")
    require(type(value.get("numel")) is int and value["numel"] == math.prod(dimensions)
            and HASH.fullmatch(value.get("sha256", "")) and value.get("all_finite") is True,
            "Invalid/nonfinite tensor content descriptor")
    require(isinstance(value.get("dtype"), str) and value["dtype"].startswith("torch.")
            and value.get("device") in {"cpu", "cuda:0"}, "Invalid tensor precision/device")
    require(dtype is None or value["dtype"] == dtype, "Tensor dtype differs from required arithmetic")
    require(device is None or value["device"] == device, "Tensor left its required execution device")
    require(shape is None or dimensions == shape, "Tensor shape differs from the pinned target")
    return dimensions


def _weight_shapes():
    return {"self_attn.q_proj.weight": [3584, 3584], "self_attn.k_proj.weight": [512, 3584],
            "self_attn.v_proj.weight": [512, 3584], "self_attn.o_proj.weight": [3584, 3584],
            "self_attn.q_proj.bias": [3584], "self_attn.k_proj.bias": [512], "self_attn.v_proj.bias": [512],
            "mlp.gate_proj.weight": [18944, 3584], "mlp.up_proj.weight": [18944, 3584],
            "mlp.down_proj.weight": [3584, 18944], "input_layernorm.weight": [3584],
            "post_attention_layernorm.weight": [3584]}


def _memory_policy(report):
    policy, sources = report["reference_memory_policy"], report["reference_sources"]
    require(set(sources) == REFERENCE_MODULES, "Missing or extra offload reference source modules")
    require(sources in reviewed_producer_tuples(), "Unreviewed offload source tuple")
    expected = {"schema_version": 1, "kind": "decoder_weight_cpu_offload_v1", "execution_device": "cuda:0",
                "compute_dtype": "torch.float32", "offload_buffers": False,
                "materialization": "complete_decoder_block", "decoder_layer_count": 28,
                "phase_policy": "batch_offloaded_serial_resident_v1",
                "accelerate_version": "1.6.0", "runtime_source_sha256": sources["offload_runtime.py"]}
    require(all(policy.get(key) == value for key, value in expected.items()), "Offload policy changed arithmetic or residency scope")
    indices = policy.get("decoder_layer_indices")
    require(isinstance(indices, list) and indices and all(type(i) is int and 2 <= i < 28 for i in indices)
            and indices == sorted(set(indices)), "Offload blocks must be unique whole later decoder layers")
    packages = policy.get("accelerate_sources", {})
    require(set(packages) == {"hooks.py", "big_modeling.py"}
            and all(sha in ACCELERATE_SOURCES[name] for name, sha in packages.items()),
            "Accelerate implementation differs from reviewed 1.6.0 source")
    names = [f"model.layers.{i}" for i in indices]
    weights = policy.get("cpu_backing_weights", {})
    require(set(weights) == set(names), "CPU backing does not cover exactly the selected decoder blocks")
    shapes = _weight_shapes()
    for layer in names:
        require(set(weights[layer]) == set(shapes), "CPU backing omits or adds pinned decoder parameters")
        for name, shape in shapes.items():
            _tensor(weights[layer][name], dtype="torch.float32", device="cpu", shape=shape)
    resident = policy.get("resident_parameter_names")
    require(isinstance(resident, list) and resident and len(set(resident)) == len(resident)
            and all(isinstance(name, str) for name in resident), "Resident parameter inventory is incomplete")
    require({"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"} <= set(resident)
            and any(name.startswith("visual.") for name in resident)
            and not any(name.startswith(tuple(layer + "." for layer in names)) for name in resident),
            "Vision/embedding/head residency is not preserved")
    require(all(f"model.layers.{i}.{name}" in resident for i in range(28) if i not in indices for name in shapes),
            "An unselected decoder parameter is missing from resident inventory")
    return policy


def _lifecycle(checks, policy, expected_shapes=None):
    require(isinstance(checks, dict) and checks.get("failures") == []
            and checks.get("cpu_backing_weights_unchanged") is True,
            "Offload lifecycle or immutable CPU backing failed")
    require(checks.get("resident_parameters_checked") == len(policy["resident_parameter_names"]),
            "Not all resident parameters were checked")
    layers = checks.get("layers", {})
    require(set(layers) == set(policy["cpu_backing_weights"]), "Missing offload layer lifecycle")
    counts = []
    for name, row in layers.items():
        calls = row.get("calls")
        require(type(calls) is int and calls > 0 and row.get("offloaded_after_calls") == calls,
                "Materialization/offload call counts differ")
        require(row.get("parameters_checked") == len(policy["cpu_backing_weights"][name]),
                "Not all materialized block parameters were checked")
        shapes = row.get("input_shapes")
        require(isinstance(shapes, list) and shapes and shapes == row.get("output_shapes")
                and all(isinstance(shape, list) and len(shape) == 3
                        and all(type(n) is int and n > 0 for n in shape) and shape[2] == 3584 for shape in shapes),
                "Offload input/output activation geometry differs")
        require(expected_shapes is None or shapes == expected_shapes,
                "Offload layer shapes do not cover exactly the recorded target forwards")
        counts.append(calls)
    require(len(set(counts)) == 1, "Decoder blocks observed different forward counts")
    return counts[0]


def _unique_shapes(shapes):
    result = []
    for shape in shapes:
        if shape not in result:
            result.append(shape)
    return result


def _phase(scope, method, label, mode):
    return {"scope": scope, "method": method, "label": label, "mode": mode}


def _phase_proof(checks, policy, expected):
    phases = checks.get("phases")
    require(isinstance(phases, list) and len(phases) == len(expected), "Missing or extra residency phases")
    names = policy["cpu_backing_weights"]
    counts = dict.fromkeys(names, 0)
    for actual, (phase, calls) in zip(phases, expected):
        require(all(actual.get(key) == value for key, value in phase.items()) and actual.get("status") == "completed",
                "Residency phase scope/order/status differs")
        require(type(actual.get("target_calls")) is int and actual["target_calls"] == calls > 0,
                "Residency phase call count differs from raw target forwards")
        require(actual.get("weight_manifest_sha256") == ne._digest(names), "Phase weight inventory is not bound")
        require(actual.get("start_layer_calls") == counts, "Phase materialization counters are discontinuous")
        if phase["mode"] == "offloaded":
            counts = {name: count + calls for name, count in counts.items()}
        require(actual.get("end_layer_calls") == counts, "Phase decoder calls disagree with resident/offloaded mode")
        for edge in ("entry_checks", "exit_checks"):
            item = actual.get(edge, {})
            require(item.get("resident_parameters_checked") == len(policy["resident_parameter_names"])
                    and item.get("cpu_backing_weights_unchanged") is True
                    and item.get("selected_parameter_dtypes") == ["torch.float32"]
                    and item.get("selected_parameter_devices") == (["meta"] if phase["mode"] == "offloaded" else ["cuda:0"])
                    and item.get("selected_weight_bytes_verified") is True,
                    "Residency transition did not preserve all selected and resident weights")
    require(all(checks["layers"][name]["calls"] == count for name, count in counts.items()),
            "Residency phases do not account for every materialized decoder call")


def _short(short, report, policy):
    require(short.get("schema_version") == 1 and short.get("kind") == "resident_vs_decoder_offload_forward_v1"
            and short.get("status") == "completed" and short.get("question_ids") == IDS[:2]
            and short.get("max_new_tokens") == 16, "Short calibration scope/status differs")
    for key in ("source_sha256", "environment", "backend_flags", "target", "processor_config", "config", "upstream",
                "stop_ids", "pad_id", "attention_implementation", "repetition_penalty",
                "dataset_sha256", "reference_sources", "reference_memory_policy"):
        require(short.get(key) == report[key], f"Short/full calibration provenance differs: {key}")
    resident, offloaded = short["resident"]["runs"], short["offloaded"]["runs"]
    require(resident == offloaded, "Resident/offloaded short calls or outputs differ bitwise")
    expected = [("batch", IDS[:2])] + [("serial:" + key, [key]) for key in IDS[:2]]
    require([(run.get("label"), run.get("request_ids")) for run in resident] == expected,
            "Short calibration omitted, reordered, or split the requested target batch")
    total_calls, shapes = 0, []
    for run, (_, request_ids) in zip(resident, expected):
        rows = run["requests"]
        require([row.get("request_id") for row in rows] == request_ids, "Short output request ownership differs")
        for row in rows:
            tokens = row.get("token_ids")
            require(isinstance(tokens, list) and tokens and all(type(t) is int and 0 <= t < 152064 for t in tokens)
                    and row.get("new_tokens") == len(tokens) <= 16, "Short output tokens are missing or miscounted")
            if row.get("finish_reason") == "length":
                require(len(tokens) == 16 and not any(t in report["stop_ids"] for t in tokens), "Short length stop is inconsistent")
            else:
                require(row.get("finish_reason") == "eos" and tokens[-1] in report["stop_ids"]
                        and not any(t in report["stop_ids"] for t in tokens[:-1]), "Short EOS stop is inconsistent")
        calls = run["calls"]
        require(isinstance(calls, list) and len(calls) >= 2 and max(row["new_tokens"] for row in rows) == len(calls),
                "Short calibration lacks every prefill/decode call")
        for index, call in enumerate(calls):
            inputs = call["inputs"]
            require({"input_ids", "attention_mask", "position_ids"} <= set(inputs), "Short forward omitted named target inputs")
            if index == 0:
                require({"pixel_values", "image_grid_thw"} <= set(inputs)
                        and inputs["image_grid_thw"].get("shape") == [len(request_ids), 3]
                        and inputs["pixel_values"].get("numel", 0) > 0, "Short prefill lacks each request's image")
            for key, tensor in inputs.items():
                _tensor(tensor, device="cuda:0")
                if key in {"pixel_values", "inputs_embeds"}:
                    require(tensor["dtype"] == "torch.float32", "Short floating input changed FP32 dtype")
                if key in {"input_ids", "position_ids", "attention_mask", "image_grid_thw", "cache_position"}:
                    require(tensor["dtype"] in {"torch.int64", "torch.int32", "torch.bool"}, "Named integer input changed dtype")
            shape = _tensor(inputs["input_ids"], dtype="torch.int64", device="cuda:0")
            live = [row for row in rows if row["new_tokens"] > index]
            require(len(shape) == 2 and shape[0] == len(live) and shape[1] > 0
                    and (index == 0 or shape[1] == 1), "Short target query shape does not represent the active requests")
            shapes.append([*shape, 3584])
            mask = inputs["attention_mask"]["shape"]
            require(len(mask) == 2 and mask[0] == shape[0] and mask[1] >= shape[1]
                    and inputs["position_ids"]["shape"] == [3, shape[0], shape[1]], "Short attention/mRoPE shape mismatch")
            _tensor(call["logits"], dtype="torch.float32", device="cuda:0", shape=[shape[0], 1, 152064])
            cache = call["cache"]
            require(isinstance(cache, list) and len(cache) == 28, "Short cache lacks every target layer")
            for pair in cache:
                require(isinstance(pair, list) and len(pair) == 2, "Short layer cache lacks K/V")
                for tensor in pair:
                    _tensor(tensor, dtype="torch.float32", device="cuda:0", shape=[shape[0], 4, mask[1], 128])
        total_calls += len(calls)
    require(_lifecycle(short["offload_checks"], policy, _unique_shapes(shapes)) == total_calls,
            "Short offload lifecycle does not cover its complete target forwards")
    _phase_proof(short["offload_checks"], policy,
                 [(_phase("short_offloaded", "greedy", "short", "offloaded"), total_calls)])
    return total_calls, shapes


def _identity(report, method):
    return {"config": report["config"], "environment": report["environment"],
            "source": report["source_sha256"], "model_revision": report["target"]["revision"],
            "attention": report["attention_implementation"], "backend_flags": report["backend_flags"]["effective"],
            "dataset_sha256": report["dataset_sha256"], "batch_size": 2, "method": method,
            "drafter_checkpoint": report["methods"][method]["checkpoint"]}


def _signature(record, audited=False):
    # Keep all output/history/trace fields, including proposals, accepted paths,
    # early retirement and projection audits. Only measurement and identity
    # fields differ legitimately when weight transfers are observed.
    result = {key: copy.deepcopy(value) for key, value in record.items() if key not in RECORD_MEASUREMENTS}
    if audited:
        # Callers must independently replay both observers and compare their
        # semantic events before excluding this inherently run-specific ref.
        result.pop("diagnostic_audit", None)
    for question in result["questions"]:
        for turn in question["turns"]:
            for name in TURN_TIMINGS:
                turn.pop(name, None)
    return result


def _runs(report, method):
    return {"greedy_batch": report["runs"]["greedy_batch"], "greedy_serial": report["runs"]["greedy_serial"],
            method + "_batch": report["methods"][method]["runs"]["batch"],
            method + "_serial": report["methods"][method]["runs"]["serial"]}


def _short_matches_full(short, batched, serial):
    """Tie short tensors/outputs to the original first-turn workload paths."""
    single_records = {row["question_id"]: record for record in serial for row in record["questions"]}
    for run in short["resident"]["runs"]:
        ids = run["request_ids"]
        record = batched[0] if run["label"] == "batch" else single_records[ids[0]]
        rows = {row["question_id"]: row for row in record["questions"]}
        prefills = [entry for entry in record["trace"] if entry["phase"] == "prefill" and entry["turn_index"] == 0]
        require(len(prefills) == 1 and prefills[0]["request_ids"] == ids
                and run["calls"][0]["inputs"]["input_ids"]["shape"] == prefills[0]["input_shape"],
                "Short prefill geometry differs from the full calibrated first turn")
        for request in run["requests"]:
            full = rows[request["request_id"]]["turns"][0]
            expected = full["token_ids"][:16]
            finish = full["finish_reason"] if len(full["token_ids"]) <= 16 else "length"
            require(request["token_ids"] == expected and request["finish_reason"] == finish,
                    "Short output differs from the full calibrated greedy prefix")


def _records(run, report_path, root, policy, phase=None, group=None, producer_sources=None):
    plan, _ = ne._load(run["plan"], root, report_path.parent)
    require(("reference_memory_policy" in plan["identity"]) == (policy is not None)
            and plan["identity"].get("reference_memory_policy") == policy,
            "RunStore identity does not bind the exact residency policy")
    require(("reference_memory_phase" in plan["identity"]) == (phase is not None)
            and plan["identity"].get("reference_memory_phase") == phase,
            "RunStore identity does not bind the exact residency phase")
    for key, expected in (("reference_calibration_group", group), ("reference_producer_sources", producer_sources)):
        require((key in plan["identity"]) == (expected is not None) and plan["identity"].get(key) == expected,
                f"RunStore identity does not bind {key}")
    return [ne._load(ref, root, report_path.parent)[0] for ref in run["records"]]


def _replay(proof, root, *, methods=METHODS, anchors=None, kind=POLICY, group=None,
            accepted_verifiers=None, audited_comparison=None):
    anchors = RESIDENT_ANCHORS if anchors is None else anchors
    require(proof.get("schema_version") == 1 and proof.get("kind") == kind,
            "Unknown offload calibration proof schema")
    current_verifiers = verifier_sources()
    produced_verifiers = proof.get("verifier_sources")
    allowed = (*REVIEWED_VERIFIER_TUPLES, current_verifiers) if accepted_verifiers is None else accepted_verifiers
    require(produced_verifiers in allowed,
            "Offload verifier source binding differs")
    if accepted_verifiers is not None:
        current_verifiers = accepted_verifiers[-1]
    report, path = ne._load(proof["calibration_report"], root)
    require(report.get("status") == SUCCESS and report.get("diagnostic_only") is True
            and report.get("certificate_eligible") is False and report.get("external_validation_required") is True,
            "Offloaded evidence is not explicitly quarantined from ordinary performance admission")
    require(report.get("requested_batch_size") == 2 and report.get("diagnostic_token_cap") == 1024
            and report.get("methods_requested") == list(methods) and set(report["methods"]) == set(methods)
            and report.get("split") == "testmini", "Calibration must cover both methods at B2/full original smoke")
    require(("calibration_group" in report) == (group is not None) and report.get("calibration_group") == group,
            "Calibration belongs to a different producer/group policy")
    require(report.get("calibration_proof") is None, "Calibration cannot recursively rely on another offload proof")
    policy = _memory_policy(report)
    short, short_path = ne._load(report["short_calibration"], root, path.parent)
    require(report["short_calibration"].get("bytes") == short_path.stat().st_size, "Short calibration byte count differs")
    short_calls, shapes = _short(short, report, policy)
    lifecycle_calls = _lifecycle(report["offload_checks"], policy)
    phases = [(_phase("short_offloaded", "greedy", "short", "offloaded"), short_calls)]
    refs = proof["resident_reports"]
    require(isinstance(refs, dict) and set(refs) == set(methods), "Every archived resident calibration anchor is required")
    ordinary = {**report, "status": "completed"}  # local view only, never saved or returned as a certificate
    checked_runs, checked_records, target_calls, offloaded_calls = {}, 0, 0, short_calls
    for method in methods:
        anchor = anchors[method]
        require(refs[method].get("sha256") == anchor["sha256"], "Resident report is not the reviewed immutable calibration anchor")
        resident, resident_path = ne._load(refs[method], root)
        require(resident.get("slurm_job_id") == anchor["job_id"] and method in resident.get("methods_requested", [])
                and not any(key in resident for key in ("reference_memory_policy", "external_validation_required", "reference_sources")),
                "Resident anchor is not the original resident diagnostic")
        identity = _identity(resident, method)
        ne._fp32(resident, resident_path, root, identity, TURNS, COHORTS)
        ne._fp32(ordinary, path, root, identity, TURNS, COHORTS)
        require(report.get("stop_ids") == resident.get("stop_ids") and report.get("pad_id") == resident.get("pad_id"),
                "Calibration stop/padding IDs differ from resident")
        require(report["methods"][method].get("adapter") == resident["methods"][method].get("adapter"),
                "Calibration adapter configuration differs from resident")
        for label, run in _runs(report, method).items():
            run_method, run_label = label.rsplit("_", 1)
            phase = _phase(label, run_method, run_label, "offloaded" if run_label == "batch" else "resident")
            actual = _records(run, path, root, policy, phase, group, report["reference_sources"] if group else None)
            expected = _records(_runs(resident, method)[label], resident_path, root, None)
            audited = run_method in ne.AUDITED_METHODS
            if audited:
                require(audited_comparison is not None, "Audited calibration requires independent observer comparison")
                audited_comparison(run, path, _runs(resident, method)[label], resident_path, root)
            require([_signature(row, audited) for row in actual] == [_signature(row, audited) for row in expected],
                    f"Full resident/offloaded outputs, history, or target decisions differ: {label}")
            if label not in checked_runs:
                checked_runs[label] = actual
                checked_records += len(actual)
                calls = sum(len(row["trace"]) for row in actual)
                target_calls += calls
                phases.append((phase, calls))
                if phase["mode"] == "offloaded":
                    offloaded_calls += calls
                    shapes.extend([*entry["input_shape"], 3584] for row in actual for entry in row["trace"])
    # Full-logit projection auditing makes an additional *head* call, not an
    # additional decoder call. Each trace corresponds to one target forward.
    require(lifecycle_calls == offloaded_calls,
            "Full offload lifecycle does not cover all recorded target forwards")
    _short_matches_full(short, checked_runs["greedy_batch"], checked_runs["greedy_serial"])
    _phase_proof(report["offload_checks"], policy, phases)
    _lifecycle(report["offload_checks"], policy, _unique_shapes(shapes))
    return {"classification": "calibrated_reference_only", "calibration_batch_size": 2,
            "produced_verifier_sources": produced_verifiers, "replayed_verifier_sources": current_verifiers,
            "verifier_compatibility": "current" if produced_verifiers == current_verifiers else "reviewed_original_r1_r2",
            "methods": ["greedy", *methods], "questions_per_path": 6, "turns_per_path": 9,
            "full_output_limit": 1024, "checked_runs": sorted(checked_runs), "checked_cohort_records": checked_records,
            "short_target_calls": short_calls, "full_target_calls": target_calls,
            "materialized_decoder_calls": offloaded_calls, "checked_residency_phases": len(phases),
            "residency_policy_sha256": ne._digest(policy), "larger_batch_admitted": False,
            "ordinary_certificate_eligible": False, "performance_eligible": False}


def verify_offload_reference(report, report_path, root, identity, turns, cohorts, calibration_reference):
    """Replay a full requested-B32 FP32 reference and its B2 calibration.

    The ordinary numerical consumer must separately bind actual BF16 production
    cohorts, independent HF oracles, and all its structural gates. This helper
    returns evidence details and never changes or emits production status.
    """
    try:
        proof, _ = ne._load(calibration_reference, Path(root).resolve())
        if proof.get("kind") == "decoder_offload_method_group_calibration_v1":
            from offload_methods_evidence import verify_offload_reference as verify_group_reference
            return verify_group_reference(report, report_path, root, identity, turns, cohorts, calibration_reference)
        return _verify_reference(report, report_path, root, identity, turns, cohorts, calibration_reference)
    except (ValueError, KeyError, TypeError, OSError, IndexError, AttributeError, ImportError) as error:
        return {"passed": False, "reasons": [str(error)], "details": {
            "production_gates_still_required": True, "performance_eligible": False}}


def _verify_reference(report, report_path, root, identity, turns, cohorts, calibration_reference,
                      *, methods=METHODS, batches=(32,), replay=_replay, group=None):
    try:
        root, report_path = Path(root).resolve(), Path(report_path).resolve()
        require(report_path.is_relative_to(root) and ne._json(report_path) == report,
                "Offload reference differs from its bound report bytes")
        size = identity.get("batch_size")
        require(size in batches and identity.get("stage") == "smoke" and identity.get("method") in {"greedy", *methods},
                "Offloaded numerical evidence is unsupported for this requested batch/method group")
        require(report.get("status") == SUCCESS and report.get("diagnostic_only") is True
                and report.get("certificate_eligible") is False and report.get("external_validation_required") is True,
                "Offloaded reference lacks explicit quarantined status")
        requested = report.get("methods_requested")
        require(isinstance(requested, list) and requested and len(set(requested)) == len(requested)
                and set(requested) <= set(methods) and set(report.get("methods", {})) == set(requested)
                and (identity["method"] == "greedy" or identity["method"] in requested)
                and report.get("requested_batch_size") == size and report.get("diagnostic_token_cap") == 1024
                and report.get("split") == "testmini" and "short_calibration" not in report,
                "Offloaded reference method/batch/full-length scope differs")
        proof, proof_path = ne._load(calibration_reference, root)
        declared, declared_path = ne._load(report["calibration_proof"], root)
        require(declared_path == proof_path and declared == proof
                and report["calibration_proof"].get("bytes") == proof_path.stat().st_size,
                "Reference report and certificate do not bind the same calibration proof")
        calibration_details = replay(proof, root)
        calibration, _ = ne._load(proof["calibration_report"], root)
        require(("calibration_group" in report) == (group is not None)
                and report.get("calibration_group") == calibration.get("calibration_group") == group,
                "Reference/calibration method group differs")
        for key in ("reference_memory_policy", "reference_sources", "source_sha256", "processor_config",
                    "config", "backend_flags", "dataset_sha256", "stop_ids", "pad_id",
                    "attention_implementation", "repetition_penalty"):
            require(report.get(key) == calibration.get(key), f"Calibrated B32 reference changed: {key}")
        require(ne._pin(report["target"]) == ne._pin(calibration["target"]), "Calibrated B32 target changed")
        for key in RUNTIME_KEYS:
            require(report["environment"].get(key) == calibration["environment"].get(key),
                    f"Calibrated B32 runtime/hardware changed: {key}")
        for method in requested:
            actual, original = report["methods"][method], calibration["methods"][method]
            checkpoint_matches = (ne._pin(actual["checkpoint"]) == ne._pin(original["checkpoint"])) if method in ne.LEARNED else (
                actual.get("checkpoint") is original.get("checkpoint") is None)
            require(checkpoint_matches
                    and actual.get("adapter") == original.get("adapter")
                    and actual.get("drafter_parameter_dtypes") == original.get("drafter_parameter_dtypes")
                    == (["torch.float32"] if method in ne.LEARNED else []),
                    f"Calibrated B32 drafter changed: {method}")
        policy = _memory_policy(report)
        ordinary = {**report, "status": "completed"}  # local validation view; never persisted
        # Replay the actual full workload, including requested-size tensor proof,
        # exact own-serial/greedy comparisons, output limits and every raw hash.
        for method in ("greedy", *requested):
            scoped = {**identity, "method": method, "drafter_checkpoint": None if method not in ne.LEARNED
                      else ne._pin(report["methods"][method]["checkpoint"])}
            ne._fp32(ordinary, report_path, root, scoped, turns, cohorts)
        phases, shapes, records_checked, offloaded_calls, full_calls = [], [], 0, 0, 0
        seen = set()
        for method in requested:
            for label, run in _runs(report, method).items():
                if label in seen:
                    continue
                seen.add(label)
                run_method, run_label = label.rsplit("_", 1)
                phase = _phase(label, run_method, run_label, "offloaded" if run_label == "batch" else "resident")
                records = _records(run, report_path, root, policy, phase, group, report["reference_sources"] if group else None)
                calls = sum(len(record["trace"]) for record in records)
                phases.append((phase, calls))
                full_calls += calls
                records_checked += len(records)
                if phase["mode"] == "offloaded":
                    offloaded_calls += calls
                    shapes.extend([*entry["input_shape"], 3584] for record in records for entry in record["trace"])
        require(_lifecycle(report["offload_checks"], policy, _unique_shapes(shapes)) == offloaded_calls,
                "B32 lifecycle does not cover every full target forward")
        _phase_proof(report["offload_checks"], policy, phases)
        return {"passed": True, "reasons": [], "details": {
            "classification": "validated_offloaded_fp32_reference", "requested_batch_size": size,
            "method": identity["method"], "completed_questions_per_path": len(turns),
            "completed_turns_per_path": sum(turns.values()), "output_limit": 1024,
            "checked_runs": sorted(seen), "checked_cohort_records": records_checked,
            "full_target_calls": full_calls, "materialized_decoder_calls": offloaded_calls,
            "checked_residency_phases": len(phases), "calibration_proof": ne._reference(proof_path, root),
            "calibration_replay": calibration_details, "residency_policy_sha256": ne._digest(policy),
            "production_gates_still_required": True, "performance_eligible": False}}
    except (ValueError, KeyError, TypeError, OSError, IndexError, AttributeError) as error:
        return {"passed": False, "reasons": [str(error)], "details": {
            "production_gates_still_required": True, "performance_eligible": False}}


def verify_offload_calibration(proof_path, evidence_root):
    """Recompute calibration; a success never changes ordinary admission rules."""
    try:
        root = Path(evidence_root).resolve()
        path = Path(proof_path).resolve()
        require(path.is_relative_to(root) and path.is_file(), "Proof missing or outside evidence root")
        details = _replay(ne._json(path), root)
        return {"passed": True, "reasons": [], "details": details}
    except (ValueError, KeyError, TypeError, OSError, IndexError, AttributeError) as error:
        return {"passed": False, "reasons": [str(error)], "details": {"performance_eligible": False,
                "ordinary_certificate_eligible": False, "larger_batch_admitted": False}}


def build_offload_calibration(offload_report, resident_reports, evidence_root, output):
    """Validate first, then atomically save a reference-only proof inside root."""
    root, output = Path(evidence_root).resolve(), Path(output).resolve()
    require(output.is_relative_to(root), "Output must remain inside evidence root")
    paths = resident_reports
    if not isinstance(paths, dict):
        require(len(paths) == 2, "Exactly two distinct resident reports are required")
        paths = {ne._json(Path(path))["methods_requested"][0]: path for path in paths}
    require(set(paths) == set(METHODS), "Both distinct resident reports are required")
    proof = {"schema_version": 1, "kind": POLICY, "verifier_sources": verifier_sources(),
             "calibration_report": ne._reference(offload_report, root),
             "resident_reports": {method: ne._reference(paths[method], root) for method in METHODS}}
    proof["details"] = _replay(proof, root)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, output)
    return proof


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_root", type=Path)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--offload-report", type=Path)
    parser.add_argument("--resident-reports", type=Path, nargs=2)
    args = parser.parse_args(argv)
    if bool(args.offload_report) != bool(args.resident_reports):
        parser.error("Building requires both offload report and two resident reports")
    if args.offload_report:
        build_offload_calibration(args.offload_report, args.resident_reports, args.evidence_root, args.proof)
    result = verify_offload_calibration(args.proof, args.evidence_root)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
