"""External CPU reconstruction of used Lookahead proposal ancestry.

This does not run a target model, replace the released verifier, approve GPU
cache bytes, or supply performance measurements. Before inspecting production
outputs it must reproduce both complete BF16/FP32 observer reports, including
their exact processor prompt IDs, proposal masks and committed round boundaries.
The original frozen runtime and every input artifact remain read-only.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from artifacts import RunStore, atomic_json, digest, summarize

UPSTREAM = "290486861eabd746075ca776adb66175636c1fc0"
DEPENDENCIES = {"run_cell.py", "core.py", "artifacts.py", "runtime.py", "engine.py",
                "target_forward.py", "tree_engine.py", "lookahead_adapter.py"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checker_sha():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def reference(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    require(path.is_relative_to(root), "Input path escapes evidence root")
    return {"path": path.relative_to(root).as_posix(), "sha256": sha(path)}


def load_reference(ref, base):
    candidate = Path(ref["path"])
    require(not candidate.is_absolute() and ".." not in candidate.parts, "Unconfined evidence reference")
    path = (base / candidate).resolve()
    require(path.is_relative_to(base.resolve()) and sha(path) == ref["sha256"], "Evidence reference hash mismatch")
    if "bytes" in ref:
        require(path.stat().st_size == ref["bytes"], "Evidence reference size mismatch")
    return read(path), path


class AncestryFailure(ValueError):
    def __init__(self, message, witness):
        super().__init__(message)
        self.witness = witness


def round_boundaries(turn, stops, limit):
    tokens, accepted, proposed = turn["token_ids"], turn["acceptance_lengths"], turn["proposed_lengths"]
    require(tokens and all(type(token) is int and token >= 0 for token in tokens), "Invalid output token IDs")
    require(turn["new_tokens"] == len(tokens) <= limit, "Output token limit/accounting mismatch")
    require(isinstance(accepted, list) and isinstance(proposed, list)
            and len(accepted) == len(proposed) == turn["verification_rounds"], "Missing per-round accounting")
    require(all(type(a) is int and type(p) is int and 0 <= a <= p for a, p in zip(accepted, proposed)),
            "Invalid accepted/proposed accounting")
    require(turn["accepted_draft_tokens"] == sum(accepted), "Accepted total differs from per-round counts")
    eos = [i for i, token in enumerate(tokens) if token in stops]
    require(not eos or eos == [len(tokens) - 1], "Output continues after EOS")
    require((turn["finish_reason"] == "eos" and eos == [len(tokens) - 1])
            or (turn["finish_reason"] == "length" and not eos and len(tokens) == limit),
            "Unexplained terminal reason or token count")
    if not accepted:
        require(len(tokens) == 1, "Outputs lack verification rounds")
        return []
    require(tokens[0] not in stops and limit > 1, "Verification after prefill retirement")
    offset, groups = 1, []
    for index, count in enumerate(accepted):
        length = count + 1 if index + 1 < len(accepted) else len(tokens) - offset
        require(length > 0 and (length == count + 1 or (index + 1 == len(accepted) and length == count)),
                "Ambiguous or inconsistent final round boundary")
        emitted = tokens[offset:offset + length]
        require(len(emitted) == length, "Round extends beyond saved output")
        groups.append(emitted)
        offset += length
    require(offset == len(tokens), "Round boundaries do not cover saved output")
    return groups


def replay_turn(cache_class, prompt_ids, turn, stops, limit, observer=None):
    """Reconstruct only deterministic draft state; no target logits are invented."""
    require(prompt_ids and all(type(token) is int and token >= 0 for token in prompt_ids), "Missing exact prompt IDs")
    groups = round_boundaries(turn, set(stops), limit)
    if observer is not None:
        require(len(observer) == len(groups), "Observer verification count differs from saved round boundaries")
    if not groups:
        return {"rounds": 0, "used_nodes": 0, "proposal_chain_sha256": digest([]), "round_proofs": []}
    cache = cache_class()
    cache.put(prompt_ids, branch_length=12, mode="input", idx=0)
    cache.stream_put(turn["token_ids"][:1], branch_length=12, mode="output", idx=0)
    history, payloads = list(prompt_ids) + turn["token_ids"][:1], []
    used = 0
    for index, emitted in enumerate(groups):
        candidate, raw_mask, _ = cache.hier_get(history, decoding_length=64, branch_length=12)
        tokens = [history[-1]] + list(candidate[1:])
        count = len(tokens)
        require(turn["proposed_lengths"][index] == count - 1, "Reconstructed proposal size differs from saved round")
        # Exact adapter root replacement; the released verifier then uses storage order.
        source = raw_mask.tolist()
        require(len(source) == count and all(len(row) == count for row in source), "Malformed reconstructed proposal mask")
        mask = [[1 if column == 0 else source[row][column] if row else 0
                 for column in range(count)] for row in range(count)]
        require(all(value in (0, 1) for row in mask for value in row), "Nonbinary reconstructed mask")
        depths = [sum(row) - 1 for row in mask]
        kept = list(range(len(emitted)))
        require(len(emitted) <= count, "Committed round exceeds proposed query nodes")
        witness = {"request_id": turn["request_id"], "turn_index": turn["turn_index"], "round_index": index,
                   "prompt_sha256": digest(prompt_ids), "context_token_ids": list(history),
                   "tree_tokens": tokens, "tree_mask": mask, "tree_depths": depths,
                   "used_path": kept, "committed_tokens": emitted}
        if observer is not None:
            event = observer[index]
            expected = {"round_index": index, "tree_tokens": tokens, "tree_mask": mask, "tree_depths": depths,
                        "cached_path": kept, "committed_tokens": emitted,
                        "context_length": len(history), "context_sha256": digest(history)}
            require(all(event.get(key) == value for key, value in expected.items()),
                    "CPU reconstruction differs from captured observer proposal/round/context")
            require(event["selected_path"][:len(emitted)] == kept, "Observer used path differs from released storage order")
        for offset, node in enumerate(kept):
            visible = [j for j, value in enumerate(mask[node]) if value]
            if visible != kept[:offset + 1] or depths[node] != offset:
                witness.update(offending_node=node, visible_ancestors=visible, expected_ancestors=kept[:offset + 1])
                raise AncestryFailure("Used storage-order node does not follow its actual tree ancestry", witness)
        require(tokens[1:len(emitted)] == emitted[:-1], "Committed prefix differs from reconstructed draft children")
        payloads.append({"tree_tokens": tokens,
                         "ancestor_bits": [sum(int(value) << column for column, value in enumerate(row)) for row in mask]})
        used += len(kept)
        history.extend(emitted)
        cache.stream_put(emitted, branch_length=12, final=index + 1 == len(groups), mode="output", idx=0)
    return {"rounds": len(groups), "used_nodes": used, "proposal_chain_sha256": digest(payloads), "round_proofs": payloads}


def validate_turn_proof(turn, proof, stops, limit):
    """Independently inspect compact masks and actual committed raw prefixes."""
    require(proof["request_id"] == turn["request_id"] and proof["turn_index"] == turn["turn_index"], "Replay turn ownership mismatch")
    prompt = proof["prompt_token_ids"]
    require(prompt and all(type(token) is int and token >= 0 for token in prompt)
            and digest(prompt) == proof["prompt_sha256"], "Replay prompt binding mismatch")
    groups = round_boundaries(turn, set(stops), limit)
    payloads = proof["round_proofs"]
    require(proof["rounds"] == len(groups) == len(payloads)
            and proof["used_nodes"] == sum(map(len, groups)) and proof["proposal_chain_sha256"] == digest(payloads),
            "Missing, changed, or inconsistent per-round ancestry payload")
    pending = turn["token_ids"][0]
    for index, (emitted, payload) in enumerate(zip(groups, payloads)):
        tokens, masks = payload["tree_tokens"], payload["ancestor_bits"]
        count = len(tokens)
        require(count == turn["proposed_lengths"][index] + 1 and len(masks) == count and len(emitted) <= count,
                "Replay proposal size differs from raw accounting")
        require(all(type(token) is int and token >= 0 for token in tokens)
                and all(type(bits) is int and 0 < bits < (1 << count) and bits & 1 and bits & (1 << node)
                        for node, bits in enumerate(masks)), "Invalid proposal token or ancestor encoding")
        require(tokens[0] == pending and masks[0] == 1, "Replay root differs from pending token")
        for node in range(len(emitted)):
            require(masks[node] == (1 << (node + 1)) - 1, "Replayed used storage node violates tree ancestry")
        require(tokens[1:len(emitted)] == emitted[:-1], "Replay committed draft prefix differs from raw output")
        pending = emitted[-1]
    return True


def load_cache(upstream):
    upstream = Path(upstream).resolve()
    require(subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip() == UPSTREAM,
            "Replay requires pinned upstream revision")
    subprocess.run(["git", "-C", str(upstream), "diff", "--quiet", "HEAD", "--", "method/lookahead"], check=True)
    path = upstream / "method/lookahead/common/lookahead_cache.py"
    spec = importlib.util.spec_from_file_location("_lookahead_cpu_replay_cache", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LookaheadCache, {"revision": UPSTREAM, "cache_sha256": sha(path)}


def verify_source(identity, runtime_source):
    tools = Path(runtime_source) / "full_batch runs/tools"
    result = {}
    for name in DEPENDENCIES:
        path = tools / name
        require(sha(path) == identity["source"][name], f"Frozen execution source mismatch: {name}")
        current = Path(__file__).with_name(name)
        require(current.read_bytes().replace(b"\r\n", b"\n") == path.read_bytes().replace(b"\r\n", b"\n"),
                f"Local helper differs from frozen source: {name}")
        result[name] = sha(path)
    return result


def prompt_ids(processor, sample, history, turn):
    from run_cell import messages
    prompt = processor.apply_chat_template(messages(sample, history, turn), add_generation_prompt=True)
    inputs = processor(images=[sample["image"]], text=[prompt], padding=True, return_tensors="pt")
    return inputs["input_ids"][0, inputs["attention_mask"][0].bool()].tolist()


def inspect_record(record, samples, processor, cache_class, stops, limit, audit=None):
    from run_cell import clean_text
    turns = []
    for question in record["questions"]:
        key = question["question_id"]
        require(key in samples and question["image_sha256"] == samples[key]["image_sha256"], "Question/image identity mismatch")
        require(question["expected_turns"] == len(samples[key]["turns"]), "Dataset turn count mismatch")
        history = []
        for index, turn in enumerate(question["turns"]):
            require(turn["request_id"] == key and turn["turn_index"] == index, "Question turn ownership mismatch")
            require(clean_text(processor.tokenizer, turn["token_ids"]) == turn["text"], "Saved text differs from exact decoded history")
            ids = prompt_ids(processor, samples[key], history, index)
            observed = None
            if audit is not None:
                events = [event for event in audit["events"] if event.get("request_id") == key and event["generation"] == index]
                prefills = [event for event in events if event["kind"] == "prefill_source"]
                require(len(prefills) == 1 and prefills[0]["prompt_token_ids"] == ids,
                        "Reconstructed processor prompt differs from captured input IDs")
                observed = [event for event in events if event["kind"] == "verification"]
            checked = replay_turn(cache_class, ids, turn, stops, limit, observed)
            turns.append({"request_id": key, "turn_index": index, "prompt_sha256": digest(ids),
                          "prompt_token_ids": ids, **checked})
            history.append(turn["text"])
    return turns


def calibrate_report(path, root, identity, datasets, processor, cache_class, runtime_source):
    from lookahead_evidence import verify_lookahead_audit
    report = read(path)
    require(report["status"] == "completed" and report["diagnostic_only"] is True
            and report["mode"] == "smoke_cohorts" and report["max_new_tokens"] == 1024,
            "Calibration requires complete original full-token smoke diagnostics")
    require(report["config"] == identity["config"] and report["target"]["revision"] == identity["model_revision"]
            and report["target"]["repo_id"] == identity["config"]["target_model"], "Calibration model/config mismatch")
    require(report["processor_config"] == {"padding_side": "left", "use_fast": True,
        "min_pixels": identity["config"]["min_pixels"], "max_pixels": identity["config"]["max_pixels"]},
        "Calibration processor configuration mismatch")
    require(all(report["source_sha256"][name] == identity["source"][name] for name in DEPENDENCIES),
            "Calibration execution source differs from production")
    require(report["source_sha256"]["lookahead_audit.py"] == sha(Path(runtime_source) / "full_batch runs/tools/lookahead_audit.py"),
            "Calibration observer source differs from frozen source")
    samples, fingerprint = datasets[report["split"]]
    require(fingerprint == report["dataset_sha256"], "Calibration dataset fingerprint mismatch")
    item = report["methods"]["lookahead"]
    require(item["status"] == "completed", "Calibration method incomplete")
    checked, inputs = [], [reference(path, root)]
    for label in ("batch", "serial"):
        run = item["runs"][label]
        require(run["status"] == "completed" and run["completed_questions"] == run["expected_questions"] == 6
                and run["completed_turns"] == run["expected_turns"] == 9, "Calibration requires all six questions/nine turns")
        plan, plan_path = load_reference(run["plan"], path.parent)
        validator = SimpleNamespace(identity=plan["identity"], cohorts=plan["cohorts"])
        require(len(run["records"]) == len(plan["cohorts"]), "Incomplete calibration cohort set")
        inputs.append(reference(plan_path, root))
        for index, ref in enumerate(run["records"]):
            require(ref["index"] == index, "Calibration cohort ordering mismatch")
            record, record_path = load_reference(ref, path.parent)
            RunStore.validate(validator, index, record)
            require(record["diagnostic_audit"] == ref["diagnostic_audit"], "Observer sidecar binding mismatch")
            audit, audit_path = load_reference(ref["diagnostic_audit"], path.parent)
            require(audit["identity_hash"] == digest(plan["identity"]) and audit["status"] == "completed"
                    and audit["source_sha256"] == report["source_sha256"]["lookahead_audit.py"]
                    and audit["run_label"] == label and audit["cohort_index"] == index,
                    "Observer scope/source mismatch")
            journal = (path.parent / audit["events_journal"]["path"]).resolve()
            require(journal.is_relative_to(path.parent.resolve()) and sha(journal) == audit["events_journal"]["sha256"],
                    "Observer event journal mismatch")
            require([json.loads(line) for line in journal.read_text().splitlines()] == audit["events"], "Observer journal/events mismatch")
            proof = verify_lookahead_audit(audit, record)
            require(proof["passed"], f"Captured observer evidence failed: {proof.get('reasons')}")
            checked.extend(inspect_record(record, samples, processor, cache_class, report["stop_ids"], 1024, audit))
            inputs.extend(reference(p, root) for p in (record_path, audit_path, journal))
    return {"dtype": report["dtype"], "passed": True, "checked_turns": len(checked),
            "checked_rounds": sum(row["rounds"] for row in checked), "turns_sha256": digest(checked), "inputs": inputs,
            "stop_ids": report["stop_ids"], "adapter": item["adapter"]}


def inspect(args):
    from run_cell import load_samples
    from transformers import AutoProcessor
    root, directory = args.evidence_root.resolve(), args.cell_directory.resolve()
    plan_path = directory / "plan.json"
    plan = read(plan_path)
    identity = plan["identity"]
    calibration_only = getattr(args, "calibration_only", False)
    require(identity["method"] == "lookahead" and identity["stage"] in ({"smoke", "testmini", "full"} if calibration_only else {"testmini", "full"}),
            "Only production Lookahead pilot/full outputs are supported; smoke may calibrate the checker only")
    require(identity["config"]["upstream_commit"] == UPSTREAM and identity["config"]["max_new_tokens"] == 1024,
            "Unsupported upstream or output workload")
    source = verify_source(identity, args.runtime_source)
    cache_class, upstream = load_cache(args.upstream_root)
    config = identity["config"]
    processor_manifest = read(args.processor_path / "source-manifest.json")
    require(processor_manifest["revision"] == identity["model_revision"]
            and processor_manifest["repo_id"] == config["target_model"], "Processor checkpoint provenance mismatch")
    require(processor_manifest["files"] and all(Path(name).name == name and sha(args.processor_path / name) == value
            for name, value in processor_manifest["files"].items()), "Pinned processor file hash mismatch")
    require({p.name for p in args.processor_path.iterdir() if p.is_file() and p.name != "source-manifest.json"}
            == set(processor_manifest["files"]), "Unmanifested processor files")
    processor = AutoProcessor.from_pretrained(str(args.processor_path), local_files_only=True, use_fast=True,
        min_pixels=config["min_pixels"], max_pixels=config["max_pixels"])
    processor.tokenizer.padding_side = "left"
    datasets = {}
    needed_splits = {read(path)["split"] for path in args.observer_reports}
    if not calibration_only:
        needed_splits.add("test" if identity["stage"] == "full" else "testmini")
    require(needed_splits <= {"test", "testmini"}, "Unknown calibration dataset split")
    for split in sorted(needed_splits):
        samples, fingerprint = load_samples(args.dataset_root / split)
        datasets[split] = ({sample["id"]: sample for sample in samples}, fingerprint)
    calibration = [calibrate_report(path.resolve(), root, identity, datasets, processor, cache_class, args.runtime_source)
                   for path in args.observer_reports]
    require(len(calibration) == 2 and {row["dtype"] for row in calibration} == {"bfloat16", "float32"},
            "Both complete BF16 and FP32 calibration reports are mandatory")
    require(calibration[0]["stop_ids"] == calibration[1]["stop_ids"]
            and calibration[0]["adapter"] == calibration[1]["adapter"] == read(directory / "drafter.json"),
            "Production/observer adapter or stopping configuration differs")
    if calibration_only:
        return {"schema_version": 1, "diagnostic_only": True, "status": "calibration_completed", "passed": True,
                "scope": "CPU reconstructor calibration only; no full workload ancestry approval",
                "source": source, "upstream": upstream, "calibration": calibration,
                "production_plan": reference(plan_path, root), "production_identity_sha256": digest(identity),
                "processor_files": [reference(p, root) for p in sorted(args.processor_path.iterdir()) if p.is_file()],
                "checker_sha256": checker_sha(), "finished_at": time.time()}
    split = "test" if identity["stage"] == "full" else "testmini"
    samples, fingerprint = datasets[split]
    require(fingerprint == identity["dataset_sha256"], "Production dataset fingerprint mismatch")
    require(len(samples) == (600 if split == "test" else 60)
            and sum(len(sample["turns"]) for sample in samples.values()) == (723 if split == "test" else 69),
            "Production dataset has unexpected question/turn coverage")
    expected = [list(samples)[start:start + identity["batch_size"]] for start in range(0, len(samples), identity["batch_size"])]
    require(plan["cohorts"] == expected, "Production cohort plan differs from original dataset ordering")
    validator = SimpleNamespace(identity=identity, cohorts=plan["cohorts"])
    report = {"schema_version": 1, "diagnostic_only": True, "status": "running", "passed": False,
        "scope": "deterministic used-proposal ancestry; does not independently validate target logits or GPU KV bytes",
        "source": source, "upstream": upstream, "calibration": calibration,
        "production_plan": reference(plan_path, root), "production_identity_sha256": digest(identity),
        "dataset_sha256": fingerprint, "records": [], "checked_questions": 0, "checked_turns": 0,
        "checked_rounds": 0, "requested_batch_size": identity["batch_size"],
        "processor_files": [reference(p, root) for p in sorted(args.processor_path.iterdir()) if p.is_file()],
        "checker_sha256": checker_sha(), "started_at": time.time()}
    records = []
    for path in sorted(directory.glob("cohort_*.json")):
        index = int(path.stem.split("_")[-1])
        require(0 <= index < len(expected), "Unexpected production cohort")
        record = read(path)
        RunStore.validate(validator, index, record)
        bound = reference(path, root)
        try:
            checked = inspect_record(record, samples, processor, cache_class, calibration[0]["stop_ids"], 1024)
        except AncestryFailure as error:
            report.update(status="correctness_failure", error=str(error), failure=error.witness,
                          failing_cohort=bound, finished_at=time.time())
            return report
        report["records"].append({**bound, "index": index, "turns_sha256": digest(checked), "turn_proofs": checked})
        report["checked_questions"] += len(record["questions"])
        report["checked_turns"] += len(checked)
        report["checked_rounds"] += sum(row["rounds"] for row in checked)
        records.append(record)
        if args.output:
            atomic_json(args.output, report)
    status = read(directory / "status.json")
    complete = len(records) == len(expected) and status["status"] == "completed"
    if complete:
        actual = summarize(records)
        saved = read(directory / "summary.json")
        require(all(saved[key] == value for key, value in actual.items()), "Saved full accounting differs from raw cohorts")
    report.update(status="completed" if complete else "incomplete", passed=complete, finished_at=time.time())
    return report


def validate_proof(cell_directory, proof_path, evidence_root):
    """Cheap content/provenance validation for analysis; never performs inference.

    As with campaign manifests this is integrity binding, not a signature.
    It cannot authenticate an arbitrary replacement JSON authored by an attacker.
    """
    try:
        root, directory, path = Path(evidence_root).resolve(), Path(cell_directory).resolve(), Path(proof_path).resolve()
        require(path.is_file(), "Full Lookahead ancestry replay is missing")
        report = read(path)
        require(report.get("schema_version") == 1 and report.get("diagnostic_only") is True,
                "Unknown ancestry replay schema")
        require(report.get("checker_sha256") == checker_sha(), "Ancestry checker source differs; regenerate replay")
        plan, bound_plan = load_reference(report["production_plan"], root)
        require(bound_plan == directory / "plan.json", "Ancestry proof belongs to another cell")
        identity = plan["identity"]
        require(identity["method"] == "lookahead" and report["production_identity_sha256"] == digest(identity)
                and report["requested_batch_size"] == identity["batch_size"]
                and report["dataset_sha256"] == identity["dataset_sha256"], "Ancestry production identity mismatch")
        require(report["source"] == {name: identity["source"][name] for name in DEPENDENCIES}
                and report["upstream"]["revision"] == identity["config"]["upstream_commit"] == UPSTREAM,
                "Ancestry source provenance mismatch")
        calibrations = report["calibration"]
        require(len(calibrations) == 2 and {item["dtype"] for item in calibrations} == {"bfloat16", "float32"},
                "Full BF16/FP32 observer calibration is required")
        for item in calibrations:
            require(item["passed"] is True and item["checked_turns"] == 18 and item["checked_rounds"] > 0
                    and len(item["inputs"]) > 2, "Incomplete ancestry calibration")
            for bound in item["inputs"]:
                candidate = Path(bound["path"])
                require(not candidate.is_absolute() and ".." not in candidate.parts, "Unconfined calibration input")
                target = (root / candidate).resolve()
                require(target.is_relative_to(root) and sha(target) == bound["sha256"], "Stale ancestry calibration input")
        require(report["processor_files"], "Missing processor source binding")
        for bound in report["processor_files"]:
            candidate = Path(bound["path"])
            require(not candidate.is_absolute() and ".." not in candidate.parts, "Unconfined processor input")
            target = (root / candidate).resolve()
            require(target.is_relative_to(root) and sha(target) == bound["sha256"], "Stale processor input")
        validator = SimpleNamespace(identity=identity, cohorts=plan["cohorts"])
        rows, seen = [], set()
        for ref in report["records"]:
            record, bound_path = load_reference(ref, root)
            index = ref["index"]
            require(type(index) is int and index not in seen and 0 <= index < len(plan["cohorts"])
                    and bound_path == directory / f"cohort_{index:04d}.json", "Wrong or duplicate ancestry cohort binding")
            RunStore.validate(validator, index, record)
            raw_turns = [turn for row in record["questions"] for turn in row["turns"]]
            proofs = ref["turn_proofs"]
            require(len(proofs) == len(raw_turns) and digest(proofs) == ref["turns_sha256"], "Incomplete or changed ancestry turn payload")
            for raw_turn, proof in zip(raw_turns, proofs):
                validate_turn_proof(raw_turn, proof, calibrations[0]["stop_ids"], identity["config"]["max_new_tokens"])
            seen.add(index)
            rows.extend(record["questions"])
        require(report["checked_questions"] == len(rows)
                and report["checked_turns"] == sum(len(row["turns"]) for row in rows)
                and report["checked_rounds"] == sum(turn["verification_rounds"] for row in rows for turn in row["turns"]),
                "Ancestry checked accounting differs from raw cohorts")
        if report["status"] == "correctness_failure":
            require(report["passed"] is False, "Contradictory ancestry failure")
            failed, failed_path = load_reference(report["failing_cohort"], root)
            require(failed_path.parent == directory, "Failing ancestry cohort belongs to another cell")
            index = int(failed_path.stem.split("_")[-1])
            RunStore.validate(validator, index, failed)
            failure = report["failure"]
            owned = [turn for row in failed["questions"] if row["question_id"] == failure["request_id"]
                     for turn in row["turns"] if turn["turn_index"] == failure["turn_index"]]
            require(len(owned) == 1, "Ancestry failure request/turn absent from raw cohort")
            groups = round_boundaries(owned[0], set(calibrations[0]["stop_ids"]), identity["config"]["max_new_tokens"])
            require(groups[failure["round_index"]] == failure["committed_tokens"], "Ancestry failure round differs from raw output")
            node = failure["offending_node"]
            kept = list(range(len(failure["committed_tokens"])))
            visible = [j for j, value in enumerate(failure["tree_mask"][node]) if value]
            require(node in kept and (visible != kept[:node + 1] or failure["tree_depths"][node] != node),
                    "Ancestry failure does not demonstrate an invalid used node")
            return {"passed": False, "status": "correctness_failure", "reasons": [report["error"]],
                    "failure": failure, "proof_sha256": sha(path)}
        require(report["status"] == "completed" and report["passed"] is True, "Full ancestry replay is incomplete or blocked")
        require(seen == set(range(len(plan["cohorts"])))
                and {p.resolve() for p in directory.glob("cohort_*.json")} == {directory / f"cohort_{i:04d}.json" for i in seen},
                "Ancestry proof does not cover the exact full cohort set")
        require(read(directory / "status.json")["status"] == "completed", "Production cell is incomplete")
        return {"passed": True, "status": "completed", "reasons": [], "proof_sha256": sha(path),
                "checked_questions": report["checked_questions"], "checked_turns": report["checked_turns"],
                "checked_rounds": report["checked_rounds"]}
    except (KeyError, ValueError, TypeError, IndexError, OSError) as error:
        return {"passed": False, "status": "blocked", "reasons": [str(error)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evidence-root", "cell-directory", "dataset-root", "processor-path", "runtime-source", "upstream-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--observer-reports", nargs=2, type=Path, required=True)
    parser.add_argument("--calibration-only", action="store_true", help="Validate/reproduce observer captures; never approve a full cell")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        require(not args.output.resolve().is_relative_to(args.cell_directory.resolve()), "Output must not modify the production cell")
    try:
        report = inspect(args)
    except Exception as error:
        report = {"schema_version": 1, "diagnostic_only": True, "passed": False, "status": "blocked",
                  "error_type": type(error).__name__, "error": str(error)}
    if args.output:
        atomic_json(args.output, report)
    print(json.dumps({key: value for key, value in report.items() if key not in {"records", "calibration", "source", "processor_files"}}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
