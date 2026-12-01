"""Structural proof fixtures contain distinct questions, never fake GPU results."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from check_requested_batch import COMMON, UPSTREAM, check_requested_batch, digest, main


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture(directory, batch=4, method="greedy"):
    config = json.loads((Path(__file__).parents[1] / "config.json").read_text())
    source = {name: digest(name) for name in COMMON | {"tree_engine.py", "drafter_adapter.py", "sam_adapter.py"}}
    identity = {"stage": "smoke", "method": method, "batch_size": batch, "config": config,
                "engine": "hf_qwen_ragged_cache_v2", "attention": "sdpa", "model_revision": "a" * 40,
                "dataset_sha256": "b" * 64, "parameter_dtypes": ["torch.bfloat16"], "source": source,
                "backend_flags": {"cuda_matmul.allow_tf32": False},
                "environment": {"python": "3.11", "torch": "2.7.0", "transformers": "4.51.3", "cuda": "12.6",
                                "hardware": {"name": "test fixture"}, "cpu_threads": {"torch_intraop": 4}},
                "drafter_checkpoint": {"repo_id": "fixture/eagle", "revision": "c" * 40} if method == "eagle" else None}
    ids = [f"q{index}" for index in range(max(batch, 6))]
    cohorts = [ids[index:index + batch] for index in range(0, len(ids), batch)]
    plan = {"identity": identity, "cohorts": cohorts}
    records = []
    for group in cohorts:
        expected = {key: 2 if ids.index(key) % 2 == 0 else 1 for key in group}
        questions = []
        for key in group:
            first = group.index(key) == 0
            output = [10, 11] if first else [10, 12, 13]
            questions.append({"question_id": key, "image_sha256": digest(key), "expected_turns": expected[key],
                "turns": [{"request_id": key, "turn_index": turn, "token_ids": list(output), "new_tokens": len(output),
                           "finish_reason": "eos", "verification_rounds": len(output) - 1}
                          for turn in range(expected[key])]})
        trace, histogram = [], {}
        for turn in range(max(expected.values())):
            active = [key for key in group if expected[key] > turn]
            lengths = {key: 2 + group.index(key) for key in active}
            trace.append({"phase": "prefill", "turn_index": turn, "request_ids": list(active),
                          "active_sequence_count": len(active), "input_shape": [len(active), max(lengths.values())],
                          "prompt_lengths": list(lengths.values())})
            for round_index in range(2):
                if not active:
                    break
                rows = []
                for row_index, key in enumerate(active):
                    first = group.index(key) == 0
                    ended = first or round_index == 1
                    rows.append({"request_id": key, "batch_row": row_index, "past_tokens": lengths[key] + round_index,
                                 "query_tokens": 1 if method == "greedy" else 2,
                                 "proposed": [] if method == "greedy" else [77], "accepted": 0,
                                 "committed": [11 if first else 12 + round_index], "finish_reason": "eos" if ended else None})
                trace.append({"phase": "decode" if method == "greedy" else "verify", "turn_index": turn,
                              "request_ids": list(active), "active_sequence_count": len(active),
                              "input_shape": [len(active), 1 if method == "greedy" else 2], "requests": rows})
                histogram[str(len(active))] = histogram.get(str(len(active)), 0) + 1
                active = [key for key in active if group.index(key) != 0] if round_index == 0 else []
        records.append({"identity_hash": digest(identity), "elapsed_s": 1.0, "questions": questions,
                        "trace": trace, "active_requests_per_decode_forward": histogram})
    write(directory / "plan.json", plan)
    for index, record in enumerate(records):
        write(directory / f"cohort_{index:04d}.json", record)
    return plan, records


@pytest.mark.parametrize("method,batch", [("greedy", 1), ("greedy", 2), ("greedy", 4), ("eagle", 4), ("eagle", 64)])
def test_exact_requested_rows_retirement_multiturn_and_short_final_cohort(tmp_path, method, batch):
    plan, _ = fixture(tmp_path, batch, method)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    result = check_requested_batch(tmp_path, expected_identity_sha256=digest(plan["identity"]))
    assert result["passed"], result
    assert result["completed_questions"] == max(6, batch)
    assert result["completed_turns"] > result["completed_questions"]
    assert result["requested_size_turns_witnessed"] > 0
    if batch == 4:
        assert [row["actual_cohort_size"] for row in result["cohorts"]] == [4, 2]
        assert result["cohorts"][-1]["short_final_batch"]
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("fault,reason", [
    ("duplicate_candidates", "split, reordered"), ("candidate_tensor", "tensor batch"),
    ("serial_calls", "split, reordered"), ("clients", "candidate/client IDs"),
    ("split_prefill", "Prefill requests"), ("bool_count", "tensor batch"),
    ("missing_turn", "Missing conversation-turn"), ("resurrected", "resurrected"),
    ("row_swap", "Physical target row"), ("wrong_commit", "commits differ"),
    ("wrong_kv_length", "cache length"), ("occupancy", "Reported occupancy"),
    ("duplicate_turn", "Turn identity"), ("wrong_identity", "identity hash"),
    ("missing_record", "Missing or unexpected"), ("extra_record", "Missing or unexpected"),
    ("short_final_split", "Prefill requests"), ("unknown_source", "execution source hashes"),
])
def test_rejects_false_batch_labels_and_broken_ownership_accounting(tmp_path, fault, reason):
    plan, records = fixture(tmp_path)
    record = records[0]
    forward = record["trace"][1]
    if fault == "duplicate_candidates":
        forward["request_ids"] = ["q0"] * 4
    elif fault == "candidate_tensor":
        forward["input_shape"][0] = 8
    elif fault == "serial_calls":
        forward.update(request_ids=["q0"], active_sequence_count=1, input_shape=[1, 1], requests=forward["requests"][:1])
    elif fault == "clients":
        forward["request_ids"] = ["client-1", "client-2", "client-3", "client-4"]
    elif fault == "split_prefill":
        record["trace"][0]["request_ids"] = ["q0", "q1"]
    elif fault == "bool_count":
        forward["active_sequence_count"] = True
    elif fault == "missing_turn":
        record["trace"] = [row for row in record["trace"] if row["turn_index"] == 0]
    elif fault == "resurrected":
        record["trace"][2]["request_ids"] = ["q0", "q1", "q2"]
    elif fault == "row_swap":
        forward["requests"][0]["batch_row"] = 1
    elif fault == "wrong_commit":
        forward["requests"][0]["committed"] = [55]
    elif fault == "wrong_kv_length":
        forward["requests"][0]["past_tokens"] = 100
    elif fault == "occupancy":
        record["active_requests_per_decode_forward"]["64"] = 1
    elif fault == "duplicate_turn":
        record["questions"][0]["turns"][1]["turn_index"] = 0
    elif fault == "wrong_identity":
        record["identity_hash"] = "d" * 64
    elif fault == "missing_record":
        (tmp_path / "cohort_0001.json").unlink()
    elif fault == "extra_record":
        write(tmp_path / "cohort_0002.json", record)
    elif fault == "short_final_split":
        records[1]["trace"][0]["request_ids"] = ["q4"]
        write(tmp_path / "cohort_0001.json", records[1])
    elif fault == "unknown_source":
        plan["identity"]["source"].pop("engine.py")
        write(tmp_path / "plan.json", plan)
    write(tmp_path / "cohort_0000.json", record)
    result = check_requested_batch(tmp_path)
    assert not result["passed"] and reason in str(result["reasons"]), result


def test_b64_plan_cannot_be_eight_serial_batches_of_eight(tmp_path):
    plan, _ = fixture(tmp_path, 64)
    ids = plan["cohorts"][0]
    plan["cohorts"] = [ids[index:index + 8] for index in range(0, 64, 8)]
    write(tmp_path / "plan.json", plan)
    assert "split below requested" in str(check_requested_batch(tmp_path)["reasons"])


def test_speculative_method_requires_an_actual_proposal_in_requested_size_forward(tmp_path):
    _, records = fixture(tmp_path, method="eagle")
    for index, record in enumerate(records):
        for call in record["trace"]:
            if call["phase"] == "verify":
                call["input_shape"][1] = 1
                for row in call["requests"]:
                    row.update(query_tokens=1, proposed=[])
        write(tmp_path / f"cohort_{index:04d}.json", record)
    assert "No speculative proposal" in str(check_requested_batch(tmp_path)["reasons"])


def test_prefill_eos_is_not_fabricated_as_shared_decode(tmp_path):
    _, records = fixture(tmp_path, 2)
    for index, record in enumerate(records):
        for question in record["questions"]:
            for turn in question["turns"]:
                turn.update(token_ids=[10], new_tokens=1, verification_rounds=0)
        record["trace"] = [row for row in record["trace"] if row["phase"] == "prefill"]
        record["active_requests_per_decode_forward"] = {}
        write(tmp_path / f"cohort_{index:04d}.json", record)
    assert "exactly the requested distinct" in str(check_requested_batch(tmp_path)["reasons"])


def test_sam_tail_trim_can_roll_back_tokens_from_an_earlier_forward(tmp_path):
    _, records = fixture(tmp_path, method="sam")
    record = records[0]
    trim = {"before_trim_token_ids": [10, 11, 12] * 3, "trim_tail_tokens": 3}
    raw = record["questions"][0]["turns"][0]
    raw.update(token_ids=[10, 11, 12] * 2, new_tokens=6, finish_reason="upstream_sam_repetition_guard",
               repetition_trim=trim, verification_rounds=2)
    first, second = record["trace"][1:3]
    first["input_shape"][1] = 7
    first["requests"][0].update(committed=[11, 12, 10, 11, 12, 10], proposed=[11, 12, 10, 11, 12, 10],
                                query_tokens=7, accepted=6, finish_reason=None)
    second["request_ids"].insert(0, "q0")
    second["active_sequence_count"] = second["input_shape"][0] = 4
    second["requests"].insert(0, {"request_id": "q0", "batch_row": 0, "past_tokens": 8, "query_tokens": 2,
                                   "proposed": [11], "accepted": 1, "committed": [11, 12],
                                   "finish_reason": "upstream_sam_repetition_guard", "repetition_trim": trim})
    for index, row in enumerate(second["requests"]):
        row["batch_row"] = index
    histogram = record["active_requests_per_decode_forward"]
    histogram["3"] -= 1
    if histogram["3"] == 0:
        del histogram["3"]
    histogram["4"] += 1
    write(tmp_path / "cohort_0000.json", record)
    result = check_requested_batch(tmp_path)
    assert result["passed"], result


def test_inherited_guard_can_retire_between_target_forwards(tmp_path):
    _, records = fixture(tmp_path, method="pld")
    record = records[0]
    record["questions"][0]["turns"][0]["finish_reason"] = "upstream_pld_repetition_guard"
    record["trace"][1]["requests"][0]["finish_reason"] = None
    write(tmp_path / "cohort_0000.json", record)
    result = check_requested_batch(tmp_path)
    assert result["passed"], result
    assert "correctness gate remains mandatory" in result["scope"]


def test_immutable_original_and_expected_digest_bindings(tmp_path):
    plan, _ = fixture(tmp_path)
    result = check_requested_batch(tmp_path)
    original = {"identity_hash": digest(plan["identity"]), "cohort_hashes":
                {name: ref["sha256"] for name, ref in result["artifacts"].items() if name.startswith("cohort_")}}
    write(tmp_path / "original_validation.json", original)
    assert check_requested_batch(tmp_path)["passed"]
    assert not check_requested_batch(tmp_path, expected_identity_sha256="f" * 64)["passed"]
    assert not check_requested_batch(tmp_path, expected_plan_sha256="f" * 64)["passed"]
    original["cohort_hashes"]["cohort_0000.json"] = "f" * 64
    write(tmp_path / "original_validation.json", original)
    assert "byte binding" in str(check_requested_batch(tmp_path)["reasons"])


def test_cli_keeps_input_artifacts_read_only_and_reports_scope(tmp_path, capsys):
    directory = tmp_path / "smoke"
    fixture(directory)
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    output = tmp_path / "proof.json"
    assert main([str(directory), "--output", str(output)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert "correctness gate remains mandatory" in result["scope"]
    assert json.loads(output.read_text())["passed"]
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == before
    with pytest.raises(ValueError, match="outside the input"):
        main([str(directory), "--output", str(directory / "plan.json")])


def test_import_has_no_inference_dependencies():
    tool_directory = Path(__file__).parents[1] / "tools"
    code = """import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'transformers', 'run_cell', 'numerical_evidence', 'numpy'}:
        raise RuntimeError('inference/runtime import forbidden: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import check_requested_batch
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=tool_directory, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
