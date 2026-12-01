"""Actual CPU tiny Qwen diagnostic events pass the separate pure replay."""
from lookahead_audit import LookaheadAudit
from lookahead_evidence import verify_lookahead_audit
from tree_engine import BatchedTreeTarget
from test_lookahead_adapter import adapter
from test_lookahead_audit import image_inputs
from test_qwen_batch import model, text_inputs


def test_actual_two_image_and_followup_turn_report_replays_without_self_asserted_success(adapter, model):
    engine = BatchedTreeTarget(model, 0, {255}, 250, adapter)
    with LookaheadAudit(adapter, engine=engine, scope="actual-tiny-Qwen") as observer:
        first = engine.generate(image_inputs(), ["a", "b"], 10, method="lookahead", diagnostic=True)
        followup = engine.generate(text_inputs([[7, 8, 9]]), ["a"], 4, method="lookahead", diagnostic=True)
    for row in first["requests"]:
        row["turn_index"] = 0
    followup["requests"][0]["turn_index"] = 1
    raw = {"questions": [
        {"question_id": "a", "expected_turns": 2, "turns": [first["requests"][0], followup["requests"][0]]},
        {"question_id": "b", "expected_turns": 1, "turns": [first["requests"][1]]}],
        "trace": [{"turn_index": 0, **event} for event in first["trace"]]
                 + [{"turn_index": 1, **event} for event in followup["trace"]]}
    result = verify_lookahead_audit(observer.report(), raw)
    assert result["passed"], result["reasons"]
    assert result["details"]["target_cache_layers"] == 2
    assert result["details"]["turns"] == 3
    assert result["details"]["observed_post_gather_checks"] > 0
