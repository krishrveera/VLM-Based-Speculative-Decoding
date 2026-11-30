from types import SimpleNamespace

import torch

from run_cell import compare_outputs, messages, run_cohort, smoke_samples


def test_smoke_uses_requested_number_and_includes_multiturn():
    samples = [{"id": str(i), "turns": ["x" * (i + 1)] * (2 if i == 5 else 1),
                "image": SimpleNamespace(width=i + 1, height=1)} for i in range(100)]
    chosen = smoke_samples(samples, 64)
    assert len(chosen) == len({s["id"] for s in chosen}) == 64
    assert any(len(s["turns"]) > 1 for s in chosen)
    assert {"0", "99"}.issubset({s["id"] for s in chosen})


def test_messages_keep_image_once_and_histories_separate():
    a = messages({"turns": ["a1", "a2"]}, ["answer a"], 1)
    b = messages({"turns": ["b1", "b2"]}, ["answer b"], 1)
    assert a[2]["content"][0]["text"] == "answer a"
    assert b[2]["content"][0]["text"] == "answer b"
    assert sum(c["type"] == "image" for msg in a for c in msg["content"]) == 1


def test_multiturn_cohort_retires_short_conversation():
    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        def __init__(self):
            self.calls = []
            self.tokenizer = SimpleNamespace(decode=lambda ids, **kw: str(ids[0]), special_tokens_map={})

        def apply_chat_template(self, msgs, **kwargs):
            return msgs

        def __call__(self, images, text, **kwargs):
            self.calls.append(text)
            return Inputs(input_ids=torch.tensor([[i + 10] for i in range(len(text))]))

    class Engine:
        model = torch.nn.Linear(1, 1)

        def synchronize(self):
            pass

        def generate(self, inputs, ids, limit, **kwargs):
            return {"active_requests_per_decode_forward": {len(ids): 1}, "trace": [],
                    "requests": [{"request_id": q, "token_ids": [10 + i], "new_tokens": 1,
                                  "finish_reason": "length", "accepted_draft_tokens": None,
                                  "verification_rounds": None, "ttft_generate_s": 0.1,
                                  "latency_generate_s": 0.2, "tpot_s": None} for i, q in enumerate(ids)]}

    processor = Processor()
    result = run_cohort(Engine(), processor, [
        {"id": "a", "turns": ["a1", "a2"], "image": None},
        {"id": "b", "turns": ["b1"], "image": None}], {"max_new_tokens": 1}, "greedy")
    assert [len(c) for c in processor.calls] == [2, 1]
    assert processor.calls[1][0][2]["content"][0]["text"] == "10"
    assert [len(q["turns"]) for q in result["questions"]] == [2, 1]
    assert result["active_requests_per_decode_forward"] == {2: 1, 1: 1}
    assert compare_outputs([result], [result]) == []
