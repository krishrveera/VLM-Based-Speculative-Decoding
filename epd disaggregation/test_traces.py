"""CPU-only protocol and accounting tests. No model runs or reported samples."""

import asyncio
import json
import unittest
from unittest.mock import patch

import traces


def event(ids, reason=None):
    obj = dict(output_ids=ids, text="caption" if ids else "",
               meta_info=dict(completion_tokens=len(ids), finish_reason=reason))
    return b"data: " + json.dumps(obj).encode()


class Response:
    status = 200

    def __init__(self, *lines):
        async def stream():
            for line in lines:
                yield line

        self.content = stream()

    def post(self, *args, **kwargs):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass


def request(*lines):
    async def call():
        with patch("traces.time") as clock:
            clock.perf_counter.side_effect = range(1, 20)
            return await traces._request(Response(*lines), "/generate", ("q", b""))

    return asyncio.run(call())


class Traces(unittest.TestCase):
    def test_logits_check_excludes_rejected_prefix(self):
        a = dict(id="test", token_ids=[1, 2, 3], prompt_tokens=20, start=1, finish=5)
        b = dict(a, token_ids=[1, 2, 5])
        event = dict(t=2, inputs=[2], positions=[21], mrope=[[4], [4], [4]],
                     top2=[[3, 5]], values=[[1.25, 1.0]], argmax=[3])
        reject = dict(event, inputs=[8])
        valid = dict(event, inputs=[1, 2], positions=[20, 21], mrope=[[3, 4]] * 3,
                     top2=[[2, 3], [5, 3]], values=[[2, 1], [1.1, 1.0]], argmax=[2, 5])
        info, = traces.target_check([a], [b], [event], [reject, valid])
        self.assertEqual(info["argmax_emitted"], [True, True])
        self.assertFalse(info["same_target_argmax"])
        self.assertTrue(info["equal_mrope"] and info["same_top_two"])
        self.assertNotIn("inputs", info)
        missing, = traces.target_check([a], [b], [event], [reject])
        self.assertNotIn("same_target_argmax", missing)

    def test_public_checkpoint_redacts_nested_token_values(self):
        diff = dict(index=3, lengths=[4, 4], token_ids=[42, 43])
        state = {"warmups": {"A": {"summary": {"pair_divergence": diff}}},
                 "cells": {"B": {"comparison": {"first_divergence": diff}}},
                 "requests": [dict(text="private", token_ids=[23], tokens=1)]}
        public = traces.public_checkpoint(state)
        self.assertNotIn("token_ids", json.dumps(public))
        self.assertNotIn("private", json.dumps(public))
        self.assertEqual(public["warmups"]["A"]["summary"]["pair_divergence"]["index"], 3)
        self.assertEqual(public["cells"]["B"]["comparison"]["first_divergence"]["lengths"], [4, 4])
        self.assertEqual(diff["token_ids"], [42, 43])

    def test_token_clock_stops_before_stream_close(self):
        row = request(event([]), event([1]), event([1, 2, 3]),
                      event([1, 2, 3], {"type": "stop"}), b"data: [DONE]")
        self.assertNotIn("error", row)
        self.assertEqual(row["tokens"], 3)
        self.assertTrue(row["bundled"])
        self.assertEqual(row["ttft_ms"], 2000)
        self.assertEqual(row["tpot_ms"], 500)
        self.assertEqual(row["e2e_ms"], 5000)
        single = request(event([1], {"type": "length"}), b"data: [DONE]")
        self.assertIsNone(single["tpot_ms"])

    def test_failure_partial_and_no_false_success(self):
        for row in (
            request(event([1])),
            request(event([1]), event([2], {"type": "stop"}), b"data: [DONE]"),
            request(event([1], {"type": "abort"}), b"data: [DONE]"),
        ):
            self.assertIn("error", row)
            stats = traces.summarize([row], "light")
            self.assertEqual(stats["failed"], 1)
            self.assertEqual(stats["partial_tokens"], 1)
            self.assertIsNone(stats["ttft_ms"])
            self.assertFalse(traces.compare({"requests": [row]}, {"requests": [row]})["match"])

    def test_burst_gaps_and_overlap(self):
        row = request(event([1]), event([1, 2], {"type": "stop"}), b"data: [DONE]")
        rows = [dict(row, start=start, first=start+1, last=start+4, finish=start+5, wave=i,
                     scheduled_s=start, spec_verify_ct=1) for i, start in enumerate((0, 2, 10), 1)]
        summary = traces.summarize(rows, "burst")
        self.assertEqual(summary["tokens_s"], 6 / 15)
        self.assertEqual(summary["spec_verify_ct"], 3)
        self.assertEqual(summary["overlap"], 1)
        self.assertEqual(summary["waves"][1]["max_ttft_ms"], 1000)

    def test_paired_ids_length_finish_and_private_payloads(self):
        row = request(event([1, 2], {"type": "stop"}), b"data: [DONE]")
        base = {"requests": [row]}
        for changes, index in ((dict(token_ids=[1]), 1), (dict(token_ids=[3, 2]), 0),
                               (dict(finish_reason={"type": "length"}), None)):
            check = traces.compare(base, {"requests": [dict(row, **changes)]})
            self.assertFalse(check["match"])
            self.assertEqual(check["first_divergence"]["index"], index)
        self.assertFalse(traces.compare(base, {"requests": [dict(row, id="other")]})["paired"])
        self.assertTrue(traces.compare(base, base)["match"])
        public = traces.compact(base)["requests"][0]
        self.assertNotIn("token_ids", public)
        self.assertNotIn("text", public)
        self.assertIn("text", row)
        pair = [row, dict(row, id="b", text="different")]
        warm = traces.summarize(pair + pair, "warmup")
        self.assertTrue(warm["distinct"] and warm["pair_match"])

    def test_arrivals(self):
        active = peak = 0

        async def observe(http, url, item, wave=None, scheduled=None):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            active -= 1
            return (item, wave, scheduled)

        def drive(trace, T=None):
            nonlocal peak
            peak = 0
            with patch("traces._request", observe):
                return asyncio.run(traces._drive(None, "", list(range(34)), trace, T))

        self.assertEqual([r[0] for r in drive("warmup")], [0, 1, 0, 1])
        self.assertEqual(peak, 2)
        for trace, count, limit in (("light", 8, 1), ("busy", 32, 8)):
            self.assertEqual([r[0] for r in drive(trace)], list(range(2, 2 + count)))
            self.assertEqual(peak, limit)
        burst = drive("burst", 0.02)
        self.assertEqual([r[0] for r in burst], list(range(2, 18)))
        self.assertEqual([r[1] for r in burst], [1]*4 + [2]*8 + [3]*4)
        self.assertEqual([r[2] for r in burst], [0]*4 + [.005]*8 + [0.65*.02]*4)
        with self.assertRaises(ValueError):
            drive("burst")


if __name__ == "__main__":
    unittest.main()
