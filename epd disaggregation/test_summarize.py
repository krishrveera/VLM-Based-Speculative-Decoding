"""Comparison eligibility tests using in-memory fixtures only."""

from copy import deepcopy
import unittest

import summarize


class Eligibility(unittest.TestCase):
    def setUp(self):
        cell = dict(
            requests=[dict(id="fixture")],
            summary=dict(successful=1, failed=0, distinct=True, pair_match=True, spec_verify_ct=1,
                         tokens_s=1, tokens=1, elapsed_s=1, ttft_ms=1, tpot_ms=None, e2e_ms=1,
                         cap_fraction=0, bundled=0),
            profile=dict(encoder_images=1, local_image_calls=0, draft_calls=1, verify_calls=1),
            comparison=dict(match=True, checked=1),
        )
        self.pilot = dict(run_id="fixture", warmups={k: deepcopy(cell) for k in ("A", "B")},
                          cells={k: deepcopy(cell) for k in ("A-light", "B-light")})

    def test_ratios_require_all_gates(self):
        self.assertIn("1.000×", summarize.render(self.pilot))
        for part, key, section, field, value in (
            ("warmups", "B", "comparison", "match", False),
            ("warmups", "A", "summary", "pair_match", False),
            ("cells", "B-light", "comparison", "match", False),
            ("cells", "B-light", "profile", "draft_calls", 0),
            ("cells", "B-light", "profile", "local_image_calls", 1),
            ("cells", "A-light", "summary", "failed", 1),
        ):
            pilot = deepcopy(self.pilot)
            pilot[part][key][section][field] = value
            self.assertNotIn("×", summarize.render(pilot), field)

    def test_no_evidence(self):
        result = summarize.render(dict(run_id="fixture"))
        self.assertIn("unmeasured", result)
        self.assertNotIn("×", result)
