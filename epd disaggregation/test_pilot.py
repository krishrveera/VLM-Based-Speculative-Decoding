"""Exercise checkpoint and resume with in-memory fixtures and no model calls."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import pilot


class Checkpoints(unittest.TestCase):
    def test_resume_never_repeats_completed_trace(self):
        calls = []
        commits = []

        def fake_request(url, prepared, trace, T):
            calls.append((url, trace, T))
            return dict(requests=[dict(id="test", text="private", token_ids=[42],
                                       finish_reason={"type": "stop"})],
                        summary=dict(start=1, finish=2, distinct=True, e2e_ms=1100,
                                     failed=0, spec_verify_ct=1))

        @contextlib.contextmanager
        def serve(mode, *args, **kwargs):
            if mode == "B" and params["attempt"] == 1:
                raise RuntimeError("test: B startup failed")
            yield mode

        params = dict(run_id="fixture", config_hash="unchanged", topology="EPD", attempt=1,
                      assets={}, app_id="test", reserved_s=1000, cumulative_estimate_usd=0,
                      deadline_s=900, target="test", draft="test", smoke=False)
        profile = dict(encoder_images=1, local_image_calls=0, draft_calls=1, verify_calls=1,
                       features=[])
        with (tempfile.TemporaryDirectory() as folder, patch.object(pilot, "hardware"),
              patch.object(pilot.engine, "serve", serve), patch.object(pilot.traces, "run", fake_request),
              patch.object(pilot.engine, "profile", return_value=profile),
              patch.object(pilot, "transfer_probe", return_value={}),
              patch.object(pilot, "signal"), contextlib.redirect_stdout(io.StringIO())):
            pilot.hardware.return_value = {}
            root = Path(folder)

            def commit():
                commits.append(json.loads((root / "pilot.json").read_text()))

            first = pilot.execute(root, params, [], commit, time.monotonic())
            self.assertEqual(first["attempts"][0]["status"], "failed")
            self.assertEqual(len(first["completed"]), 3)
            self.assertTrue((root / "attempt-1/failure.log").exists())
            params["attempt"] = 2
            state = pilot.execute(root, params, [], commit, time.monotonic())
            self.assertEqual(state["attempts"][-1]["status"], "complete")
            self.assertEqual(len(state["completed"]), 6)
            self.assertEqual(len(calls), 8)
            self.assertEqual([t for _, trace, t in calls if trace == "burst"], [1.1, 1.1])
            self.assertTrue(state["cells"]["B-light"]["comparison"]["match"])
            self.assertNotIn("private", json.dumps(commits))
            self.assertIn("private", (root / "attempt-1/A-light.json").read_text())
            self.assertEqual({len(c["completed"]) for c in commits}, set(range(7)))
