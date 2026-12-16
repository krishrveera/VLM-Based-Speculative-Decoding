"""Exercise checkpoint and resume with in-memory fixtures and no model calls."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pilot


class Checkpoints(unittest.TestCase):
    def test_topology_failure_keeps_verified_inventory(self):
        inventory = "\n".join(f"{i}, GPU-{i}, NVIDIA A100-SXM4-80GB" for i in range(3))
        cuda = SimpleNamespace(device_count=lambda: 3, can_device_access_peer=lambda i, j: True)
        with (patch.dict("sys.modules", {"torch": SimpleNamespace(cuda=cuda)}),
              patch.object(pilot.subprocess, "check_output", return_value=inventory),
              patch.object(pilot.subprocess, "run", return_value=SimpleNamespace(
                  returncode=255, stdout="unavailable", stderr="")),
              contextlib.redirect_stdout(io.StringIO())):
            info = pilot.hardware()
            self.assertEqual(info["topo_exit"], 255)
            self.assertEqual(info["devices"], inventory.splitlines())
            self.assertTrue(info["peer_access"][0][1])
            cuda.device_count = lambda: 2
            with self.assertRaises(RuntimeError):
                pilot.hardware()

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
