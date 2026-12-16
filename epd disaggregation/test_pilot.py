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


class Hardware(unittest.TestCase):
    @contextlib.contextmanager
    def inventory(self, models):
        vram = {"A100-SXM4-80GB": 81920, "A100-SXM4-40GB": 40960, "L40S": 46068}
        inventory = "\n".join(
            f"{i}, GPU-{i}, NVIDIA {model}, {vram[model]} MiB, 00000000:{i}1:00.0, 580.65.06"
            for i, model in enumerate(models)
        )
        cuda = SimpleNamespace(device_count=lambda: 3, can_device_access_peer=lambda i, j: True)
        with (patch.dict("sys.modules", {"torch": SimpleNamespace(cuda=cuda)}),
              patch.object(pilot.subprocess, "check_output", return_value=inventory),
              patch.object(pilot.subprocess, "run", return_value=SimpleNamespace(
                  returncode=255, stdout="unavailable", stderr="")),
              contextlib.redirect_stdout(io.StringIO())):
            yield inventory, cuda

    def test_auto_identifies_three_matching_devices(self):
        for model, family in [("A100-SXM4-80GB", "A100-80GB"), ("L40S", "L40S")]:
            with self.subTest(model=model), self.inventory([model] * 3):
                self.assertEqual(pilot.hardware("auto")["gpu"], family)

    def test_auto_rejects_mixed_or_smaller_devices(self):
        for models in [["A100-SXM4-80GB", "A100-SXM4-80GB", "L40S"], ["A100-SXM4-40GB"] * 3]:
            with self.subTest(models=models), self.inventory(models), self.assertRaises(RuntimeError):
                pilot.hardware("auto")

    def test_topology_failure_keeps_verified_inventory(self):
        with self.inventory(["A100-SXM4-80GB"] * 3) as (inventory, cuda):
            info = pilot.hardware()
            self.assertEqual(info["topo_exit"], 255)
            self.assertEqual(info["devices"], inventory.splitlines())
            self.assertTrue(info["peer_access"][0][1])
            cuda.device_count = lambda: 2
            with self.assertRaises(RuntimeError):
                pilot.hardware()


class Checkpoints(unittest.TestCase):
    def test_split_fallback_is_before_measurement_only(self):
        for failure, expected in (("P exited (1)", ["EPD", "E+PD", "E+PD"]),
                                  ("E exited (1)", ["EPD"])):
            roles = []

            @contextlib.contextmanager
            def serve(mode, *args, topology, probe):
                roles.append(topology)
                if topology == "EPD":
                    raise RuntimeError(failure)
                (args[2] / "PD.jsonl").parent.mkdir(exist_ok=True)
                (args[2] / "PD.jsonl").touch()
                yield mode

            def warmup(url, prepared, trace, T):
                self.assertEqual(trace, "warmup")
                return dict(requests=[dict(id="q", token_ids=[1], finish_reason="stop")],
                            summary=dict(start=1, finish=2, distinct=True,
                                         failed=0, spec_verify_ct=1))

            params = dict(run_id="fixture", config_hash="fixture", topology="EPD", attempt=2,
                          assets={}, app_id="test", reserved_s=1290, cumulative_estimate_usd=7.74,
                          deadline_s=960, target="test", draft="test", smoke=True, gpu="auto")
            profile = dict(encoder_images=1, local_image_calls=0, draft_calls=1, verify_calls=1)
            with (tempfile.TemporaryDirectory() as folder,
                  patch.object(pilot, "hardware", return_value={"gpu": "L40S"}),
                  patch.object(pilot.engine, "serve", serve),
                  patch.object(pilot.traces, "run", warmup),
                  patch.object(pilot.engine, "profile", return_value=profile),
                  patch.object(pilot, "signal"), contextlib.redirect_stdout(io.StringIO())):
                state = pilot.execute(folder, params, [], lambda: None, time.monotonic())
                self.assertEqual(roles, expected)
                self.assertEqual(state["gpu"], "L40S")
                self.assertEqual(state["topology"], expected[-1])
                self.assertEqual(state["started_cells"], [])
                if len(roles) > 1:
                    self.assertEqual(state["attempts"][-1]["status"], "smoke complete")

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
            pilot.hardware.return_value = {"gpu": "A100-80GB"}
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
