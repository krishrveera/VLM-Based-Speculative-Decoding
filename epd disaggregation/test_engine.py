"""CPU checks of placement, CLI construction, timing boundaries and hook installation."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import engine
import hooks


class Workers(unittest.TestCase):
    def test_roles(self):
        self.assertEqual(engine.mapping("EPD", "GPU-x,GPU-y,GPU-z"),
                         {"E": "GPU-x", "P": "GPU-y", "D": "GPU-z"})
        self.assertEqual(engine.mapping("E+PD", "3,4,5"), {"E": "3", "PD": "4"})
        with self.assertRaises(ValueError):
            engine.mapping("EPD", "0,0,2")
        with self.assertRaises(ValueError):
            engine.command("D", "C", "t", "d")
        for role in ("E", "P", "PD", "D"):
            a = engine.command(role, "A", "t", "d")
            b = engine.command(role, "B", "t", "d")
            self.assertEqual(b[:len(a)], a)
            self.assertIn("--disable-radix-cache", a)
            self.assertIn("127.0.0.1", a)
            self.assertEqual("EAGLE3" in b, role != "E")
            self.assertEqual("--language-only" in b, role in ("P", "PD"))
            self.assertEqual("mooncake_tcp" in b, role in ("P", "D"))
            self.assertEqual("--encoder-only" in b, role == "E")
            self.assertEqual("--enable-deterministic-inference" in b, role != "E")
            self.assertEqual("flashinfer" in b, role != "E")

    def test_encoder_probes_and_decode_backup(self):
        self.assertEqual(engine.WORKER_ENV["SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL"], "0")
        for mode in ("A", "B"):
            for role in ("P", "E", "PD", "D"):
                cmd = engine.command(role, mode, "t", "d")
                flag = "--disaggregation-decode-retraction-backup"
                self.assertEqual(flag in cmd, role == "D")
                if role == "D":
                    self.assertEqual(cmd[cmd.index(flag) + 1], "cpu_tensor")

    def test_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "workers.json").write_text(json.dumps(dict(
                mapping={"E": "0", "PD": "1"}, resolved={}, commands={})))
            rows = [dict(phase="encode", t=t, n=n, gpu_ms=gpu, ms=20)
                    for t, n, gpu in [(1, 1, 0), (2, 2, 500), (2.5, 1, 800)]]
            (folder / "E.jsonl").write_text("\n".join(map(json.dumps, rows)))
            (folder / "PD.jsonl").write_text(json.dumps(
                dict(phase="draft", t=2.1, n=3, ms=7, device=0, uuid="GPU-z")))
            result = engine.profile(folder, 2, 3)
            self.assertEqual(result["encoder_images"], 3)
            self.assertEqual(result["encoder_calls"], 2)
            self.assertEqual(result["encoder_busy_fraction"], .04)
            self.assertEqual(result["gaps_ms"], [280])
            self.assertEqual(result["draft_calls"], 1)
            self.assertEqual(result["observed_uuids"], {"PD": "GPU-z"})
            self.assertEqual(result["timings_ms"]["draft"]["3"]["median"], 7)

    def test_import_observer(self):
        with tempfile.TemporaryDirectory() as tmp:
            name = "_test_specepd_target"
            (Path(tmp) / f"{name}.py").write_text("class Worker:\n    def draft(self): return 1\n")
            with patch.dict(hooks._HOOKS, {name: [("Worker", "draft", "draft")]}), \
                 patch.object(sys, "path", [tmp, *sys.path]), \
                 patch.object(sys, "meta_path", [hooks._Observe, *sys.meta_path]):
                module = importlib.import_module(name)
                self.assertEqual(module.Worker.draft.__wrapped__(module.Worker()), 1)
                del sys.modules[name]
