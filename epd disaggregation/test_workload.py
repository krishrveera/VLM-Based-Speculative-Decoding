import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import workload


class WorkloadTest(unittest.TestCase):
    def test_frozen_selection(self):
        rows = [dict(id=f"mmspec_{idx}", image=f"mmspec_{idx}.jpg",
                     topic="image captioning", turns=["Describe this image in detail."])
                for idx in range(201, 301)]
        rows += [rows[0], dict(rows[0], id="other"), {"topic": "OCR"}]
        selected = workload.sample(rows)
        frozen = json.loads((workload.HERE / "manifest.json").read_bytes())
        records = frozen["warmup"] + frozen["measured"]
        self.assertEqual(len(frozen["warmup"]), 2)
        self.assertEqual(len(frozen["measured"]), 32)
        self.assertEqual(len(set(row["rgb_sha256"] for row in records)), 34)
        self.assertEqual([key for key, _, _ in selected], [row["id"] for row in records])
        for (_, prompt, _), row in zip(selected, records, strict=True):
            self.assertEqual(workload.digest(prompt.encode()), row["prompt_sha256"])

    def test_default_grid(self):
        self.assertEqual(workload.resize_grid(640, 480), (644, 476))
        self.assertEqual(workload.resize_grid(64, 64), (448, 448))
        self.assertEqual(workload.resize_grid(3000, 3000), (980, 980))

    def test_prepare_and_verify_short_local_split(self):
        with tempfile.TemporaryDirectory(dir=workload.HERE) as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            with (root / "mmspec.jsonl").open("w") as f:
                for i in range(4):
                    row = dict(id=f"id_{i}", image=f"{i}.png", category="image captioning",
                               turns=str([f"Prompt {i}"]))
                    print(json.dumps(row), file=f)
                    Image.new("RGB", (48, 32), (i, 0, 0)).save(root / "images" / row["image"])
            out = root / "data"
            manifest = workload.prepare(root, out)
            self.assertEqual(len(manifest["measured"]), 2)
            (root / "manifest.json").write_text(json.dumps(manifest))
            with patch.object(workload, "HERE", root):
                staged = workload.validate(out)
                self.assertEqual(staged[0]["prompt"], "Prompt " + staged[0]["id"][-1])
                staged[0]["prompt"] = "changed"
                (out / "requests.json").write_text(json.dumps(staged))
                with self.assertRaisesRegex(ValueError, "Request mismatch"):
                    workload.validate(out)
