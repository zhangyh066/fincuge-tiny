# -*- coding: utf-8 -*-
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import harness
from export_release import main as export_main


class ReleaseTest(unittest.TestCase):
    def test_export_uses_peft_directory_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for task in ("emotion", "newscat", "entity"):
                target = root / "weights" / task
                target.mkdir(parents=True)
                (target / "adapter_config.json").write_text(json.dumps({
                    "base_model_name_or_path": "Qwen/Qwen3-0.6B",
                }), encoding="utf-8")
                (target / "adapter_model.safetensors").write_bytes(task.encode("utf-8"))
            output = root / "release.zip"
            with patch.object(sys, "argv", ["export_release.py", "--weights", str(root / "weights"),
                                            "--output", str(output)]):
                export_main()
            with zipfile.ZipFile(output) as archive:
                names = set(archive.namelist())
                self.assertIn("manifest.json", names)
                for task in ("emotion", "newscat", "entity"):
                    self.assertIn(f"{task}/adapter_config.json", names)
                    self.assertIn(f"{task}/adapter_model.safetensors", names)

    def test_emotion_default_training_output_is_a_valid_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            fallback = Path(directory) / "out" / "adapter-emotion"
            fallback.mkdir(parents=True)
            (fallback / "adapter_config.json").write_text("{}", encoding="utf-8")
            (fallback / "adapter_model.safetensors").write_bytes(b"test")
            with patch.object(harness, "HERE", directory):
                selected = harness.resolve_adapter("emotion", "not-present")
            self.assertEqual(selected, str(fallback))


if __name__ == "__main__":
    unittest.main()
