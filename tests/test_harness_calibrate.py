# -*- coding: utf-8 -*-
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import harness


class RestrictedCalibrationTest(unittest.TestCase):
    def test_newscat_calibration_uses_restricted_softmax(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = root / "adapter"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"test")
            eval_path = root / "calibration.json"
            eval_path.write_text(json.dumps([{
                "instruction": "分类", "input": "央行发布政策", "output": "以上新闻类别是政策。",
                "_split": "calibration",
            }], ensure_ascii=False), encoding="utf-8")
            output = root / "result.json"
            cache = root / "cache.jsonl"

            class FakeHarness:
                dev = "cpu"
                paths = {"newscat": str(adapter)}

                def _use(self, task):
                    self.task = task

                def _newscat(self, row):
                    return "政策", 0.98, {"政策": 0.98}

                def _generate(self, row, max_new):
                    raise AssertionError("新闻标定不得走自由生成")

            with patch.object(harness, "Harness", return_value=FakeHarness()), \
                    patch.object(harness, "evaluation_cache_path", return_value=str(cache)):
                harness.calibrate("newscat", eval_path=str(eval_path), output=str(output))
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["summary"]["accuracy"], 1.0)
            self.assertEqual(payload["summary"]["n"], 1)
            self.assertTrue(payload["summary"]["method"].startswith("newscat_restricted_v2:"))
            self.assertEqual(payload["results"][0]["pred"], "政策")


if __name__ == "__main__":
    unittest.main()
