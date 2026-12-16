# -*- coding: utf-8 -*-
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from calibrate import evaluate_at_thresholds, fit_thresholds, load
from eval_entity import character_prf
from eval_protocol import cache_identity, load_evaluation_cache, normalized_input, sample_id
from eval_vote import mcnemar_exact
from prepare_eval import prepare_task
from runtime_config import emotion_token_ids, resolve_device
from train_sft import SFTDataset, default_eval_paths, main as train_main
from webui import EVENT_TYPES


class TinyTokenizer:
    eos_token = "<eos>"
    chat_template = ""

    def apply_chat_template(self, messages, **kwargs):
        return [1, 2]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3]}


def row(text, label="积极", instruction="判断以下句子的情感属性。"):
    return {"instruction": instruction, "input": text, "output": label}


class CacheProtocolTest(unittest.TestCase):
    def test_limit_and_content_change_cache_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory) / "adapter"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            samples = [row("甲"), row("乙", "消极"), row("丙", "中性")]
            small = cache_identity(samples[:2], "base", str(adapter), "test")
            full = cache_identity(samples, "base", str(adapter), "test")
            self.assertNotEqual(small, full)
            cache = Path(directory) / "cache.jsonl"
            cache.write_text(json.dumps({
                "sample_id": sample_id(samples[0]), "cache_id": small,
                "pred": "积极", "gold": "积极",
            }) + "\n", encoding="utf-8")
            self.assertEqual(load_evaluation_cache(str(cache), samples, full), {})
            restored = load_evaluation_cache(str(cache), samples[:2], small)
            self.assertIn(sample_id(samples[0]), restored)
            (adapter / "adapter_model.safetensors").write_bytes(b"changed")
            self.assertNotEqual(small, cache_identity(samples[:2], "base", str(adapter), "test"))

    def test_calibration_loader_rejects_test_or_legacy_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(json.dumps({
                "summary": {"dataset_split": "test"},
                "results": [{"sample_id": "a", "gold": "积极", "pred": "积极", "conf": 0.9}],
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load(str(path), expected_split="calibration")
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["summary"]["method"] = "entity_generic_v2:test"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load(str(path), expected_split="test", expected_method="entity_event_v2")
            legacy = Path(directory) / "legacy.jsonl"
            legacy.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load(str(legacy))


class CleanSplitTest(unittest.TestCase):
    def test_overlap_conflict_and_cross_split_leak_are_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            train = [row("共享文本"), row("仅训练", "消极")]
            evaluation = [
                row("共享文本"), row("甲"), row("乙"), row("丙", "消极"), row("丁", "消极"),
                row("冲突"), row("冲突", "消极"), row("甲"),
            ]
            for name, rows in (
                ("emotion_train.json", train), ("emotion_vb_train.json", train),
                ("emotion_eval.json", evaluation),
            ):
                Path(directory, name).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            splits, stats, _, _ = prepare_task("emotion", directory, seed=7)
            self.assertEqual(stats["train_overlap_rows_removed"], 1)
            self.assertEqual(stats["ambiguous_texts_removed"], 1)
            calibration_texts = {normalized_input(r) for r in splits["calibration"]}
            test_texts = {normalized_input(r) for r in splits["test"]}
            self.assertFalse(calibration_texts & test_texts)
            self.assertNotIn("共享文本", calibration_texts | test_texts)
            self.assertNotIn("冲突", calibration_texts | test_texts)
            self.assertEqual(stats["duplicate_rows_removed"], 1)

    def test_training_split_excludes_eval_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            train_path = Path(directory) / "train.json"
            eval_path = Path(directory) / "eval.json"
            train = [row("共享"), row("重复"), row("重复")] + [row(f"文本{i}") for i in range(8)]
            train_path.write_text(json.dumps(train, ensure_ascii=False), encoding="utf-8")
            eval_path.write_text(json.dumps([row("共享")], ensure_ascii=False), encoding="utf-8")
            kwargs = dict(num_samples=0, seq_len=32, data_path=str(train_path),
                          val_ratio=0.2, val_words=["积极"], seed=13,
                          exclude_paths=[str(eval_path)])
            first = SFTDataset(TinyTokenizer(), **kwargs)
            second = SFTDataset(TinyTokenizer(), **kwargs)
            train_texts = {normalized_input(r) for r in first.train_rows}
            val_texts = {normalized_input(r) for r in first.val_rows}
            self.assertNotIn("共享", train_texts | val_texts)
            self.assertEqual(sum(normalized_input(r) == "重复" for r in first.train_rows + first.val_rows), 1)
            self.assertFalse(train_texts & val_texts)
            self.assertEqual(first.train_rows, second.train_rows)
            self.assertEqual(first.val_rows, second.val_rows)

    def test_classification_training_requires_label_words(self):
        with patch.object(sys, "argv", ["train_sft.py", "--val_ratio", "0.1"]):
            with self.assertRaisesRegex(ValueError, "val_words"):
                train_main()
        self.assertTrue(default_eval_paths("anywhere/emotion_vb_train.json")[0].endswith("emotion_eval.json"))

    def test_sample_limit_is_not_counted_as_deduplication(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.json"
            path.write_text(json.dumps([
                row("重复"), row("重复"), row("甲"), row("乙"), row("丙"),
            ], ensure_ascii=False), encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output):
                dataset = SFTDataset(TinyTokenizer(), 4, 32, str(path))
            self.assertEqual(len(dataset), 3)
            self.assertIn("按上限取 4 条；去重 1 条；剩余 3 条", output.getvalue())


class ThresholdTest(unittest.TestCase):
    def test_selection_and_final_report_are_separate(self):
        calibration = [{"conf": 0.95, "ok": True} for _ in range(150)]
        calibration += [{"conf": 0.1, "ok": False} for _ in range(50)]
        fitted = fit_thresholds(calibration)
        self.assertEqual(fitted["high"]["threshold"], 0.11)
        self.assertEqual(fitted["low"]["threshold"], 0.11)
        config = {"hi": fitted["high"]["threshold"], "lo": fitted["low"]["threshold"]}
        test = [{"conf": 0.95, "ok": False} for _ in range(10)]
        test += [{"conf": 0.1, "ok": True} for _ in range(10)]
        report = evaluate_at_thresholds(test, config)
        self.assertEqual(report["auto_accuracy"], 0.0)
        self.assertEqual(report["low_confidence_accuracy"], 1.0)

    def test_mcnemar_uses_discordant_pairs(self):
        self.assertEqual(mcnemar_exact(5, 1), 0.21875)
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertEqual(mcnemar_exact(1, 5), 0.21875)


class MetricAndRuntimeTest(unittest.TestCase):
    def test_character_metric_is_not_strict_match_relabelled(self):
        results = [
            {"pred": "甲公司", "gold": "甲公司集团"},
            {"pred": "甲公司", "gold": "甲公司"},
        ]
        metrics = character_prf(results)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 0.75)
        self.assertAlmostEqual(metrics["f1"], 6 / 7)

    def test_emotion_token_ids_are_checked(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return {"积极": [10], "消极": [11], "中性": [12, 13]}[text]
        self.assertEqual(emotion_token_ids(Tokenizer()), (10, 11, 12, 13))
        with patch.object(Tokenizer, "encode", return_value=[1, 2]):
            with self.assertRaises(ValueError):
                emotion_token_ids(Tokenizer())

    def test_event_options_have_training_support(self):
        rows = json.loads(Path(ROOT, "data", "fincuge", "entity_train.json").read_text(encoding="utf-8"))
        counts = {event: sum(event in row["instruction"] for row in rows) for event in EVENT_TYPES}
        self.assertEqual(len(EVENT_TYPES), len(set(EVENT_TYPES)))
        self.assertTrue(all(count > 0 for count in counts.values()), counts)
        self.assertIn("重组失败", EVENT_TYPES)
        self.assertNotIn("非法吸收公众存款", EVENT_TYPES)

    def test_explicit_cpu_and_path_hygiene(self):
        self.assertEqual(resolve_device("cpu"), "cpu")
        with patch("runtime_config.torch.cuda.is_available", return_value=False), \
                patch("runtime_config.torch.backends.mps.is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), "cpu")
        for path in Path(ROOT).glob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("D:" + "/ai", text, path.name)
            self.assertNotIn("D:" + r"\\ai", text, path.name)


if __name__ == "__main__":
    unittest.main()
