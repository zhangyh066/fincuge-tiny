# -*- coding: utf-8 -*-
"""仅在去污染 calibration 集上选择阈值，并在独立 test 集上只读复评。"""
import argparse
import json
import os

from eval_protocol import file_sha256, write_json
from runtime_config import ROOT, project_path, resolve_path

CACHES = {
    "emotion": "logs/eval_emotion_calibration.json",
    "newscat": "logs/eval_newscat_calibration.json",
    "entity": "logs/eval_entity_calibration.json",
}
METHODS = {
    "emotion": "emotion_verbalizer_v2",
    "newscat": "newscat_restricted_v2",
    "entity": "entity_event_v2",
}


def load(path, expected_split=None, expected_method=None):
    path = resolve_path(path)
    if str(path).endswith(".jsonl"):
        raise ValueError(f"旧 JSONL 缓存没有数据集身份，不能用于标定: {path}")
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or "summary" not in payload:
        raise ValueError(f"缺少评估元数据，不能用于标定: {path}")
    summary = payload["summary"]
    if expected_split and summary.get("dataset_split") != expected_split:
        raise ValueError(
            f"{path} 的 split={summary.get('dataset_split')!r}，标定必须使用 calibration，复评必须使用 test"
        )
    if expected_method and not str(summary.get("method", "")).startswith(expected_method + ":"):
        raise ValueError(f"{path} 的推理方式不是 {expected_method}，不能混用结果")
    rows = []
    seen = set()
    for record in payload.get("results", []):
        if record.get("sample_id") in seen:
            continue
        if "ok" not in record:
            record["ok"] = record.get("pred") == record.get("gold")
        if record.get("gold") is not None and record.get("conf") is not None:
            rows.append(record)
            seen.add(record.get("sample_id"))
    if not rows:
        raise ValueError(f"没有有效记录: {path}")
    return rows, summary


def accuracy(rows):
    return sum(bool(row["ok"]) for row in rows) / len(rows) if rows else 0.0


def fit_thresholds(rows, min_accuracy=0.95, min_coverage=0.30,
                   max_low_accuracy=0.60, min_reject=20):
    """阈值网格在计算结果前固定；高置信档优先最大覆盖，低置信档优先最大拦截。"""
    n = len(rows)
    high_candidates = []
    for step in range(101):
        threshold = step / 100
        selected = [row for row in rows if row["conf"] >= threshold]
        if len(selected) / n < min_coverage:
            continue
        value = accuracy(selected)
        if value >= min_accuracy:
            high_candidates.append({
                "threshold": threshold, "n": len(selected),
                "coverage": len(selected) / n, "accuracy": value,
            })
    high = min(
        high_candidates,
        key=lambda item: (item["threshold"], -item["coverage"]),
    ) if high_candidates else None
    high_threshold = high["threshold"] if high else 1.01

    low_candidates = []
    for step in range(1, 101):
        threshold = step / 100
        if threshold > high_threshold:
            break
        selected = [row for row in rows if row["conf"] < threshold]
        if len(selected) < min_reject:
            continue
        value = accuracy(selected)
        if value <= max_low_accuracy:
            low_candidates.append({
                "threshold": threshold, "n": len(selected),
                "coverage": len(selected) / n, "accuracy": value,
            })
    low = max(low_candidates, key=lambda item: item["threshold"]) if low_candidates else None
    return {"high": high, "low": low}


def evaluate_at_thresholds(rows, config):
    high = config["hi"]
    low = config["lo"]
    automatic = [row for row in rows if row["conf"] >= high]
    rejected = [row for row in rows if row["conf"] < low]
    return {
        "n": len(rows),
        "accuracy": accuracy(rows),
        "auto_threshold": high,
        "low_threshold": low,
        "auto_n": len(automatic),
        "auto_coverage": len(automatic) / len(rows),
        "auto_accuracy": accuracy(automatic) if automatic else None,
        "low_confidence_reject_rate": len(rejected) / len(rows),
        "low_confidence_accuracy": accuracy(rejected) if rejected else None,
        "scope": "仅按置信度复评；线上还会应用格式校验、分布外提示和投票降级",
    }


def parse_assignments(values):
    result = {}
    for value in values or []:
        task, separator, path = value.partition("=")
        if not separator or task not in CACHES or not path:
            raise ValueError(f"记录参数应为 emotion/newscat/entity=文件路径: {value}")
        result[task] = path
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", action="append", help="task=calibration结果JSON")
    parser.add_argument("--report", action="append", help="task=test结果JSON；只报告，不参与调参")
    parser.add_argument("--config", default=project_path("calibration.json"))
    parser.add_argument("--report-output", default=project_path("logs", "decontaminated_test_report.json"))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    reports = parse_assignments(args.report)

    if args.report_only:
        with open(resolve_path(args.config), encoding="utf-8") as handle:
            config = json.load(handle)
    else:
        assignments = {**CACHES, **parse_assignments(args.records)}
        config = {
            "protocol": "decontaminated_v1",
            "fit_split": "calibration",
            "selection": {
                "auto_min_accuracy": 0.95, "auto_min_coverage": 0.30,
                "low_max_accuracy": 0.60, "low_min_samples": 20,
                "high_objective": "满足准确率约束后最大化覆盖率（0.01 网格）",
                "low_objective": "满足低置信准确率约束后最大化拒答覆盖，且不高于 θ_hi",
            },
            "tasks": {},
        }
        for task, path in assignments.items():
            rows, summary = load(path, expected_split="calibration", expected_method=METHODS[task])
            fitted = fit_thresholds(rows)
            version = summary["adapter"].get("weights_sha256", "base")[:16]
            config["tasks"][task] = {
                "hi": fitted["high"]["threshold"] if fitted["high"] else 1.01,
                "lo": fitted["low"]["threshold"] if fitted["low"] else 0.0,
                "calibrated": True,
                "adapter_version": version,
                "calibration_n": len(rows),
                "calibration_accuracy": accuracy(rows),
                "calibration_fit": fitted,
                "source_records": os.path.relpath(resolve_path(path), ROOT).replace(os.sep, "/"),
                "source_sha256": file_sha256(resolve_path(path)),
            }
            print(task, json.dumps(config["tasks"][task], ensure_ascii=False))
        write_json(args.config, config)
        print(f"校准配置: {resolve_path(args.config)}")

    if reports:
        output = {"protocol": config["protocol"], "evaluation_split": "test", "tasks": {}}
        for task, path in reports.items():
            rows, summary = load(path, expected_split="test", expected_method=METHODS[task])
            task_config = config["tasks"][task]
            version = summary["adapter"].get("weights_sha256", "base")[:16]
            if version != task_config["adapter_version"]:
                raise ValueError(f"{task} 的复评 adapter 与校准 adapter 不一致")
            output["tasks"][task] = {
                **evaluate_at_thresholds(rows, task_config),
                "weighted_f1": summary.get("weighted_f1"),
                "macro_f1": summary.get("macro_f1"),
                "loose_match": summary.get("loose_match"),
                "character_micro": summary.get("character_micro"),
                "out_of_text_rate": summary.get("out_of_text_rate"),
                "empty_prediction_rate": summary.get("empty_prediction_rate"),
                "latency_ms_avg": summary.get("avg_latency_ms"),
                "source_records": os.path.relpath(resolve_path(path), ROOT).replace(os.sep, "/"),
            }
            print(task, json.dumps(output["tasks"][task], ensure_ascii=False))
        path = write_json(args.report_output, output)
        print(f"复评报告: {path}")


if __name__ == "__main__":
    main()
