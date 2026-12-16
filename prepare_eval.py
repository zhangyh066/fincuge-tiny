# -*- coding: utf-8 -*-
"""生成与训练文本不相交的校准集/复评集，保留原始数据不变。"""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict

from eval_multi import TASKS, parse_label
from eval_protocol import file_sha256, normalized_input, sample_id, write_json
from runtime_config import project_path
from train_sft import extract_entity

TASK_FILES = {
    "emotion": ("emotion_train.json", "emotion_vb_train.json", "emotion_eval.json"),
    "newscat": ("newscat7_train.json", "newscat7_eval.json"),
    "entity": ("entity_train.json", "entity_eval.json"),
}


def gold_label(task, row):
    if task == "entity":
        return extract_entity(row.get("output", "")) or None
    key = "emotion" if task == "emotion" else "newscat7"
    return parse_label(row.get("output", ""), TASKS[key]["alias"])


def split_groups(groups, task, seed):
    strata = defaultdict(list)
    for text, rows in groups.items():
        label = gold_label(task, rows[0]) if task != "entity" else "entity"
        strata[label].append((text, rows))
    result = {"calibration": [], "test": []}
    for label in sorted(strata, key=str):
        ordered = sorted(
            strata[label],
            key=lambda item: hashlib.sha256(
                f"{seed}\0{task}\0{label}\0{item[0]}".encode("utf-8")
            ).hexdigest(),
        )
        for index, (text, rows) in enumerate(ordered):
            split = "calibration" if index % 2 == 0 else "test"
            for row in rows:
                result[split].append({**row, "_split": split})
    return result


def prepare_task(task, source_dir, seed):
    names = TASK_FILES[task]
    train_paths = [os.path.join(source_dir, name) for name in names[:-1]]
    eval_path = os.path.join(source_dir, names[-1])
    with open(eval_path, encoding="utf-8") as handle:
        evaluation = json.load(handle)
    train_texts = set()
    for path in train_paths:
        with open(path, encoding="utf-8") as handle:
            train_texts.update(normalized_input(row) for row in json.load(handle))

    stats = {
        "evaluation_rows": len(evaluation),
        "train_overlap_rows_removed": 0,
        "ambiguous_texts_removed": 0,
        "invalid_gold_rows_removed": 0,
        "duplicate_rows_removed": 0,
    }
    groups = defaultdict(list)
    for source_index, row in enumerate(evaluation):
        if normalized_input(row) in train_texts:
            stats["train_overlap_rows_removed"] += 1
            continue
        groups[normalized_input(row)].append({**row, "_source_index": source_index})

    clean_groups = {}
    for text, rows in groups.items():
        unique = {}
        invalid = False
        for row in rows:
            if not gold_label(task, row):
                stats["invalid_gold_rows_removed"] += 1
                invalid = True
                continue
            key = (str(row.get("instruction", "")).strip(), str(row.get("output", "")).strip())
            if key in unique:
                stats["duplicate_rows_removed"] += 1
            else:
                unique[key] = row
        rows = list(unique.values())
        if not rows or invalid:
            continue
        if task != "entity" and len({gold_label(task, row) for row in rows}) > 1:
            stats["ambiguous_texts_removed"] += 1
            continue
        by_instruction = defaultdict(set)
        for row in rows:
            by_instruction[str(row.get("instruction", "")).strip()].add(gold_label(task, row))
        if task == "entity" and any(len(labels) > 1 for labels in by_instruction.values()):
            stats["ambiguous_texts_removed"] += 1
            continue
        for row in rows:
            row["_sample_id"] = sample_id(row)
        clean_groups[text] = rows

    splits = split_groups(clean_groups, task, seed)
    stats.update({
        "clean_unique_texts": len(clean_groups),
        "clean_rows": sum(len(rows) for rows in clean_groups.values()),
        "calibration_rows": len(splits["calibration"]),
        "test_rows": len(splits["test"]),
    })
    if task != "entity":
        stats["calibration_labels"] = dict(Counter(gold_label(task, row) for row in splits["calibration"]))
        stats["test_labels"] = dict(Counter(gold_label(task, row) for row in splits["test"]))
    return splits, stats, train_paths, eval_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", default=project_path("data", "fincuge"))
    parser.add_argument("--output-dir", default=project_path("data", "fincuge", "decontaminated"))
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()

    manifest = {
        "protocol": "decontaminated_v1",
        "seed": args.seed,
        "normalization": "str(input).strip()",
        "calibration_use": "只用于阈值选择；不得作为最终独立结果",
        "test_use": "去污染复评；历史上参与过模型选择，不等同全新外部盲测",
        "tasks": {},
    }
    for task in TASK_FILES:
        splits, stats, train_paths, eval_path = prepare_task(task, args.source_dir, args.seed)
        for split, rows in splits.items():
            write_json(os.path.join(args.output_dir, f"{task}_{split}.json"), rows)
        manifest["tasks"][task] = {
            **stats,
            "sources": [os.path.relpath(path, project_path()).replace(os.sep, "/") for path in [*train_paths, eval_path]],
            "source_sha256": {os.path.basename(path): file_sha256(path) for path in [*train_paths, eval_path]},
        }
        print(task, json.dumps(stats, ensure_ascii=False))
    path = write_json(os.path.join(args.output_dir, "manifest.json"), manifest)
    print(f"评估清单: {path}")


if __name__ == "__main__":
    main()
