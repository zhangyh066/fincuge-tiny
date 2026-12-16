# -*- coding: utf-8 -*-
"""在冻结阈值的去污染 test 集上复评实体投票；不为投票结果启用 auto。"""
import argparse
import json
import os
import sys
import time
from math import comb

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calibrate import load
from eval_protocol import (cache_identity, evaluation_cache_path, load_evaluation_cache,
                           load_rows, sample_id, write_json)
from harness import (BASE, PROMPT_VERSION, VOTE_IF_BELOW, VOTE_K, VOTE_TEMP,
                     VOTE_TOP_P, Harness)
from train_sft import entity_match


def mcnemar_exact(rescued, broken):
    discordant = rescued + broken
    if not discordant:
        return 1.0
    tail = sum(comb(discordant, k) for k in range(min(rescued, broken) + 1)) / 2**discordant
    return min(1.0, 2 * tail)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-file", default=os.path.join("data", "fincuge", "decontaminated", "entity_test.json"))
    parser.add_argument("--records", default=os.path.join("logs", "eval_entity_test.json"))
    parser.add_argument("--output", default=os.path.join("logs", "eval_entity_vote_test.json"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", type=int, default=1)
    args = parser.parse_args()

    records, baseline_summary = load(args.records, expected_split="test", expected_method="entity_event_v2")
    if args.limit > 0:
        records = records[:args.limit]
    source_rows = load_rows(args.eval_file)
    by_id = {sample_id(row): row for row in source_rows}
    rows = [by_id[record["sample_id"]] for record in records]
    h = Harness(device=args.device)
    if baseline_summary["adapter"].get("weights_sha256", "")[:16] != h.versions["entity"]:
        raise ValueError("贪婪结果的 adapter 与当前实体 adapter 不一致")
    method = (f"entity_vote_v1:{PROMPT_VERSION}:{h.dev}:threshold={VOTE_IF_BELOW}"
              f":k={VOTE_K}:temperature={VOTE_TEMP}:top_p={VOTE_TOP_P}:max_new=24")
    cache_id = cache_identity(rows, BASE, h.paths["entity"], method)
    cache_path = evaluation_cache_path("eval_vote_v1", h.paths["entity"], cache_id)
    cached = load_evaluation_cache(cache_path, rows, cache_id) if args.resume else {}
    h._use("entity")
    results = []
    started = time.time()
    with open(cache_path, "a", encoding="utf-8") as cache_file:
        for index, (row, baseline) in enumerate(zip(rows, records)):
            greedy = baseline["pred"]
            greedy_ok = entity_match(greedy, baseline["gold"])[0]
            if baseline["conf"] >= VOTE_IF_BELOW:
                results.append({
                    "sample_id": sample_id(row), "triggered": False, "greedy": greedy,
                    "selected": greedy, "greedy_ok": greedy_ok, "selected_ok": greedy_ok,
                })
                continue
            saved = cached.get(sample_id(row))
            if saved is None:
                vote, agreement, raw, detail = h._generate_vote(row, 24)
                saved = {
                    "sample_id": sample_id(row), "cache_id": cache_id, "triggered": True,
                    "greedy": greedy, "vote": vote, "selected": vote or greedy,
                    "agreement": agreement, "winning_raw": raw, "votes": detail["votes"],
                }
                cache_file.write(json.dumps(saved, ensure_ascii=False) + "\n")
                cache_file.flush()
            selected = saved["selected"] or greedy
            results.append({
                "sample_id": sample_id(row), "triggered": True, "greedy": greedy,
                "selected": selected, "greedy_ok": greedy_ok,
                "selected_ok": entity_match(selected, baseline["gold"])[0],
                "vote": saved["vote"], "agreement": saved["agreement"], "votes": saved["votes"],
            })
            if (index + 1) % 20 == 0:
                print(f"  {index + 1}/{len(rows)}  {time.time() - started:.0f}s")

    n = len(results)
    rescued = sum(not r["greedy_ok"] and r["selected_ok"] for r in results)
    broken = sum(r["greedy_ok"] and not r["selected_ok"] for r in results)
    triggered = sum(r["triggered"] for r in results)
    greedy_accuracy = sum(r["greedy_ok"] for r in results) / n
    vote_accuracy = sum(r["selected_ok"] for r in results) / n
    summary = {
        "task": "entity", "dataset_split": "test", "n": n,
        "greedy_accuracy": greedy_accuracy, "conditional_vote_accuracy": vote_accuracy,
        "delta": vote_accuracy - greedy_accuracy, "vote_threshold_fixed_before_test": VOTE_IF_BELOW,
        "triggered": triggered, "trigger_rate": triggered / n,
        "rescued": rescued, "broken": broken, "mcnemar_exact_two_sided_p": mcnemar_exact(rescued, broken),
        "additional_generations": triggered * VOTE_K,
        "total_generations_including_cached_greedy": n + triggered * VOTE_K,
        "cache_id": cache_id,
        "note": "独立对照显示负收益，线上默认关闭；本脚本显式调用采样，投票最高只给 hint",
    }
    if args.limit > 0:
        summary["note"] = "前 N 条 smoke，不代表完整复评集；" + summary["note"]
    path = write_json(args.output, {"summary": summary, "results": results})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"结果: {path}")


if __name__ == "__main__":
    main()
