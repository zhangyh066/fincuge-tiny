# -*- coding: utf-8 -*-
"""新闻七分类受限 Softmax 评估，与生成式对照实验分开保存。"""
import argparse
import json
import os
import sys
import time
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_multi import TASKS, parse_label
from eval_protocol import (adapter_identity, cache_identity, evaluation_cache_path,
                           evaluation_file, load_evaluation_cache, load_rows,
                           model_identity, restore_results, sample_id, write_json)
from prompt_util import PROMPT_VERSION, build_user_text
from restricted_softmax import score_label_choices
from runtime_config import DEFAULT_MODEL, model_dtype, resolve_device, resolve_path

BASE = DEFAULT_MODEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="前 N 条 smoke；0 表示全量")
    parser.add_argument("--adapter", default="weights/newscat", help="空字符串表示零样本基座")
    parser.add_argument("--eval-file", default=evaluation_file("newscat", "test"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--resume", type=int, default=1)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    task = TASKS["newscat7"]
    labels = task["labels"]
    adapter = resolve_path(args.adapter) if args.adapter else ""
    eval_path = resolve_path(args.eval_file)
    samples = load_rows(eval_path)
    if args.limit > 0:
        samples = samples[:args.limit]
    if not samples:
        raise ValueError("评估集为空")
    device = "cpu" if args.cpu else resolve_device(args.device)
    dtype = model_dtype(device)
    method = f"newscat_restricted_v2:{PROMPT_VERSION}:{device}:{dtype}"
    cache_id = cache_identity(samples, BASE, adapter, method)
    cache_path = evaluation_cache_path("eval_newscat_v2", adapter, cache_id)
    cached = load_evaluation_cache(cache_path, samples, cache_id) if args.resume else {}
    results = restore_results(samples, cached)
    if cached:
        print(f"[续跑] 已验证 {len(cached)}/{len(samples)} 条内容匹配的结果")

    tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=dtype, device_map={"": device}, trust_remote_code=True
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    has_think = "enable_thinking" in (tokenizer.chat_template or "")
    started = time.time()
    print(f"评估 {len(samples)} 条；设备 {device}")

    with open(cache_path, "a", encoding="utf-8") as cache_file, torch.inference_mode():
        for index, sample in enumerate(samples):
            if results[index] is not None:
                continue
            messages = [[{"role": "user", "content": build_user_text(sample)}]]
            kwargs = {"tokenize": True, "add_generation_prompt": True, "return_tensors": "pt"}
            if has_think:
                kwargs["enable_thinking"] = False
            encoded = tokenizer.apply_chat_template(messages, **kwargs)
            input_ids = encoded["input_ids"].to(device)
            before = time.time()
            probabilities = score_label_choices(
                model, tokenizer, input_ids[0], labels, prefix="以上新闻类别是"
            )
            latency_ms = round((time.time() - before) * 1000)
            prediction = max(probabilities, key=probabilities.get)
            gold = parse_label(sample["output"], task["alias"])
            record = {
                "i": index, "sample_id": sample_id(sample), "cache_id": cache_id,
                "gold": gold, "pred": prediction, "ok": prediction == gold,
                "conf": probabilities[prediction], "probs": probabilities,
                "latency_ms": latency_ms, "input": sample["input"],
            }
            results[index] = record
            cache_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            cache_file.flush()
            done = sum(item is not None for item in results)
            if done % 50 == 0 or done == len(samples):
                hits = sum(item["pred"] == item["gold"] for item in results if item)
                print(f"  {done}/{len(samples)}  准确率 {hits / done:.1%}  {time.time() - started:.0f}s")

    if any(record is None for record in results):
        print(f"仅完成 {sum(r is not None for r in results)}/{len(samples)} 条；重跑同一命令继续")
        return
    n = len(results)
    split = samples[0].get("_split", "custom") if len({r.get("_split") for r in samples}) == 1 else "custom"
    summary = {
        "task": "newscat", "method": method, "n": n,
        "accuracy": sum(item["pred"] == item["gold"] for item in results) / n,
        "avg_latency_ms": sum(item["latency_ms"] for item in results) / n,
        "dataset_split": split, "eval_file": eval_path, "cache_id": cache_id,
        "model": model_identity(BASE), "adapter": adapter_identity(adapter),
        "device": device, "elapsed_seconds": time.time() - started,
        "note": "前 N 条 smoke，不代表完整复评集" if args.limit > 0 else "所选文件全量评估",
    }
    output = args.output or os.path.join("logs", f"eval_newscat_{split}_{cache_id[:16]}.json")
    path = write_json(output, {"summary": summary, "results": results})
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"预测分布: {Counter(item['pred'] for item in results).most_common()}")
    print(f"结果: {path}")


if __name__ == "__main__":
    main()
