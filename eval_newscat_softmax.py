# -*- coding: utf-8 -*-
"""新闻七分类受限 Softmax 评估，与生成式结果分开保存，不覆盖旧口径。"""

import argparse
import json
import os
import time
from collections import Counter

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_multi import TASKS, parse_label
from prompt_util import build_user_text
from restricted_softmax import score_label_choices

BASE = os.environ.get("QWEN_MODEL") or (
    "D:/ai/models/Qwen3-0.6B" if os.path.isdir("D:/ai/models/Qwen3-0.6B")
    else "Qwen/Qwen3-0.6B"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="前 N 条；0 表示全量 884 条")
    parser.add_argument("--adapter", default="weights/newscat", help="空字符串表示零样本基座")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output", default="logs/eval_newscat_softmax.json")
    args = parser.parse_args()

    task = TASKS["newscat7"]
    labels = task["labels"]
    with open(task["eval"], encoding="utf-8") as f:
        samples = json.load(f)
    if args.limit > 0:
        samples = samples[:args.limit]

    device = "cpu" if args.cpu else "cuda:0"
    dtype = torch.float32 if args.cpu else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=dtype, device_map={"": device}, trust_remote_code=True
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    has_think = "enable_thinking" in (tokenizer.chat_template or "")

    results = []
    started = time.time()
    with torch.inference_mode():
        for index, sample in enumerate(samples):
            row = {"instruction": sample["instruction"], "input": sample["input"]}
            messages = [[{"role": "user", "content": build_user_text(row)}]]
            kwargs = {
                "tokenize": True,
                "add_generation_prompt": True,
                "return_tensors": "pt",
            }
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
            results.append({
                "i": index,
                "gold": gold,
                "pred": prediction,
                "conf": probabilities[prediction],
                "probs": probabilities,
                "latency_ms": latency_ms,
                "input": sample["input"],
            })
            if (index + 1) % 50 == 0 or index + 1 == len(samples):
                correct = sum(item["pred"] == item["gold"] for item in results)
                print(f"{index + 1}/{len(samples)}  准确率 {correct / len(results):.1%}")

    correct = sum(item["pred"] == item["gold"] for item in results)
    elapsed = time.time() - started
    summary = {
        "task": "newscat7",
        "method": "multi_token_restricted_softmax",
        "adapter": args.adapter or "base",
        "device": device,
        "n": len(results),
        "accuracy": correct / len(results) if results else 0,
        "avg_latency_ms": sum(item["latency_ms"] for item in results) / len(results) if results else None,
        "elapsed_seconds": elapsed,
        "note": "前 N 条 smoke 不能代表全量" if 0 < args.limit < 884 else "全量评估",
    }
    payload = {"summary": summary, "results": results}
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)

    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    print("预测分布:", Counter(item["pred"] for item in results).most_common())
    for threshold in (0.5, 0.7, 0.9, 0.95):
        subset = [item for item in results if item["conf"] >= threshold]
        if subset:
            hits = sum(item["pred"] == item["gold"] for item in subset)
            print(f"conf≥{threshold:.2f}: 覆盖 {len(subset) / len(results):.1%}, 准确率 {hits / len(subset):.1%}")
    print(f"明细已写入: {args.output}")


if __name__ == "__main__":
    main()
