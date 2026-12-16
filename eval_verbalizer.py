# -*- coding: utf-8 -*-
"""情绪三分类的完整标签 Verbalizer 评估。

积极、消极各一个 token；中性用 P(中) × P(性|中)，三类内部归一化。
缓存同时绑定样本内容、模型、adapter、提示词版本与选择范围，禁止按下标混用。
"""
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

from eval_protocol import (adapter_identity, cache_identity, evaluation_cache_path,
                           evaluation_file, load_evaluation_cache, load_rows,
                           model_identity, restore_results, sample_id, write_json)
from prompt_util import PROMPT_VERSION, build_user_text
from runtime_config import DEFAULT_MODEL, emotion_token_ids, model_dtype, resolve_device, resolve_path

BASE = DEFAULT_MODEL
ADAPTER = "weights/emotion"
EVAL_JSON = evaluation_file("emotion", "test")
SYN_GOLD = {
    "积极": ["积极", "正面", "乐观", "正向"],
    "消极": ["消极", "负面", "悲观", "负向"],
    "中性": ["中性", "中立", "无明显", "无情绪"],
}


def gold_label(text):
    text = str(text)
    for label, words in SYN_GOLD.items():
        if any(word in text for word in words):
            return label
    return None


def select_samples(samples, limit):
    if limit <= 0 or limit >= len(samples):
        return samples
    by_label = {}
    for sample in samples:
        by_label.setdefault(sample["gold"], []).append(sample)
    per_label = max(1, limit // len(by_label))
    selected = []
    for label in sorted(by_label):
        selected.extend(by_label[label][:per_label])
    return selected[:limit]


def label_metrics(results):
    metrics = {}
    for label in ("积极", "消极", "中性"):
        tp = sum(r["gold"] == label and r["pred"] == label for r in results)
        fp = sum(r["gold"] != label and r["pred"] == label for r in results)
        fn = sum(r["gold"] == label and r["pred"] != label for r in results)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "support": sum(r["gold"] == label for r in results),
        }
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="分层 smoke 条数；0 表示所选文件全量")
    parser.add_argument("--adapter", default=ADAPTER, help="空字符串表示零样本基座")
    parser.add_argument("--eval-file", default=EVAL_JSON)
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda:0 / mps")
    parser.add_argument("--cpu", action="store_true", help="等价于 --device cpu")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--resume", type=int, default=1)
    parser.add_argument("--output", default="", help="默认按缓存身份写入 logs/，不会覆盖其他数据集结果")
    args = parser.parse_args()

    adapter = resolve_path(args.adapter) if args.adapter else ""
    eval_path = resolve_path(args.eval_file)
    samples = []
    for row in load_rows(eval_path):
        gold = gold_label(row.get("output", ""))
        if gold:
            samples.append({**row, "gold": gold})
    available = len(samples)
    samples = select_samples(samples, args.limit)
    if not samples:
        raise ValueError("评估集没有可识别标签的样本")
    device = "cpu" if args.cpu else resolve_device(args.device)
    dtype = model_dtype(device)
    method = f"emotion_verbalizer_v2:{PROMPT_VERSION}:{device}:{dtype}"
    cache_id = cache_identity(samples, BASE, adapter, method)
    cache_path = evaluation_cache_path("eval_vb_v2", adapter, cache_id)
    cached = load_evaluation_cache(cache_path, samples, cache_id) if args.resume else {}
    results = restore_results(samples, cached)
    if cached:
        print(f"[续跑] 已验证 {len(cached)}/{len(samples)} 条内容匹配的结果")

    print(f"评估 {len(samples)} 条；设备 {device}；{Counter(s['gold'] for s in samples).most_common()}")
    started = time.time()
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    tok_pos, tok_neg, tok_zhong, tok_xing = emotion_token_ids(tok)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=dtype, device_map={"": device}, trust_remote_code=True
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    has_think = "enable_thinking" in (tok.chat_template or "")
    batch_size = max(1, args.batch)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "a", encoding="utf-8") as cache_file, torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            indexes = [
                index for index in range(start, min(start + batch_size, len(samples)))
                if results[index] is None
            ]
            if not indexes:
                continue
            chunk = [samples[index] for index in indexes]
            conversations = [
                [{"role": "user", "content": build_user_text(sample)}] for sample in chunk
            ]
            kwargs = {
                "tokenize": True, "add_generation_prompt": True,
                "return_dict": True, "return_tensors": "pt", "padding": True,
            }
            if has_think:
                kwargs["enable_thinking"] = False
            encoded = tok.apply_chat_template(conversations, **kwargs)
            ids = encoded["input_ids"].to(device)
            mask = encoded["attention_mask"].to(device)
            extra = torch.full((ids.size(0), 1), tok_zhong, device=device, dtype=ids.dtype)
            ids = torch.cat([ids, extra], dim=1)
            mask = torch.cat([mask, torch.ones((mask.size(0), 1), device=device, dtype=mask.dtype)], dim=1)
            output = model(input_ids=ids, attention_mask=mask)
            p_first = torch.softmax(output.logits[:, -2, :].float(), dim=-1)
            p_second = torch.softmax(output.logits[:, -1, :].float(), dim=-1)
            p_pos = p_first[:, tok_pos]
            p_neg = p_first[:, tok_neg]
            p_neu = p_first[:, tok_zhong] * p_second[:, tok_xing]
            total = p_pos + p_neg + p_neu

            for column, (index, sample) in enumerate(zip(indexes, chunk)):
                a, b, c = p_pos[column].item(), p_neg[column].item(), p_neu[column].item()
                denominator = total[column].item()
                probs = (
                    {"积极": a / denominator, "消极": b / denominator, "中性": c / denominator}
                    if denominator > 0 else {"积极": 1 / 3, "消极": 1 / 3, "中性": 1 / 3}
                )
                prediction = max(probs, key=probs.get)
                record = {
                    "i": index, "sample_id": sample_id(sample), "cache_id": cache_id,
                    "gold": sample["gold"], "pred": prediction, "conf": probs[prediction],
                    "probs": probs, "raw3": (a, b, c), "input": sample["input"],
                }
                results[index] = record
                cache_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            cache_file.flush()
            os.fsync(cache_file.fileno())
            done = sum(record is not None for record in results)
            if done % 50 < len(chunk) or done == len(samples):
                hits = sum(r["pred"] == r["gold"] for r in results if r)
                print(f"  {done}/{len(samples)}  准确率 {hits / done:.1%}  {time.time() - started:.0f}s")

    if any(record is None for record in results):
        print(f"仅完成 {sum(r is not None for r in results)}/{len(samples)} 条；重跑同一命令继续")
        return
    n = len(results)
    metrics = label_metrics(results)
    accuracy = sum(r["pred"] == r["gold"] for r in results) / n
    split = samples[0].get("_split", "custom") if len({r.get("_split") for r in samples}) == 1 else "custom"
    summary = {
        "task": "emotion", "method": method, "n": n, "accuracy": accuracy,
        "weighted_f1": sum(m["f1"] * m["support"] for m in metrics.values()) / n,
        "macro_f1": sum(m["f1"] for m in metrics.values()) / len(metrics),
        "label_metrics": metrics, "dataset_split": split, "eval_file": eval_path,
        "cache_id": cache_id, "model": model_identity(BASE), "adapter": adapter_identity(adapter),
        "device": device, "elapsed_seconds": time.time() - started,
        "note": "分层 smoke，不代表完整复评集" if 0 < args.limit < available else "所选文件全量评估",
    }
    output = args.output or os.path.join("logs", f"eval_emotion_{split}_{cache_id[:16]}.json")
    path = write_json(output, {"summary": summary, "results": results})
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    for label, values in metrics.items():
        print(f"{label}: P={values['precision']:.3f} R={values['recall']:.3f} F1={values['f1']:.3f}")
    print(f"预测分布: {Counter(r['pred'] for r in results).most_common()}")
    print(f"结果: {path}")


if __name__ == "__main__":
    main()
