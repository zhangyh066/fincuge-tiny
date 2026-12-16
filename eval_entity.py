# -*- coding: utf-8 -*-
"""FinESE 单主体抽取评估。

主指标是严格匹配率；另报包含式宽松匹配、原文外预测率和空预测率。
原数据没有多实体集合及 span offset，不能伪造实体级 P/R/F1；字符级指标仅作边界错误的辅助观察。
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
from prompt_util import GENERIC_ENTITY_INSTRUCTION, PROMPT_VERSION, build_user_text
from runtime_config import DEFAULT_MODEL, model_dtype, resolve_device, resolve_path
from train_sft import extract_entity, entity_match, normalize_entity

BASE = DEFAULT_MODEL
EVAL_JSON = evaluation_file("entity", "test")


def character_prf(results):
    tp = fp = fn = 0
    for result in results:
        pred = Counter(normalize_entity(result["pred"]))
        gold = Counter(normalize_entity(result["gold"]))
        matched = pred & gold
        tp += sum(matched.values())
        fp += sum((pred - gold).values())
        fn += sum((gold - pred).values())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def generated_confidence(scores, sequence):
    log_probs = []
    for index, score in enumerate(scores):
        if index >= len(sequence):
            break
        probabilities = torch.log_softmax(score[0].float(), dim=-1)
        log_probs.append(probabilities[sequence[index]].item())
    return float(torch.tensor(log_probs).mean().exp()) if log_probs else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="weights/entity", help="空字符串表示零样本基座")
    parser.add_argument("--eval-file", default=EVAL_JSON)
    parser.add_argument("--limit", type=int, default=0, help="前 N 条 smoke；0 表示全量")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--resume", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=24)
    parser.add_argument("--generic-event", action="store_true", help="把指令替换为不带事件类型的通用抽取，用于‘无’分支复评")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    adapter = resolve_path(args.adapter) if args.adapter else ""
    eval_path = resolve_path(args.eval_file)
    samples = load_rows(eval_path)
    if args.limit > 0:
        samples = samples[:args.limit]
    if args.generic_event:
        samples = [{**row, "instruction": GENERIC_ENTITY_INSTRUCTION} for row in samples]
    if not samples:
        raise ValueError("评估集为空")
    device = "cpu" if args.cpu else resolve_device(args.device)
    dtype = model_dtype(device)
    method = f"entity_{'generic' if args.generic_event else 'event'}_v2:{PROMPT_VERSION}:{device}:{dtype}"
    cache_id = cache_identity(samples, BASE, adapter, method)
    cache_path = evaluation_cache_path("eval_entity_v2", adapter, cache_id)
    cached = load_evaluation_cache(cache_path, samples, cache_id) if args.resume else {}
    results = restore_results(samples, cached)
    if cached:
        print(f"[续跑] 已验证 {len(cached)}/{len(samples)} 条内容匹配的结果")

    print(f"评估 {len(samples)} 条；设备 {device}；指令 {'通用' if args.generic_event else '事件类型'}")
    tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=dtype, device_map={"": device}, trust_remote_code=True
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    has_think = "enable_thinking" in (tokenizer.chat_template or "")
    started = time.time()

    with open(cache_path, "a", encoding="utf-8") as cache_file, torch.inference_mode():
        for index, sample in enumerate(samples):
            if results[index] is not None:
                continue
            messages = [{"role": "user", "content": build_user_text(sample)}]
            kwargs = {"tokenize": True, "add_generation_prompt": True, "return_tensors": "pt"}
            if has_think:
                kwargs["enable_thinking"] = False
            encoded = tokenizer.apply_chat_template(messages, **kwargs)
            ids = encoded["input_ids"].to(device)
            output = model.generate(
                ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True, output_scores=True,
            )
            sequence = output.sequences[0][ids.shape[1]:]
            generated = tokenizer.decode(sequence, skip_special_tokens=True).strip()
            pred = extract_entity(generated)
            gold = extract_entity(sample.get("output", ""))
            strict, loose = entity_match(pred, gold)
            record = {
                "i": index, "sample_id": sample_id(sample), "cache_id": cache_id,
                "gen": generated, "pred": pred, "gold": gold,
                "conf": generated_confidence(output.scores, sequence), "ok": bool(strict),
                "strict": bool(strict), "loose": bool(loose),
                "in_text": pred in sample.get("input", "") if pred else False,
                "input": sample.get("input", ""),
            }
            results[index] = record
            cache_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            cache_file.flush()
            done = sum(r is not None for r in results)
            if done % 50 == 0 or done == len(samples):
                hits = sum(r["strict"] for r in results if r)
                print(f"  {done}/{len(samples)}  严格 {hits / done:.1%}  {time.time() - started:.0f}s")

    if any(record is None for record in results):
        print(f"仅完成 {sum(r is not None for r in results)}/{len(samples)} 条；重跑同一命令继续")
        return
    n = len(results)
    split = samples[0].get("_split", "custom") if len({r.get("_split") for r in samples}) == 1 else "custom"
    summary = {
        "task": "entity", "method": method, "n": n,
        "accuracy": sum(r["strict"] for r in results) / n,
        "strict_match": sum(r["strict"] for r in results) / n,
        "loose_match": sum(r["loose"] for r in results) / n,
        "character_micro": character_prf(results),
        "out_of_text_rate": sum(bool(r["pred"]) and not r["in_text"] for r in results) / n,
        "empty_prediction_rate": sum(not r["pred"] for r in results) / n,
        "dataset_split": split, "eval_file": eval_path, "cache_id": cache_id,
        "model": model_identity(BASE), "adapter": adapter_identity(adapter),
        "device": device, "elapsed_seconds": time.time() - started,
        "metric_note": "原数据是单主体且无 span offset；字符级 P/R/F1 仅辅助，不是实体级论文口径",
        "note": "前 N 条 smoke，不代表完整复评集" if args.limit > 0 else "所选文件全量评估",
    }
    output = args.output or os.path.join("logs", f"eval_entity_{split}_{cache_id[:16]}.json")
    path = write_json(output, {"summary": summary, "results": results})
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"结果: {path}")
    for result in [r for r in results if not r["strict"]][:8]:
        print(f"  gold={result['gold']!r} pred={result['pred']!r} 原文里有={result['in_text']}")


if __name__ == "__main__":
    main()
