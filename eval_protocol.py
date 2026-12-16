# -*- coding: utf-8 -*-
"""去污染评估的样本标识、缓存隔离与结果落盘。"""
import hashlib
import json
import os
import re

from runtime_config import LOG_DIR, project_path, resolve_path

SPLIT_DIR = project_path("data", "fincuge", "decontaminated")


def normalized_input(row):
    return str(row.get("input", "")).strip()


def sample_id(row):
    fields = {key: str(row.get(key, "")) for key in ("instruction", "input", "output")}
    return hashlib.sha256(
        json.dumps(fields, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_identity(model):
    if os.path.isdir(model):
        result = {"model": os.path.basename(os.path.normpath(model))}
        for name in ("config.json", "model.safetensors", "model.safetensors.index.json"):
            path = os.path.join(model, name)
            if os.path.isfile(path):
                stat = os.stat(path)
                result[name] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        return result
    return {"model": model}


def adapter_identity(adapter):
    if not adapter:
        return {"adapter": "base"}
    path = resolve_path(adapter)
    result = {"adapter": os.path.basename(os.path.normpath(path))}
    config = os.path.join(path, "adapter_config.json")
    if not os.path.isfile(config):
        raise FileNotFoundError(f"adapter 缺少标准配置文件: {config}")
    result["config_sha256"] = file_sha256(config)
    weights = next(
        (os.path.join(path, name) for name in ("adapter_model.safetensors", "adapter_model.bin")
         if os.path.isfile(os.path.join(path, name))),
        None,
    )
    if weights is None:
        raise FileNotFoundError(f"adapter 缺少 adapter_model.safetensors 或 adapter_model.bin: {path}")
    result["weights_sha256"] = file_sha256(weights)
    return result


def cache_identity(samples, model, adapter, method):
    payload = {
        "protocol": 2,
        "method": method,
        "samples": [sample_id(row) for row in samples],
        "model": model_identity(model),
        "adapter": adapter_identity(adapter),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def evaluation_cache_path(kind, adapter, cache_id):
    tag = os.path.basename(os.path.normpath(adapter)) if adapter else "base"
    tag = re.sub(r"[^0-9A-Za-z_.-]+", "_", tag)
    os.makedirs(LOG_DIR, exist_ok=True)
    return os.path.join(LOG_DIR, f"{kind}_{tag}_{cache_id[:16]}.jsonl")


def load_evaluation_cache(path, samples, cache_id):
    cached = {}
    if not path or not os.path.isfile(path):
        return cached
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict) or record.get("cache_id") != cache_id:
                continue
            identifier = record.get("sample_id")
            if isinstance(identifier, str):
                cached[identifier] = record
    valid_ids = {sample_id(row) for row in samples}
    return {key: value for key, value in cached.items() if key in valid_ids}


def restore_results(samples, cached):
    results = []
    for index, row in enumerate(samples):
        record = cached.get(sample_id(row))
        if record is not None:
            record = dict(record)
            record["i"] = index
        results.append(record)
    return results


def evaluation_file(task, split="test"):
    return os.path.join(SPLIT_DIR, f"{task}_{split}.json")


def load_rows(path):
    with open(resolve_path(path), encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, payload):
    path = resolve_path(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return path
