# -*- coding: utf-8 -*-
"""项目路径、模型设备和标签 token 的统一配置。"""
import os

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
LOG_DIR = os.path.join(ROOT, "logs")
MODEL_DIR = os.path.join(ROOT, "models", "Qwen3-0.6B")
DEFAULT_MODEL = os.environ.get("QWEN_MODEL") or (
    MODEL_DIR if os.path.isdir(MODEL_DIR) else "Qwen/Qwen3-0.6B"
)


def project_path(*parts):
    return os.path.join(ROOT, *parts)


def resolve_path(path):
    if not path or os.path.isabs(path):
        return path
    if os.path.exists(path):
        return os.path.abspath(path)
    return project_path(path)


def resolve_device(requested="auto"):
    requested = requested or "auto"
    if requested != "auto":
        if requested.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"请求了 {requested}，但当前 PyTorch 无法使用 CUDA；请改用 --device cpu")
        return requested
    if torch.cuda.is_available():
        return "cuda:0"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def model_dtype(device):
    return torch.float16 if str(device).startswith("cuda") else torch.float32


def emotion_token_ids(tokenizer):
    """返回积极、消极、中、性的 token；分词结构变化时拒绝静默评估。"""
    encoded = {
        label: tokenizer.encode(label, add_special_tokens=False)
        for label in ("积极", "消极", "中性")
    }
    expected = {"积极": 1, "消极": 1, "中性": 2}
    actual = {label: len(ids) for label, ids in encoded.items()}
    if actual != expected or any(not ids for ids in encoded.values()):
        raise ValueError(f"当前分词器不兼容三分类 verbalizer：{actual}，预期 {expected}")
    return encoded["积极"][0], encoded["消极"][0], *encoded["中性"]
