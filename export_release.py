# -*- coding: utf-8 -*-
"""导出可由 PEFT 直接读取的三目录 adapter 发布包；不访问或修改远端 Release。"""
import argparse
import json
import os
import zipfile

from eval_protocol import file_sha256
from runtime_config import project_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=project_path("weights"))
    parser.add_argument("--output", default=project_path("dist", "fincuge-tiny-adapters-v0.1.0-peft.zip"))
    args = parser.parse_args()
    manifest = {"base_model": "Qwen/Qwen3-0.6B", "format": "peft", "adapters": {}}
    entries = []
    for task in ("emotion", "newscat", "entity"):
        directory = os.path.join(args.weights, task)
        config_path = os.path.join(directory, "adapter_config.json")
        weights_path = os.path.join(directory, "adapter_model.safetensors")
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
        if config.get("base_model_name_or_path") != manifest["base_model"]:
            raise ValueError(f"{task} 的 base_model_name_or_path 不是可移植的模型 ID")
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(weights_path)
        for name, path in (("adapter_config.json", config_path), ("adapter_model.safetensors", weights_path)):
            entries.append((path, f"{task}/{name}"))
        manifest["adapters"][task] = {
            "weights_sha256": file_sha256(weights_path),
            "config_sha256": file_sha256(config_path),
        }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path, name in entries:
            archive.write(path, name)
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(args.output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("ZIP 校验失败")
        names = set(archive.namelist())
        expected = {name for _, name in entries} | {"manifest.json"}
        if names != expected:
            raise RuntimeError("发布包目录结构不符合预期")
    print(f"发布包: {args.output}")
    print(f"大小: {os.path.getsize(args.output) / 1024**2:.1f} MiB")


if __name__ == "__main__":
    main()
