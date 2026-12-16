# -*- coding: utf-8 -*-
"""从去污染复评报告生成 README 结果图，不混入旧基座成绩。"""
import argparse
import json
import os
from xml.sax.saxutils import escape

from runtime_config import project_path, resolve_path


def render(report):
    tasks = [
        ("emotion", "情绪三分类", "Accuracy"),
        ("newscat", "新闻七分类", "Accuracy"),
        ("entity", "事件主体抽取", "严格匹配"),
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="320" viewBox="0 0 720 320" font-family="-apple-system, Segoe UI, Microsoft YaHei, sans-serif">',
        '<rect width="720" height="320" fill="#ffffff"/>',
        '<text x="24" y="32" font-size="17" font-weight="600" fill="#1f2328">去污染复评 · 固定 LoRA 权重（未重训）</text>',
        '<text x="24" y="53" font-size="12" fill="#6b7280">阈值只在 calibration 集选择；test 只读复评，不是全新外部盲测</text>',
    ]
    for value in range(0, 101, 25):
        y = 245 - value * 1.6
        parts.append(f'<line x1="70" y1="{y}" x2="690" y2="{y}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="58" y="{y + 4}" text-anchor="end" font-size="11" fill="#6b7280">{value}</text>')
    for (key, label, metric), x in zip(tasks, (150, 350, 550)):
        result = report["tasks"][key]
        score = result["accuracy"] * 100
        height = score * 1.6
        y = 245 - height
        parts.extend([
            f'<rect x="{x}" y="{y:.2f}" width="72" height="{height:.2f}" rx="4" fill="#c2410c"/>',
            f'<text x="{x + 36}" y="{y - 9:.2f}" text-anchor="middle" font-size="15" font-weight="600" fill="#9a3412">{score:.1f}%</text>',
            f'<text x="{x + 36}" y="273" text-anchor="middle" font-size="13" fill="#1f2328">{escape(label)}</text>',
            f'<text x="{x + 36}" y="292" text-anchor="middle" font-size="11" fill="#6b7280">{metric} · n={result["n"]}</text>',
        ])
    parts.extend([
        '<text x="24" y="313" font-size="10" fill="#8c959f">与旧版含训练重叠正文的原始分数不可直接作增减比较。</text>',
        '</svg>',
    ])
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default=project_path("logs", "decontaminated_test_report.json"))
    parser.add_argument("--output", default=project_path("assets", "results.svg"))
    args = parser.parse_args()
    with open(resolve_path(args.report), encoding="utf-8") as handle:
        report = json.load(handle)
    output = resolve_path(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        handle.write(render(report))
    print(f"结果图: {output}")


if __name__ == "__main__":
    main()
