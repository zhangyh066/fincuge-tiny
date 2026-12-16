# -*- coding: utf-8 -*-
"""生成三张公开对照图（每个任务一张，横向条形）

样式对齐全项目开头的 assets/results.svg：灰=公开模型，橙=本项目，浅灰网格。
样式：灰=公开模型，橙=本项目，刻度 0~1，说明文字在固定列。
公开分数来源：Golden Touchstone 论文 Table 6；公开评估使用 valid，本项目使用去污染子集。
"""
import os

W, H = 820, 340
X0, X1 = 220, 620          # 条形区域 400px 对应 0~1.0
DESC_X = 668               # 训练方式说明的固定左边界
ROW_H, ROW_GAP = 16, 32
TOP = 70
GRAY, ORANGE = "#b6bcc4", "#e0672a"
TEXT, MUTED, GRID, FAINT = "#1f2328", "#57606a", "#eaecef", "#8c959f"

TASKS = {
    "emotion": {
        "title": "情绪三分类 · FinFE-CN · Weighted-F1（新结果对照）",
        "rows": [
            ("Touchstone-GPT", 0.7888, "7B · 预训练+微调", GRAY),
            ("本项目 Qwen3-0.6B", 0.7827885144977715, "0.6B · LoRA", ORANGE),
            ("GPT-4o", 0.6593, "零样本", GRAY),
            ("Qwen2-7B-Instruct", 0.6274, "7B · 零样本", GRAY),
            ("DISC-FinLLM", 0.4177, "13B · 微调", GRAY),
            ("Llama-3-8B-Instruct", 0.3633, "8B · 零样本", GRAY),
            ("CFGPT1-7B", 0.2528, "7B · 继续预训练", GRAY),
        ],
        "note": "公开：Golden Touchstone valid；本项目：448 条去污染复评。",
    },
    "newscat": {
        "title": "新闻分类 · FinNL-CN · 新结果数值对照",
        "rows": [
            ("本项目 Qwen3-0.6B", 0.8894009216589862, "7 类 · 434 条", ORANGE),
            ("Touchstone-GPT", 0.8360, "15 类 · 公开结果", GRAY),
            ("GPT-4o", 0.3303, "15 类 · 零样本", GRAY),
            ("CFGPT1-7B", 0.0894, "15 类 · 继续预训练", GRAY),
            ("Llama-3-8B-Instruct", 0.0747, "15 类 · 零样本", GRAY),
            ("Qwen2-7B-Instruct", 0.0622, "15 类 · 零样本", GRAY),
            ("DISC-FinLLM", 0.0011, "15 类 · 微调", GRAY),
        ],
        "note": "公开：Golden Touchstone valid、15 类 ORMACC；本项目：7 类 Accuracy。",
    },
    "entity": {
        "title": "事件主体抽取 · FinESE-CN · 新结果数值对照",
        "rows": [
            ("本项目 Qwen3-0.6B", 0.9376026272577996, "0.6B · LoRA", ORANGE),
            ("Touchstone-GPT", 0.9074, "7B · 预训练+微调", GRAY),
            ("GPT-4o", 0.6867, "零样本", GRAY),
            ("DISC-FinLLM", 0.4346, "13B · 微调", GRAY),
            ("CFGPT1-7B", 0.3863, "7B · 继续预训练", GRAY),
            ("Qwen2-7B-Instruct", 0.3678, "7B · 零样本", GRAY),
            ("Llama-3-8B-Instruct", 0.3088, "8B · 零样本", GRAY),
        ],
        "note": "公开：Golden Touchstone valid、ORMACC；本项目：609 条去污染复评、严格匹配。",
    },
}


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build(cfg):
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}" font-family="-apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">',
         f'  <rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'  <text x="24" y="28" font-size="15" font-weight="600" fill="{TEXT}">{esc(cfg["title"])}</text>']

    # 图例
    p.append(f'  <rect x="606" y="18" width="11" height="11" fill="{GRAY}" rx="2"/>')
    p.append(f'  <text x="623" y="27" font-size="11" fill="{MUTED}">公开模型</text>')
    p.append(f'  <rect x="682" y="18" width="11" height="11" fill="{ORANGE}" rx="2"/>')
    p.append(f'  <text x="699" y="27" font-size="11" fill="{MUTED}">本项目</text>')

    bottom = TOP + len(cfg["rows"]) * ROW_GAP - 8

    # 网格 + 刻度
    for i in range(5):
        v = i / 4
        x = X0 + (X1 - X0) * v
        p.append(f'  <line x1="{x:.0f}" y1="{TOP - 8}" x2="{x:.0f}" y2="{bottom}" stroke="{GRID}" stroke-width="1"/>')
        p.append(f'  <text x="{x:.0f}" y="{bottom + 16}" font-size="10" fill="{FAINT}" '
                 f'text-anchor="middle">{v:.2f}</text>')

    for i, (name, val, desc, color) in enumerate(cfg["rows"]):
        y = TOP + i * ROW_GAP
        bw = max(1.5, (X1 - X0) * val)
        is_me = color == ORANGE
        p.append(f'  <text x="{X0 - 12}" y="{y + 12}" font-size="12" fill="{TEXT}" text-anchor="end">'
                 f'{esc(name)}</text>')
        p.append(f'  <rect x="{X0}" y="{y}" width="{bw:.1f}" height="{ROW_H}" fill="{color}" rx="3"/>')
        p.append(f'  <text x="{X0 + bw + 8:.1f}" y="{y + 12}" font-size="11.5" '
                 f'font-weight="{"600" if is_me else "400"}" '
                 f'fill="{"#b8501c" if is_me else MUTED}">{val:.3f}</text>')
        p.append(f'  <text x="{DESC_X}" y="{y + 12}" font-size="10.5" fill="{FAINT}">{esc(desc)}</text>')

    p.append(f'  <text x="24" y="{H - 12}" font-size="10.5" fill="{FAINT}">{esc(cfg["note"])}</text>')
    p.append('</svg>')
    return "\n".join(p)


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
    os.makedirs(out, exist_ok=True)
    for key, cfg in TASKS.items():
        path = os.path.join(out, f"compare-{key}.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(build(cfg))
        print("写入", path, os.path.getsize(path), "字节")


if __name__ == "__main__":
    main()
