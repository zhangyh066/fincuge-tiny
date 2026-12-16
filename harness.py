# -*- coding: utf-8 -*-
"""微小模型 agent · harness 第一版（技能层 + 路由 + 校验 + 三档判定 + 单行日志）

对应设计文档 AGENT_HARNESS.md 的 §2~§10：
    [1] 前置清洗 → [2] 路由（先只做 L1 规则）→ [3] 技能执行 → [4] 校验
    → [5] 三档判定 → [6] 输出 + 一行结构化日志

三条铁律（文档 §0/§12）：
    1. 技能之间不互相调用：一次请求只走一个技能，路由决定走哪个
    2. 提示词模板逐字节固定：不许动态拼（实测换措辞掉 10pp）
    3. 每次输出都能从日志复原走哪一步

用法：
    python harness.py "这家公司业绩暴雷，股价要崩" --task emotion
    python harness.py "某某公司被查" --task entity --event-type 信批违规
    python harness.py "正文" --route-text "判断这段话的情绪"  # 路由意图不进入模型正文
    python harness.py "..." --instruction "分析以下新闻，抽取信批违规事件相关的主体信息。"
    python harness.py --selftest --n 50                     # 和已有评估缓存逐条比对
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import uuid
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from prompt_util import GENERIC_ENTITY_INSTRUCTION, PROMPT_VERSION, build_user_text
from restricted_softmax import score_label_choices
from train_sft import extract_entity, entity_match
from eval_protocol import (adapter_identity, cache_identity, evaluation_cache_path,
                           evaluation_file, load_evaluation_cache, model_identity,
                           restore_results, sample_id, write_json)
from runtime_config import (DEFAULT_MODEL, LOG_DIR, ROOT, emotion_token_ids,
                            model_dtype, resolve_device, resolve_path)

BASE = DEFAULT_MODEL
TRACE = os.path.join(LOG_DIR, "harness_trace.jsonl")
HERE = ROOT

# 历史 200 条为 +2.0pp（p=0.21875）；去污染复评 609 条则为 -1.81pp（p=0.0127）。
# 默认禁用投票；enable_voting=True 仅供显式实验，投票结果最高只能 hint。
VOTE_IF_BELOW = 0.88
VOTE_K = 3
VOTE_TEMP = 0.7
VOTE_TOP_P = 0.9

# adapter 优先用仓库内的 weights/，clone 下来就能跑；找不到再退回本地训练产物
ADAPTER_FALLBACK = {
    "emotion": ["out/adapter-emotion", "out/adapter-emotion-vb", "out/adapter-emotion-16k"],
    "newscat": ["out/adapter-newscat"],
    "entity": ["out/adapter-entity"],
}


def resolve_adapter(task, primary):
    for c in [primary] + ADAPTER_FALLBACK.get(task, []):
        p = c if os.path.isabs(c) else os.path.join(HERE, c)
        if (os.path.isfile(os.path.join(p, "adapter_config.json")) and
                any(os.path.isfile(os.path.join(p, name))
                    for name in ("adapter_model.safetensors", "adapter_model.bin"))):
            return os.path.normpath(p)
    return primary


def adapter_version(path):
    model_path = os.path.join(path, "adapter_model.safetensors")
    if not os.path.exists(model_path):
        return "unknown"
    digest = hashlib.sha256()
    with open(model_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]

EVAL_FILES = {task: evaluation_file(task, "calibration") for task in ("emotion", "newscat", "entity")}

EMOTION_LABELS = ["积极", "消极", "中性"]

# ── 新闻：七分类的别名表（与 eval_multi.py 完全一致）──
NEWS_LABELS = ["公司", "新冠", "经济", "行业", "大盘", "政策", "其它"]
NEWS_ALIAS = {
    "公司": ["公司", "个股", "组织"],
    "新冠": ["新冠", "疫情"],
    "经济": ["经济"],
    "行业": ["行业", "板块"],
    "大盘": ["大盘", "指数"],
    "政策": ["政策"],
    "其它": ["其它", "其他"],
}

# 默认不接受自动通过；只有 calibration.json 与当前 adapter 权重匹配时才启用阈值。
# train_seq_len 对齐各任务训练长度，截断在实际 chat 模板编码后计算，不再共用 448。
SKILLS = {
    "emotion": {
        "adapter": "weights/emotion",
        "mode": "restricted",
        "instruction": "判断以下句子的情感属性。",
        "train_seq_len": 128, "reserved_output_tokens": 4,
        "hi": 1.01, "lo": 0.0, "calibrated": False,
    },
    "newscat": {
        "adapter": "weights/newscat",
        "mode": "restricted",
        "max_new": 16,
        "instruction": "针对以下新闻进行分类，类别包括：公司、新冠、经济、行业、大盘、政策、其它。请直接回答类别名称。",
        "train_seq_len": 512, "reserved_output_tokens": 16,
        "hi": 1.01, "lo": 0.0, "calibrated": False,
    },
    "entity": {
        "adapter": "weights/entity",
        "mode": "generate",
        "max_new": 24,
        "instruction": GENERIC_ENTITY_INSTRUCTION,
        "train_seq_len": 320, "reserved_output_tokens": 24,
        "hi": 1.01, "lo": 0.0, "calibrated": False,
    },
}

# ── L1 路由规则：只在高精度时生效，宁可漏判交给反问 ──
ROUTE_RULES = {
    "emotion": ["情绪", "情感", "态度", "正面", "负面", "积极", "消极", "中性",
                "看多", "看空", "乐观", "悲观", "利好", "利空", "偏正面", "偏负面"],
    "newscat": ["分类", "哪一类", "类别", "属于什么", "新闻类型", "归类", "哪类",
                "板块", "类型", "题材", "赛道", "政策", "行业"],
    "entity": ["主体", "哪家公司", "哪家", "谁", "公司名", "机构", "主体信息",
               "涉案", "哪家企业", "公司叫", "立案", "被查", "违规", "处罚"],
}


def clean_input(text):
    """[1] 前置清洗：去首尾空白、压掉多余空行、截断超长"""
    t = str(text or "").strip()
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t


def route(text):
    """[2] 路由（L1 规则）。返回 (task, conf, reason)

    规则：取文本里**最后出现**的任务线索（中文语序里后置的往往是真实意图）。
    无命中返回 (None, 0.0, ...)，由上层去反问用户。
    """
    best = None
    for task, kws in ROUTE_RULES.items():
        for kw in kws:
            pos = text.rfind(kw)
            if pos >= 0 and (best is None or pos > best[0]):
                best = (pos, task, kw)
    if best is None:
        return None, 0.0, "无任务线索"
    pos, task, kw = best
    return task, 0.9, f'命中"{kw}"@{pos}'


def parse_news(text):
    """新闻答案解析：按别名匹配，长词优先（与 eval_multi.py 一致）"""
    t = str(text)
    hits = []
    for lab, words in NEWS_ALIAS.items():
        for w in words:
            i = t.find(w)
            if i >= 0:
                hits.append((-len(w), i, lab))
    if not hits:
        return None
    hits.sort()
    return hits[0][2]


class Harness:
    def __init__(self, device="auto", verbose=True, enable_voting=False):
        self.dev = resolve_device(device)
        self.enable_voting = enable_voting
        self.tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
        self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.tok_pos, self.tok_neg, self.tok_zhong, self.tok_xing = emotion_token_ids(self.tok)
        base = AutoModelForCausalLM.from_pretrained(
            BASE, dtype=model_dtype(self.dev), device_map={"": self.dev}, trust_remote_code=True
        )
        # 三个 adapter 共用一份基座，每份 LoRA 约 20MB。
        names = list(SKILLS)
        self.paths = {n: resolve_adapter(n, SKILLS[n]["adapter"]) for n in names}
        self.versions = {n: adapter_version(self.paths[n]) for n in names}
        self.model = PeftModel.from_pretrained(base, self.paths[names[0]],
                                              adapter_name=names[0])
        for n in names[1:]:
            self.model.load_adapter(self.paths[n], adapter_name=n)
        self.model.eval()
        self.has_think = "enable_thinking" in (self.tok.chat_template or "")
        self._cur = None
        calibration_path = os.path.join(ROOT, "calibration.json")
        self.calibration = {}
        if os.path.isfile(calibration_path):
            with open(calibration_path, encoding="utf-8") as f:
                self.calibration = json.load(f).get("tasks", {})
        if verbose:
            calibrated = [n for n in names if self._skill_config(n)["calibrated"]]
            print(f"[harness] 已挂载 adapter: {names}  设备 {self.dev}  已标定 {calibrated}")

    # ---------- 内部工具 ----------
    def _skill_config(self, task):
        cfg = dict(SKILLS[task])
        calibrated = getattr(self, "calibration", {}).get(task)
        versions = getattr(self, "versions", {})
        if calibrated and calibrated.get("adapter_version") == versions.get(task):
            cfg.update({key: calibrated[key] for key in ("hi", "lo", "calibrated")})
        else:
            cfg["calibrated"] = False
        return cfg

    def _use(self, task):
        if self._cur != task:
            self.model.set_adapter(task)
            self._cur = task

    def _encode(self, row):
        msgs = [{"role": "user", "content": build_user_text(row)}]
        kw = {"tokenize": True, "add_generation_prompt": True, "return_tensors": "pt"}
        if self.has_think:
            kw["enable_thinking"] = False
        enc = self.tok.apply_chat_template(msgs, **kw)
        return enc["input_ids"].to(self.dev)

    def _fit_to_training_length(self, row, cfg):
        ids = self._encode(row)
        budget = cfg["train_seq_len"] - cfg["reserved_output_tokens"]
        excess = ids.shape[1] - budget
        if excess <= 0:
            return row, False
        tokens = self.tok.encode(str(row.get("input", "")), add_special_tokens=False)
        if not tokens:
            return row, False
        keep = max(1, len(tokens) - excess)
        tokens = tokens[:keep]
        while len(tokens) > 1:
            fitted = {**row, "input": self.tok.decode(tokens, skip_special_tokens=True)}
            if self._encode(fitted).shape[1] <= budget:
                return fitted, True
            tokens = tokens[:-1]
        return {**row, "input": self.tok.decode(tokens, skip_special_tokens=True)}, True

    def _emotion(self, row):
        """一次前向计算完整标签概率；token id 来自当前分词器。"""
        ids = self._encode(row)
        extra = torch.full((1, 1), self.tok_zhong, device=self.dev, dtype=ids.dtype)
        ids1 = torch.cat([ids, extra], dim=1)
        out = self.model(input_ids=ids1)
        p1 = torch.softmax(out.logits[0, -2, :].float(), dim=-1)
        p2 = torch.softmax(out.logits[0, -1, :].float(), dim=-1)
        p_pos, p_neg = p1[self.tok_pos].item(), p1[self.tok_neg].item()
        p_neu = p1[self.tok_zhong].item() * p2[self.tok_xing].item()
        total = p_pos + p_neg + p_neu
        if total <= 0:
            return "中性", 1 / 3, {}
        probs = {"积极": p_pos / total, "消极": p_neg / total, "中性": p_neu / total}
        pred = max(probs, key=probs.get)
        return pred, probs[pred], probs

    def _newscat(self, row):
        """七个完整标签共用一次批量前向，不再逐 token 生成后解析。"""
        ids = self._encode(row)
        probs = score_label_choices(
            self.model, self.tok, ids[0], NEWS_LABELS, prefix="以上新闻类别是"
        )
        pred = max(probs, key=probs.get)
        return pred, probs[pred], probs

    def _generate(self, row, max_new):
        """生成式：生成答案，同时用各步的 token 概率算置信度（几何平均）"""
        ids = self._encode(row)
        with torch.inference_mode():
            out = self.model.generate(
                ids, max_new_tokens=max_new, do_sample=False,
                pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id,
                return_dict_in_generate=True, output_scores=True,
            )
        seq = out.sequences[0][ids.shape[1]:]
        text = self.tok.decode(seq, skip_special_tokens=True).strip()
        lps = []
        for t, sc in enumerate(out.scores):
            if t >= len(seq):
                break
            lp = torch.log_softmax(sc[0].float(), dim=-1)
            lps.append(lp[seq[t]].item())
        conf = float(torch.tensor(lps).mean().exp()) if lps else 0.0
        return text, conf

    def _generate_vote(self, row, max_new, k=None):
        """在贪婪解之外采样 k 次，返回获选实体及其对应的原始输出和票明细。"""
        k = k or VOTE_K
        texts, ents = [], []
        seed = int(hashlib.sha256(build_user_text(row).encode("utf-8")).hexdigest()[:8], 16)
        for sample_index in range(k):
            torch.manual_seed(seed + sample_index)
            if str(getattr(self, "dev", "cpu")).startswith("cuda"):
                torch.cuda.manual_seed_all(seed + sample_index)
            ids = self._encode(row)
            out = self.model.generate(
                ids, max_new_tokens=max_new, do_sample=True,
                temperature=VOTE_TEMP, top_p=VOTE_TOP_P,
                pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id,
            )
            t = self.tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
            texts.append(t)
            ents.append(extract_entity(t))
        counts = Counter(ents)
        top, cnt = counts.most_common(1)[0]
        winning_raw = next(t for t, ent in zip(texts, ents) if ent == top)
        detail = {
            "samples": [{"entity": ent, "raw": t[:120]} for t, ent in zip(texts, ents)],
            "votes": dict(counts),
        }
        return top, cnt / k, winning_raw, detail

    # ---------- 校验层 ----------
    # 拦截项（必须拒答）：答案根本不成立
    # 提醒项（不拒答，但把 auto 降级成 hint）：可能有瑕疵，值得人看一眼
    BLOCKING = {"label_illegal", "entity_empty", "entity_not_in_text"}
    DOWNGRADE = {"format_multiline", "entity_length", "entity_punct", "entity_multiple", "input_truncated"}

    def _validate(self, task, answer, row, raw):
        """[4] 硬规则校验。返回 (ok, flags)"""
        flags = []
        if "\n" in raw.strip() or raw.strip().startswith(("-", "*", "1.")):
            flags.append("format_multiline")
        if task == "emotion":
            if answer not in EMOTION_LABELS:
                flags.append("label_illegal")
        elif task == "newscat":
            if answer not in NEWS_LABELS:
                flags.append("label_illegal")
        elif task == "entity":
            if not answer:
                flags.append("entity_empty")
            else:
                if not (2 <= len(answer) <= 40):
                    flags.append("entity_length")
                # 注意：括号/空格在合法公司名里很常见（"××（中国）有限公司"），
                # 所以这里只作提醒，不能当拦截理由
                if re.search(r"[，。；、\n\"'“”*]", answer):
                    flags.append("entity_punct")
                if answer not in str(row.get("input", "")):
                    flags.append("entity_not_in_text")
                if raw.count("**") >= 4 or raw.count("\n- ") >= 2:
                    flags.append("entity_multiple")
        ok = not any(f in self.BLOCKING for f in flags)
        return ok, flags

    # ---------- 主入口 ----------
    def answer(self, text=None, task_hint=None, row=None, instruction=None,
               event_type=None, route_text=None):
        t0 = time.time()
        truncated = False
        if task_hint is not None and task_hint not in SKILLS:
            return self._reject("task_illegal", t0, task_hint, 0.0,
                                "不支持的任务，请选择 emotion/newscat/entity",
                                status="unsupported", missing=["task"], body=text)
        if row is None:
            body = clean_input(text)
            if not body:
                return self._reject("empty_input", t0, None, 0.0, "输入为空",
                                    missing=["text"], body=body)
            if task_hint:
                task, rconf, reason = task_hint, 1.0, "上游指定任务"
                task_source = "task_hint"
            else:
                route_body = clean_input(route_text) if route_text is not None else body
                task, rconf, reason = route(route_body)
                task_source = "keyword"
            if task is None:
                return self._reject("no_route", t0, None, 0.0,
                                    "看不出你想做哪件事（情绪/新闻分类/抽主体），请说明",
                                    status="need_task", missing=["task"], body=body)
            cfg = self._skill_config(task)
            if instruction:
                ins = instruction
                instruction_source = "manual"
            elif task == "entity":
                event_type = clean_input(event_type)
                if not event_type:
                    return self._reject("missing_event_type", t0, task, 0.0,
                                        "请先指定事件类型；不属于预定义类型时请选择“无”",
                                        missing=["event_type"], body=body)
                if event_type == "无":
                    ins = cfg["instruction"]
                    instruction_source = "generic_no_event"
                else:
                    ins = f"分析以下新闻，抽取{event_type}事件相关的主体信息。"
                    instruction_source = "event_type"
            else:
                ins = cfg["instruction"]
                instruction_source = "skill_default"
            row = {"instruction": ins, "input": body}
        else:
            body = str(row.get("input", ""))
            task, rconf, reason = (task_hint, 1.0, "评估模式指定任务") if task_hint else route(body)
            task = task or "emotion"
            task_source = "evaluation"
            instruction_source = "evaluation"

        cfg = self._skill_config(task)
        row, truncated = self._fit_to_training_length(row, cfg)
        body = str(row.get("input", ""))
        voted = False
        vote_detail = None
        token_confidence = None
        generation_count = 0
        t_infer = time.time()
        self._use(task)

        with torch.inference_mode():
            if cfg["mode"] == "restricted":
                if task == "emotion":
                    pred, conf, detail = self._emotion(row)
                else:
                    pred, conf, detail = self._newscat(row)
                raw = pred
                confidence_kind = "restricted_softmax"
            else:
                generation_count = 1
                raw, conf = self._generate(row, cfg["max_new"])
                token_confidence = conf
                confidence_kind = "token_geomean"
                if task == "newscat":
                    pred = parse_news(raw)
                    if pred is None:
                        pred = raw[:10]
                else:
                    pred = extract_entity(raw)
                    if getattr(self, "enable_voting", False) and conf < VOTE_IF_BELOW:
                        vote_detail = {
                            "triggered": True,
                            "greedy_entity": pred,
                            "greedy_confidence": round(float(conf), 4),
                        }
                        v_pred, v_conf, v_raw, v_detail = self._generate_vote(row, cfg["max_new"])
                        generation_count += VOTE_K
                        vote_detail.update(v_detail)
                        vote_detail["selected_entity"] = v_pred or pred
                        vote_detail["selection_source"] = "sample_vote" if v_pred else "greedy"
                        if v_pred:
                            pred, conf, raw = v_pred, v_conf, v_raw
                            confidence_kind = "vote_agreement"
                            voted = True
                detail = {}
        inference_ms = int((time.time() - t_infer) * 1000)

        ok, flags = self._validate(task, pred, row, raw)
        if vote_detail is not None:
            flags.append("vote_triggered")
        if voted:
            flags.append("voted")
        if instruction_source == "generic_no_event":
            flags.append("general_event_ood")
        if truncated:
            flags.append("input_truncated")
        if not cfg["calibrated"]:
            flags.append("threshold_uncalibrated")

        # 投票一致度和新概率口径未完成独立标定时，最高只给 hint。
        if not ok:
            decision, decision_reason = "abstain", "validation_failed"
        elif instruction_source == "generic_no_event":
            decision, decision_reason = "hint", "general_event_ood"
        elif voted:
            if conf >= 0.66:
                decision, decision_reason = "hint", "vote_agreement_uncalibrated"
            else:
                decision, decision_reason = "abstain", "vote_disagreement"
        elif not cfg["calibrated"]:
            decision, decision_reason = "hint", "threshold_uncalibrated"
        elif conf >= cfg["hi"]:
            if any(f in self.DOWNGRADE for f in flags):
                decision, decision_reason = "hint", "downgrade_flags"
            else:
                decision, decision_reason = "auto", "high_confidence"
        elif conf >= cfg["lo"]:
            decision, decision_reason = "hint", "medium_confidence"
        else:
            decision, decision_reason = "abstain", "low_confidence"

        res = {
            "status": "completed",
            "missing": [],
            "task": task,
            "schema_valid": ok,
            "answer": pred if ok else "我不确定",
            "raw": raw[:120],
            "confidence": round(float(conf), 4),
            "confidence_kind": confidence_kind,
            "token_confidence": round(float(token_confidence), 4) if token_confidence is not None else None,
            "decision": decision,
            "decision_reason": decision_reason,
            "flags": flags,
            "route": {"conf": rconf, "reason": reason, "source": task_source},
            "probs": {k: round(v, 4) for k, v in detail.items()} if detail else None,
            "vote": vote_detail,
            "attempts": max(1, generation_count),
            "generation_count": generation_count,
            "adapter_version": getattr(self, "versions", {}).get(task, "unknown"),
            "prompt_version": PROMPT_VERSION,
            "instruction_source": instruction_source,
            "instruction_hash": hashlib.sha256(str(row.get("instruction", "")).encode("utf-8")).hexdigest()[:16],
            "inference_ms": inference_ms,
            "latency_ms": int((time.time() - t0) * 1000),
            "request_id": uuid.uuid4().hex,
            "trace_id": hashlib.md5((body or "")[:200].encode("utf-8")).hexdigest()[:8],
        }
        self._log(res, body)
        return res

    def _reject(self, why, t0, task, conf, msg, status="need_input", missing=None, body=""):
        res = {
            "status": status,
            "missing": missing or [],
            "task": task,
            "schema_valid": None,
            "answer": msg,
            "raw": "",
            "confidence": conf,
            "confidence_kind": "none",
            "token_confidence": None,
            "decision": "abstain",
            "decision_reason": why,
            "flags": [why],
            "route": {"conf": 0.0, "reason": why, "source": "none"},
            "probs": None,
            "vote": None,
            "attempts": 0,
            "generation_count": 0,
            "adapter_version": None,
            "prompt_version": PROMPT_VERSION,
            "instruction_source": None,
            "instruction_hash": None,
            "inference_ms": 0,
            "latency_ms": int((time.time() - t0) * 1000),
            "request_id": uuid.uuid4().hex,
            "trace_id": hashlib.md5(str(body or "")[:200].encode("utf-8")).hexdigest()[:8],
        }
        self._log(res, body)
        return res

    def _log(self, res, body):
        """[6] 单行结构化日志，任何一次输出都能复原走哪一步"""
        rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
               "input_len": len(body or ""),
               "input_hash": hashlib.sha256(str(body or "").encode("utf-8")).hexdigest(),
               "base_model": BASE,
               **res}
        try:
            os.makedirs(os.path.dirname(TRACE), exist_ok=True)
            with open(TRACE, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"[harness] 日志写入失败: {exc}", file=sys.stderr)


# ============================================================
# 自检：harness 的输出必须和已有评估脚本逐条一致
# ============================================================
def selftest(n=50, device="auto"):
    h = Harness(device=device)
    print(f"\n{'='*62}\n  去污染复评集 smoke：每任务前 {n} 条（不是全量指标）\n{'='*62}")
    for task in ("emotion", "newscat", "entity"):
        with open(evaluation_file(task, "test"), encoding="utf-8") as f:
            rows = json.load(f)[:n]
        results = [h.answer(row=row, task_hint=task) for row in rows]
        completed = [r for r in results if r["status"] == "completed"]
        correct = sum(
            r["answer"] != "我不确定" and entity_match(r["answer"], gold_of(task, row))[0]
            if task == "entity" else r["answer"] == gold_of(task, row)
            for r, row in zip(results, rows)
        )
        print(f"  {task}: {correct}/{len(rows)}；完成 {len(completed)}；"
              f"自动 {sum(r['decision'] == 'auto' for r in results)}")


EMOTION_ALIAS = {
    "积极": ["积极", "正面", "乐观", "正向"],
    "消极": ["消极", "负面", "悲观", "负向"],
    "中性": ["中性", "中立", "无明显", "无情绪"],
}


def gold_of(task, row):
    """从金标 output 里取出标准答案（与各评估脚本同一套规则）"""
    out = str(row.get("output", ""))
    if task == "emotion":
        for lab, ws in EMOTION_ALIAS.items():
            if any(w in out for w in ws):
                return lab
        return None
    if task == "newscat":
        return parse_news(out)
    return extract_entity(out)


def calibrate(task, limit=0, eval_path=None, device="auto", output=""):
    """生成 calibration 预测缓存；阈值选择由 calibrate.py 独立完成。"""
    eval_path = resolve_path(eval_path or EVAL_FILES[task])
    with open(eval_path, encoding="utf-8") as f:
        rows = json.load(f)
    if limit > 0:
        rows = rows[:limit]
    if not rows:
        raise ValueError("标定数据为空")
    h = Harness(device=device, verbose=True)
    h._use(task)
    adapter = h.paths[task]
    methods = {
        "emotion": "emotion_verbalizer_v2",
        "newscat": "newscat_restricted_v2",
        "entity": "entity_event_v2",
    }
    method = f"{methods[task]}:{PROMPT_VERSION}:{h.dev}:{model_dtype(h.dev)}"
    cache_id = cache_identity(rows, BASE, adapter, method)
    kind = {"emotion": "eval_vb_v2", "newscat": "eval_newscat_v2", "entity": "eval_entity_v2"}[task]
    path = evaluation_cache_path(kind, adapter, cache_id)
    cached = load_evaluation_cache(path, rows, cache_id)
    results = restore_results(rows, cached)
    print(f"  [标定 {task}] 共 {len(rows)} 条，已有 {len(cached)} 条")

    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f, torch.inference_mode():
        for i, row in enumerate(rows):
            if results[i] is not None:
                continue
            if task == "emotion":
                pred, conf, probs = h._emotion(row)
            elif task == "newscat":
                pred, conf, probs = h._newscat(row)
            else:
                raw, conf = h._generate(row, SKILLS[task]["max_new"])
                pred = extract_entity(raw)
                probs = None
            gold = gold_of(task, row)
            ok = entity_match(pred, gold)[0] if task == "entity" else pred == gold
            record = {
                "i": i, "sample_id": sample_id(row), "cache_id": cache_id,
                "gold": gold, "pred": pred, "conf": float(conf), "ok": bool(ok),
                "probs": probs, "input": row.get("input", ""),
            }
            results[i] = record
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            done = sum(r is not None for r in results)
            if done % 50 == 0 or done == len(rows):
                right = sum(r["ok"] for r in results if r)
                print(f"    {done}/{len(rows)}  准确率 {right/done:.1%}  {time.time()-t0:.0f}s")
    if any(r is None for r in results):
        print(f"仅完成 {sum(r is not None for r in results)}/{len(rows)} 条")
        return
    split = rows[0].get("_split", "custom") if len({r.get("_split") for r in rows}) == 1 else "custom"
    summary = {
        "task": task, "method": method, "n": len(rows),
        "accuracy": sum(r["ok"] for r in results) / len(rows),
        "dataset_split": split, "eval_file": eval_path, "cache_id": cache_id,
        "model": model_identity(BASE), "adapter": adapter_identity(adapter), "device": h.dev,
    }
    output = output or os.path.join("logs", f"eval_{task}_{split}_{cache_id[:16]}.json")
    result_path = write_json(output, {"summary": summary, "results": results})
    print(f"  [标定 {task}] 完成 {len(rows)} 条，准确率 {summary['accuracy']:.1%} → {result_path}")


def chat(device="auto"):
    """交互模式：一行一行地喂文本，看它判成什么任务、答什么、有多大把握

    事件类型用于限定抽取范围；选择“无”会执行通用主体抽取，但因该指令未训练，
    必须标记 general_event_ood 并建议人工核对。
    """
    h = Harness(device=device)
    print("\n输入一段文本回车即可。命令：")
    print("  :task emotion|newscat|entity|auto   锁定或解除任务")
    print("  :instr <一句话>                     手动指定指令（一般不用）")
    print("  :q                                  退出\n")

    task, instr = None, None
    while True:
        try:
            line = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in (":q", ":quit", "exit"):
            break
        if line.startswith(":task"):
            parts = line.split(maxsplit=1)
            v = parts[1].strip() if len(parts) > 1 else "auto"
            task = None if v in ("auto", "") else v
            print(f"  [任务：{task or '自动判断'}]")
            continue
        if line.startswith(":instr"):
            parts = line.split(maxsplit=1)
            instr = parts[1].strip() if len(parts) > 1 else None
            print(f"  [指令：{instr or '默认'}]")
            continue

        # 实体任务先问事件类型，否则是分布外输入
        use_instr = instr
        event_type = None
        if task is None:
            guess, _, _ = route(line)
        else:
            guess = task
        if guess == "entity" and not use_instr:
            event_type = input("  事件类型（如 信批违规 / 涉嫌非法集资；不属于预定义类型填“无”，结果建议核对）> ").strip()

        r = h.answer(line, task_hint=task, instruction=use_instr, event_type=event_type)
        print(f"  状态 {r['status']}   任务 {r['task']}   答案 {r['answer']!r}   "
              f"置信 {r['confidence']:.2f}   {r['decision']}   {r['latency_ms']}ms")
        if r.get("probs"):
            print(f"  三类概率 {r['probs']}")
        if r["flags"]:
            print(f"  标记 {r['flags']}")
    print("再见。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", default="")
    ap.add_argument("--task", default=None, choices=list(SKILLS))
    ap.add_argument("--instruction", default=None)
    ap.add_argument("--event-type", default=None, help="实体任务的事件类型；与 --instruction 二选一")
    ap.add_argument("--route-text", default=None, help="只用于路由的意图文本，不进入模型正文")
    ap.add_argument("--device", default="auto", help="auto / cpu / cuda:0 / mps")
    ap.add_argument("--eval-file", default=None, help="标定输入，默认去污染 calibration 集")
    ap.add_argument("--output", default="", help="标定结果 JSON 输出路径")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--calibrate", default=None, choices=list(SKILLS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args()

    if args.chat:
        chat(args.device)
        return
    if args.calibrate:
        calibrate(args.calibrate, args.limit, args.eval_file, args.device, args.output)
        return
    if args.selftest:
        selftest(args.n, args.device)
        return
    if not args.text:
        print("用法: python harness.py \"你的文本\" [--task emotion|newscat|entity] [--event-type 事件类型]")
        return

    h = Harness(device=args.device)
    res = h.answer(args.text, task_hint=args.task, instruction=args.instruction,
                   event_type=args.event_type, route_text=args.route_text)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
