# FinCUGE-Tiny Agent Harness

> 当前实现说明，适用于 Qwen3-0.6B + LoRA 和 GTX 1650 4GB。历史上的原始全量评估存在训练/评估正文重叠，旧数字只保留作问题追踪；当前去污染复评见 README 与 `logs/decontaminated_test_report.json`（运行评估后生成）。

## 1. 目标与边界

Harness 是模型外的确定流程：参数检查、任务路由、固定提示词、受限概率或生成、结果校验、置信度分档、结构化日志。

它解决格式、任务选择、成本限制和拒答，不把 0.6B 变成通用推理模型，也不把新闻情绪解释为股票涨跌预测。

三个 adapter 共用一份基座并同时挂载，每个 LoRA 约 20MB；切换 adapter 不重载基座。实测 4GB 显存可运行，不需要为每个任务启动一个模型进程。

## 2. 实际调用链

```text
text / task_hint / event_type / route_text
        │
        ├─ 参数检查：空正文、非法任务、实体缺少事件类型
        ├─ 路由：显式 task_hint 优先，否则 route_text/body 走关键词规则
        ├─ 长度检查：按当前任务的训练序列预算处理
        ├─ 技能执行：切换对应 LoRA
        ├─ 校验：标签合法性、实体原文约束、格式提醒
        ├─ 判定：auto / hint / abstain
        └─ 输出统一字段并追加 JSONL trace
```

当前只有规则路由和上游显式指定任务；没有实现小模型二级路由。不能识别任务时返回 `need_task`，不擅自猜一个技能。

`route_text` 只表达用户意图，不拼入待分析正文。`status` 表示流程状态，`decision` 表示对模型结果的采用建议，两者不混用。

## 3. 三个技能

| 技能 | adapter | 推理方式 | 输出 |
|---|---|---|---|
| 情绪 | `weights/emotion` | 完整标签受限 Softmax | 积极 / 消极 / 中性 |
| 新闻 | `weights/newscat` | 带固定答案前缀的七标签受限 Softmax | 公司 / 新冠 / 经济 / 行业 / 大盘 / 政策 / 其它 |
| 主体 | `weights/entity` | 默认贪婪生成；投票只在显式实验中调用 | 原文中的事件主体 |

情绪标签 token 由当前 tokenizer 动态计算。`积极`、`消极`必须各为一个 token，`中性`必须为两个 token；不满足时明确报错，不使用别的模型 ID 静默计算。

新闻与情绪不再先自由生成再解析。新闻使用 `以上新闻类别是` 作为训练中见过的前缀；`generation_count=0` 表示没有逐 token 生成，但仍有一次模型前向。

主体生成最多 24 个新 token。原始 token 几何平均保存在 `token_confidence`；触发投票后的采样一致度是另一种尺度，不能混作同一概率。

## 4. 事件类型契约

实体任务需要 `event_type`，缺省时在任何模型推理前返回：

```json
{"status":"need_input","missing":["event_type"],"generation_count":0}
```

给定具体类型时，按训练格式构造指令，例如：

```text
分析以下新闻，抽取信批违规事件相关的主体信息。
```

选择“无”表示新闻不属于预定义类型，仍使用通用指令继续抽取，不是取消任务。通用指令不在实体训练指令中，因此该分支带 `general_event_ood`，最高只给 `hint`。这是明确的分布外降级，不是把通用主体抽取宣称为已训练能力。前 64 条真实配对 smoke 中，具体事件类型为 63/64，通用指令为 42/64，并有 2 条通用预测落在原文外；该 smoke 不代表全量，但足以否定“通用指令可以自动通过”的假设。另一次 CPU 正面新闻 smoke 对“宁德时代发布新一代动力电池……”返回“宁德时代”，`generation_count=1` 且保持 `hint`；这说明功能没有被禁用，但单个成功案例不能替代通用能力评估。

页面事件选项来自训练指令中实际出现的类型，同时保留“其它（手填）”。121 是训练指令模板数量，不是事件类型数量。

## 5. 输入长度

不再给三个任务共用 448 token 的截断线。当前训练序列预算为：

| 任务 | 训练序列上限 | 给输出预留 |
|---|---:|---:|
| 情绪 | 128 | 4 |
| 新闻 | 512 | 16 |
| 主体 | 320 | 24 |

Harness 在完整指令、正文和 chat 模板编码后计算超出量，只截正文，保留任务指令。被截断的结果带 `input_truncated`，最高只给 `hint`。

## 6. 校验与三档决策

拦截项：

- `label_illegal`
- `entity_empty`
- `entity_not_in_text`

降级提醒项：

- `format_multiline`
- `entity_length`
- `entity_punct`
- `entity_multiple`
- `input_truncated`

公司名中的合法括号或空格不应直接拒答。拦截项导致 `abstain`；非致命问题使高置信答案降为 `hint`。

| decision | 含义 |
|---|---|
| `auto` | 当前 adapter 已完成校准、校验通过且达到高置信阈值 |
| `hint` | 可以给候选答案，但应人工核对 |
| `abstain` | 校验失败或置信度落入拒答区 |

`need_input` / `need_task` 是流程未执行，不等同于模型推理后的拒答。

## 7. 去污染评估与阈值

### 固定流程

1. `prepare_eval.py` 按 `str(input).strip()` 排除训练集中出现过的正文。
2. 分类任务排除评估内部标签冲突正文；所有任务去除完全重复的指令/正文/答案组合。
3. 以正文为分组单位固定拆分 `calibration` 和 `test`，同一正文不能跨组。
4. 三个评估脚本先在 calibration 集生成带元数据的结果。
5. `calibrate.py` 只读 calibration 结果，生成 `calibration.json`。
6. 阈值冻结后，才在 test 集执行 `--report-only` 复评。

高置信档的约束为准确率至少 95%、覆盖至少 30%，在满足约束后最大化覆盖；低置信档要求该区间准确率不高于 60%、至少 20 条。找不到合格阈值时不硬设，`θ_hi=1.01` 可表示禁止自动通过。

### 不能把复评包装成全新盲测

这些样本历史上参与过模型和方案选择。去污染复评消除了当前训练/评估正文直接重叠，并隔离了本轮阈值选择，但不能抹去历史选择偏差。最终泛化结论仍需要新增外部时间切分或人工盲测集。

### 权重绑定

Harness 只有在 `calibration.json` 的 adapter 权重 SHA-256 前缀与当前加载权重一致时才启用阈值。缺配置或换权重时带 `threshold_uncalibrated`，最高只给 `hint`。

## 8. 缓存与评估指标

评估缓存不再只存样本下标。缓存身份包括：

- 每条指令、正文和答案的内容哈希及当前选择范围；
- 基座模型标识；
- adapter 配置和权重的内容哈希；
- 提示词版本、推理方式、设备和精度。

更换 `--limit`、分层样本、权重或推理方式都会使用不同缓存。旧的无身份 JSONL 不用于新标定。

实体原始数据是单主体答案，没有多实体集合和 span offset，不能把严格匹配率复制成“实体级 P/R/F1”。当前主指标为严格匹配率，另报包含式宽松匹配、原文外预测率、空预测率及明确标注的字符级辅助指标。

## 9. 自一致性投票（独立复评后默认关闭）

历史 200 条实验中，greedy 为 89.0%，投票为 91.0%；救回 5 条、损失 1 条。McNemar 双侧精确检验 `p=0.21875`，不能据此声称稳定提升，历史触发阈值 0.88 也来自同一小批数据。

本轮在冻结 0.88 触发规则后，对去污染 test 的 609 条重新实验：贪婪 571/609（93.8%），条件投票 560/609（91.9%）；触发 193 条，只救回 3 条、改错 14 条，McNemar 双侧精确检验 `p=0.0127`，显示显著负收益。总生成次数为 1,188，相比 609 次约为 1.95 倍。

因此线上 `Harness()` 默认 `enable_voting=False`，不再自动触发投票。`enable_voting=True` 仅用于显式实验，投票结果最高只给 `hint`；`eval_vote.py` 直接调用采样器复现对照，不依赖线上开关。采样使用可复现种子，保留获选实体的真实原始输出、票数和生成成本。

## 10. 日志、批量与接口

每次响应包含 `request_id`、`trace_id`、正文哈希、adapter/prompt 版本、指令来源与哈希、置信度类型、生成次数、投票明细、决策原因和耗时。日志写入失败会输出到 stderr，不再静默吞掉。

WebUI 提供情绪、新闻、主体和批量任务四页。模型常驻，单 GPU 请求加锁；批量任务逐行释放锁，支持 CSV/XLSX、进度、取消、断点续跑和三列导出。

`Harness(device="auto")` 自动选择 CUDA、MPS 或 CPU，也可通过 CLI `--device` 显式指定。无 GPU 不等于不能运行，但 CPU 长任务耗时会明显增加。

## 11. 验证

```bash
python prepare_eval.py
python -m pytest tests -q
python eval_verbalizer.py --eval-file data/fincuge/decontaminated/emotion_calibration.json --adapter weights/emotion --output logs/eval_emotion_calibration.json
python eval_newscat_softmax.py --eval-file data/fincuge/decontaminated/newscat_calibration.json --adapter weights/newscat --output logs/eval_newscat_calibration.json
python eval_entity.py --eval-file data/fincuge/decontaminated/entity_calibration.json --adapter weights/entity --output logs/eval_entity_calibration.json
python calibrate.py

# 冻结 calibration.json 后才运行 test
python eval_verbalizer.py --eval-file data/fincuge/decontaminated/emotion_test.json --adapter weights/emotion --batch 4 --output logs/eval_emotion_test.json
python eval_newscat_softmax.py --eval-file data/fincuge/decontaminated/newscat_test.json --adapter weights/newscat --output logs/eval_newscat_test.json
python eval_entity.py --eval-file data/fincuge/decontaminated/entity_test.json --adapter weights/entity --output logs/eval_entity_test.json
python calibrate.py --report-only --report emotion=logs/eval_emotion_test.json --report newscat=logs/eval_newscat_test.json --report entity=logs/eval_entity_test.json

# 可选：冻结 0.88 触发规则后的投票对照，不参与上述阈值选择
python eval_vote.py
```

测试不加载模型；真实模型评估单独执行。CI 负责无 GPU 的单元回归，本地验收还必须覆盖真实推理、校验、拒答和批量导出。

当前没有实现自由多轮 Agent、自主工具规划、通用自我反思循环或语义结果缓存；文档中的未来设计不能当作已经交付的功能。
