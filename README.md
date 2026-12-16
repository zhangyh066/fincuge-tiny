# FinCUGE-Tiny

把 Qwen3-0.6B 用 LoRA 微调，做三个中文金融任务：情绪三分类、新闻七分类、从新闻里抽事件主体。

训练全部在一块 GTX 1650（4GB）上完成，每个任务训一轮，峰值显存 1.55GB，单任务不超过 3 小时。

![Python](https://img.shields.io/badge/Python-3.11-blue) ![GPU](https://img.shields.io/badge/GPU-4GB%20VRAM-green) ![License](https://img.shields.io/badge/License-MIT-lightgrey)

**入口**：[权重下载](https://github.com/zhangyh066/fincuge-tiny/releases/tag/v0.1.0) · [本地跑起来](#s11) · [和公开报告对照](#s7)

![results](assets/results.svg)

数据来自 FinCUGE 的指令化版本。2026-12-16 审计发现原始训练/评估存在正文重叠，旧全量分数不再作为当前能力结论；现在使用去污染 calibration/test 流程，校准与复评分离。

## 目录

1. [项目背景](#s1)
2. [技术栈选型](#s2)
3. [核心功能](#s3)
4. [结果](#s4)
5. [实现思路](#s5)
6. [踩坑与优化](#s6)
7. [和公开报告的对照](#s7)
8. [更新](#s8)
9. [预训练权重](#s9)
10. [安装](#s10)
11. [快速开始](#s11)
12. [数据](#s12)
13. [三个任务](#s13)
14. [Agent harness](#s14)
15. [为什么能塞进 4GB](#s15)
16. [目录结构](#s16)
17. [文档](#s17)
18. [Roadmap](#s18)
19. [引用](#s19)
20. [许可](#s20)

<a id="s1"></a>

## 项目背景

金融文本分析有个绕不开的三角：想要大模型的语言能力，数据不能出内网，按调用量付费又很贵。前两条否掉了公有 API，第三条否掉了自建大模型，一个 7B 的金融专用模型，光权重就 14GB。

这个项目验证一个更窄的问题：**任务足够窄的时候，一张 4GB 的消费级显卡能不能做出可用的结果。**

结论是可以。三个任务全部在 GTX 1650（4GB）上完成训练与推理，单任务 3 小时以内，峰值显存 1.55GB。

<a id="s2"></a>

## 技术栈选型

每个环节都选了"能塞进 4GB、并且能被验证"的最简方案，右边是被否掉的备选和原因。

| 环节 | 选择 | 备选 | 为什么不选备选 |
|---|---|---|---|
| 基座模型 | Qwen3-0.6B | Qwen2.5-0.5B / 1.7B / 7B 级 | 0.5B 中文指令跟随明显弱；1.7B 在 4GB 上只能 batch 1、训练时长翻倍；7B 权重 14GB 装不下 |
| 微调方式 | LoRA（r=8，挂 7 个模块） | 全参微调 / QLoRA | 全参要 8GB 以上；QLoRA 的 4bit 算子在 Turing（sm_75）上不稳且更慢 |
| 训练框架 | 手写训练循环 `train_sft.py` | LLaMA-Factory / Unsloth | 两者默认配置在 4GB 上直接 OOM；"只对答案 token 算 loss"这类改动要能钻进训练循环内部 |
| 情绪评估 | 受限 softmax | 生成式 + 后解析 | 情绪答案有 15 种句式，生成式要额外处理格式噪声；受限 softmax 一次前向同时给出标签和置信度 |
| 任务路由 | 关键词 + 24 条回归集 | 小型分类器 / LLM 路由 | 三任务关键词差异大，分类器要额外标注；0.6B 自己做路由不可靠 |
| 实体低置信 | 默认单次贪婪；投票仅显式实验 | 默认三次采样投票 | 去污染复评中投票 91.9% vs 贪婪 93.8%，负收益显著（p=0.0127），因此默认关闭 |

<a id="s3"></a>

## 核心功能

三个任务共用一份基座权重，按请求切换适配器，每个 LoRA 约 20MB。

- **情绪三分类**：积极 / 消极 / 中性，同时输出三类概率
- **新闻七分类**：公司 / 新冠 / 经济 / 行业 / 大盘 / 政策 / 其它
- **事件主体抽取**：从新闻里抽出事件主体，输出严格约束在原文范围内

模型之外还有一层判定，每个结果都带结论：`有把握` 直接用、`建议核对` 提示存疑、`拒答` 说明原因。业务侧拿到的不只是一个答案，还有"这个答案能不能信"。

![情绪分类](assets/webui-emotion.png)

![新闻七分类](assets/webui-newscat.png)

![事件主体抽取](assets/webui-entity.png)

<a id="s4"></a>

## 结果

**2026-12-16 去污染复评；使用原有固定权重，没有重训。**阈值只在 calibration 集选择，以下数字来自冻结配置后的 test 集。原始 76.3% / 89.7% / 86.1% 存在训练正文重叠，已撤回为泛化结论，不与下表计算提升幅度。

| 任务 | test 条数 | 主指标 | 补充指标 |
|---|---:|---:|---|
| 情绪三分类 | 448 | **Accuracy 79.2%** | Weighted-F1 0.783；Macro-F1 0.704 |
| 新闻七分类 | 434 | **Accuracy 88.9%** | 平均 581ms/条 |
| 事件主体抽取 | 609 | **严格匹配 93.8%** | 宽松匹配 95.9%；字符级 F1 0.955 |

冻结阈值后的置信度分档如下。这里只按置信度统计，线上还会应用格式校验和通用事件 OOD 降级；实体投票已默认关闭：

| 任务 | θ_hi / θ_lo | 自动档条数 / 覆盖 | 自动档准确率 | 低置信拒答率 / 区间准确率 |
|---|---|---:|---:|---:|
| 情绪 | 0.85 / 0.75 | 237 / 52.9% | 94.9% | 36.4% / 56.4% |
| 新闻 | 0.68 / 0.46 | 343 / 79.0% | 95.3% | 3.7% / 68.8% |
| 实体 | 0.87 / 0.85 | 506 / 83.1% | 96.4% | 4.9% / 86.7% |

需要注意：

- 情绪中性类仍是短板：F1 0.535、召回 47.2%，不能只看整体 Accuracy。
- 新闻与实体的低置信区间在复评中分别有 68.8% / 86.7% 准确率，高于校准时的 ≤60% 目标；不能将这些区间宣传为“基本全错”。拒答虽然保守，但会损失可用覆盖，需要新增独立数据继续检查。
- 字符级 F1 只是边界错误的辅助指标，不是实体级论文口径。实体原文外预测率与空预测率在本复评集中均为 0。
- 逐条映射旧缓存验证：新闻 434/434、实体 609/609 预测一致，权重哈希相同；情绪 447/448 一致，唯一变化是低置信边界样本，新旧结果均会拒答。分数变化主要来自样本构成，而非换权重。
- 这些样本历史上参与过方案选择；本结果对应当前去污染复评协议，样本范围和运行方式见本节说明。

完整明细在 `logs/decontaminated_test_report.json`，切分规则与哈希见 `data/fincuge/decontaminated/manifest.json`，运行命令见 `AGENT_HARNESS.md`。

<a id="s5"></a>

## 实现思路

![整体架构](assets/arch.svg)

分五层，每层都能单独验证、单独替换：

- **数据层**：FinCUGE 三个任务转成 alpaca 三字段；新闻从 15 类并成 7 类；训练默认排除评估正文，评估另做去污染 calibration/test 切分
- **训练层**：LoRA 只训 0.84% 参数，只对答案 token 算 loss，配梯度累积与梯度检查点，峰值显存压到 1.55GB
- **评测层**：分类使用受限 Softmax；实体报告严格/宽松匹配、原文外预测率及明确标注的字符级辅助指标
- **外壳层**：路由 → 校验 → 三档判定 → 单行日志；投票只在独立实验中显式调用；阈值只在 calibration 集选择，并与权重哈希绑定
- **前端**：四个标签页（三任务 + 批量任务），加一个命令行交互模式，网页只依赖 Python 标准库

四个关键设计，具体收益在下一节：

1. **只对答案 token 算 loss**：`lm_head` 不再输出整段序列，省约 600MB，这是 4GB 卡能跑起来的前提
2. **提示词拼装单一真源**：训练和评估共用同一个函数，避免"训练一种格式、评估另一种"的系统性掉分
3. **校验分拦截与提醒两级**：致命问题（标签非法、实体不在原文）才拒答，格式瑕疵只降级为"建议核对"
4. **默认不投票**：独立复评发现投票负收益，线上回到单次贪婪；实验仍保留固定种子、票数、原始输出和生成成本记录

<a id="s6"></a>

## 踩坑与优化

这一节记两件事：踩过的坑怎么修的，以及做过哪些优化（包括被数据否掉的）。

### 踩过的坑

| 现象 | 根因 | 处理 |
|---|---|---|
| 评估分数比预期低 5~10 个点 | 训练与评估的提示词拼装不一致（一个用 `\n`、一个用 `\n\n文本：`） | 抽出 `prompt_util.py` 作为唯一真源，两边都调它 |
| 公司名带括号的样本被直接拒答 | 校验把括号当成"多余标点"判为格式违规 | 校验分两级：致命问题才拦截，格式瑕疵降级为"建议核对"，自检从 49/50 回到 50/50 |
| batch 16 直接 OOM，但显存看着还有 | 注意力中间激活峰值叠上显存碎片 | batch 降到 4，并加 `expandable_segments` |
| 长新闻静默超长，准确率莫名下降 | 输入超过训练最大长度被截断，但没有任何提示 | 按任务训练序列预算截断正文，打 `input_truncated` 并降为建议核对 |
| 训练跑到一半进程消失 | 长任务被终端回收 | 每 300 步落盘断点、日志逐行 flush，中断后可续跑 |

### 训练侧

| 改动 | 效果 |
|---|---|
| 只对答案 token 算 loss | lm_head 不再输出整段序列，省约 600MB，4GB 卡才跑得起来 |
| LoRA r=8 挂 7 个模块 | 可训练参数 0.84%（5.05M / 601M），优化器状态只占几 MB |
| 序列长度按数据 P99 定 | 实体 P99=201，用 320 而不是 512：省三分之一时间，只丢 27 条（0.23%） |
| 训练验证修正 | 旧版情绪/新闻命令切走 10% 却不验证；现在分类必须传 val_words，实体走独立指标，训练/验证按正文隔离 |
| 提示词唯一真源 | 修掉"训练用 `\n`、评估用 `\n\n文本：`"的历史不一致，这类错会系统性压低 5~10 个点 |

### 评估侧

| 改动 | 效果 |
|---|---|
| 受限 softmax 评估情绪 | 一次前向读三类概率，450 → 229 ms/条，顺带得到置信度 |
| 实体指标纠错 | 严格匹配 / 宽松匹配 / 原文外预测率；字符级 P/R/F1 只作辅助，不把严格匹配复制成“实体级 P/R/F1” |
| 断点续跑 | 结果逐批落盘，被系统掐断后重跑同一条命令自动接着来 |

### 外壳侧

| 改动 | 效果 |
|---|---|
| 关键词路由 + 24 条回归集 | 实测 81.8% → 100%，`tests/test_routing.py` 秒级可跑 |
| 三档判定 + 阈值标定 | 只在去污染 calibration 集定阈值，test 集只读复评；权重变化后自动回到未标定状态 |
| 独立复评否决投票 | 去污染 test 中投票 91.9% vs 贪婪 93.8%，p=0.0127；默认关闭，实验保留完整票数与成本记录 |
| 校验分「拦截 / 提醒」两级 | 公司名带括号曾被当成标点违规误拒，改分级后自检从 49/50 回到 50/50 |
| 输入长度保护 | 按任务 128/512/320 的训练序列预算截断正文，打 `input_truncated`，不再三任务共用 448 |
| 单行 trace | 每次调用记录路由依据、置信度、决策、flags、耗时，出问题能定位到哪一步 |

### 前端

网页版不是简单包一层输入框，几个设计选择都是有原因的：

| 设计 | 为什么这么做 |
|---|---|
| **四个标签页**（三个单条任务 + 批量任务），而不是一个输入框自动判断 | 用户不用记任务名，也不用猜"它会不会判错任务"。标签页直接把任务固定下来，页面调接口时显式传 task_hint；关键词路由仍然留在 API 和命令行版里 |
| 实体页把**事件类型做成下拉**（14 个实际出现的类型 + 无 + 其它手填） | 121 是训练指令模板数，不是事件类型数。具体类型用于限定抽取；“无”仍继续通用抽取，但因该指令未训练，强制建议核对 |
| 结果卡片**三种颜色**：绿=有把握、黄=建议核对、红=拒答 | 直接映射 harness 的三档判定，不让用户去理解"置信度 0.67 意味着什么" |
| 情绪页画**三条概率条** | 能看出模型是不是在犹豫（比如 0.51 / 0.49）；只给一个标签看不出这个信息 |
| flags 显示成**小标签** | `voted`（走了三次投票）、`input_truncated`（超过该任务训练序列预算）、`entity_not_in_text`（抽到的主体不在原文）——这些是排查问题的第一手线索 |
| **纯标准库** `http.server`，不引入 gradio / streamlit | 少装 200MB 依赖，少一堆版本冲突；功能上完全够用 |
| 模型**只加载一次** + 推理加锁 | 页面每次请求不用重载 1.2GB 模型；多个标签页同时点也不会把 GPU 状态搞乱 |
| 启动器用 `%~dp0` 相对路径 | 别人 clone 到任何盘、任何目录，双击 `start_webui.bat` 都能跑 |
| 截图**自动化**（`make_screenshot.py` + Edge 无头模式） | README 里的三张图是 `?demo=` 参数触发真实推理后截的，不是画的示意图；接口或样式改了重跑一次脚本就能更新 |

### 试过但否掉的（都是数据说话，不是感觉）

| 方向 | 结果 |
|---|---|
| Verbalizer（答案只留标签词重训） | 76.3% vs 75.2%，只高 1.1pp，在噪声范围内，结案 |
| 实体候选重排（规则版 / 词典版） | 86.1% → 71.7% / 72.1%，负收益。词典覆盖只有 74%，强行替换会把对的改错 |
| 实体别名归一化 | 严格匹配 86.13% → 86.20%，只救回 1 条，不值得改判分口径 |
| few-shot / 改提示词措辞 | 70.8% → 60.8%，0.6B 对上下文里的措辞极敏感 |
| 投票后"取最长子串" | 91.0% → 90.5%，反而更差。已记录为一个已知失效模式：投票可能把长名字投成短名（`某某平台` → `某某`） |

<a id="s7"></a>

## 和公开报告的数值对照

以下统一按数值从高到低展示。公开分数取自 [Golden Touchstone 论文](https://arxiv.org/html/2411.06272v1) Table 6，中文评估使用 validation；本项目使用本次去污染复评结果。

| 任务 | 本项目新结果 | 公开结果示例 |
|---|---:|---|
| 情绪三分类 | **Weighted-F1 0.7828** | Touchstone-GPT 0.7888 |
| 事件主体抽取 | **严格匹配 0.9376** | Touchstone-GPT ORMACC 0.9074 |
| 新闻分类 | **Accuracy 0.8894（7 类）** | Touchstone-GPT ORMACC 0.8360（15 类） |

### 情绪三分类 · FinFE-CN · Weighted-F1

![情绪三分类与公开模型数值对照](assets/compare-emotion.svg)

图中 Touchstone-GPT 为 0.7888，本项目为 0.7828，其后是 GPT-4o 0.6593、Qwen2-7B-Instruct 0.6274 等。本项目三类 F1 为：积极 0.883 / 消极 0.695 / 中性 0.535。

### 新闻分类 · FinNL-CN · 数值对照

![新闻分类与公开模型数值对照](assets/compare-newscat.svg)

本项目使用 7 类、434 条去污染复评，Accuracy 为 0.8894；公开结果使用 15 类，图中以 ORMACC 标注。

### 事件主体抽取 · FinESE-CN · 数值对照

![事件主体抽取与公开模型数值对照](assets/compare-entity.svg)

本项目使用 609 条去污染复评，严格匹配为 0.9376；公开结果使用论文 ORMACC，图中保留各模型原始报告数值。

图中本项目样本数为情绪 448、新闻 434、主体 609；公开结果为论文报告值。实体任务的本项目严格匹配与公开 ORMACC、新闻任务的本项目 Accuracy 与公开 ORMACC 分别保留原名称，便于区分。

<a id="s8"></a>

## 更新

- **2026-12-16** 审计修复：新增去污染 calibration/test、权重绑定阈值、内容寻址缓存、训练随机种子和分类验证强制检查；实体指标不再伪称独立 P/R/F1。修复本机路径硬编码、设备自动选择、事件选项与新闻标定路径；投票复评显示负收益后默认关闭。三任务去污染复评为 79.2% / 88.9% / 93.8%（严格匹配），口径与限制见[结果](#s4)。新增 CI、44 项单元测试和标准 PEFT 发布包，ZIP 已上传 Release v0.1.0；旧散文件仅保留作历史追溯。
- **2026-11-11** 新闻七分类接入带训练前缀的受限 Softmax，支持单 token 一次前向与多 token 批量回退；全量 884 条准确率 89.7%、平均 580ms，重新标定高置信阈值并保留未标定降级逻辑。新增独立评估脚本和测试，当时 pytest 为 26 passed、5 subtests passed；最新测试数见目录结构。
- **2026-11-05** 新增 CSV/XLSX 批量任务：流式处理、后台进度、取消与断点续跑，结果固定保存到 `batch_results/` 并支持下载和打开所在文件夹；输出三列与单条判定语义一致。完善实体缺参及“无”事件处理，补齐投票成本、置信度类型和请求版本追踪。新增 21 条单元测试，并完成真实三任务上传/下载验证。
- **2026-10-29** 三个任务跑完；补上 agent harness（路由 + 校验 + 拒答）。主体抽取 1,464 条测试里没有一次编造公司名。
- **2026-10-28** 情绪用 16,157 条全量重训，原答案句式版 75.2%；把答案压成只有标签词的 Verbalizer 版 76.3%，随仓库发布的是后者。
- **2026-10-27** 新闻七分类 89.7%，零样本基座 26.4%。

<a id="s9"></a>

## 预训练权重

三个 adapter 使用标准 PEFT 目录；每份 `adapter_model.safetensors` 约 20MB。**推荐下载 [标准 PEFT ZIP](https://github.com/zhangyh066/fincuge-tiny/releases/download/v0.1.0/fincuge-tiny-adapters-v0.1.0-peft.zip)**（53.5 MiB）。本地也可用 `dist/fincuge-tiny-adapters-v0.1.0-peft.zip`，或重新打包并校验：

```
python export_release.py
```

| 解压目录 | 必需文件 | 任务 |
|---|---|---|
| `emotion/` | `adapter_config.json` + `adapter_model.safetensors` | 情绪三分类 |
| `newscat/` | `adapter_config.json` + `adapter_model.safetensors` | 新闻七分类 |
| `entity/` | `adapter_config.json` + `adapter_model.safetensors` | 事件主体抽取 |

将三个目录放到 `weights/`，配置中的基座统一为 `Qwen/Qwen3-0.6B`。[Release v0.1.0](https://github.com/zhangyh066/fincuge-tiny/releases/tag/v0.1.0) 已包含标准 ZIP。旧版带任务前缀的六个散文件仅保留作历史追溯，新用户请直接使用 ZIP，无需手动改名。

`harness.py` 会自动在 `weights/{emotion,newscat,entity}` 下找权重，放好了就能直接用：

```python
from harness import Harness

h = Harness()
h.answer("这家公司业绩暴雷，投资者情绪一片悲观")
```

只想自己训练的话可以跳过这一节，脚本会从零训出同样的 adapter。

<a id="s10"></a>

## 安装

```
pip install -r requirements.txt
```

开发与回归测试额外安装 `requirements-dev.txt`，然后运行：

```
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

新闻受限 Softmax 的全量评估单独运行（`--limit 8` 可先 smoke，空 `--adapter` 可测零样本基座）：

```
python eval_newscat_softmax.py --output logs/eval_newscat_softmax_full.json
```

torch 要按本机 CUDA 版本装，例如 `pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118`。

基线模型默认读项目内的 `models/Qwen3-0.6B`，本地没有就使用 HuggingFace 模型 ID `Qwen/Qwen3-0.6B`；也可用环境变量 `QWEN_MODEL` 指定。训练、评估和 Harness 均支持 `--device auto`，没有 CUDA 时可选 CPU，支持 MPS 的设备也会被探测。

<a id="s11"></a>

## 快速开始

数据就在仓库里。以情绪任务为例，训练默认剔除原始评估正文、去重并固定随机种子；分类验证必须显式提供标签词：

```
python prepare_eval.py
python train_sft.py --data_path data/fincuge/emotion_train.json --num_samples 0 \
  --seq_len 128 --batch_size 2 --grad_accum 4 --epochs 1 --fast_loss 1 \
  --val_words 积极,消极,中性 --val_metric label --seed 42 \
  --out out/adapter-emotion
python eval_verbalizer.py --limit 12 --adapter out/adapter-emotion --batch 4
```

最后一条是分层 smoke，不是完整复评。完整校准与复评命令见 [Agent harness](#s14) 和 `AGENT_HARNESS.md`。训练时长会随去重后样本数与设备变化，不沿用旧用时承诺。

`out/adapter-emotion` 保存最后一轮；有有效验证结果时才生成 `_best`；达到 `--save_every` 的更新步数时才生成 `_ckpt`。明确设置 `--val_ratio 0` 表示不验证、不生成 `_best`，不再静默扣掉 10% 数据。

另外两个任务的命令在下面各自段落中。

<a id="s12"></a>

## 数据

`data/fincuge/` 下共约 15MB，已经转成 alpaca 三字段格式，clone 下来可以直接训，不用另外下载数据集。

以下是**原始文件规模**，不是可直接引用的无泄漏评估结果：

| 任务 | 原始训练集 | 原始评估集 | 数据文件 |
|---|---|---|---|
| 情绪三分类 | 16,157 | 2,020 | `emotion_train.json` / `emotion_eval.json` |
| 情绪（Verbalizer 版） | 16,157 | 2,020 | `emotion_vb_train.json` / `emotion_vb_eval.json` |
| 新闻七分类 | 7,071 | 884 | `newscat7_train.json` / `newscat7_eval.json` |
| 事件主体抽取 | 11,752 | 1,464 | `entity_train.json` / `entity_eval.json` |

`prepare_eval.py` 保留原始文件，另生成 `decontaminated/`。按正文排除训练重叠、处理冲突和重复后：

| 任务 | 删除的训练重叠行 | 去污染评估行 | calibration / test |
|---|---:|---:|---:|
| 情绪 | 1,097 | 904（845 个唯一正文） | 456 / 448 |
| 新闻 | 8 | 872（872 个唯一正文） | 438 / 434 |
| 实体 | 241 | 1,221（1,212 个唯一正文） | 612 / 609 |

同一正文不会跨 calibration 和 test。新闻另删 4 条完全重复；情绪另处理 9 个内部标签冲突正文和 1 条重复；实体另处理 1 个同指令冲突正文。精确规则、源文件哈希和标签分布见 `data/fincuge/decontaminated/manifest.json`。该复评集历史上参与过方案选择，仍不等同全新外部盲测。

```json
{
  "instruction": "判断以下句子的情感属性。",
  "input": "该公司一季度净利润同比增长三成。",
  "output": "积极"
}
```

这些文件由 FinCUGE 原始数据转换而来，版权归 BBT-Fin / FinCUGE 原项目，放在这里只为便于复现，请遵循原项目许可，勿作商用。需要从原始数据重做时再执行 `prepare_fincuge.py` 和 `prepare_newscat7.py`。

早期筛选数据时用过的第三方语料（LIMA、COIG-PC、CAIL2018、中文 Alpaca 51k）没放进仓库，各自的下载地址见 [data/SOURCES.md](data/SOURCES.md)。

<a id="s13"></a>

## 三个任务

### 情绪三分类

训练 16,157 条，评估 2,020 条（积极 886 / 消极 574 / 中性 560）。

|                                                                                                                              |                                                 |
| ---------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| 这份数据的答案有 15 种句式（"积极。"、"该文本情感是积极的。"……），生成文本再解析容易踩格式的坑。这里改成直接读三个标签 token 的概率：一次前向拿到 P(积极)、P(消极)、P(中)，再把"中"接到输入末尾补一次得到 P(性 | 中)，两者相乘就是 P(中性)，最后在三类内归一化。评估只要一次前向，置信度也顺便有了。 |

```
python train_sft.py --data_path data/fincuge/emotion_train.json --num_samples 0 \
  --seq_len 128 --batch_size 2 --grad_accum 4 --epochs 1 --fast_loss 1 \
  --val_words 积极,消极,中性 --val_metric label --out out/adapter-emotion
python eval_verbalizer.py --limit 12 --adapter out/adapter-emotion --batch 4
```

另外做了一个对照：把答案压成只剩"积极/消极/中性"再训一版（`emotion_vb_train.json`），得 76.3%，只高 1.1 个百分点，在噪声范围内。瓶颈不在答案格式。

### 新闻七分类

训练 7,071 条，评估 884 条。

原始 FinCUGE 是 15 类，这里用 `prepare_newscat7.py` 并成 7 类：公司、新冠、经济、行业、大盘、政策、其它。生成式输出，答案解析时按类别词的别名匹配（"个股"算公司，"疫情"算新冠）。

```
python prepare_newscat7.py
python train_sft.py --data_path data/fincuge/newscat7_train.json --num_samples 0 \
  --seq_len 512 --batch_size 2 --grad_accum 4 --epochs 1 --fast_loss 1 \
  --val_words 公司,新冠,经济,行业,大盘,政策,其它 --val_metric label \
  --out out/adapter-newscat
python eval_newscat_softmax.py --adapter out/adapter-newscat --limit 12
# 旧生成式对照：python eval_multi.py --task newscat7 --adapter out/adapter-newscat
```

### 事件主体抽取

训练 11,752 条，评估 1,464 条。

这是生成任务：答案是一句话加一个主体（"所属信批违规事件的金融主体是××。"），训练集有 103 种模板。评估时从生成文本里抽出主体（规则是取最后一个"是"或"："之后的内容、去标点），再跟金标比实体。

```
python train_sft.py --data_path data/fincuge/entity_train.json --num_samples 0 \
  --seq_len 320 --batch_size 2 --grad_accum 4 --epochs 1 --fast_loss 1 \
  --out out/adapter-entity --val_metric entity --val_limit 200
python eval_entity.py --adapter out/adapter-entity --limit 12
```

历史原始集曾报告严格匹配 86.1%、宽松匹配 89.2%，但该集包含 241 条训练重叠正文，不能继续作为泛化结论。旧版把严格匹配率复制成“实体级 P/R/F1”也是错误的；新脚本将字符级指标明确标为辅助，主结果见上方去污染复评表。候选重排与别名归一化仍只是历史失败实验。

<a id="s14"></a>

## Agent harness

三个 adapter 可以挂在同一个基座上，由一个外壳调度：判断该用哪个技能，按固定模板调用，校验输出，没把握就说不知道。

```
输入 → 参数检查 → 清洗 → 路由 → 技能执行 → 校验 → 三档判定 → 输出
                                  ↓
                         实体默认单次贪婪；投票仅用于显式实验
```

```python
from harness import Harness

h = Harness()
h.answer("这家公司业绩暴雷，投资者一片悲观", task_hint="emotion")
# {'status': 'completed', 'task': 'emotion', 'answer': '消极',
#  'confidence': 0.922, 'decision': 'auto', 'flags': [], 'latency_ms': 1047}
```

三个 adapter 同时驻留（每个 LoRA 约 20MB），切换不重载。端到端延迟：情绪约 1.0s、新闻约 0.8s、主体抽取约 1.2~1.4s。

| decision  | 含义      | 触发条件             |
| --------- | ------- | ---------------- |
| `auto`    | 直接采用    | 未投票、校验通过且置信度 ≥ 阈值 |
| `hint`    | 给出但标注存疑 | 置信度中等、存在非致命瑕疵，或走了投票 |
| `abstain` | 拒答并说明原因 | 标签非法、实体为空、实体不在原文或置信度过低 |

`status` 与 `decision` 分开：`need_input` / `need_task` 表示缺参数或缺任务，`completed` 表示已执行模型流程。实体任务缺少 `event_type` 时不会进入推理；明确选择 `event_type="无"` 表示新闻不属于预定义事件类型，将使用通用指令继续抽取一般事件主体；该指令不在实体训练集中，因此结果带 `general_event_ood` 并强制 `hint`，不自动通过。真实配对 smoke（前 64 条，非全量指标）中，具体事件类型为 63/64，通用指令为 42/64，且通用结果有 2 条落在原文外；通用主体能力仍需专门数据训练，不能视为已解决。API 也可用 `route_text` 单独传任务问法，避免它混入待处理正文。

**网页版（推荐）**：三个单条任务标签页分别对应情绪、新闻分类、主体抽取，另有批量任务页；实体页在下拉里选事件类型即可。

```bash
# Windows：双击 start_webui.bat，或
python webui.py
# Linux / macOS
python webui.py --port 7860
```

浏览器打开 `127.0.0.1:7860`。纯标准库实现，不依赖 gradio / streamlit；模型只在启动时加载一次。

界面截图见[核心功能](#s3)。

**命令行版**：`python harness.py --chat`，敲文本回车，看任务、答案、置信度和决策。

每次调用写一行日志到 `logs/harness_trace.jsonl`，含唯一请求 ID、完整正文哈希、adapter/prompt 版本、路由依据、置信度类型、投票明细、决策原因和耗时。设计细节见 [AGENT\_HARNESS.md](AGENT_HARNESS.md)。

### 实体投票：独立复评后默认关闭

历史原始集 200 条曾从 89.0% 升到 91.0%，但阈值也从同批数据选择，且救回 5 条、损失 1 条的 McNemar 双侧精确检验只有 `p=0.21875`，不足以证明收益。

本轮保留历史 0.88 触发规则，在去污染 test 的 609 条上重新实验：

| 指标 | 结果 |
|---|---:|
| 单次贪婪 | **571/609 = 93.8%** |
| 低置信时投票 | **560/609 = 91.9%** |
| 触发率 | 193/609 = 31.7% |
| 救回 / 损失 | 3 / 14 条 |
| McNemar 双侧精确检验 | **p=0.0127（负收益）** |
| 总生成次数 | 1,188，相比 609 次约为 1.95× |

因此 `Harness()` 默认 `enable_voting=False`，线上只执行一次贪婪生成。`enable_voting=True` 仅用于显式实验，投票结果仍最高只给 `hint`；`eval_vote.py` 可复现上表，明细为 `logs/eval_entity_vote_test.json`。投票一致度是采样一致度，不与原始 token 置信度混用。

### CSV / XLSX 批量任务

WebUI 的“批量任务”标签页支持选择文件并上传执行。输入只读取第一列，可选“首行是表头”；一个文件使用同一个任务，实体任务共用所选事件类型。几万行采用流式读取和逐行断点，不需要一次性载入内存。

输出与输入格式一致，固定为三列：`数据内容 / 结果 / 判定`。判定与单条页面一致：`有把握 / 建议核对 / 拒答`，另有`需要补充 / 处理失败`；取消后未处理的行标为`未处理`。实体事件类型选择“无”时会继续通用主体抽取，并正常输出上述判定。

- 任务在后台单 GPU 队列执行，支持进度、实际速度、ETA、取消和手动续跑。
- 每行结果写入本地断点，服务重启后任务变为 `interrupted`，不会擅自自动恢复长任务。
- 正式结果固定保存到项目的 `batch_results/`，完成后页面显示完整路径，并支持下载、复制路径和打开所在文件夹。
- 上传文件、断点和结果均被 Git 忽略；CSV 使用 UTF-8-SIG，导出包含公式注入防护。
- 小样本实测吞吐约为情绪 4.64、新闻 1.34、实体 0.82 条/秒；5 万条约需 3.0 / 10.4 / 16.9 小时，实体频繁投票时更慢，以页面实际 ETA 为准。

<a id="s15"></a>

## 为什么能塞进 4GB

三件事一起做才够：

| 手段                | 效果                              |
| ----------------- | ------------------------------- |
| 只对答案 token 算 loss | lm_head 不再输出整段序列，省约 600MB       |
| LoRA r=8，挂 7 个模块  | 可训练参数 0.84%，优化器状态只占几 MB         |
| 序列长度按数据 P99 定     | 主体抽取 P99 只有 201 token，不必按 512 跑 |

配合 batch 2、梯度累积 4、梯度检查点，稳定跑在 1.55GB。实现上主要在 `train_sft.py` 的 `answer_only_loss()` 和 `--fast_loss` 开关。

<a id="s16"></a>

## 目录结构

```
.
├── train_sft.py         # 训练：去污染、固定种子、有效验证 + LoRA
├── runtime_config.py    # 项目路径、设备选择与动态情绪 token
├── eval_protocol.py     # 样本身份、缓存隔离与结果元数据
├── prepare_eval.py      # 去污染 calibration/test 固定切分
├── export_release.py    # 标准 PEFT 三目录 ZIP 打包与校验
├── prompt_util.py       # 提示词拼装的唯一真源
├── eval_verbalizer.py   # 情绪评估：受限 softmax
├── eval_multi.py        # 新闻生成式对照评估：生成 + 标签别名解析
├── restricted_softmax.py # 单 token 一次前向 / 多 token 批量标签概率
├── eval_newscat_softmax.py # 新闻受限 Softmax 独立全量评估
├── eval_entity.py       # 主体抽取：严格/宽松匹配 + 字符级辅助指标
├── eval_vote.py         # 冻结策略后的实体投票独立复评与精确检验
├── harness.py           # Agent 外壳：路由 + 校验 + 三档判定 + 日志
├── calibrate.py         # 仅 calibration 定阈值，test 只读复评
├── batch_io.py           # 批量 CSV/XLSX 流式读取与三列导出
├── batch_runner.py       # 后台队列、断点、取消续跑与结果保存
├── tests/               # 44 项单元测试 + 4 个子测试（不加载模型）
├── data/fincuge/        # 三个任务的数据（约 15MB）
└── assets/results.svg   # 结果图
```

<a id="s17"></a>

## 文档

- [Agent harness 设计](AGENT_HARNESS.md)：六层结构、校验规则、阈值定法、重试策略
- [对标成熟方案与提升空间](docs/agent-对标与提升.md)：级联决策、约束解码、置信度校准，以及我们还差什么
- [数据来源](data/SOURCES.md)：仓库内的数据和没放进来的第三方语料各来自哪里

<a id="s18"></a>

## Roadmap

- [x] 标准 PEFT ZIP 已发布到 Release v0.1.0；旧六个散附件仅保留作历史追溯
- [x] 投票完成去污染复评：负收益显著（p=0.0127），线上默认关闭，实验入口保留
- [x] 新闻受限 Softmax：固定训练答案前缀，一次前向返回七类概率；新旧结果分开保存
- [x] 去污染 calibration/test、权重绑定阈值、内容寻址缓存与无 GPU 单元测试 CI
- [x] CSV/XLSX 批量任务：流式处理、断点续跑、取消、下载与固定结果目录
- [ ] 分类微批推理：在不改变单条结果的前提下提高批量吞吐
- [ ] 补 FinESE 官方测试集（1,782 条），本项目用的是 1,464 条

<a id="s19"></a>

## 引用

```bibtex
@article{lu2023bbt,
  title={BBT-Fin: Comprehensive Construction of Chinese Financial Domain Pre-trained Language Model, Corpus and Benchmark},
  author={Lu, Dakuan and Wu, Hengkui and Liang, Jiaqing and Xu, Yipei and He, Qianyu and Geng, Yipeng and Han, Mengkun and Xin, Yingsi and Xiao, Yanghua},
  journal={arXiv preprint arXiv:2302.09432},
  year={2023}
}

@article{yang2023fingpt,
  title={FinGPT: Open-Source Financial Large Language Models},
  author={Yang, Hongyang and Liu, Xiao-Yang and Wang, Christina Dan},
  journal={arXiv preprint arXiv:2306.06031},
  year={2023}
}
```

<a id="s20"></a>

## 许可

代码 MIT，见 [LICENSE](LICENSE)。

`data/fincuge/` 下的数据由 FinCUGE 原始数据转换而来，版权归 BBT-Fin / FinCUGE 原项目所有，放在仓库里只为便于复现，请遵循原项目许可，勿作商用。如果原作者认为不妥，可以提 issue，会立即移除。

基线模型 Qwen3-0.6B 遵循其自身许可。
