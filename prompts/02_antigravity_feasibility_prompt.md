# 阶段二：交给 Antigravity Agent 的“魔鬼审稿人”精筛与定题提示词

> **使用前置条件**：
> 1. 你已经用阶段一提示词跑完 Gemini Deep Research，并将它的完整输出粘贴保存在了 `docs/research/01_deep_research_raw.md`。
> 2. （推荐）在 Antigravity 中安装了官方 **Scientific Literature** 文献检索插件，方便 Agent 自动交叉核验 DOI 与最新预印本撞车情况。
> 3. 在 Antigravity 中新建一个专门的文献调研会话（建议选择 `wt-lit` Worktree 或开启 New worktree mode），把下方代码块直接发给 Agent。

---

```markdown
请先完整阅读仓库中的 @[AGENTS.md](AGENTS.md) 与刚刚由外部深度检索生成的初步调研报告 @[docs/research/01_deep_research_raw.md](docs/research/01_deep_research_raw.md)。

你现在的角色是 **Elsevier 交叉顶刊（DSS / ESWA / IJAIS）的严苛副主编（Associate Editor）兼数据工程架构师**。我的硬性边界是：**“审计硕士 + 数科本科”、“主力使用 CSMAR/CNRDS/Wind 现成子库（可选 SEC EDGAR 免费数据做轻量级外部验证）”、“Mac + Windows RTX 3050 + Google Colab (AI Pro) 三端算力”、“必须在 3–4 个月内完成高质量英文 LaTeX 初稿”**。

请对 `01_deep_research_raw.md` 中提出的文献与候选题目执行一次严格的 **“二次核验、排雷精筛与实验蓝图定稿”**，具体执行以下 4 步任务：

### 任务 1：文献真实性与撞车风险核查（Anti-Hallucination & Novelty Check）
1. 使用你的联网检索工具（及 Scientific Literature 插件，如可用），抽检报告中Top候选方案所依赖的核心锚定文献是否真实存在（核对标题、期刊、年份、DOI），标记并剔除任何疑似幻觉或错引的文献。
2. 针对报告中的 Top 5 候选题目，实时检索 2024–2026 年最新发表论文与 SSRN/arXiv 预印本，检查是否存在 **“高度撞车（别人刚刚用几乎一模一样的 CSMAR 数据 + 相同架构发过了）”** 的情况。

### 任务 2：五大工程与审稿死穴“排雷压力测试”
对每个候选题目按以下 5 条红线逐一过筛（任一红线不达标必须降级或给出具体改造方案）：
1. **因变量 $Y$ 洁净度与正样本规模**：在 A 股 2018–2024/2025 样本期内，正样本数量是否充足（建议至少 $\ge 400$ 个公司-年度正样本，否则深度学习极易过拟合）？标签构造是否 100% 免去耗时的人工标注？
2. **未来信息泄露与标签延迟（Look-Ahead Bias & Label Delay）**：例如违规处罚公告往往滞后于违规发生年度 1–3 年，问询函发送在年报披露后 1–3 个月——模型预测的精确时间截点（Information Cutoff Timestamp $t_0$）是什么？训练集中是否存在把 $t_0$ 之后才揭露的标签提前当作已知负样本/正样本的跨期泄漏？请把时间轴彻底卡死！
3. **CSMAR / CNRDS 字段级拼表工期**：输入特征 $X$ 是否真的能在 **2 周内** 从 CSMAR / CNRDS 现成结构化表 + 预提取文本库直接按 `Stkcd`（证券代码）和 `Accper`（会计期间）对齐？如果涉及原始 PDF 解析，评估是否有现成结构化替代方案以保住 3–4 个月工期。
4. **Colab + RTX 3050 显存与耗时测算**：明确估算 Colab 预抽取阶段的数据量与预计运行时长，以及下游 PyTorch 模型在 RTX 3050（按 4GB–8GB 显存保守估计）上的单 Epoch 训练时间，确保 10 组消融实验可在 1–2 天内全部跑完。
5. **DSS / ESWA / IJAIS 拒稿免疫度**：算法部分是否有足够清晰的数学形式化建模（Loss 设计、网络结构、图拓扑或 PU 风险估计器）以征服 ESWA/DSS 计算机背景审稿人？同时审计实证与 XAI 案例部分是否足够征服 IJAIS/DSS 商学院背景审稿人？

### 任务 3：拍板输出 Top 2 终极执行方案（首选主攻 Plan A + 保底稳妥 Plan B）
将精筛与改造后的完整定题决策报告写入 @[docs/research/02_final_topic_decision.md](docs/research/02_final_topic_decision.md)，其中针对 **Plan A（冲击 Q1 首选方案）** 与 **Plan B（极速稳妥保底方案）** 必须详细给出：
- 最终敲定的英文题目、首选/备选投稿期刊及推荐理由；
- 精确到时间截点 $t_0$ 的样本筛选流程、变量定义清单（精确到 CSMAR/CNRDS 子库类别）与严格跨期切分窗口（Train / Val / Test 年份划分）；
- 完整的模型架构数据流图（Mermaid `flowchart LR` 图，清晰标出 `[Colab 离线预抽取层]` 与 `[RTX 3050 / Mac 可训练核心创新层]`）；
- 核心损失函数与创新模块的数学公式草案（LaTeX 公式）；
- 论文将要呈现的 **“5 张核心实验表 + 4 张核心图”** 规划清单（提前对标顶刊版面结构：数据描述统计表、主实验 SOTA 对比表、消融实验表、审计预算 Top-k% 效率与经济价值表、异质性/稳健性检验表；模型总架构图、参数敏感性图、SHAP/Attention 真实上市公司审计案例剖析图）；
- 核实无误的首批核心参考文献 BibTeX 草稿（可直接迁入 `paper/references.bib`）。

### 任务 4：向我汇报决策摘要
完成后在对话中简要告诉我：5 个原题目里哪些踩了坑被淘汰、为什么推荐最终的 Plan A 和 Plan B，并请我拍板选定其中一个正式启动 `wt-data` 数据流水线开发。
```
