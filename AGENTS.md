---
description: Core academic, methodological, and engineering rules for all Antigravity agents across every Git Worktree in MyPaper (English SCI/SSCI + Chinese CSSCI/PKU Core dual-track).
---

# MyPaper — Antigravity Agent 科研协作宪法 (AGENTS.md)

本仓库用于冲刺 **“机器学习/深度学习 × 审计（Intelligent Auditing）”** 领域的**中英文双轨学术论文**（实现“一套数据底座 → 英文算法创新论文 + 中文制度/实证核心论文 + 硕士毕业大论文”的协同产出）：
- **英文交叉学科 SCI/SSCI 赛道（Track E）**：瞄准 Elsevier 旗下的 *Decision Support Systems (DSS)*、*Expert Systems with Applications (ESWA)*、*International Journal of Accounting Information Systems (IJAIS)*（备选 *KBS* / *IPM*）。
- **中文核心期刊赛道（Track C）**：
  - **C1 经管/会计审计类（CSSCI / 北大核心）**：如《审计研究》《审计与经济研究》《中南财经政法大学学报》《会计与经济研究》《会计之友》等（主打“DL/LLM 构造新型审计指标 + 计量因果识别与机制检验”）；
  - **C2 信息管理/管理科学/计算机交叉类（CSSCI / CSCD / 北大核心）**：如《管理科学》《情报学报》《数据分析与知识发现》《管理评论》《计算机工程与应用》等（主打中文监管语境下的深度学习/知识图谱/大模型审计核查方法）。

所有主分支及子 Worktree 中的 Agent 必须严格遵守以下规范：

## 1. 硬件分工与“算力解耦”原则
研究者拥有三端协同算力：**本地 Mac（主控、计量实证回归与论文写作） + Windows RTX 3050（下游深度模型快速训练与消融实验） + Google Colab AI Pro（大模型语义特征批处理抽取 / 7B QLoRA 微调）**。
- **特征预计算与解耦**：涉及长文本（年报、ESG 报告、问询函、KAM）的预训练编码（FinBERT / BGE-M3 / LLM 抽取）代码统一放在 `notebooks/colab/`，输出结果保存为紧凑的 `.parquet` 或 `.pt` 特征文件至共享数据区 `data/embeddings/`（一次抽取，同时服务英文深度学习模型与中文实证构造指标）。
- **轻量化快速迭代**：`src/models/` 中的核心网络必须保证在单张 RTX 3050 (4G–8G 显存) 或 Mac MPS 上可在分钟级至 1 小时内完成单次训练与消融实验，显存敏感处默认支持 `fp16/bf16` 与梯度累积。

## 2. 双轨方法论红线（防 Desk-Reject 铁律）

### A. 机器学习/深度学习预测与核查范式红线（适用于英文 Track E 与中文信管 Track C2）
1. **严禁跨期随机切分（No Random K-Fold on Panel Data）**：公司-年度（Firm-Year）面板数据严禁使用随机 `train_test_split`，必须按**严格时间先后切分（Out-of-Time Temporal Split，如 2018–2022 训练、2023 验证、2024–2025 测试）**，并显式排查标签延迟（Label Delay / Look-ahead Bias）。
2. **审计导向评价指标**：面对极端类别不平衡，严禁只汇报 Accuracy 或单一 ROC-AUC；必须同时汇报 **PR-AUC**、**F1 / G-Mean** 及符合审计师有限核查预算的排序指标（**Recall@Top-k%**、**Precision@k**、**NDCG@k**、**代价敏感收益 Cost-Sensitive Utility**）。
3. **可解释性与审计准则对齐**：必须输出可供注册会计师（CPA）复核的解释证据（SHAP 归因、跨文本冲突高亮、子图路径或中国审计准则 CSA / 国际审计准则 ISA 对应条款）。

### B. 经管审计计量实证范式红线（适用于中文经管核心 Track C1）
1. **严禁写成纯预测刷榜文**：在中文审计经管期刊中，ML/DL/LLM 的核心使命是**度量传统词频/词典法无法捕捉的深层语义特征**（如漂绿言行背离度、KAM 实质性信息含量、问询函回复敷衍度），并必须提供**指标有效性验证（Construct Validity Check）**。
2. **计量规范与内生性闭环**：连续变量默认执行上下 1% 缩尾（Winsorize at 1% and 99%），控制双向固定效应（Firm & Year FE 或 Industry & Year FE），采用**公司层面聚类稳健标准误（Firm-Clustered Robust Standard Errors）**；必须完整包含**内生性检验（DID 外生冲击 / 工具变量 IV / Heckman / PSM / 倾向得分熵平衡）**、**作用机制检验**与**异质性分析**。

## 3. 学术诚信、一鱼多吃边界与数据合规铁律
- **零幻觉文献引用**：写入 `docs/` 或 `paper/` 的任何中英文文献，必须通过联网检索或 `Scientific Literature` 插件核实真实标题、作者、年份、期刊及 DOI/期号；无法核实的必须显式标注 `[UNVERIFIED]`，绝不允许编造引用。
- **严守双轨学术边界（杜绝一稿多投 / 自我剽窃）**：若基于同一套清洗后的数据底座同时推进英文论文与中文论文，两篇论文必须在**核心研究问题、模型/识别策略、因变量与贡献焦点**上严格区分（例如：英文篇聚焦跨模态深度学习预测架构创新，中文篇聚焦中国特有制度背景下的经济后果与作用机制检验）。
- **数据来源合法可引用 & 结果真实可复现**：所有数据源须具备正规学术出处（CSMAR / CNRDS / Wind / 巨潮资讯网 / 沪深交易所 / SEC EDGAR 等）；所有实验表与回归表必须由 `src/` 脚本真实运行自动导出至 `results/tables/`，严禁虚构数值。

## 4. 跨 Worktree 文件边界与防冲突规范（“1 主控 + 5 专席”）
- **大体积数据只读共享**：所有 Worktree 通过根目录下的软链接 `data -> _shared_data` 访问同一份数据。**`data/raw/` 为严格只读目录**；严禁将大体积数据、原始压缩包或模型权重提交至 Git。
- **严格按专席边界编辑，严禁跨 Worktree 修改代码/稿件**：
  - `main`（仓库根目录）：总指挥主控台，负责 `AGENTS.md`、`docs/COMMAND_CENTER.md`、分支集成合并与全仓 GitHub 备份；
  - `.worktrees/wt-data`（`feat/data-pipeline`）：仅限 `src/data_pipeline/`、`notebooks/colab/01_*`、`tests/test_data_pipeline.py`；
  - `.worktrees/wt-lit`（`feat/lit-review`）：仅限 `paper/references.bib`、`docs/research/` 与英文综述前期稿件；
  - `.worktrees/wt-model`（`exp/model-core`）：仅限英文建模与评测（`src/models/`、`src/evaluation/`、`src/explainability/`、`notebooks/colab/02–03*`、`tests/test_models.py`）；**严禁在 `wt-paper` 或 `wt-cn-paper` 中开发/修改 `src/models/` 代码**；
  - `.worktrees/wt-paper`（`docs/manuscript`）：**仅限英文论文**（`paper/`、`results/tables/`、`results/figures/`）；
  - `.worktrees/wt-cn-paper`（`feat/cn-core-paper`）：**仅限中文论文**（`src/empirical_cn/`、`paper_cn/`、`results/tables_cn/`、`results/figures_cn/`），旧版废止表图必须清理出目录（历史版本由 Git 永久保留），避免污染实证复核附件。
- **模块化论文管理**：英文 Elsevier LaTeX 源码按章节拆分在 `paper/sections/`，中文论文源码按章节拆分在 `paper_cn/sections/`，图表通过对应 `results/` 目录自动引入，避免合并冲突。

## 5. 总指挥统筹与跨会话交接规范
- 项目唯一进度与决策真相源位于 `main` 分支的 `docs/COMMAND_CENTER.md`。
- 各专席会话完成阶段性里程碑后，必须在自身所属分支完成清晰原子提交（`git commit`），严禁将大段未提交产出滞留在脏工作区；如涉及跨轨道排雷发现（例如底层数据缺失或口径修订），须写入只读备忘录（如 `docs/track_e1_linkage_memo.md`）供总指挥统筹调度，不得越界直接修改另一轨道稿件。
