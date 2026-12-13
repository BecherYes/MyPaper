---
description: Core academic, methodological, and engineering rules for all Antigravity agents across every Git Worktree in MyPaper.
---

# MyPaper — Antigravity Agent 科研协作宪法 (AGENTS.md)

本仓库用于冲刺一篇 **“机器学习/深度学习 × 审计（Intelligent Auditing）”** 领域的英文交叉学科 SCI/SSCI 期刊论文（目标载体：Elsevier 旗下的 *Decision Support Systems (DSS)*、*Expert Systems with Applications (ESWA)*、*International Journal of Accounting Information Systems (IJAIS)*）。所有主分支及子 Worktree 中的 Agent 必须严格遵守以下规范：

## 1. 硬件分工与“算力解耦”原则
研究者拥有三端协同算力：**本地 Mac（主控与写作） + Windows RTX 3050（下游深度模型快速训练与消融实验） + Google Colab AI Pro（大模型语义特征批处理抽取 / 7B QLoRA 微调）**。
- **特征预计算与解耦**：涉及长文本（年报、ESG 报告、问询函、KAM）的预训练编码（FinBERT / BGE-M3 / LLM 抽取）代码统一放在 `notebooks/colab/`，输出结果保存为紧凑的 `.parquet` 或 `.pt` 特征文件至共享数据区 `data/embeddings/`。
- **轻量化快速迭代**：`src/models/` 中的核心创新网络（如跨模态差异注意力、异构图神经网络 GNN、PU-Learning、神经符号核查模块）必须保证在单张 RTX 3050 (4G–8G 显存) 或 Mac MPS 上可在分钟级至 1 小时内完成单次训练与消融实验，显存敏感处默认支持 `fp16/bf16` 与梯度累积。

## 2. 审计机器学习方法论红线（防 Desk-Reject 铁律）
1. **严禁跨期随机切分（No Random K-Fold on Panel Data）**：公司-年度（Firm-Year）面板数据严禁使用随机 `train_test_split` 或跨年份随机交叉验证，必须按**严格时间先后切分（Out-of-Time Temporal Split，如 2018–2022 训练、2023 验证、2024–2025 测试）**，并检验是否存在标签延迟（Label Delay / Look-ahead Bias）。
2. **审计导向评价指标**：审计风险识别存在极端类别不平衡，严禁只汇报 Accuracy 或单一 ROC-AUC；必须同时汇报 **PR-AUC (Average Precision)**、**F1 / G-Mean**，以及符合审计师有限核查预算的排序指标（**Recall@Top-k%**、**Precision@k**、**NDCG@k**、**误报/漏报代价敏感收益 Cost-Sensitive Utility**）。
3. **可解释性与审计准则对齐**：所有模型必须输出可供注册会计师（CPA）或监管机构复核的解释证据（如 SHAP 归因、跨文本冲突片段高亮、子图路径或中国注册会计师审计准则 CSA / 国际审计准则 ISA 对应条款）。

## 3. 学术诚信与数据合规铁律
- **零幻觉文献引用**：写入 `docs/` 或 `paper/references.bib` 的任何文献，必须通过联网检索或文献插件核实真实标题、作者、年份、期刊及 DOI；无法核实的文献必须显式标注 `[UNVERIFIED]`，绝不允许编造 BibTeX。
- **数据来源合法可引用**：论文最终采用的所有数据源必须具备正规学术可引用出处（如学校机构订阅的 CSMAR / CNRDS / Wind，或官方免费公开的 SEC EDGAR / 巨潮资讯网 / 沪深交易所 / 证监会公开数据）。
- **实验结果真实可复现**：固定全局随机种子（Random Seed），`paper/` 中的所有实验数据必须由 `src/` 脚本真实运行生成并自动导出至 `results/tables/*.tex`，严禁手填或虚构实验数值。

## 4. 跨 Worktree 文件边界与防冲突规范
- **大体积数据只读共享**：所有 Worktree 通过根目录下的软链接 `data -> _shared_data` 访问同一份数据。**`data/raw/` 为严格只读目录**，任何 Agent 不得修改或覆盖原始数据；严禁将大体积数据或模型权重提交至 Git。
- **模块化 LaTeX 协作**：论文源码按章节拆分在 `paper/sections/01_introduction.tex` 至 `06_conclusion.tex`，实验表格通过 `\input{../results/tables/xxx.tex}` 引入，不同 Worktree 各司其职，避免合并冲突。
