# 阶段一：交给 Gemini Deep Research 的方向与选题深度调研提示词

> **使用方式**：
> 1. 打开你的 **Gemini（开启 Deep Research 深度研究模式，利用 Google AI Pro 权限）**。
> 2. 将下方代码块中的提示词**完整复制粘贴**发送；Gemini 生成研究计划（Research Plan）确认时，确认让它重点覆盖 *Decision Support Systems (DSS)*、*Expert Systems with Applications (ESWA)*、*International Journal of Accounting Information Systems (IJAIS)* 等期刊 2022–2026 年最新文献。
> 3. 拿到完整报告后，将其粘贴保存到本仓库的 `docs/research/01_deep_research_raw.md` 中，随后进入阶段二。

---

```markdown
# Role & Mission
你是一位横跨“智能审计（Intelligent Auditing / Accounting Information Systems）”与“机器学习/深度学习（ML/DL）”两个领域的国际顶刊资深审稿人及博导（长期担任 Elsevier 旗下 *Decision Support Systems (DSS)*、*Expert Systems with Applications (ESWA)*、*International Journal of Accounting Information Systems (IJAIS)*、*Knowledge-Based Systems (KBS)* 审稿人）。

请基于我提供的**研究者画像、目标期刊、数据弹药、算力边界与 3–4 个月冲刺周期约束**，执行一次系统性的 2022–2026 前沿文献深度调研，对 **“3 大审计业务场景 × 3 种 ML/DL 核心技术范式”** 进行交叉组合评估，并最终为我筛选和设计出 **5 个最具录用潜力、数据干净且能在 3–4 个月内高质量跑通初稿的具体论文题目方案**。

---

## 1. 研究者背景与硬性约束（所有选题必须 100% 适配，违背任一条直接剔除）

1. **学术背景**：本科为“数据科学与大数据技术”（熟悉 Python/PyTorch、机器学习、深度学习、NLP/GNN），硕士为“审计学”（熟悉审计理论、中国审计制度背景、注册会计师审计流程与风险导向审计准则）。
2. **目标发表载体**：英文交叉学科 SCI/SSCI 期刊（第一梯队瞄准 **DSS、ESWA、IJAIS**；备选 **KBS、Information Processing & Management**）。
   - *审稿口味对齐*：既不能是没有算法创新的“单纯调大模型 API 套壳 / 简单跑个调包 XGBoost”，也不能是脱离审计业务逻辑与可解释性的“纯黑盒刷榜”；必须是 **“真实审计痛点驱动 + 针对性的深度学习/机器学习架构或学习范式创新 + 严谨的跨期实验与消融实验 + 面向审计师的可解释性（XAI）与管理启示”**。
3. **时间周期硬约束（极关键）**：**3–4 个月内完成从数据构建、实验到英文 LaTeX 初稿**！
   - **严禁**：需要人工手工标注数千条文本的选题；需要从零对海量扫描版脏 PDF 做复杂 OCR 清洗数月的选题；依赖无法获取的事务所内部底稿的选题。
   - **优先**：能在 **2–3 周内** 直接通过现成结构化表与预提取文本库拼表对齐的方案！
4. **可用数据弹药**：
   - **主力数据（中国 A 股）**：学校已订阅 **CSMAR（国泰安）、CNRDS（中国研究数据服务平台）、Wind**，可直接获取现成的：关键审计事项（KAM）文本表、沪深交易所年报问询函及回函文本表、年报 MD&A 文本、财务重述/违规处罚公告、审计意见与审计师变更、ESG/CSR 披露指标与报告文本、环保行政处罚与绿色专利、关联交易/对外担保/供应链数据等。
   - **补充数据（美股免费公开库）**：**SEC EDGAR 10-K 财报文本（Item 1A/7/8）、Critical Audit Matters (CAMs)、SEC Comment Letters、公开 AAER 舞弊样本**（仅在无需繁琐爬虫清洗、可低成本作为“跨市场泛化性附加实验”时选用，作为冲刺 DSS/ESWA 的加分项；若耗时过长则专注把 A 股单一市场做深做透）。
   - *合规要求*：所有推荐数据源必须具备正规学术可引用性。
5. **算力边界（三端算力解耦）**：
   - **Google Colab（含 Google AI Pro 会员）**：适合离线批处理抽取大规模文本语义特征（如 FinBERT / BGE-M3 / LLM 结构化信息抽取并缓存为向量或三元组），或对 7B/8B 开源模型做轻量级 QLoRA 微调。
   - **本地 Windows（RTX 3050 独显）+ Mac**：适合在预抽取特征之上，快速训练自定义 PyTorch 下游网络（如跨模态注意力、异构图网络 GNN、对比学习、PU-Learning 等），单次训练须控制在分钟级至 1 小时内，以便高效完成多组消融实验（Ablation Study）与超参数敏感性分析。

---

## 2. 需要你交叉检索与评估的“3 × 3 研究矩阵”

请重点检索 **2022–2026 年** 发表于 *DSS, ESWA, IJAIS, KBS, IPM, ICAIF* 以及会计审计顶刊（*JAR, TAR, JAE, CAR, AJPT, JIS*，用于提炼审计理论动机）的相关文献，对以下 **3 大审计场景** 与 **3 种技术路线** 做交叉评估：

### 【维度 A：三大审计业务场景】
- **场景 S1：ESG 信息披露鉴证与企业“漂绿（Greenwashing）”审计风险识别**
  - 核心矛盾：企业年报/ESG 报告中的“定性乐观承诺文本（Cheap Talk）”与“定量客观履责证据（环保处罚、排污/碳排指标、绿色专利质量、供应链违规、第三方评级分歧）”之间的语义-数值背离识别及第三方鉴证风险预警。
- **场景 S2：关键审计事项（KAM）、交易所问询函与审计意见/审计失败风险**
  - 核心矛盾：审计师披露的 KAM 是否存在“敷衍式/模板化披露（Boilerplate KAM）”？年报 MD&A、KAM 与交易所年报问询函（Comment Letters）之间的跨文本风险点错位（Mismatch）能否提前预警后续财务重述、监管处罚或审计失败？
- **场景 S3：大模型（LLM / RAG / Agent）驱动的智能审计决策支持与幻觉受控核查**
  - 核心矛盾：通用大模型在审计核查中存在严重幻觉、数值勾稽错误及缺乏审计准则依据。如何结合中国注册会计师审计准则（CSA）/国际审计准则（ISA）、财报附注与历史问询函构建**可验证、零幻觉倾向、证据链可追溯**的智能审计风险线索生成或合规核查框架（须有明确的客观定量评测集，如以真实交易所问询函核心关注点或已知财报违规点作为 Ground Truth Benchmark）？

### 【维度 B：三种核心技术范式】
- **路线 T1：语义解耦 + 端到端深度学习融合架构（Semantic Decoupling + Cross-Modal / Heterogeneous GNN + XAI）**
  - 思路：先用 Colab 上的 LLM/FinBERT 将非结构化长文本解耦为细粒度语义表征（如“具体承诺 vs. 模糊表态”、“风险暴露 vs. 审计应对”），再构建**跨模态差异注意力网络（Discrepancy-Aware Cross-Attention）**或**动态异构图神经网络（融合同行/供应链/共同审计师关系图）**进行风险预测，配合层级注意力与 SHAP 输出可审计解释。
- **路线 T2：知识图谱增强 KG-RAG / 神经符号多智能体审计核查框架（KG-RAG / Neuro-Symbolic Verifier + 7B QLoRA）**
  - 思路：构建“财报科目勾稽与审计准则知识图谱”，结合神经符号规则校验或 Colab 上 QLoRA 微调的 7B 审计核查判别器，解决多文档审计证据检索、数值一致性校验与风险线索生成中的幻觉问题。
- **路线 T3：金融预训练语言模型 + 审计部分可观测学习（FinBERT/BGE + PU-Learning / 代价敏感不平衡学习 + 实证机制检验）**
  - 思路：直击审计学最经典的标签痛点——**“未被监管处罚/未被发现漂绿 ≠ 真实合规（隐藏在负样本中的未暴露违规，即 Partial Observability / Label Noise）”**，将细粒度文本表征与 **正例未标注学习（Positive-Unlabeled Learning）**、动态代价敏感学习相结合，并辅以审计师特征/制度背景的异质性机制分析。

---

## 3. 检索执行规范与防幻觉要求（必须严格遵守）

1. **多组英文关键词深度检索**：请主动组合检索如 `"greenwashing detection" AND ("machine learning" OR "deep learning" OR "NLP")`, `"key audit matters" OR "critical audit matters" AND ("text mining" OR "deep learning" OR "LLM")`, `"SEC comment letters" OR "exchange inquiry letters" AND ("machine learning" OR "audit risk")`, `"audit" AND ("retrieval-augmented generation" OR "knowledge graph" OR "PU learning")`, `site:sciencedirect.com "Decision Support Systems" audit machine learning` 等。
2. **零容忍虚构文献**：引用的每一篇代表性文献，必须给出 **真实英文标题、第一作者与年份、发表期刊/会议名称、可核验的 DOI 或链接**。若某篇文献信息不确定，宁可不列或标注 `[待核实]`，绝对禁止编造不存在的论文！
3. **跨期泄漏审视**：设计任何监督/半监督任务时，必须明确指出因变量 $Y$ 是否存在滞后性（Label Delay），确保可在严格按时间跨期切分（Out-of-Time Split）下评估。

---

## 4. 期望报告输出结构（请严格按以下 4 个章节输出详实 Markdown 报告）

### 第一部分：2022–2026 目标期刊（DSS / ESWA / IJAIS）审稿风向与研究空白总结
- 梳理近 4 年上述期刊在“NLP/DL/LLM + 审计/公司治理风险”方向已发表的核心代表作（列出至少 10–15 篇真实高质量文献及核心方法）。
- 总结当前已被做滥的“红海套路”（容易被 Desk-Reject 的写法）与尚未被充分挖掘的“高价值蓝海痛点”。

### 第二部分：3×3（场景 × 技术路线）九宫格交叉可行性评估矩阵
- 用一张结构化 Markdown 表格及逐格简评，对 `S1/S2/S3 × T1/T2/T3` 共 9 种组合逐一打分（1–5 分）并点评：
  1. 方法论创新上限（对 DSS/ESWA 审稿人的吸引力）
  2. 审计业务痛点契合度（对 IJAIS/审计学审稿人的说服力）
  3. 数据获取与清洗速度（能否靠 CSMAR/CNRDS 现成表在 2–3 周内搞定干净 Ground Truth $Y$）
  4. 算力适配度（Colab + RTX 3050 是否轻松跑完消融实验）
  5. **3–4 个月冲刺综合推荐指数**（明确标出淘汰组合与晋级组合）

### 第三部分：Top 5 高命中率具体论文选题深度提案（核心重头戏）
从晋级组合中精选 **5 个最具发表把握的具体题目**（按推荐优先级排序），每个题目必须包含以下 8 项落地细节：
1. **拟定英文标题（Title）+ 中文译名** + **首选/次选目标期刊（如 1st: DSS, 2nd: ESWA）**
2. **核心审计痛点与研究问题（Research Questions）**（一句话讲清为什么现有方法不行，特别是为什么中国 A 股制度/披露数据在此问题上具有国际审稿人认可的独特优势）
3. **精确的数据配方（2–3 周可落地的 $X$ 与 $Y$ 定义）**：
   - 样本区间建议（如 2018–2024 A 股上市公司）与预计样本规模/正负样本比例；
   - **因变量 $Y$（Ground Truth 标签）的精确构造方式**（必须客观、免人工大规模标注！）；
   - **多模态自变量 $X$** 具体对应 CSMAR / CNRDS / 巨潮 / SEC EDGAR 的哪些具体子库与字段。
4. **模型架构与方法论创新点（Methodological Novelty）**：详细拆解 2–3 个可写进论文 Methodology 章节、有明确数学公式表达的子模块（明确哪一步在 Colab 离线预抽取，哪一步在 RTX 3050 训练）。
5. **对比基线（Baselines）与消融实验设计（Ablation Studies）**：列出 5–7 个必须对比的经典 ML、DL、金融预训练模型及最新 SOTA 基线。
6. **审计导向评价指标与可解释性（XAI）设计**：如何用 Recall@Top-k%、代价敏感收益及案例可视化说服审计师？
7. **潜在审稿人刁难问题（Reviewer #2 Attack）与防御策略**：预判国际审稿人最可能质疑的 2 个致命问题（如内生性/标签噪声/中国市场普适性）及在实验设计阶段的提前化解方案。
8. **关键锚定参考文献（2–3 篇真实对标顶刊论文）**。

### 第四部分：Top 1 首推题目的“14 周极速冲刺路线图”建议
简要给出首推题目的分周里程碑（第 1–2 周数据对齐、第 3–4 周 Colab 特征抽取与基线复现、第 5–8 周主模型与消融实验、第 9–14 周图表美化与 Elsevier LaTeX 撰写）。
```
