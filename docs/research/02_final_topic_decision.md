# 双轨选题二次核验、排雷精筛与终极定题执行蓝图

> **文档状态**：阶段二终审拍板定稿（Plan A 双轨黄金组合：`英文 E1 [DeBoil-EDL]` + `中文 C1-1 [言审背离与审计失败]`；Plan B 独立备选：`E4 / C2-1 [CSA-KG-Verify]`）
> **硬件与数据基线**：Mac（主控 / Stata 计量 / LaTeX）+ Windows RTX 3050（FP16 轻量深度模型训练与 10 组消融）+ Google Colab AI Pro（每月 200 CU，`BGE-M3` 离线句段编码一次抽取双轨复用）
> **合规准则**：严格执行 [AGENTS.md](../../AGENTS.md) 防跨期随机切分、审计导向排序与校准评估、计量内生性闭环、零幻觉文献引用及中英文双轨零重复发表红线。

---

## 零、 二次核验与“魔鬼审稿人”排雷总览（任务 1 & 任务 2 终裁）

### 0.1 原调研报告文献防幻觉清查与 2024–2026 撞车核验

经 CrossRef、OpenAlex/Semantic Scholar、arXiv、ACL Anthology、OSF 及国内权威期刊官网逐篇核对 [01_deep_research_raw.md](./01_deep_research_raw.md) 中的核心锚定文献，清查与纠偏结论如下：

| 清查类别 | 原报告引文表述 | 核验事实与处置裁决 |
| :--- | :--- | :--- |
| **剔除（检索无此文+跨界错配）** | `慕鑫、韩晓旭、朱飞达 (2025)`，《基于自监督的数据审计方法》，《数据分析与知识发现》2025(1): 31–40 | **彻底剔除**：公开索引无此确切条目，且计算机领域“机器学习训练数据估值审计（Data Valuation Auditing）”与注册会计师“财务报表审计”属概念错配。 |
| **剔除/替换（期刊未证实）** | `Sun, Zhou, Wang, Tan, & Yang (2026)`，"Proving a negative is difficult..."，*Decision Support Systems* (2026, Nov) | **禁止作为 *DSS* 正式发表论文引用**：ScienceDirect / CrossRef *DSS* 目录无此文正式出版记录；统一改引同团队已获正式 DOI 的 `Sun, Huang, Wang, Zhang, Liu, & Yang (2026, ECRA, 77, 101604)`（`10.1016/j.elerap.2026.101604`）。 |
| **修正（两文拼接错引）** | `杨国超、院茜、龚强 (2025)`，《管理世界》2025(12) `[待核实]` | **拆分还原两篇真实顶刊**：① `杨国超、院茜、龚强 (2026)`，《自然语言处理与经济学研究范式变革：一个文本分析、理解与生成的框架》，**《经济学（季刊）》26(3): 343–362**；② `杨国超、刘琪、王克敏 (2025)`，《“存贷双高”企业的高现金持有之谜——基于现金操纵视角的分析与证据》，**《管理世界》2025(12)**（直接支撑本文财务异常指标构造）。 |
| **修正（作者/出版年/主题）** | ① `Liao et al. (2026, CAR)`<br>② `Lu et al. (2024, DSS, 189, 114381)`<br>③ `陆伟等 (2024)` / `武帅等 (2026)` | ① 核定完整作者顺序为 `Liao, L., Minutti-Meza, M., Sulcaj, V., Zhang, Y., & Zou, Y. (2026)`（`10.1111/1911-3846.70072`）；② *DSS* Vol. 189 正式出版年修正为 **2025**；③ 厘清两篇《情报学报》论文分别聚焦大模型学术文本挖掘与 LLM-BERT 长文本关系识别，避免张冠李戴为 KG-RAG。 |
| **补齐 `[待核实]` 标识** | `Zhao et al. (2026, JCP)`、`张璇等 (2026)`、`UMAR`、`SEC Open CAM` | 全部锁定真实唯一标识：`10.1016/j.jclepro.2026.148147`、`10.16381/j.cnki.issn1003-207x.2024.1765`、`arXiv:2606.15640`、`https://osf.io/tv2u5/`。 |

**2024–2026 撞车排查终裁**：
1. **高危撞车红区（果断淘汰 `E2 / E3 / C1-2 / C2-2`）**：合工大王刚/孙旭升/张璇团队 2026 年已在 *ECRA*（`Sun et al., 2026`）、《中国管理科学》（`张璇等, 2026`）与 *Journal of Cleaner Production*（`Zhao et al., 2026`）密集发表“A 股多模态图神经网络 + PU 对比学习舞弊检测”与“多源深度学习 ESG 漂绿检测”，叠加 `李建平等 (2024，《管理科学学报》)` 与 `部慧等 (2026，《管理科学学报》)`，图网络舞弊与深度学习漂绿在 A 股赛道已进入高度拥挤红海。
2. **高价值蓝海切口（锁定 `E1 + C1-1`）**：
   - **英文端**：*ESWA / DSS / IJAIS* 尚无将 **“关键审计事项（KAM）层级经验贝叶斯去模板正交投影 + 空槽（Null-Sink）非对称跨文档风险漏检注意力 + 冲突保真主观逻辑融合”** 融为一体的端到端重述预警研究（最新预印本 `UMAR, arXiv:2606.15640` 仅用三个独立训练子智能体做静态 Dempster 合成，未剥离 KAM 行业/事务所模板噪声，更未解决高冲突下 Dempster 归一化导致的不确定性坍缩悖论）。
   - **中文端**：最新发表的 **王海林、高永昌、高颖超 (2026，《会计研究》2026(3): 179–192)** 从“管理层策略性应对”视角检验了 KAM 披露诱发管理层操纵 MD&A 语调（采用传统词典语调）；而我们的 **`C1-1`** 反向切入 **“管理层已在 MD&A 暴露特质性经营风险，但注册会计师因独立性妥协或审计投入不足而以模板化 KAM 敷衍失语（言审背离 `Div_MK`），进而诱发清洁意见下的事后审计失败”**，并在基准回归中显式控制 MD&A 异常语调 `AbTone_MDA`，与顶刊最新文献形成严密对话与错位互补。

---

### 0.2 八大候选题目分赛道“魔鬼审稿人”压力测试裁决表

| 候选题目 | ① 2 周纯现成库拼表（免脏 PDF / 免手工标注） | ② 正样本规模（$\ge 400$）或构念不可替代性 | ③ 截点 $t_0$ 零泄漏或内生性硬度 | ④ RTX 3050 $<1\text{h}$ 消融与防撞车 | 终审裁决 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`E1`（去模板跨文档错位与证据冲突重述预警）** | **改造后通过**<br>锁死首次披露原始财报口径 + 30 行正则切分 `CNRDS CMDA` | **充沛**<br>2018–2024 正例 $>1,650$，测试集（2023–2024）$>460$ | **零泄漏**<br>`5 月 1 日` 集中筛查截点 + $t-1$ 经验贝叶斯模板基底 | **极快 & 蓝海**<br>~1.5M 可训练参数，3050 单轮 `<90s`，10 消融 `<25min` | **🏆 英文主攻 Plan A** |
| **`E2`（ESG 言行解耦 PU 漂绿鉴证）** | **不达标**<br>2021 前年报无独立环境章（证监会〔2021〕15 号后才规范） | **高危不足**<br>A 股重大环保处罚年发生率仅 1%–3%，测试集正例 $<150$ | **致命同义反复**<br>原方案把“前 40% 承诺语气”同时放入特征 $X$ 与正例标签 $Y$ | **高度撞车**<br>撞车 `Zhao et al. (2026, JCP)` + `Sun et al. (2026)` | **❌ 淘汰** |
| **`E3`（时序异构审计图 PU 舞弊预警）** | **不达标**<br>CSMAR 无标准“分所代码”列，需额外爬取清洗中注协信息 | **严重右删失**<br>证监会造假立案处罚滞后 3–5 年，2023–2024 正例严重未暴雷 | **中等**<br>归纳式年度快照可行，但近期测试集假阴性噪声极大 | **严重撞车**<br>正面撞车合工大团队 2026 多篇 + `李建平等 (2024)` | **❌ 淘汰** |
| **`E4`（CSA-KG-Verify 神经符号审计核查）** | **中等**<br>需手工整理 ~350 条 CSA 准则三元组与 ~40 条勾稽规则 | **评测集达标**<br>500 份问询正例 + 200 份零问询稳健负对照 | **通过**<br>符号硬校验 + 50 份双人盲评规避 LLM 自评循环偏差 | **受限**<br>7B QLoRA 难在本地 3050 快跑消融；*IJAIS* 年发文仅 ~37 篇 | **⚠️ 英文独立备选 Plan B** |
| **`C1-1`（年报“言审背离”与审计失败风险）** | **满分**<br>与 `E1` 100% 共享底层面板与 `BGE-M3` 离线向量 | **极强**<br>正交剥离准则套话伪相似，捕捉跨词表风险未响应缺口 | **三重闭环**<br>`CARD` 唯一 CPA 同师/同所同省非同行双 IV + 5 年强制轮换 DID + 双变量 Probit | **零瓶颈**<br>Mac CPU 3 分钟无参数矩阵运算出指标，Stata 秒级回归 | **🏆 中文主攻 Plan A** |
| **`C1-2`（ESG 漂绿与强制披露 DID 审计定价）** | **不达标**<br>2021 前年报环境文本断层，430 家独立 ESG PDF 清洗重 | **较强**<br>可克服彭博 ESG 评级仅覆盖大盘股的样本截断 | **致命硬伤**<br>`2026-04-30` 首披仅 **2025 单期 Post**；430 家指数巨头极难匹配可比对照组；新规未强制 CPA 鉴证 | **周期风险高**<br>单期 DID 极易在《审计研究》外审被质疑动态效应不足 | **❌ 淘汰** |
| **`C2-1`（中国审计准则 KG-RAG 合规核查）** | **中等**<br>需手建中文审计准则图谱与财报附注切片索引 | **较强**<br>契合《情报学报》《数据分析与知识发现》审稿偏好 | **通过**<br>交易所真实问询函关注点作客观锚点 + 算术零幻觉门控 | **底座割裂**<br>与 `E1` 数据不共享；若与 `E4` 同投则触碰中英重复发表红线 | **⚠️ 中文信管备选 Plan B** |
| **`C2-2`（跨文本冲突+动态审计图舞弊预警）** | **不达标**<br>缺干净分所代码列 + 2023–2024 舞弊处罚严重右删失 | **测试集正例稀疏** | **学术边界冲突**<br>与 `E1` 同为 A 股跨文本错报预测，存在中英一稿多投隐患 | **国内红海**<br>正面撞车 `张璇等 (2026)` + `李刚等 (2025)` + `部慧等 (2026)` | **❌ 淘汰** |

> **关键工程排雷补丁（在 `E1` 与 `C1-1` 立项前已全部完成前置修复）**：
> 1. **阻断 CSMAR 追溯重述报表数字回填泄漏**：CSMAR 常规财报库包含企业事后差错更正回填的“调整后比较期报表”，数据流水线必须严格限定提取 **`首次披露原始报表口径（As-First-Reported）`**，彻底杜绝用被事后重述修正过的财务比率去预测重述本身。
> 2. **根治同群模板锚点除零与披露日偏误**：A 股 `45 家事务所 × 45 个行业 × 12 类 KAM 主题` 细分格在卡死当日截点后有 $>60\%$ 为空集，改用**基于 $t-1$ 完整年度语料的二阶经验贝叶斯层级收缩锚点** + **训练集均值中心化非负锥正交投影**，100% 零未来泄漏、永不除零且消除 1–4 月披露早晚机械偏误。
> 3. **根治 Dempster 冲突归一化坍缩与成对 Yager 非结合律**：摒弃在高冲突下令不确定性反常坍缩的经典 Dempster 除法规则，设计**三视图同步对称 Yager 冲突保真融合算子 + 单调有向审计冲突门控**。
> 4. **严格对齐《审计准则第 1504 号》第六条与审计失败定义**：法定“无法表示意见”禁止披露 KAM（$L_k=0$）；英文 `E1` 通过可学习空槽令牌（Null-Sink $\mathbf{k}_{\emptyset}$）原生兼容 $L_k=0$，中文 `C1-1` 则严格按审计学权威定义将主因变量界定为 **“当期出具标准无保留意见（清洁意见）但该期财报事后发生实质性差错重述或财务违规处罚”**。

---

## 模块一：主攻英文篇终极方案（Track E 首选：`DeBoil-EDL`）

### 1.1 敲定英文标题与梯度目标期刊

- **定稿英文标题**：
  **Beyond Boilerplate Audits: Hierarchical Semantic Decoupling and Conflict-Aware Evidential Fusion for Financial Restatement Risk Prediction**
  *（超越模板化审计：面向财务重述风险预测的层级语义解耦与冲突感知证据融合）*
- **梯度目标期刊策略**：
  1. **首选冲刺（快审中科院一区 Top）**：***Expert Systems with Applications (ESWA)***（IF $\approx 9.4$，送审后首轮审稿决定平均 ~62 天、投稿至录用平均 ~147 天；高度青睐面向真实专业决策痛点的定制轻量深度架构、严密防泄漏时序实验与 Group SHAP / 底稿级可解释性，对硕士一作零身份门槛）。
  2. **次选旗舰（信息系统与决策支持顶刊）**：***Decision Support Systems (DSS)***（IF $\approx 7.5$，ABS 3 星 / FMS A 类，多模态财务错报预警核心阵地；综合周期约 9–11 个月，适合时间充裕时冲刺）。
  3. **稳妥备选（Q1 / ABDC-A）**：***Information Processing & Management (IPM)*** 或 ***International Journal of Accounting Information Systems (IJAIS)***。

### 1.2 精确到 CSMAR / CNRDS 子库的变量表与防前视泄漏硬约束

锚定中国 A 股年报法定披露截止日（每年 `4 月 30 日`）次日为**年度集中审计稽查与监管风险筛查决策时点 $T_{\text{screen}}(t) = (t+1)\text{-05-01}$**，所有模型输入特征必须严格满足信息生成与公开时间 $\le (t+1)\text{-04-30}$：

| 模态视图 | 符号与张量维度 | 精确数据库与子库表名 | 主键对齐与字段提取加工规则 | 防前视泄漏（Zero Look-Ahead）硬约束 |
| :--- | :--- | :--- | :--- | :--- |
| **View 1a：管理层讨论与分析** | MD&A 句段序列<br>$\mathbf{E}_{i,t}^{M} \in \mathbb{R}^{L_m \times 1024}$ | **CNRDS**《管理层讨论与分析数据库 (`CMDA`)》 | 按 `Stkcd + Year` 对齐；对 `经营讨论与分析内容` 全文用 30 行正则按证监会年报准则标题与自然段切分（保留经营回顾、核心竞争力与**可能面对的风险/未来展望**段落，截断/填充至 $L_m \le 32$），同步提取 `Tone1/Tone2` 词频统计 | 随 $t$ 年年报于 $\le (t+1)\text{-04-30}$ 公开；去各向异性全局均值 $\boldsymbol{\mu}_{\text{train}}^{M}$ **仅在训练集（2018–2021）拟合** |
| **View 1b：关键审计事项** | 事项级 KAM 序列<br>$\mathbf{E}_{i,t}^{K} \in \mathbb{R}^{L_k \times 1024}$ | **CNRDS**《关键审计事项数据库 (`KAMD`)》+ **CSMAR**《审计意见数据库》互校 | 按 `Stkcd + Accper` 对齐；提取每条 KAM 的 `事项标题/分类`（归一化映射至 12 类标准审计主题 $\tau$）、`事项描述` 与 `审计应对`（$0 \le L_k \le 6$；无法表示意见等法定无 KAM 样本记 $L_k=0$，由空槽注意力原生兼容） | 经验贝叶斯同群模板锚点**严格仅使用 $t-1$ 完整会计年度已公开 KAM 语料**计算，100% 杜绝同年度晚披露信息穿越与披露日偏误 |
| **View 2：首次披露原始财务特征** | 28 维报表底层比率<br>$\mathbf{x}_{i,t}^{\text{fin}} \in \mathbb{R}^{28}$ | **CSMAR**《财务报表数据库》（**严格锁定首次披露原始报表口径**） | 按 `Stkcd + Accper` 对齐；**严禁使用事后因差错更正追溯调整后的比较期报表行！** 基于首次披露原始资产负债表、利润表、现金流量表计算 `Bao et al. (2020)` 28 维底层财务比率及营收-现金流剪刀差、存贷双高指标、商誉/净资产 | 同比变化率严格由 $t$ 期首次披露值与 $t-1$ 期首次披露值计算；Winsorize 分位数与 `StandardScaler` 参数**仅在训练集拟合** |
| **View 3：审计治理与历史问询** | 10 维治理与历史监管向量<br>$\mathbf{x}_{i,t}^{\text{gov}} \in \mathbb{R}^{10}$ | **CSMAR**《审计意见库》《公司治理库》+ **CNRDS** `CARD` / `CRID` | 按 `Stkcd + Accper` 提取：`当期审计意见编码`、`Ln(审计费用)`、`Big4`、`签字CPA任期`（由 `CARD` 唯一人员 ID 核定）、`是否变更事务所`、`内控重大缺陷`、`第一大股东持股`、`独董比例` 及 **$t-1, t-2$ 期是否收年报问询函与问询问题数** | **绝对禁止将 $t$ 期当期年报问询函作为输入特征**（当期年报问询函集中于 $(t+1)$ 年 5–8 月 $> T_{\text{screen}}(t)$ 下发） |
| **训练期专属多任务辅助监督** | 当期问询 6 类议题标签<br>$\mathbf{y}_{i,t}^{\text{inq}} \in \{0,1\}^6$ | **CNRDS**《监管问询数据库 (`CRID`)》 | 筛选 `函件类别 == '年报问询函'`，将 `问询内容` 通过审计领域关键词词表+原型余弦映射至 6 大核心核查议题（收入确认、资产/商誉减值、货币资金与关联占用、存货与成本、期间费用、偿债与持续经营），免人工逐条标注 | **物理防火墙**：仅挂接于训练集（2018–2021 年报对应问询函全部在 `2022-09-30` 前发毕）辅助损失头；验证与测试推理阶段彻底移除该分支 |
| **预测目标标签 $Y_{i,t}$** | 实质性财务重述 / 财报违规<br>$Y_{i,t} \in \{0,1\}$ | **CNRDS**《盈余重述数据库 (`EIQD`)》+ **CSMAR**《附注重大会计差错更正》《违规处理库》 | 按 `差错/违规所属会计年度 Accper` 回溯对齐（**非**按重述公告年对齐！）；严格保留**实质性前期会计差错更正（剔除会计准则变更、税率调整等正常追溯重述）或因财报虚假记载/重大遗漏遭受证监会、财政部、交易所处罚**的样本，精确保留**首次公开公告日 `FirstAnnounceDate`** | 严格执行 `5 月 1 日` 时点标签掩蔽（Point-in-Time Label Masking）：在任意历史训练截点 $T_{\text{mask}}$，凡 `FirstAnnounceDate > T_mask` 的未暴露正样本在训练中一律掩蔽为 `0` |
| **美股跨制度泛化评测集** | SEC 10-K MD&A + CAM + 8-K 重述 | **Wang & Wang (2026)** `osf.io/tv2u5` + **SEC EDGAR 官方免费 API** | 选取 2020–2024 年 S&P 1500 非金融匹配面板（~2,800–3,200 观测）：`osf.io/tv2u5` 提取结构化 CAM，`edgartools` 提取 10-K Item 7 MD&A，SEC `companyfacts.json` XBRL API 提取原始财务指标，**SEC EFTS API 检索 `Form 8-K Item 4.02`（Non-Reliance on Previously Issued Financial Statements）** 锁定实质性重述（Big R）及首次公告日 | 零商业库成本（免 Audit Analytics 订阅），验证模型在财政部 `CSA 1504` 与美国 `PCAOB AS 3101` 双准则体系下均显著有效 |

### 1.3 卡死时间截点 $t_0$ 的严格跨期切分窗口（Out-of-Time Temporal Split）

由于《财会〔2016〕24 号》规定全 A 股自 2017 年报（`2018-01-01` 后出具审计报告）全面强制实施关键审计事项准则，本文以 **2017 全 A 股首年 KAM 语料作为 2018 年样本的 $t-1$ 历史模板锚点初始化基底**（彻底消除 2017 年 97% 非 A+H 股无上期 KAM 的结构断层），对 **2018–2024 年**沪深 A 股非金融上市公司（约 26,500 个公司-年度观测，累计已暴露实质性重述/财报违规正样本约 1,650–1,950 例，基准正例率约 6.5%–7.3%）实施零时序重叠切分：

| 数据分区 | 所属财报年度 (`Accper`) | 输入特征冻结截止日 | **标签知识截断日 $T_{\text{mask}}$（仅 `FirstAnnounceDate <= T_mask` 可见）** | 预计观测数 $N$ | 预计可见正样本 $N_+$ | 严谨防泄漏用途说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **历史模板基底** | **2017** | `2018-04-30` | 不参与梯度回传，仅构建 2018 年度所需的 $t-1$ 事务所/行业/主题 KAM 模板先验库 | ~3,300 | — | 确保训练首年（2018）每家公司均具备完备无断层的 $t-1$ 模板锚点 |
| **训练集 (Train)** | **2018 – 2021** | `2022-04-30` | 调参选模期掩蔽于 **`2023-04-30`**；超参锁定后于 `2024-05-01` 正式预测前可更新至 **`2024-04-30`** | ~13,600 | ~880 – 1,050 | 拟合向量均值 $\boldsymbol{\mu}_{\text{train}}$、表格标准化参数与全部可训练网络权重 |
| **验证集 (Val)** | **2022** | `2023-04-30` | **`2024-04-30`**（严格早于 2023 年报集中筛查日 `2024-05-01`，实现 **100% 零日期重叠**） | ~4,100 | ~210 – 250 | 早停（Early Stopping）、超参数寻优与概率校准检验 |
| **测试集 (Test)** | **2023 – 2024** | `2025-04-30` | **`2026-12-15`**（采用最新全量已公开重述/处罚公告评估真实事前预警捕获力；同时分报 2023、2024 单年及 2024 滚动扩展重训表现） | ~8,800 | **~460 – 580** | 样本外盲测（稳超 $\ge 400$ 正例红线，统计检验功效充足） |

### 1.4 `DeBoil-EDL` 模型总架构图（Mermaid `flowchart LR`）

```mermaid
flowchart LR
    subgraph DataLayer["1. CSMAR / CNRDS 时点对齐层 (首次披露原始口径 <= t+1年4月30日)"]
        D1["CNRDS CMDA 切段文本 · 经营与风险段落 (Lm <= 32)"]
        D2["CNRDS KAMD / CSMAR · 事项级 KAM 描述与应对 (0 <= Lk <= 6)"]
        D3["CSMAR 首次披露原始财报 28 维比率 + 10 维治理与 t-1/t-2 历史问询"]
    end

    subgraph ColabLayer["2. [Colab 离线预抽取层] (NVIDIA L4 · Frozen BGE-M3 · 一次耗 ~18-24 CU)"]
        C1["Frozen BGE-M3 (FP16) 编码 + 训练集全局均值中心化去各向异性"]
        C2["t-1 完整年度二阶经验贝叶斯层级收缩同群模板锚点 (零除零 · 零披露日偏误)"]
        C3["非负锥二阶 Gram-Schmidt 正交投影解耦 (e_self + e_peer + e_spec)"]
        C4[("共享特征底座 data/embeddings/shared_bge_m3.pt (100% 双轨复用)")]
    end

    subgraph LocalLayer["3. [RTX 3050 可训练创新层] (~1.5M 参数 · FP16 单轮 < 90s · 10组消融 < 25min)"]
        L1["风险隐空间投影适配器 (1024-d -> 256-d + LayerNorm + Dropout)"]
        L2["空槽增强 (Null-Sink k_0, v_0=0) 非对称跨文档风险漏检注意力 (兼容 Lk=0)"]
        L3["门控风险未覆盖残差池化 + 双维模板化率统计特征 (rho_self, rho_peer)"]
        L4["原始财务比率与审计治理门控残差编码器 (Gated Residual MLP)"]
        L5["三视图同步对称 Yager 冲突保真主观逻辑融合 + 单调有向审计冲突门控"]
        L6["Train 专属：CRID 当期问询 6 类议题辅助头 (Val/Test 物理拔除)"]
        L7["输出：重述风险概率 P_hat + 认知不确定性 u + CPA 人工转交告警 + Group SHAP & 句对底稿卡"]
    end

    D1 --> C1
    D2 --> C1
    C1 --> C2 --> C3 --> C4
    D3 --> C4
    C4 --> L1 --> L2 --> L3 --> L5
    C4 --> L4 --> L5
    L3 -. "仅 Train 多任务梯度回传" .-> L6
    L5 --> L7
```

### 1.5 核心数学形式化建模（LaTeX）

#### 模块一：去各向异性与经验贝叶斯层级非负锥二阶正交解耦（Colab 离线计算，零参数泄漏）
预训练语言模型句向量在高维空间存在窄锥各向异性（任意两句原始余弦基线偏高）。令冻结 `BGE-M3` 输出的原始 1024 维向量经**训练集全局均值** $\boldsymbol{\mu}_{\text{train}}$ 中心化并单位化：
$$\tilde{\mathbf{e}} = \text{Norm}\!\left(\mathbf{e} - \boldsymbol{\mu}_{\text{train}}\right) = \frac{\mathbf{e} - \boldsymbol{\mu}_{\text{train}}}{\left\|\mathbf{e} - \boldsymbol{\mu}_{\text{train}}\right\|_2 + \epsilon}$$

对公司 $i$ 在第 $t$ 年披露的第 $l$ 项 KAM（审计师所属事务所 $a$、证监会行业 $c$、标准事项主题 $\tau \in \{1,\dots,12\}$），严格基于 **$t-1$ 完整年度已披露 KAM 语料** 构造两阶段经验贝叶斯层级收缩同群模板锚点 $\bar{\mathbf{e}}_{a,c,\tau,t-1}^{\text{peer}}$（先验强度 $m_1=m_2=5$，混合权重 $\eta=0.6$，确保任意稀疏格 $n_{a,c,\tau,t-1}=0$ 乃至 $n_{a,\tau,t-1}=0$ 时均平滑回退至行业/全局主题先验，永不除零且彻底消除同年度披露早晚偏误）：
$$\boldsymbol{\mu}_{a,\tau,t-1}^{\text{firm}} = \frac{n_{a,\tau,t-1}\bar{\mathbf{e}}_{a,\tau,t-1} + m_1 \bar{\mathbf{e}}_{\tau,t-1}}{n_{a,\tau,t-1} + m_1}, \qquad \bar{\mathbf{e}}_{a,c,\tau,t-1}^{\text{peer}} = \text{Norm}\!\left(\frac{n_{a,c,\tau,t-1}\bar{\mathbf{e}}_{a,c,\tau,t-1} + m_2\left(\eta\,\boldsymbol{\mu}_{a,\tau,t-1}^{\text{firm}} + (1-\eta)\,\bar{\mathbf{e}}_{c,\tau,t-1}\right)}{n_{a,c,\tau,t-1} + m_2}\right)$$

设企业自身在 $t-1$ 期同主题最相似 KAM 单位向量为 $\hat{\mathbf{u}}_1 = \tilde{\mathbf{e}}_{i,t-1,\tau}^{\text{self}}$（若上期无同主题 KAM 则置 $\hat{\mathbf{u}}_1 = \mathbf{0}$）。为防止中心化空间中的负向不相似被误计入“正向模板抄袭”，采用**非负锥二阶 Gram-Schmidt 正交投影**依次剥离**跨期自我复制分量** $\mathbf{e}_{i,t,l}^{\text{self}}$ 与**同群事务所/行业模板分量** $\mathbf{e}_{i,t,l}^{\text{peer}}$，还原纯粹的**特质性审计应对向量** $\mathbf{e}_{i,t,l}^{\text{spec}}$：
$$c_{1} = \max\!\left(0,\; \langle \tilde{\mathbf{e}}_{i,t,l}^{\text{KAM}},\, \hat{\mathbf{u}}_1 \rangle\right), \qquad \mathbf{e}_{i,t,l}^{\text{self}} = c_{1}\hat{\mathbf{u}}_1, \qquad \mathbf{r}_{i,t,l} = \tilde{\mathbf{e}}_{i,t,l}^{\text{KAM}} - \mathbf{e}_{i,t,l}^{\text{self}}$$
$$\hat{\mathbf{u}}_2 = \text{Norm}\!\left(\bar{\mathbf{e}}_{a,c,\tau,t-1}^{\text{peer}} - \mathbb{I}(c_1 > 0)\langle \bar{\mathbf{e}}_{a,c,\tau,t-1}^{\text{peer}},\, \hat{\mathbf{u}}_1 \rangle \hat{\mathbf{u}}_1\right), \qquad c_{2} = \max\!\left(0,\; \langle \mathbf{r}_{i,t,l},\, \hat{\mathbf{u}}_2 \rangle\right), \qquad \mathbf{e}_{i,t,l}^{\text{peer}} = c_{2}\hat{\mathbf{u}}_2, \qquad \mathbf{e}_{i,t,l}^{\text{spec}} = \mathbf{r}_{i,t,l} - \mathbf{e}_{i,t,l}^{\text{peer}}$$
由正交勾股定理，任意事项恒满足精确能量守恒分解：
$$\rho_{i,t,l}^{\text{self}} + \rho_{i,t,l}^{\text{peer}} + \left\|\mathbf{e}_{i,t,l}^{\text{spec}}\right\|_2^2 \equiv 1, \qquad \text{其中}\;\; \rho_{i,t,l}^{\text{self}} = c_1^2 \in [0,1], \quad \rho_{i,t,l}^{\text{peer}} = c_2^2 \in [0,1]$$
当某项 KAM 完全照搬上期或同所模板时，$\left\|\mathbf{e}_{i,t,l}^{\text{spec}}\right\|_2 \to 0$，自然压制其在跨文档注意力中的有效应对信号。

#### 模块二：带可学习“未响应审计空槽（Null-Sink）”的非对称跨文档风险漏检注意力（本地 RTX 3050 训练）
将 MD&A 段落矩阵与解耦后的特质性 KAM 矩阵通过可训练领域适配器投影至风险隐空间 $\mathbb{R}^{d_h}$（$d_h = 256$），得 $\mathbf{H}_M \in \mathbb{R}^{L_m \times d_h}$ 与 $\mathbf{H}_K^{\text{spec}} \in \mathbb{R}^{L_k \times d_h}$。针对标准跨注意力中 Softmax 强制行和为 1（即使所有 KAM 均未回应某条 MD&A 重大风险，仍会强行拼凑伪对齐向量）以及法定无法表示意见无 KAM（$L_k=0$）的结构痛点，引入**可学习空槽键 $\mathbf{k}_{\emptyset} \in \mathbb{R}^{d_h}$ 与恒零值槽 $\mathbf{v}_{\emptyset} = \mathbf{0} \in \mathbb{R}^{d_h}$**：
$$\mathbf{A} = \text{Softmax}\!\left(\frac{(\mathbf{H}_M \mathbf{W}_Q)\left[\mathbf{H}_K^{\text{spec}}\mathbf{W}_K;\; \mathbf{k}_{\emptyset}^\top\right]^\top}{\sqrt{d_h}}\right) \in \mathbb{R}^{L_m \times (L_k + 1)}, \qquad \tilde{\mathbf{H}}_{M \leftarrow K} = \mathbf{A}_{:, 1:L_k}\left(\mathbf{H}_K^{\text{spec}}\mathbf{W}_V\right)$$
令第 $m$ 段 MD&A 分配给空槽的注意力权重为 $a_{m,\emptyset} = A_{m, L_k+1} \in (0,1]$（即**审计未响应逃逸率**；当 $L_k=0$ 时 $a_{m,\emptyset} \equiv 1, \tilde{\mathbf{H}}_{M \leftarrow K} = \mathbf{0}$）。构造门控风险漏检残差矩阵并聚合为跨文本错位表征 $\mathbf{z}_{i,t}^{\text{mis}}$：
$$\mathbf{D}_{i,t} = \text{LayerNorm}\!\left(\mathbf{H}_M \mathbf{W}_M - \tilde{\mathbf{H}}_{M \leftarrow K}\right) \odot \sigma\!\left(\mathbf{W}_g \left[\mathbf{H}_M \mathbf{W}_M;\; \tilde{\mathbf{H}}_{M \leftarrow K};\; \mathbf{a}_{\emptyset}\right]\right), \qquad \mathbf{z}_{i,t}^{\text{mis}} = \left[\text{AttnPool}(\mathbf{D}_{i,t});\; \bar{\rho}_{i,t}^{\text{self}};\; \bar{\rho}_{i,t}^{\text{peer}};\; \bar{a}_{i,t,\emptyset}\right]$$

#### 模块三：三视图同步对称 Yager 冲突保真融合与单调有向审计冲突门控（本地 RTX 3050 训练）
对跨文本错位视图、首次披露原始财务视图与审计治理视图 $v \in \{\text{mis}, \text{fin}, \text{gov}\}$，各自通过非负证据头输出二分类证据量 $\mathbf{e}^{(v)} = \text{Softplus}(f_v(\mathbf{z}^{(v)})) \in \mathbb{R}_+^2$，对应 Dirichlet 参数 $\boldsymbol{\alpha}^{(v)} = \mathbf{e}^{(v)} + \mathbf{1}$、总证据强度 $S^{(v)} = \alpha_0^{(v)} + \alpha_1^{(v)}$、主观逻辑信念质量 $b_k^{(v)} = e_k^{(v)} / S^{(v)}$（$k \in \{0,1\}$）及认知不确定性 $u^{(v)} = 2 / S^{(v)}$（满足 $b_0^{(v)} + b_1^{(v)} + u^{(v)} = 1$）。

为彻底克服经典 Dempster 组合规则在视图高度冲突时因除以 $(1-K)$ 引发的 Zadeh 悖论（冲突越剧烈，融合不确定性反而坍缩趋零），同时避免成对顺序应用 Yager 算子导致的非结合律（顺序依赖）缺陷，定义**三视图同步对称 Yager 冲突保真融合算子**：
$$b_k^{\text{fused}} = \prod_{v \in \{\text{mis},\text{fin},\text{gov}\}} \left(b_k^{(v)} + u^{(v)}\right) - \prod_{v \in \{\text{mis},\text{fin},\text{gov}\}} u^{(v)} \quad (k \in \{0,1\})$$
$$K_{\text{total}} = 1 - \sum_{k \in \{0,1\}} \prod_{v} \left(b_k^{(v)} + u^{(v)}\right) + \prod_{v} u^{(v)}, \qquad u^{\text{fused}} = \prod_{v} u^{(v)} + K_{\text{total}} = 1 - b_0^{\text{fused}} - b_1^{\text{fused}}$$
该算子具备**严格置换不变性、无分母爆炸且总质量恒等于 1**，将跨视图证据矛盾质量 $K_{\text{total}}$ 无损转化为融合认知不确定性 $u^{\text{fused}}$（直接驱动高冲突样本向注册会计师人工复核分流）。进一步基于审计风险模型（重大错报风险高而检查风险应对松懈时审计风险倍增的非对称特性），提取**有向审计红旗冲突向量**：
$$\mathbf{c}_{i,t} = \left[b_1^{\text{mis}} b_0^{\text{gov}},\;\; b_1^{\text{mis}} b_0^{\text{fin}},\;\; b_1^{\text{fin}} b_0^{\text{gov}}\right]^\top \in [0,1]^3$$
通过参数非负约束 $\mathbf{w}_c = \text{Softplus}(\tilde{\mathbf{w}}_c) \ge \mathbf{0}$ 的单调冲突门控生成最终重述风险预测概率：
$$\hat{p}_{i,t} = \sigma\!\left(\text{logit}\!\left(b_1^{\text{fused}} + \frac{1}{2}u^{\text{fused}}\right) + \mathbf{w}_c^\top \mathbf{c}_{i,t}\right)$$
总体训练目标融合类别加权 Dirichlet 贝叶斯风险损失、错误类零证据 KL 正则项以及**仅在训练集启用**的 `CRID` 当期年报问询 6 类议题多标签交叉熵损失：
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{EDL-Risk}} + \lambda_{\text{KL}}(e) \mathcal{L}_{\text{KL}} + \gamma_{\text{aux}} \mathbb{I}(i \in \mathcal{D}_{\text{train}}) \mathcal{L}_{\text{BCE}}\!\left(\hat{\mathbf{y}}_{i,t}^{\text{inq}}, \mathbf{y}_{i,t}^{\text{inq}}\right)$$

### 1.6 对标 *ESWA / DSS* 顶刊版面的“5 表 + 4 图”实验规划清单

| 图表编号 | 顶刊图表标题与版面定位 | 核心对比维度、评价指标与审稿防御设计 |
| :--- | :--- | :--- |
| **Table 1** | **Dataset Statistics & Point-in-Time Screening Protocol** | 完整披露 A 股（2017 模板基底 / 2018–2021 Train / 2022 Val / 2023–2024 Test）与美股 SEC 匹配集（2020–2024）在 `5 月 1 日` 截点掩蔽前后的正样本数、首次披露原始报表过滤比例、KAM 事项分布及重述公告滞后月数分位数。 |
| **Table 2** | **Out-of-Time Restatement Prediction Performance (A-Share Test Set)** | 对比 **9 大公平基线**（Logistic、`Bao-2020` XGBoost、LightGBM、FinBERT-MLP、`Craja-2020` HAN、`Wang-2023` Fine-Grained Attn、Zero-Shot `Qwen2.5-7B`、`UMAR-2026` Multi-Agent 及本文 `DeBoil-EDL`），汇报 5 随机种子 `Mean ± SD`：**PR-AUC、Recall@5%/10%/20%、Precision@100、NDCG@100、G-Mean、AUROC、ECE（期望校准误差）** 及 Wilcoxon / DeLong 显著性检验。 |
| **Table 3** | **10-Group Component Ablation Study on RTX 3050** | 逐项剥离核心数学设计：① `w/o Mean-Centering`；② `w/o EB-Shrinkage`（展示直接按同期切片均值导致的空集退化）；③ `w/o Self-Decouple`；④ `w/o Peer-Decouple`；⑤ `w/o Null-Sink`（退化为标准 Softmax）；⑥ `w/o Symmetric-Yager`（对比经典 Dempster 除法在高冲突子集上的 ECE 恶化）；⑦ `w/o Directional-Conflict-Gate`；⑧ `w/o CRID-AuxHead`；⑨ `Text-Only`；⑩ `Tabular-Only`。 |
| **Table 4** | **High-Stakes Subgroup Stress Tests & Cross-Institutional Generalization** | **Panel A（A 股实战压力测试）**：① **标准无保留意见子样本（`MAO=0`）** 隐匿重述盲测（外部审计最难识别的灰犀牛）；② **首次重述新犯样本**（剔除历史曾重述老客户，封堵主体记忆捷径）；③ 2024 滚动扩展窗口重训对比。**Panel B（美股跨准则泛化）**：S&P 1500 `osf.io/tv2u5` CAM + `Form 8-K Item 4.02` 重述样本外评测。 |
| **Table 5** | **Cost-Sensitive Audit Utility & Epistemic Human-in-the-Loop Triage** | **Panel A**：在漏报:误报不对称成本比 $C_{\text{FN}}:C_{\text{FP}} \in \{5:1, 10:1, 20:1\}$ 及固定核查预算 $k \in \{5\%, 10\%\}$ 下的期望审计损失节约率（Expected Cost Saving %）；**Panel B**：按 $(u^{\text{fused}}, \mathbf{c}_{i,t})$ 四象限分层的真实重述率与“高不确定性优先转交资深 CPA 复核”的协同拦截增益。 |
| **Figure 1** | **Overall Architecture & Orthogonal Cone Decoupling Geometry** | 双栏矢量架构总图（左：三端时点防火墙与三视图证据流；右：二阶非负锥正交剥离几何示意图与同步对称 Yager 单纯形映射）。 |
| **Figure 2** | **Audit Budget Lift Curves, PR Curves & Calibration Reliability Diagrams** | 三联实务评估图：(a) Top-$k\%$ 有限核查预算累计重述捕获 Lift 曲线；(b) 极端类别不平衡下的 Precision-Recall 曲线；(c) 概率校准可靠性曲线（直观展示 `DeBoil-EDL` 对 Dempster 过度自信的纠偏）。 |
| **Figure 3** | **Group SHAP Attribution & Conflict-Boilerplate Risk Contour** | 左：基于 `Lin & Gao (2022)` 的四大证据簇（特质风险漏检、双维模板化率、原始报表异常、治理历史问询）Group SHAP 贡献分布；右：$(\bar{\rho}^{\text{peer}}, \|\mathbf{c}_{i,t}\|_1)$ 二维实测重述率等高热力图。 |
| **Figure 4** | **CPA-Auditable Red-Flag Evidence Card (Case Study A)** | 选取 2023–2024 测试集中 1 家“当年获标准无保留意见、次年爆出重大差错重述”的真实 A 股案例（**与中文篇案例严格错开**），并列高亮高空槽逃逸权重 $a_{m,\emptyset}$ 的 MD&A 风险原句、模板重复率 $>90\%$ 的 KAM 段落及对应 **CSA 1504 / CSA 1521** 准则核查提示。 |

---

## 模块二：主攻中文篇终极方案（Track C 首选：C1 经管审计核心范式）

> **为什么中文篇首选 `C1-1`（经管审计实证范式）而非 `C2`（信管交叉范式）？**
> 1. **100% 零成本复用数据底座**：`C1-1` 直接读取 `E1` 第 1–3 周产出的同一套 CSMAR/CNRDS 清洗面板与 `BGE-M3` 离线向量缓存，无需像 `C2-1` 那样另行手建 400 条审计准则知识图谱和清洗附注长文本；
> 2. **学术边界天然绝缘**：英文 `E1` 走“端到端可训练深度网络 + 跨期时点预测（How to Predict）”，中文 `C1-1` 走“无训练参数确定性几何测度 + 面板因果识别与机制检验（Why It Happens）”，两篇论文**零共享模型权重、零共享实验方程、零共享图表**，从根源上杜绝重复发表嫌疑，且最契合“审计硕士”专业学位答辩委员会的审美偏好。（注：若后续希望加投中文图情/信管核心，`C2-1` 作为完全独立的数据与方法备选保留。）

### 2.1 敲定中文标题与“冲顶 C 刊 → 稳投快审北大核心”梯度选刊表

- **定稿中文标题**：
  **《年报“言审背离”与审计失败风险——基于预训练语言模型正交语义解耦的经验证据》**
- **梯度目标期刊选刊矩阵**：

| 选刊梯度 | 目标期刊名称 | 期刊级别与分区 | 审稿周期与风格匹配度诊断 | 投稿梯次策略 |
| :--- | :--- | :--- | :--- | :--- |
| **第一梯队（冲顶旗舰）** | **《审计研究》** | CSSCI / FMS T1 / 中国审计学最高权威期刊 | 外审约 4–6 个月；极度看重中国本土审计准则痛点（CSA 1504/1521 执行异化）、严谨审计理论概念（清洁意见下的审计失败）及扎实的文本新指标效度检验（如 `郭照蕊等, 2023`; `胡国强等, 2024`） | **首轮头号冲刺**（导师通讯/合著，严抓审计理论深度与三重内生性） |
| **第二梯队（主力 C 刊）** | **《审计与经济研究》**<br>**《会计与经济研究》**<br>**《中南财经政法大学学报》** | CSSCI 核心库 / 北大核心 | 初审快（通常 3–4 周知晓是否进外审，总周期 3–5 个月）；对“审计质量 + 预训练语言模型细粒度文本测度 + 同签字师 IV / 强制轮换 DID”高度青睐，对硕士生与导师合作稿件友好 | 首轮若未进外审则无缝改投，力争毕业前拿下 CSSCI 录用 |
| **第三梯队（快审北核兜底）** | **《会计之友》**<br>**《财会月刊》** | 北大核心（中文核心期刊） | **快审标杆**（通常 3–6 周出审稿结果）；高度重视注册会计师执业监管实务、新审计报告准则评价与数智审计治理启示 | 临近毕业成果审核截止线时的稳妥快审保底方案 |

*(注：若课题组偏向管理科学交叉方向，亦可将同套指标拓展投递 CSSCI 源刊《管理评论》或《管理学报》，但优先主攻上述纯正审计会计梯队胜率最高。)*

### 2.2 基于共享 `BGE-M3` 离线向量的确定性“言审背离度（`Div_MK`）”构造公式

遵循《审计研究》对指标**完全透明可复现（零神经网络黑箱随机权重）**以及《中国注册会计师审计准则第 1504 号》第六条（**发表无法表示意见时法定不得沟通关键审计事项**）的制度硬约束，在 2017–2024 年非无法表示/否定意见且合法披露 KAM（$L_k \ge 1$）的 A 股样本上，直接利用 Colab 预抽取的中心化单位向量在本地 Mac CPU（< 3 分钟）导出确定性连续指标 `Div_MK`：

1. **提取管理层实质风险句段集 $\mathcal{R}_{i,t}^{M}$**：从年报 MD&A 中锁定“可能面对的风险/未来发展展望”章节（及含 Loughran-McDonald 中文金融负面/不确定风险词的经营段落），记句段中心化单位向量集为 $\mathcal{R}_{i,t}^{M} = \{\tilde{\mathbf{e}}_{i,t,m}^{M}\}_{m=1}^{M_r}$，按各段落风险词密度赋予归一化重要度权重 $w_{i,t,m} = \frac{\text{RiskWords}_{i,t,m} + 1}{\sum_{m'=1}^{M_r}(\text{RiskWords}_{i,t,m'} + 1)}$。
2. **二阶非负正交剥离 KAM 模板与准则套话**：对每项 KAM 单位向量 $\tilde{\mathbf{e}}_{i,t,l}^{\text{KAM}}$，以自身上期同主题向量 $\hat{\mathbf{u}}_1$ 与同年度除自身外（Leave-One-Out）“同事务所×同事项主题”经验贝叶斯收缩均值 $\hat{\mathbf{u}}_2$ 为基底，执行与 1.5 节同构的无参数非负锥二阶 Gram-Schmidt 正交投影，提取特质性审计应对向量 $\mathbf{e}_{i,t,l}^{\text{spec}}$（满足 $\|\mathbf{e}_{i,t,l}^{\text{spec}}\|_2 = \sqrt{1 - \rho_{i,t,l}^{\text{self}} - \rho_{i,t,l}^{\text{peer}}} \in [0,1]$）。
3. **测算加权风险未响应语义缺口并做行业-年度标准化**：对每段管理层风险陈述 $m$，计算其被审计师全部特质性 KAM 应对向量覆盖的最大正向语义内积，求加权未覆盖缺口并在“行业-年度（$c,t$）”内标准化为 `Div_MK`：
$$\text{RawDiv}_{i,t} = \sum_{m=1}^{M_r} w_{i,t,m} \left(1 - \max_{1 \le l \le L_k} \max\!\left\{0,\; \langle \tilde{\mathbf{e}}_{i,t,m}^{M},\; \mathbf{e}_{i,t,l}^{\text{spec}} \rangle\right\}\right) \in [0, 1], \qquad \text{Div\_MK}_{i,t} = \frac{\text{RawDiv}_{i,t} - \mu_{c,t}}{\sigma_{c,t}}$$

- **相比传统词典法 / TF-IDF 的不可替代性（直击审稿人灵魂拷问）**：
  ① **剥离准则标准套话伪相似**：传统 TF-IDF 余弦会把大段照搬审计准则原文的免责套话算作高权重词项，而正交去模板令纯模板 KAM 的 $\|\mathbf{e}_{i,t,l}^{\text{spec}}\|_2 \to 0$，使其无法虚假冲抵风险缺口；
  ② **跨越专业术语鸿沟的深层语义对齐**：管理层在 MD&A 用业务语言描述“下游头部地产客户回款周期拉长”，而勤勉的 CPA 在 KAM 用审计专业语言描述“按单项与账龄组合复核预期信用损失模型并执行穿透函证”，两段文字表面词项几乎零重叠（TF-IDF 误判为背离），唯有 `BGE-M3` 稠密语义空间能准确识别二者实质呼应！

### 2.3 研究假说体系（H1–H3）

- **假说 H1（职业怀疑失灵与审计失败效应假说）**：在控制管理层 MD&A 异常语调操纵及传统 KAM 篇幅/相似度特征后，上市公司年报“言审背离度（`Div_MK`）”越高，表明注册会计师对被审计单位已暴露经营风险的职业怀疑与特质性核查应对越不足，该期财报发生**审计失败**（当期获标准无保留意见但该期财报事后发生实质性差错重述或会计违规处罚）的概率显著越高。
- **假说 H2（客户经济依赖与审计投入缩水双机制假说）**：高“言审背离”在动机端源于**客户经济重要性（`ClientImp`）引致的审计独立性受损**，在行为端伴随**实质性审计努力不足（异常审计报告时滞缩短与特质性核查程序动词密度下降）**，进而传导放大审计失败风险。
- **假说 H3（强制轮换与一线监管溢出纠偏假说）**：当签字注册会计师经历**连续执业满 5 年法定强制轮换**，或同一签字师审计的其他非同行业客户上期收到**证券交易所年报问询函（监管威慑溢出）**时，外生独立性重置与监管压力会显著抑制“言审背离”并削弱其对审计失败的诱发效应。

### 2.4 完整计量回归方程与三重内生性识别设计

#### （1）基准双向固定效应回归方程
在 2017–2024 年沪深 A 股非金融、非 ST 面板上（基准回归严格聚焦**当期获标准无保留意见**样本以精准对应审计学“审计失败”定义；全样本纳入保留/带强调事项段意见并控制意见类型作为稳健性检验；所有连续变量执行上下 1% Winsorize 缩尾；采用**公司层面聚类稳健标准误 Firm-Clustered Robust SE**，同时汇报面板固定效应 LPM 与面板 Logit 平均边际效应）：
$$\text{AuditFail}_{i,t}^{\text{future}} = \beta_0 + \beta_1 \text{Div\_MK}_{i,t} + \beta_2 \text{AbTone\_MDA}_{i,t} + \beta_3 \text{TFIDF\_Sim}_{i,t} + \sum_k \gamma_k \text{Controls}_{i,t} + \mu_i + \lambda_t + \varepsilon_{i,t}$$

- **被解释变量 $\text{AuditFail}_{i,t}^{\text{future}}$**（注意下标为 **$t$ 期财报在后续年度暴露的审计失败**，严格纠正误写为 $t+1$ 期新发错报的常见概念错误）：
  1. `Fail_Restate_{i,t}`：公司 $i$ 第 $t$ 期年报获标准无保留意见，但第 $t$ 期财报在 $t+1$ 至 $t+3$ 期发生实质性前期会计差错更正重述（取自 CNRDS `EIQD` 与 CSMAR 差错更正附注表）取 1，否则取 0；
  2. `Fail_Viol_{i,t}`：公司 $i$ 第 $t$ 期年报获标准无保留意见，但因第 $t$ 期财报存在虚增利润、虚假记载或重大遗漏在后续年度被证监会、财政部或交易所公开处罚取 1，否则取 0；
  3. 审计质量连续辅助指标：修正 Jones 模型操控性应计利润绝对值 $|\text{DA}_{i,t}|$。
- **核心解释变量与竞争性文本控制变量**：
  核心解释变量为 $\text{Div\_MK}_{i,t}$（预期 $\beta_1 > 0$ 且显著）；**显式控制** `王海林等 (2026，《会计研究》)` 的 MD&A 异常语调操纵 `AbTone_MDA`、传统 MD&A-KAM 词频余弦相似度 `TFIDF_Sim`、KAM 事项条数 `KAM_Num` 与字数对数 `KAM_Len`，以及公司财务与治理控制变量集（`Size, Lev, ROA, Loss, Growth, InvRec, CashRatio, OCF, Top1, Indep, Dual, Big4, Tenure, Switch, LnFee`）；固定效应同时汇报 `Firm FE + Year FE`（$\mu_i + \lambda_t$）与 `Industry × Year FE` 双重规格。

#### （2）三重内生性救命闭环（拒绝“生搬硬套同行业均值 IV”）
1. **双工具变量两阶段回归（IV-2SLS，彻底破解重名与分所代码缺失）**：
   利用 **CNRDS `CARD` 签字注册会计师唯一人员代码**（辅以 `事务所代码 + 签字师姓名` 校验消歧），构造两个满足排他性约束的供给侧工具变量：
   - **`IV1_CPAPeerDiv`**：同一签字 CPA（主审或复核签字师）在同一年执业的**其他非同行业（剔除同一证监会大类行业）上市公司**的平均 `Div_MK`；
   - **`IV2_ProvFirmPeerDiv`**：同一会计师事务所×同一省份（办公执业辖区）在同一年审计的**其他非同行业客户**（剔除本签字师本人客户）的平均 `Div_MK`。
   - *相关性与排他性论证*：年报审计忙季（1–4 月）同一签字师与同省执业团队高度共享底稿复核尺度与 KAM 撰文习惯（强相关，预期 Kleibergen-Paap rk Wald $F \gg 20$）；而完全不同行业的其他企业审计报告行文风格，除通过影响该审计团队对目标公司的审计沟通质量外，不存在直接导致目标公司自身财务报表发生会计差错的渠道。回归中额外控制“同签字师其他非同行客户的平均规模、杠杆与亏损率”，并汇报 **Hansen $J$ 过度识别检验** 以严证外生性。
2. **双外生制度冲击检验（多期 DID）**：
   - *冲击 A（法定 5 年期满签字师强制轮换）*：依据《证监会计字〔2003〕13 号》，在**未变更会计师事务所**样本中，识别签字 CPA 连续签字满 5 年触发的**法定强制换人**（完全由历史签字年限算术决定，外生于企业第 $t$ 期突发财务恶化驱动的主动换所/换师），构建多期 DID（附事前平行趋势事件研究图），检验外生新签字师介入是否显著压降 `Div_MK`（“新视角纠偏效应”）；
   - *冲击 B（非同行客户年报问询监管溢出）*：借鉴 `江承鑫等 (2024，《会计研究》)`，以“同一签字 CPA 审计的其他非同行业客户在 $t-1$ 期收到交易所年报问询函”作为外生监管震慑冲击，检验监管溢出对当期 `Div_MK` 及审计失败的抑制作用。
3. **部分可观测双变量 Probit 模型（Partially Observable Bivariate Probit，`Poirier, 1980`; `Wang, 2013`）**：
   针对“事后未被重述/处罚 $\neq$ 绝对无审计失职”的部分可观测偏误，联立估计潜变量**审计失职发生方程 $Z_{1,i,t}^*$** 与**事后稽查暴露方程 $Z_{2,i,t}^*$**（可观测 $\text{AuditFail}_{i,t}^{\text{future}} = \mathbb{I}(Z_{1}^* > 0) \cdot \mathbb{I}(Z_{2}^* > 0)$），在暴露方程中纳入“注册地所属省级证监局辖区历史稽查处罚强度”与“财经媒体负面关注度”作为排他识别变量，剥离稽查发现率干扰。

### 2.5 对标《审计研究》规范的“6 张标准实证三线表”规划

| 三线表编号 | 标准中文三线表标题 | 核心列布局（Panel / Columns）与实证职责 |
| :--- | :--- | :--- |
| **表 1** | **主要变量定义、描述性统计与单变量分组检验** | **Panel A**：核心变量符号与计算口径；**Panel B**：全样本 N、均值、标准差、P25、中位数、P75；**Panel C**：按 `Div_MK` 中位数分组的未来实质性重述率、`Fail_Viol` 率及 $|\text{DA}|$ 均值/中位数差异 $t/z$ 检验。 |
| **表 2** | **“言审背离度（`Div_MK`）”构念有效性检验（Construct Validity Check）** | **Panel A（人工盲评收敛效度）**：分层随机抽取 300 份年报，由 2 名审计专业研究者按标准化量表双盲评价“MD&A 风险—KAM 实质应对背离程度”，汇报评分者间一致性 **Cohen's $\kappa$** 及与 `Div_MK`、传统 `TFIDF_Sim` 的相关系数显著性对比；**Panel B（监管外部效度）**：验证 `Div_MK` 对年报披露后 1–3 个月内是否收到交易所年报问询函（`Inq_t`）及问询财务问题数的显著增量预测力。 |
| **表 3** | **年报“言审背离”与审计失败风险：基准面板回归结果** | 第 (1)–(3) 列因变量为 `Fail_Restate_{i,t}`（单变量 + 控制变量 + 同时控制 `AbTone_MDA` 与 `TFIDF_Sim` + Firm & Year FE）；第 (4)–(6) 列因变量为 `Fail_Viol_{i,t}`；附面板 Logit 边际效应列，证实 `Div_MK` 的增量解释力。 |
| **表 4** | **内生性检验：双工具变量 2SLS、外生强制轮换/问询冲击 DID 与双变量 Probit** | **Panel A**：`IV1_CPAPeerDiv + IV2_ProvFirmPeerDiv` 一阶段与二阶段回归（完整汇报 KP rk LM、KP rk Wald $F$、Hansen $J$ $p$ 值）；**Panel B**：签字 CPA 5 年法定强制轮换多期 DID（附事前事后动态系数检验）与同师非同行问询溢出冲击；**Panel C**：部分可观测双变量 Probit 双方程联立估计。 |
| **表 5** | **稳健性检验与作用机制检验** | **Panel A（稳健性）**：① 限定 2018–2024 均衡有前值面板；② 纳入保留/带强调事项段意见全样本；③ 替换因变量为 $|\text{DA}_{i,t}|$ 与财务重述调减盈余幅度；④ 倾向得分熵平衡匹配（Entropy Balancing）。**Panel B（双机制检验）**：① 客户经济重要性（`ClientImp`）诱发路径；② 异常审计时滞（`AbLag`）与 KAM 实质核查程序动词密度缩水路径。 |
| **表 6** | **异质性分析（审计供给能力与内外部治理环境）** | 四组分组及交互检验（均汇报组间系数差异费舍尔置换检验 Bootstrap $p$ 值）：① 国际四大/国内八大 vs. 其他中小事务所；② 审计师行业专长高 vs. 低；③ 被审计单位内部控制质量高 vs. 低；④ 机构投资者持股/分析师跟踪高 vs. 低。 |

---

## 模块三：“一次数据清洗、双篇合规产出、无缝合成硕士大论文”协同路线图

### 3.1 100% 复用的底层 CSMAR / CNRDS 流水线与 Colab 语义缓存

通过仓库内置的 `_shared_data/` 单点存储与 Git Worktree 软链机制（见 [docs/worktree_guide.md](../worktree_guide.md)），**前 3 周在 `wt-data` 执行一次数据工程，即可同时喂饱英文 `E1` 与中文 `C1-1`**：

1. **100% 复用的结构化面板拼表流水线（`src/data_pipeline/`，Week 1–2）**：
   - `01_extract_first_reported_financials.py`：从 CSMAR 提取 2016–2024 **首次披露原始报表口径** 28 维底层财务比率（同时作为 `E1` 的 View 2 输入张量 $\mathbf{x}_{i,t}^{\text{fin}}$ 与 `C1-1` 的财务控制变量 + $|\text{DA}|$ 计算底座）；
   - `02_align_audit_governance_cpa.py`：对齐 CSMAR 审计意见、审计费用、公司治理与 CNRDS `CARD` 签字 CPA 唯一人员编码（同时产出 `E1` 的 View 3 治理向量、`C1-1` 的 5 年法定强制轮换 DID 标识及同签字师/同省事务所双 IV 分组键）；
   - `03_build_point_in_time_labels.py`：合并 CNRDS `EIQD` 实质性差错重述与 CSMAR 财报违规处罚表，输出精确到 `Accper + FirstAnnounceDate` 的主事件表（对 `E1` 按 `5 月 1 日` 动态掩蔽生成防泄漏时序标签；对 `C1-1` 交集 `MAO == 0` 生成审计失败因变量）；
   - `04_segment_mda_kam_crid.py`：切分 CNRDS `CMDA` 段落、标准化 `KAMD` 12 类事项主题、映射 `CRID` 年报问询 6 类议题。
2. **100% 复用的 Colab 云端语义向量缓存（`notebooks/colab/01_bge_m3_encode_decouple.ipynb`，Week 3）**：
   - 在 Colab NVIDIA L4 上以 FP16 批处理运行**仅一次**冻结 `BGE-M3`（含断点续传，预计耗时 10–13 小时，仅消耗 **~18–24 CU**，不足单月 200 CU 配额的 12%）；
   - 落盘至 `_shared_data/embeddings/shared_bge_m3_2017_2024.pt` 与 `.parquet`：
     - **分流至英文 `E1`（`wt-model`）**：加载句段级张量，在 Windows RTX 3050 上训练 `DeBoil-EDL` 神经网络与 10 组消融；
     - **分流至中文 `C1-1`（`wt-cn-paper`）**：Mac CPU 运行 3 分钟无参数几何脚本直接导出 `panel_c1_div_mk.dta`，即刻进入 Stata 计量回归。

### 3.2 英文篇与中文篇的严格学术边界对比表（零重叠防自我剽窃防火墙）

严格遵守国际出版伦理委员会（COPE）与国内学术规范，两篇论文在五大核心维度建立**零重叠物理边界**：

| 学术边界维度 | 英文主攻篇 `E1`（目标：*ESWA / DSS*） | 中文主攻篇 `C1-1`（目标：*《审计研究》/《审计与经济研究》*） | 合规零重叠保障机制 |
| :--- | :--- | :--- | :--- |
| **核心研究问题** | **预测建模与智能审计决策支持（How to Predict & Triage）**：如何通过层级去模板注意力与冲突保真主观逻辑神经网络，在有限审计核查预算下最大化样本外错报捕获率、校准度与人机协同分流收益？ | **审计制度经济后果与因果识别（Why It Happens & Institutional Cure）**：中国新审计报告准则下为何产生“言审背离”？它是否因果诱发清洁意见下的注册会计师审计失败？受何种经济激励驱动与监管制度纠偏？ | 交叉学科算法工程问题 vs. 本土审计经济学因果机制问题，读者群与理论贡献零重叠 |
| **因变量（$Y$）定义** | 严格按 `5 月 1 日` 时点掩蔽的**广义实质性财务重述/违规风险 $Y_{i,t}$**（覆盖全部意见类型样本，重点考核事前未知状态下的 Top-$k\%$ 排序拦截） | 严格审计学定义的**清洁意见事后审计失败 $\text{AuditFail}_{i,t}^{\text{future}}$**（限定当期出具标准无保留意见但事后发生实质性重述 `Fail_Restate` 或违规处罚 `Fail_Viol`，辅以操控性应计 $|\text{DA}|$） | 预测目标内涵、样本筛选口径与时点掩蔽机制截然不同 |
| **核心方法论** | **端到端有监督深度神经网络（`DeBoil-EDL`）**：可训练空槽跨文档风险漏检注意力 + 同步对称 Yager 主观逻辑融合 + 有向审计冲突门控 + 训练期问询多任务学习 + Group SHAP | **无训练参数确定性几何构念 `Div_MK` + 现代面板计量因果推断**：300 份双盲人工效度检验 + 双向固定效应 + 同签字师/同省双 IV-2SLS + 5 年强制轮换多期 DID + 部分可观测双变量 Probit | 深度学习架构创新 vs. 计量经济学因果推断，**零共享模型权重、零共享数学回归/预测方程** |
| **数据切分与外延拓展** | 2018–2024 严格跨期切分（Train / Val / Test）+ **美股 SEC 10-K (`PCAOB AS 3101` + `Form 8-K Item 4.02`) 跨制度泛化数据集** | 2017–2024 全面板因果估计 + **中国特有签字 CPA 5 年法定强制轮换、省级证监局辖区稽查强度及客户重要性本土制度变量** | 跨国双准则算法泛化 vs. 中国审计监管制度纵深挖掘 |
| **图表、案例与引注规范** | **5 张 ML 实验/消融/代价表 + 4 张架构/PR-校准/SHAP/底稿图**（剖析测试集案例公司 A） | **6 张标准计量经济学三线表**（描述统计、效度、基准、IV/DID/双变量 Probit、机制、异质性；剖析独立案例公司 B） | **零共享表格、零共享图片、零重叠案例**；后投稿件在方法章节规范透明引用前序工作论文 |

### 3.3 无缝整合扩展为“审计硕士毕业大论文”的六章目录草案

两篇独立成果在逻辑上恰好构成 **“制度痛点测度（What）→ 审计失败因果机理与监管纠偏（Why）→ 智能审计预警系统落地（How）”** 的完整硕士学位论文递进闭环：

- **拟定硕士学位论文题目**：
  **《基于跨文本语义解耦的上市公司“言审背离”测度、审计失败效应与智能预警研究》**

  - **第一章 绪论**
    - 1.1 研究背景与现实痛点（CSA 1504/1521 模板化困局、财务重述隐蔽化与数智审计转型）
    - 1.2 研究问题界定与研究意义（审计理论意义与事务所质控/交易所监管实务价值）
    - 1.3 研究内容、技术路线图与结构安排
    - 1.4 主要创新点（测度方法创新、审计因果机制创新、证据冲突预警模型创新）
  - **第二章 制度背景、理论基础与文献综述**
    - 2.1 制度背景：我国新审计报告准则（CSA 1504/1521）、签字师强制轮换与交易所年报问询监管
    - 2.2 理论基础：审计风险模型、委托代理与独立性理论、有限注意力与不确定性证据推理理论
    - 2.3 文献综述：关键审计事项信息含量、管理层年报文本披露、多模态机器学习财务错报预警及文献述评
  - **第三章 年报“言审背离”语义解耦测度构建与有效性检验** *(共享数据工程底座章)*
    - 3.1 首次披露原始报表与跨文档文本数据对齐规范
    - 3.2 基于预训练语言模型经验贝叶斯二阶正交投影的去模板解耦方法
    - 3.3 “言审背离度”指标构造、300 份双盲人工效度评估、监管问询增量效度与行业时序演化特征
  - **第四章 年报“言审背离”对审计失败的影响效应、作用机制与监管纠偏检验** *(核心实证章：有机承接中文篇 `C1-1`)*
    - 4.1 理论分析与研究假说（H1–H3）
    - 4.2 研究设计（样本筛选、审计失败界定、基准固定效应模型）
    - 4.3 基准回归分析与内生性治理（同签字师/同省双工具变量 2SLS、5 年强制轮换与问询溢出 DID、部分可观测双变量 Probit）
    - 4.4 作用机制检验（客户经济依赖路径与审计投入缩水路径）与异质性分析
  - **第五章 面向有限核查预算的跨文档证据冲突深度学习预警系统构建与评估** *(核心算法系统章：有机承接英文篇 `E1`)*
    - 5.1 审计事前筛查时点防泄漏协议（`5 月 1 日` 决策截点与点时标签掩蔽）
    - 5.2 `DeBoil-EDL` 模型架构设计（空槽跨文档风险漏检注意力、同步对称 Yager 主观逻辑融合与有向冲突门控）
    - 5.3 跨期样本外对比实验、10 组模块消融、清洁意见与新犯子样本压力测试及跨市场泛化验证
    - 5.4 代价敏感审计效用评估、人机协同复核分流策略与 Group SHAP / 审计工作底稿级案例复盘
  - **第六章 研究结论、审计实务应用建议与研究展望**
    - 6.1 核心研究结论汇总
    - 6.2 面向会计师事务所（智能独立复核与反模板质控）、监管机构（精准问询靶向分流）与审计准则完善的对策建议
    - 6.3 研究局限性与未来展望

---

## 模块四：经核实无误的首批核心中英文参考文献清单（零幻觉验证版）

> 以下 35 篇核心中英文文献（23 英 + 12 中）已全部通过学术数据库与期刊官网交叉核对真实标题、完整作者、出版年份、期刊卷期页码及 DOI / 唯一标识，可直接录入 `paper/references.bib` 与中文稿参考文献表。

### A. 核心英文参考文献（23 篇）

1. **Bao, Y., Ke, B., Li, B., Yu, Y. J., & Zhang, J. (2020)**. Detecting accounting fraud in publicly traded U.S. firms using a machine learning approach. *Journal of Accounting Research*, 58(1), 199–235. DOI: `10.1111/1475-679X.12292`
2. **Craja, P., Kim, A., & Lessmann, S. (2020)**. Deep learning for detecting financial statement fraud. *Decision Support Systems*, 139, 113421. DOI: `10.1016/j.dss.2020.113421`
3. **Jøsang, A. (2016)**. *Subjective Logic: A Formalism for Reasoning Under Uncertainty*. Springer. DOI: `10.1007/978-3-319-42337-1`
4. **Zavitsanos, E., Mavroeidis, D., Bougiatiotis, K., Spyropoulou, E., Loukas, L., & Paliouras, G. (2021)**. Financial misstatement detection: A realistic evaluation. *Proceedings of the 2nd ACM International Conference on AI in Finance (ICAIF '21)*. DOI: `10.1145/3490354.3494453`
5. **Lin, K., & Gao, Y. (2022)**. Model interpretability of financial fraud detection by group SHAP. *Expert Systems with Applications*, 210, 118354. DOI: `10.1016/j.eswa.2022.118354`
6. **Zhang, C. A., Cho, S., & Vasarhelyi, M. A. (2022)**. Explainable Artificial Intelligence (XAI) in auditing. *International Journal of Accounting Information Systems*, 46, 100572. DOI: `10.1016/j.accinf.2022.100572`
7. **Wang, G., Ma, J., & Chen, G. (2023)**. Attentive statement fraud detection: Distinguishing multimodal financial data with fine-grained attention. *Decision Support Systems*, 167, 113913. DOI: `10.1016/j.dss.2022.113913`
8. **Burke, J. J., Hoitash, R., Hoitash, U., & Xiao, S. X. (2023)**. The disclosure and consequences of U.S. Critical Audit Matters. *The Accounting Review*, 98(2), 59–95. DOI: `10.2308/TAR-2021-0013`
9. **Lennox, C. S., Schmidt, J. J., & Thompson, A. M. (2023)**. Why are expanded audit reports not informative to investors? Evidence from the United Kingdom. *Review of Accounting Studies*, 28, 497–532. DOI: `10.1007/s11142-021-09650-4`
10. **Han, Z., Zhang, C., Fu, H., & Zhou, J. T. (2023)**. Trusted multi-view classification with dynamic evidential fusion. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 45(2), 2551–2566. DOI: `10.1109/TPAMI.2022.3171983`
11. **Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D., & Liu, Z. (2024)**. M3-Embedding: Multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation. *Findings of the Association for Computational Linguistics: ACL 2024*, 2318–2335. DOI: `10.18653/v1/2024.findings-acl.137`
12. **Motie, S., & Raahemi, B. (2024)**. Financial fraud detection using graph neural networks: A systematic review. *Expert Systems with Applications*, 240, 122156. DOI: `10.1016/j.eswa.2023.122156`
13. **Dong, M. M., Stratopoulos, T. C., & Wang, V. X. (2024)**. A scoping review of ChatGPT research in accounting and finance. *International Journal of Accounting Information Systems*, 55, 100715. DOI: `10.1016/j.accinf.2024.100715`
14. **Lu, Q., Du, W., Yang, S., Xu, W., & Zhao, J. L. (2025)**. Can earnings conference calls tell more lies? A contrastive multimodal dialogue network for advanced financial statement fraud detection. *Decision Support Systems*, 189, 114381. DOI: `10.1016/j.dss.2024.114381`
15. **Fotoh, L. E., & Mugwira, T. (2025)**. Exploring Large Language Models in external audits: Implications and ethical considerations. *International Journal of Accounting Information Systems*, 56, 100748. DOI: `10.1016/j.accinf.2025.100748`
16. **Levich, S., & Knust, L. (2025)**. Discriminative meets generative: Automated information retrieval from unstructured corporate documents via (large) language models. *International Journal of Accounting Information Systems*, 56, 100750. DOI: `10.1016/j.accinf.2025.100750`
17. **Zavitsanos, E., Bougiatiotis, K., Sideras, A., & Paliouras, G. (2025)**. Positive-unlabeled learning for financial misstatement detection under realistic constraints. *Proceedings of the 6th ACM International Conference on AI in Finance (ICAIF '25)*, 864–872. DOI: `10.1145/3768292.3770366`
18. **Bai, Y., Wu, Z., Zhang, J., et al. (2025)**. AuditAgent: Expert-guided multi-agent reasoning for cross-document fraudulent evidence discovery. *Proceedings of the 6th ACM International Conference on AI in Finance (ICAIF '25)* (`arXiv:2510.00156`). DOI: `10.1145/3768292.3770383`
19. **Hájek, P., Novotný, J., & Munk, M. (2026)**. Financial statement fraud detection using topic-driven financial sentiment analysis. *Decision Support Systems*, 203, 114615. DOI: `10.1016/j.dss.2026.114615`
20. **Liao, L., Minutti-Meza, M., Sulcaj, V., Zhang, Y., & Zou, Y. (2026)**. Do Key Audit Matters in Hong Kong and Mainland China provide incremental information and improve audit quality? *Contemporary Accounting Research*. DOI: `10.1111/1911-3846.70072`
21. **Sun, X.-S., Huang, J., Wang, G., Zhang, X., Liu, M., & Yang, S.-L. (2026)**. Uncovering financial statement fraud detection with multi-modal positive-unlabeled contrastive learning. *Electronic Commerce Research and Applications*, 77, 101604. DOI: `10.1016/j.elerap.2026.101604`
22. **Wang, Y., Wang, M., Lu, Y., Peng, Z., & Lin, S. (2026)**. Multi-agent framework for audit risk assessment with explicit uncertainty and evidence conflict modeling. *arXiv preprint* `arXiv:2606.15640`.
23. **Wang, J., & Wang, V. X. (2026)**. Introducing an open corpus of Critical Audit Matter (CAM) disclosures. *Open Science Framework Repository*: `https://osf.io/tv2u5/`

### B. 核心中文参考文献（12 篇）

1. **陈运森, 邓祎璐, 李哲 (2019)**. 证券交易所一线监管的有效性研究：基于财务报告问询函的证据. 《管理世界》, 35(3): 169–185.
2. **叶钦华, 叶凡, 黄世忠 (2022)**. 财务舞弊识别框架构建——基于会计信息系统论及大数据视角. 《会计研究》, 2022(3): 3–16.
3. **郭照蕊, 袁嘉浩, 傅毅 (2023)**. 上市公司“答非所问”程度与审计费用——基于年报问询函与回函的综合研究. 《审计研究》, 2023(1): 99–111.
4. **胡国强, 邳宇晨, 孙文祥 (2024)**. 审计师变更的“新视角”效应——基于关键审计事项披露的文本证据. 《审计研究》, 2024(1): 41–52. DOI: `10.3969/j.issn.1002-4239.2024.01.006`
5. **江承鑫, 刘媛媛, 刘婉宙 (2024)**. 年报问询函的审计监管溢出效应——来自文本相似度的证据. 《会计研究》, 2024(3): 150–163. DOI: `10.3969/j.issn.1003-2886.2024.03.011`
6. **李建平, 孙灏, 常闫芃, 朱晓谦 (2024)**. 考虑审计要素多重语义关联的财务欺诈识别. 《管理科学学报》, 27(3): 58–70.
7. **陈建宇, 沈娇, 蔡闫东 (2025)**. 关键审计事项披露能否抑制企业“漂绿”行为？——基于A股重污染上市公司的证据. 《审计与经济研究》, 40(1): 59–72.
8. **李刚, 仇朝朝, 张志鹏, 秦思萌, 薛星楠 (2025)**. 基于多源文本数据和特征增强树模型的上市公司欺诈预测研究. 《中国管理科学》, 33(11): 29–40. DOI: `10.16381/j.cnki.issn1003-207x.2024.0438`
9. **杨国超, 刘琪, 王克敏 (2025)**. “存贷双高”企业的高现金持有之谜——基于现金操纵视角的分析与证据. 《管理世界》, 2025(12).
10. **杨国超, 院茜, 龚强 (2026)**. 自然语言处理与经济学研究范式变革：一个文本分析、理解与生成的框架. 《经济学（季刊）》, 26(3): 343–362.
11. **王海林, 高永昌, 高颖超 (2026)**. 关键审计事项披露与管理层策略性应对：基于MD&A语调操纵的分析. 《会计研究》, 2026(3): 179–192.
12. **张璇, 魏玉洁, 郭丰彰, 孙旭升, 王刚 (2026)**. 基于多模态图表示深度学习的上市公司财务报表舞弊识别研究. 《中国管理科学》, 34(10): 14–27. DOI: `10.16381/j.cnki.issn1003-207x.2024.1765`
