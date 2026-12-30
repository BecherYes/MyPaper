## 三、研究设计

### （一）样本选择与数据来源

依据财会〔2016〕24号文自2017年年报起在全体A股上市公司全面实施新审计报告准则的制度节点，本文选取2017—2024年沪深A股上市公司作为初始样本，并依次执行如下筛选：第一，剔除金融保险业（证监会行业代码`J`），得非金融A股初始观测35,313个（5,497家公司）；第二，剔除ST、*ST及PT异常样本833个，剩余34,480个；第三，遵循CSA 1504第六条法定豁免规则，剔除未披露关键审计事项（`KAM_Num=0`）观测1,106个，剩余33,374个；第四，剔除MD&A风险段或KAM文本向量缺失观测55个，得含非标意见在内的全意见样本33,319个（5,453家公司，含477个非清洁意见样本用于稳健性检验）；第五，严格按审计失败界定（李爽和吴溪，2002；DeFond & Zhang, 2014）剔除上述477个非清洁意见样本，最终确定当期获标准无保留意见的基准样本32,842个公司—年度观测（涵盖5,441家公司）。2017—2024年各年度清洁样本数依次为3,277、3,294、3,397、3,803、4,338、4,691、4,994和5,048个。纳入全部控制变量后，行业×年份固定效应回归完整样本为30,269个（5,335家公司），公司与年份双向固定效应自动剔除328个单期观测公司后为29,941个。

本文数据均来自国内主流权威学术数据库：MD&A文本（`CMDA`，共切分257,555段风险文本）、KAM文本（`KAMD`，共67,869条）、签字注册会计师唯一代码（`CARD`）及盈余重述（`EIQD`）取自CNRDS；首次披露口径财务报表、审计意见、审计费用、公司治理、财报违规主表及证监会针对会计师事务所的行政处罚记录（匹配170起他户受罚事件）取自CSMAR；为弥补CNRDS问询库（`CRID`）2024年记录右删失，本文合并CSMAR交易所问询库（`CMS_InquiriesSE`）并严格剔除半年报、季报及并购重组问询，将2024年年报问询覆盖率由0.02%恢复至5.71%；实际控制人产权性质（`SOE`）基于RESSET原始表（`CACTCTRL`/`MSHINFO_EXT`/`STIBLSTKINFO`）严格按年末公告日截断（`InfoPubDt<=YYYY-12-31`）重构，清洁样本覆盖率达97.77%（32,111个非缺失观测，国企占27.96%）。全部连续变量在全意见样本内执行上下1%缩尾处理（重述调减盈余幅度因超99%为零值，故不作缩尾）。

### （二）核心解释变量：基于正交语义解耦的双向“言审背离度（`Div_MK`）”构造

为克服传统词频相似度在经营叙事与审计专业术语之间的词汇壁垒，同时保证计量指标完全确定、不含监督训练参数与黑箱随机性，本文采用冻结的多语言预训练语言模型`BGE-M3`（Chen et al., 2024），分四步构造双向“言审背离度（`Div_MK`）”。

#### 1. 句段编码与参考窗联合均值中心化

参照Loughran & McDonald（2011）的风险词筛选思路，提取年报MD&A中“可能面对的风险/未来展望”及含风险关键词的经营段落向量 $\{\mathbf{e}_{i,t,m}^{M}\}_{m=1}^{M_r}$，并将每条KAM归入12类标准审计主题 $\tau$ 后编码为1024维向量 $\{\mathbf{e}_{i,t,l}^{K}\}_{l=1}^{L_k}$。为缓解预训练句向量空间存在的窄锥各向异性（Ethayarajh, 2019），同时兼顾跨期稳定性与防前视泄漏原则，本文选取2018—2021年作为固定参考窗（避开2017年准则切换首年非平稳过渡，且不纳入2022—2024年后期样本以杜绝数据窥探），估计跨文档联合均值中心 $\boldsymbol{\mu}_{\text{joint}}$ 并执行中心化与单位化：

$$\boldsymbol{\mu}_{\text{joint}} = \frac{1}{2}\left(\bar{\mathbf{e}}_{2018\text{--}2021}^{M} + \bar{\mathbf{e}}_{2018\text{--}2021}^{K}\right), \qquad \tilde{\mathbf{e}} = \text{Norm}\!\left(\mathbf{e} - \boldsymbol{\mu}_{\text{joint}}\right) = \frac{\mathbf{e} - \boldsymbol{\mu}_{\text{joint}}}{\left\|\mathbf{e} - \boldsymbol{\mu}_{\text{joint}}\right\|_2 + \epsilon} \tag{1}$$

#### 2. 留一法二阶经验贝叶斯纯同群模板锚点

针对公司 $i$ 第 $t$ 年的第 $l$ 条KAM（承接事务所 $a$、证监会二级行业 $c$、主题 $\tau$），严格剔除目标公司 $i$ 当年在主题 $\tau$ 下的全部KAM记录（留一法计数与向量和记为 $n^{(-i)}$、$\mathbf{s}^{(-i)}$），构建二阶经验贝叶斯层级收缩同群模板锚点（收缩强度 $m_1 = m_2 = 5$，事务所与行业先验权重 $\eta = 0.6$），以在任意稀疏格中平稳回退且避免除零：

$$\bar{\mathbf{e}}_{\tau,t}^{(-i)} = \frac{\mathbf{s}_{\tau,t}^{(-i)}}{n_{\tau,t}^{(-i)}}, \qquad \boldsymbol{\mu}_{a,\tau,t}^{(-i)} = \frac{\mathbf{s}_{a,\tau,t}^{(-i)} + m_1 \bar{\mathbf{e}}_{\tau,t}^{(-i)}}{n_{a,\tau,t}^{(-i)} + m_1}, \qquad \boldsymbol{\mu}_{c,\tau,t}^{(-i)} = \frac{\mathbf{s}_{c,\tau,t}^{(-i)} + m_1 \bar{\mathbf{e}}_{\tau,t}^{(-i)}}{n_{c,\tau,t}^{(-i)} + m_1} \tag{2}$$

$$\bar{\mathbf{e}}_{a,c,\tau,t}^{\text{peer,LOO}} = \text{Norm}\!\left(\frac{\mathbf{s}_{a,c,\tau,t}^{(-i)} + m_2\left(\eta\,\boldsymbol{\mu}_{a,\tau,t}^{(-i)} + (1-\eta)\,\boldsymbol{\mu}_{c,\tau,t}^{(-i)}\right)}{n_{a,c,\tau,t}^{(-i)} + m_2}\right) \tag{3}$$

此外，本文同步构造严格基于 $t-1$ 年度（剔除目标公司 $t-1$ 期）的滞后同群锚点，用于稳健性检验以消除同期反射疑虑。

#### 3. 非负锥纯同群正交投影与自复制混淆辨析

为避免语义负相关被误计为模板抄袭，采用非负锥正交投影从每条KAM中剥离同群模板分量，还原特质性审计应对向量 $\mathbf{e}_{i,t,l}^{\text{spec}}$：

$$c_{i,t,l}^{\text{peer}} = \max\!\left(0,\; \left\langle \tilde{\mathbf{e}}_{i,t,l}^{K},\; \bar{\mathbf{e}}_{a,c,\tau,t}^{\text{peer,LOO}} \right\rangle\right), \qquad \mathbf{e}_{i,t,l}^{\text{spec}} = \tilde{\mathbf{e}}_{i,t,l}^{K} - c_{i,t,l}^{\text{peer}}\,\bar{\mathbf{e}}_{a,c,\tau,t}^{\text{peer,LOO}} \tag{4}$$

由勾股定理，每条KAM恒满足 $\rho_{i,t,l}^{\text{peer}} + \|\mathbf{e}_{i,t,l}^{\text{spec}}\|_2^2 \equiv 1$，其中 $\rho_{i,t,l}^{\text{peer}} = (c_{i,t,l}^{\text{peer}})^2$ 衡量同群模板化语义能量占比（公司—年度均值记为`Rho_Peer_Only`）。高度照搬同群套话的KAM满足 $\|\mathbf{e}_{i,t,l}^{\text{spec}}\|_2 \to 0$，在后续跨文档语义匹配中自然丧失虚假回应权重。

需要着重辨析的是，本文仅剥离跨公司的同群模板分量，而不剥离企业自身上期的KAM向量。业务模式相对稳定的上市公司往往跨期持续面临同类核心估计风险（如软件企业连续面临完工进度收入确认、并购型企业连续面临存量商誉减值），注册会计师在相邻会计年度延续同类实质关注契合风险导向审计要求。实测面板显示，A股企业当年KAM与自身上期同主题向量的投影能量占比（`Rho_Self_Mean`）在2018—2024年高达0.6850—0.8526。若通过二阶Gram-Schmidt投影强行剔除自身上期向量（即同时剥离自身上期KAM的二阶正交口径，记为`RawDiv_v1`），将引发“自复制范数坍缩混淆（Norm-Collapse Confounding）”：一方面，业务风险跨期延续的稳健企业其特质残差范数 $\sqrt{1 - \rho^{\text{self}} - \rho^{\text{peer}}}$ 会被机械压缩至近零，导致未标准化背离度（`RawDiv_v1`）畸高至0.9562—0.9749，将“真实特质风险的跨期延续”误判为“抄袭同群套话”；另一方面，2017年作为全体A股全面执行新准则首年，绝大多数公司缺乏2016年上期KAM（`Rho_Self_Mean=0`），强行剥离自身上期还会在2017年（0.9071）与2018年（0.9562）之间人为制造结构断层。相比之下，留一法纯同群正交去模板仅剥离跨公司通用准则套话，既完整保留企业跨期延续的真实风险回应，又使2017—2023年`RawDiv`年度均值平稳维持在0.8547—0.8630区间（2024年因年报文本结构微调略降至0.8367，经行业—年度标准化后完全处于可比尺度，后文表7亦剔除2024年验证稳健性）。后文表7 Panel B列(5)的含自复制解耦对照检验（`Div_MK_v1`）亦将从实证层面印证该设计的合理性。

#### 4. 双向加权背离聚合与行业—年度标准化

记正向语义对齐矩阵 $S_{m,l} = \max(0, \langle \tilde{\mathbf{e}}_{i,t,m}^{M}, \mathbf{e}_{i,t,l}^{\text{spec}} \rangle)$。采用双向而非单向测度，旨在同时刻画两类互补的跨文档错位：前向风险未覆盖缺口（MD&A $\to$ KAM）按MD&A各段落风险词密度赋权 $w_{i,t,m}$，衡量管理层已揭示的核心经营风险未能获得特质性KAM有效回应的漏检程度；后向审计脱节缺口（KAM $\to$ MD&A）衡量审计师沟通的KAM脱离公司当期风险语境、沦为泛泛套话的空转程度。等权合成原始双向背离度并按证监会二级行业—年度（$c,t$）标准化得核心变量`Div_MK`：

$$\text{RawDiv}_{i,t}^{\text{Fwd}} = \sum_{m=1}^{M_r} w_{i,t,m}\left(1 - \max_{1 \le l \le L_k} S_{m,l}\right), \qquad \text{RawDiv}_{i,t}^{\text{Bwd}} = \frac{1}{L_k}\sum_{l=1}^{L_k}\left(1 - \max_{1 \le m \le M_r} S_{m,l}\right) \tag{5}$$

$$\text{RawDiv}_{i,t} = \frac{1}{2}\left(\text{RawDiv}_{i,t}^{\text{Fwd}} + \text{RawDiv}_{i,t}^{\text{Bwd}}\right), \qquad \text{Div\_MK}_{i,t} = \frac{\text{RawDiv}_{i,t} - \mu_{c,t}}{\sigma_{c,t}} \tag{6}$$

本文同步保留单向分量`Div_MK_Fwd`/`Div_MK_Bwd`、滞后同群锚点`Div_MK_lagpeer`及未去模板直接语义背离度`Div_MK_Direct`（直接采用 $\tilde{\mathbf{e}}_{i,t,l}^{K}$ 计算）作为消融与增量赛马对照。

### （三）被解释变量与基准模型设定

本文将审计失败的时间下标 $t$ 严格回溯归属至第 $t$ 期财务报表本身在后续年度暴露的审计失职：（1）`Fail_Viol`：第 $t$ 期获清洁意见，但事后因该期财报存在虚假记载、重大遗漏等财务违规遭证监会、财政部或交易所行政处罚及监管关注取1；（2）`Fail_Restate`：第 $t$ 期获清洁意见，但该期财报事后发生实质性前期差错更正（剔除会计准则及税率变更等正常追溯调整）取1；（3）`AuditFail`：上述二者的并集；（4）`Abs_DA`：分行业分年度修正Jones模型（Dechow et al., 1995）估算的操控性应计利润绝对值。

为检验假说H1，构建如下基准双向固定效应模型（同步采用面板Logit模型估算平均边际效应AME）：

$$\text{AuditFail}_{i,t} = \beta_0 + \beta_1\,\text{Div\_MK}_{i,t} + \boldsymbol{\theta}'\,\text{TextControls}_{i,t} + \boldsymbol{\gamma}'\,\text{Controls}_{i,t} + \mu_i + \lambda_t + \varepsilon_{i,t} \tag{7}$$

模型显式控制4项竞争性文本变量（参照Huang et al., 2014与王海林等, 2026构造的`AbTone_MDA`、传统词频余弦相似度`TFIDF_Sim`、`KAM_Num`、`KAM_Len`）及16项标准财务与治理控制变量（`Size`、`Lev`、`ROA`、`Loss`、`Growth`、`InvRec`、`CashRatio`、`OCF`、`Top1`、`Indep`、`Dual`、`Big4`、`Tenure`、`Switch`、`LnFee`、`IC_Weakness`），分别控制“公司+年份固定效应”与“行业×年份固定效应”，标准误全部在公司层面聚类调整。主要变量定义汇总见表0。

#### 表0：主要变量定义表

| 变量类别 | 变量符号 | 测度口径 |
| :--- | :--- | :--- |
| **被解释变量** | `AuditFail` / `Fail_Viol` / `Fail_Restate` | 清洁意见样本中，第 $t$ 期财报事后暴露综合审计失败 / 财报违规处罚 / 实质性差错重述（是=1，否=0） |
| | `Abs_DA` | 分行业分年度修正Jones模型（Dechow et al., 1995）估算的操控性应计利润绝对值 |
| **核心解释变量** | `Div_MK` / `RawDiv` | 基于`BGE-M3`留一法二阶经验贝叶斯纯同群正交去模板的双向言审背离度（行业—年度标准化 / 原始值） |
| | `Div_MK_Direct` / `Rho_Peer_Only` | 未去模板直接语义背离度（消融对照） / KAM纯同群模板化能量占比均值 |
| **机制与效度变量** | `AbTone_MDA` / `AbFee` / `Ln_CPA_Busy` | MD&A异常乐观语调 / Simunic（1980）模型异常审计费用残差 / 签字CPA当年审计客户数均值加1取对数 |
| | `ClientImp` / `AbLag` / `Inq_Curr_Flag` | 客户收费占事务所总收费比 / 异常审计报告时滞（天） / 当年收到年报问询函（`CRID∪CSMAR`） |
| | `AuditFirm_Sanction` | 承接事务所在第 $t$ 期年报审计签发前一年（即第 $t$ 日历年度内）因**其他客户**（剔除本公司）受证监会行政处罚取1 |
| **内生性与异质性** | `Div_MK_Lag1/2` / `IV1` / `IV2` | 连续滞后1、2期背离度 / 同签字师非同行背离度 / 同省同所非同行非本师背离度 |
| | `Rot_Curr0` / `MandatoryRot_Post` | 未换所样本中，签字CPA连续执业满5年触发法定强制轮换当年（`t=0`）及轮换后（`t>=0`）虚拟变量 |
| | `Prov_Enforce_Intensity` / `Media_Neg_Count` | 省级证监局辖区历史稽查强度 / 财经媒体负面报道量对数（双变量Probit暴露方程排他变量） |
| | `Top8_Auditor` / `SOE` / `High_Analyst` | 四大或国内八大=1 / RESSET年末截断国有企业=1 / 分析师关注度高于年度中位数=1 |
| **其余控制变量** | `TFIDF_Sim`、`KAM_Num`、`KAM_Len`及16项财务治理变量 | 依次控制词频相似度、KAM条数与字数对数、规模、杠杆、ROA、亏损、营收增长、存货应收比、现金比、经营现金流、第一大股东持股、独董比、两职合一、四大、任期、换所、审计费用对数及内控缺陷 |
