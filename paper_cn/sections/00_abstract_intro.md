# 年报“言审背离”与审计失败风险——基于预训练语言模型正交语义解耦的经验证据

**Word-Audit Divergence in Annual Reports and Audit Failure Risk: Empirical Evidence Based on Orthogonal Semantic Decoupling with a Pre-trained Language Model**

---

**摘要**：新审计报告准则实施以来，关键审计事项（KAM）日趋模板化。当审计师在出具标准无保留意见时，对管理层讨论与分析（MD&A）已披露的经营风险仅以同群常规套话敷衍应对，这种年报“言审背离”正演变为一类隐蔽的审计风险。本文基于冻结预训练语言模型（`BGE-M3`）提出联合均值中心化与留一法（Leave-One-Firm-Out）二阶经验贝叶斯纯同群正交去模板方法，在不剥离企业跨期延续风险、规避自复制范数坍缩混淆的前提下，构造双向“言审背离度（`Div_MK`）”，并以2017—2024年沪深A股获标准无保留意见的32,842个公司—年度观测（5,441家公司）为样本展开实证检验。研究发现：（1）A股KAM文本中40.75%的语义能量落入同所、同行标准模板空间，该占比由2017年的37.87%总体攀升至2024年的42.62%。（2）控制MD&A异常语调操纵及传统词频相似度后，`Div_MK`在1%水平上显著推高清洁意见财报事后发生综合审计失败的风险，且该效应主要由财报违规处罚驱动（对单独差错重述呈方向一致的微弱正向，对常规应计盈余管理无正向影响）；`Div_MK`每增加1个标准差，综合审计失败概率上升0.84至0.94个百分点（占样本均值的7.07%至7.90%），且在增量赛马中显著优于未去模板语义背离度。同时，高背离样本在年报披露当期收到交易所问询函的概率反而更低，呈现“当期规避常规问询、事后集中暴露违规”的风险特征。上述结论经双滞后工具变量（含控制滞后一期审计失败以缓解序列相关）、签字师5年法定强制轮换多期DID、Poirier双变量Probit、熵平衡与1:1 PSM等检验后依然稳健。（3）机制检验表明，管理层异常乐观语调、审计费用异常压缩与签字师忙季负荷约束共同加剧`Div_MK`，并伴随KAM披露篇幅缩水及亏损困境下的违规风险放大；而未换所条件下的法定5年强制轮换能够显著压降`Div_MK`。（4）异质性分析显示，该风险呈现“中小事务所 > 国内八大 > 国际四大（不显著）”的梯队分化并集中于低分析师关注企业，但在国有与民营企业间具有跨产权普适性。结合万达信息与盛屯矿业案例，本文为审计准则联动完善、监管科技预警与事务所质控治理提供了经验证据。

**关键词**：言审背离；关键审计事项；正交语义解耦；审计失败；强制轮换

**中图分类号**：F239.4　　**文献标识码**：A

---

**Abstract**: Since China implemented the expanded auditing reporting standards (CSA 1504 and CSA 1521), Key Audit Matters (KAMs) have increasingly converged toward standardized boilerplate templates. When auditors issue clean opinions while responding to firm-specific operating risks disclosed in Management Discussion and Analysis (MD&A) with generic boilerplate language, such “word-audit divergence” creates a concealed source of audit failure risk. Using a frozen pre-trained language model (`BGE-M3`), we propose a deterministic orthogonal semantic decoupling measure of bidirectional word-audit divergence (`Div_MK`) based on joint reference-window mean centering and Leave-One-Firm-Out two-stage Empirical Bayes cross-firm peer anchors. By stripping only cross-firm boilerplate without removing a firm’s own persistent risk history, `Div_MK` avoids norm-collapse confounding. Across 32,842 clean-opinion Chinese A-share firm-year observations (5,441 firms) during 2017–2024, 40.75% of KAM semantic energy lies in peer templates, rising steadily from 37.87% (2017) to 42.62% (2024). Controlling for abnormal MD&A tone and lexical similarity, higher `Div_MK` significantly increases subsequent composite audit failure—driven primarily by regulatory-sanctioned financial violations rather than standalone restatements or routine discretionary accruals—at the 1% level (+1 SD raises composite failure risk by 0.84–0.94 percentage points, or 7.07%–7.90% of the mean), and subsumes undecoupled semantic divergence in horse-race tests. Notably, higher `Div_MK` is associated with a lower probability of receiving an exchange inquiry letter in the disclosure year, revealing a divergence between short-term screening evasion and ex-post enforcement. Findings remain robust across dual-lag IV-2SLS (including controlling for lagged audit failure against serial correlation), mandatory 5-year partner rotation DID, Poirier bivariate Probit, entropy balancing, and PSM. Mechanism tests link `Div_MK` to optimistic tone masking, abnormal fee compression, partner busyness, compressed KAM length, and loss-period amplification, while mandatory rotation reduces `Div_MK`. Effects follow an auditor-tier gradient and concentrate in low-analyst-coverage firms, yet persist across both SOEs and non-SOEs. Case studies of Wanda Information (`300168`) and Chengtun Mining (`600711`) corroborate these mechanisms.

**Keywords**: Word-Audit Divergence; Key Audit Matters; Orthogonal Semantic Decoupling; Audit Failure; Mandatory Partner Rotation

---

## 一、引言

资本市场信息披露体系的有效运转，有赖于管理层对经营风险的如实揭示与注册会计师的独立鉴证互校。为克服传统“标准化、二元化”审计报告信息含量不足的弊端，财政部于2016年12月印发《中国注册会计师审计准则第1504号——在审计报告中沟通关键审计事项》（CSA 1504）与《中国注册会计师审计准则第1521号——注册会计师对其他信息的责任》（CSA 1521）等12项准则（财会〔2016〕24号），规定A+H股公司自2017年1月1日、全体境内上市公司自2018年1月1日起全面实施（即全体A股上市公司自2017年年报起全面披露关键审计事项）。在制度设计上，两项准则形成紧密衔接：CSA 1504要求注册会计师结合被审计单位具体情况沟通关键审计事项（KAM）及实质应对程序；CSA 1521则要求注册会计师阅读年报“管理层讨论与分析（MD&A）”等其他信息，识别其与财务报表或审计认知之间的重大不一致。

新准则实施八年来，审计实务逐渐显现形式合规与实质空心化并存的隐忧。在忙季工期紧迫与执业责任防御压力下，不少会计师事务所依托内部统一话术库批量套用KAM表述（陈丽红等，2023；胡国强等，2024）。本文对2017—2024年沪深A股67,869条KAM进行正交语义分解后发现，平均40.75%的语义能量落入同所、同行标准模板空间，该占比由2017年的37.87%总体攀升至2024年的42.62%。当上市公司已在MD&A中暴露非常规经营冲击、资金链吃紧或治理动荡等特质风险线索，而注册会计师仍以高度模板化的常规KAM作答并照常出具标准无保留意见时，审计报告的风险警示功能便可能陷入失灵。

万达信息股份有限公司（`300168`）2019年年报即是典型例证。公司2019年报MD&A核心段落已明示：“受国内经济增速下行……叠加公司内部出现非常规的经营风险，管理层频繁调整，原第一大股东资金占用，现金流阶段性紧张等因素综合影响，业绩出现较大幅度下滑。”面对这一明确指向控股股东资金占用的高危信号，当年承接审计的国内大型事务所仍出具了标准无保留意见，仅沟通了同群模板化率达70.74%（第98.9百分位）的常规“商誉减值”与“存货跌价准备”两项KAM（本文测算其“言审背离度”为+1.7709，居全样本前1.4%），对大股东资金占用与关联往来核查只字未提。2020年10月，上海证监局下发《行政处罚决定书》（沪〔2020〕10号），查明公司原实控人于2019年1—3月累计违规转出关联资金7.435亿元（占净资产27.0%）并隐瞒披露，公司事后亦发生会计差错重述。这一案例引出本文的核心研究问题：当管理层风险叙事与审计师特质性KAM应对发生严重错位（本文界定为年报“言审背离”）时，标准无保留意见背后是否潜藏着系统性的事后审计失败风险？

既有文献围绕KAM与MD&A展开了丰富讨论，但仍存在三方面值得推进的空间。第一，多数研究割裂考察审计报告或管理层披露的单侧文本特征（王艳艳等，2018；Zeng et al., 2021；Lennox et al., 2023；Burke et al., 2023；Liao et al., 2026）。近期，王海林等（2026）探讨了KAM与MD&A的跨文档互动，证实KAM披露会诱发管理层上调MD&A异常乐观语调以对冲负面影响。该研究侧重“KAM披露 $\to$ 管理层语调修饰”的单向防御反应，尚未反向审视另一重审计鉴证隐患：当MD&A已揭示特质风险或伴随语调粉饰，而审计师以模板化KAM消极应对、形成显著“言审背离”时，是否会诱发清洁意见下的事后审计失败。第二，既有跨文本度量多依赖词典法或TF-IDF字面余弦相似度（郭照蕊等，2023；江承鑫等，2024），受限于MD&A经营叙事与KAM审计术语之间的词表差异（全样本词频相似度均值仅0.1197），且难以在语义空间中剔除准则套话干扰（杨国超等，2026）。第三，文本特征与事后审计失败之间交织着遗漏变量、跨期序列相关及稽查部分可观测偏误，尚需依托中国本土审计制度特征构建多重识别证据链。

基于此，本文利用冻结预训练语言模型`BGE-M3`（Chen et al., 2024），构建联合均值中心化与留一法二阶经验贝叶斯纯同群正交去模板算法，导出无训练参数、完全可复现的双向“言审背离度（`Div_MK`）”。以2017—2024年沪深A股获标准无保留意见的32,842个公司—年度观测（5,441家公司）为样本，本文系统检验年报“言审背离”对事后审计失败的影响机理、制度纠偏与治理边界。

本文的边际贡献体现在三个方面：第一，在理论视角上，将CSA 1504与CSA 1521纳入统一跨文档框架，与王海林等（2026）形成反向呼应。在控制管理层异常语调`AbTone_MDA`及传统词频特征后，大样本证据表明“言审背离”独立且显著地推高清洁意见下的财报违规型审计失败风险；同时发现高背离样本在年报披露当期收到交易所问询函的概率反而更低，提示“表面平和规避当期常规问询、事后暴露重大违规”的一线监管盲区。第二，在测度方法上，针对预训练句向量各向异性（Ethayarajh, 2019）与剥离自身上期KAM可能引致的“自复制范数坍缩混淆”，提出纯同群留一法二阶经验贝叶斯正交去模板框架，通过多维客观构念效度检验，并在同回归增量赛马中证实`Div_MK`能够吸收未去模板语义背离度（`Div_MK_Direct`）对审计失败的解释力。第三，在识别与治理启示上，综合双滞后工具变量（含控制滞后审计失败防御序列相关）、签字师5年法定强制轮换多期DID、Poirier（1980）双变量Probit及熵平衡/PSM形成多重互证，并诚实界定供给侧同群IV的客户正向筛选偏误边界；厘清了语调粉饰、低价压费与忙季负荷过载三大诱因，验证强制轮换的“新视角纠偏效应”，并基于RESSET穿透产权数据发现该风险跨越国企与民企普遍存在，而在事务所梯队与分析师监督维度显著分化，为准则协同、监管科技应用与事务所质控改革提供参考。
