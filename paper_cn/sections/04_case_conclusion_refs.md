## 五、典型案例剖析

为在微观文本层面还原“MD&A暴露风险—KAM模板化敷衍—清洁意见放行—事后违规暴露”的演进链条，本文从清洁意见样本中遴选两起A股真实案例开展剖析：以万达信息（`300168`，2019年报）作为主剖析案例，以盛屯矿业（`600711`，2019年报）作为中小事务所与无正向语调粉饰情境下的对照案例。两起案例的核心量化指标汇总见表8。

#### 表8：典型审计失败案例核心测度指标与全样本基准对照

| 核心指标 | 万达信息（300168，2019） | 盛屯矿业（600711，2019） | 清洁意见样本均值 |
| :--- | :---: | :---: | :---: |
| 承接事务所 / 梯队 / 意见 | 立信（国内八大）/ 标准无保留 | 中证天通（中小所）/ 标准无保留 | 大所占 71.25% |
| 言审背离度 `Div_MK`（分位） | +1.7709（Top 1.4%） | +1.8305（Top 1.0%，99%缩尾上界） | 0.0051（SD 0.9822） |
| 原始背离度 `RawDiv` / 模板率 `Rho_Peer_Only` | 0.9901 / 0.7074（P98.9） | 0.9935 / 0.5048（P81.8） | 0.8561 / 0.4075 |
| `AbTone_MDA` / 异常审计费 `AbFee` | +0.0429 / -0.4138 | -0.1000 / -0.2540 | +0.0112 / -0.0016 |
| `TFIDF_Sim` / `KAM_Len` / 当期亏损 | 0.0666 / 6.7856 / 亏损（1） | 0.0926 / 6.6720 / 盈利（0） | 0.1197 / 6.9762 / 15.30% |
| 事后审计失败结果 | `Fail_Viol=1` & `Fail_Restate=1` | `Fail_Viol=1` & `Fail_Restate=1` | 10.62% / 2.98% |

### （一）主剖析案例：万达信息（`300168`，2019年报）

万达信息（民营软件企业，上海市）2019年年报由国内八大立信会计师事务所出具标准无保留意见。表8显示，其多项特征同时契合前文检验的核心机制：`Div_MK`高达+1.7709（居全样本前1.4%），KAM同群模板化率`Rho_Peer_Only`达0.7074（第98.9百分位），同时伴随管理层正向语调粉饰（`AbTone_MDA=+0.0429`）、显著低价压费（`AbFee=-0.4138`）、KAM篇幅偏短（`6.7856`）及严重亏损困境（`ROA=-0.1842`）。

比对年报文本与事后监管决定书可见三层错位。第一，MD&A已释放明确的高危风险线索。2019年报MD&A最高权重风险段（段落#9，权重0.250）直言：“受国内经济增速下行，软件及信息技术行业竞争加剧，叠加公司内部出现非常规的经营风险，管理层频繁调整，原第一大股东资金占用，现金流阶段性紧张等因素综合影响，业绩出现较大幅度下滑。”资产构成变动段（段落#28）亦显示货币资金占总资产比重由13.28%升至21.30%（+8.02%），存货占比下降7.49%。依据CSA 1521，控股股东资金占用与资金结构异常变动本应触发审慎的关联往来穿透核查。第二，审计报告KAM表述却高度模板化。当年审计报告仅列示两项软件行业常规事项——“商誉减值”（账面原值10.39亿元、减值1.17亿元）与“存货跌价准备”（余额13.19亿元、跌价7.84亿元），审计应对停留在了解内控、复核方法与抽查合同等常规话术，对MD&A明示的大股东资金占用、关联资金拆借及管理层凌驾内控风险只字未提。第三，事后行政处罚坐实审计失职。2020年10月19日，上海证监局下发《行政处罚决定书》（沪〔2020〕10号），查明原实控人史一兵于2019年1—3月指使公司及子公司向控股股东万豪投资累计转账5.4亿元、向指定关联方深圳前海蓝黛投资转账2.035亿元（合计7.435亿元，占最近一期经审计净资产的27.0%，虽于2019年12月26日前归还但未按规定披露，涉及定期报告虚假记载、推迟披露与重大遗漏），对史一兵给予警告并罚款60万元，公司事后亦发生会计差错重述。

该案例从微观层面呼应了本文的多项大样本结论：即便承接审计的是国内八大头部事务所，在显著压费（`AbFee=-0.4138`）与同群模板惯性（`Rho_Peer_Only=0.7074`）叠加下，仍未能将CSA 1521审阅所得转化为CSA 1504实质应对，印证了表6中“国内八大虽较中小所稳健、但依然存在显著残余失败风险（0.0068** / 0.0050*）”的梯队结构；此外，尽管公司因大幅亏损在当年也触发了交易所常规年报问询，但若仅依据清洁审计意见与常规KAM条数（`KAM_Num=2`）判断审计质量，极易忽视其中潜藏的关联资金占用失查风险，而`Div_MK`早在2019年报披露当日即将其识别至全样本前1.4%的高危区间。

### （二）对照辅证案例：盛屯矿业（`600711`，2019年报）

由中小事务所中证天通审计并获标准无保留意见的民营采矿企业盛屯矿业（2019年报），提供了互补的无语调粉饰且当期逃逸问询对照。公司当年处于盈利状态（`Loss=0`），MD&A亦无正向语调粉饰（`AbTone_MDA=-0.1000`），但同样存在低价压费（`AbFee=-0.2540`）、KAM篇幅偏短（`6.6720`）与极高言审背离（`Div_MK=+1.8305`，居全样本前1%且达99%缩尾上界；`Rho_Peer_Only=0.5048`）。其MD&A已披露货币资金激增82.88%、其他应收款因缩减供应链业务大降43.82%及境外汇兑风险，审计报告却仅以同群常规话术沟通“收入确认”（373.14亿元营收仅列标准内控与抽单程序）与“商誉减值”（12.61亿元），未对大宗商品供应链业务的商业实质作任何穿透说明。值得关注的是，在盈利且表述平和的模板化报告掩护下，盛屯矿业2019年报披露当期并未收到交易所年报问询函（`Inq_Curr_Flag=0`）；直至2021年1月公司发布会计差错更正公告（`Fail_Restate=1`），并于2021年4月15日遭上交所监管关注（`Fail_Viol=1`）：2018—2019年公司通过第三方与关联方四川四环锌锗间接发生5.3亿元购销业务（占净资产11.55%）未披露，且子公司珠海科立鑫氢氧化钴贸易实为刚果子公司自产、回款几近全付第三方，不具商业实质。两起案例互为印证：无论企业是否伴随管理层语调粉饰或当期亏损，只要审计师在压费与模板惯性下对MD&A风险回应缺位，高`Div_MK`即可在事前有效预警清洁意见下的重大财报违规风险，并弥补常规问询筛查的盲区。

---

## 六、研究结论与政策启示

### （一）研究结论

基于冻结`BGE-M3`模型的留一法二阶经验贝叶斯纯同群正交去模板方法，本文构造了无监督训练参数、可复现的双向“言审背离度（`Div_MK`）”，并以2017—2024年沪深A股32,842个清洁意见观测为样本展开实证研究，主要结论如下：第一，A股KAM文本中平均40.75%的语义能量落入同所、同行标准模板空间，该占比由2017年的37.87%总体攀升至2024年的42.62%；`Div_MK`在不剥离企业跨期延续风险、规避自复制范数坍缩混淆的前提下，通过了多维客观构念效度检验，并在同回归增量赛马中显著优于未去模板语义背离度。第二，在控制MD&A异常语调与传统词频相似度后，`Div_MK`在1%水平上显著推高清洁意见财报事后发生综合审计失败的风险（+1标准差对应综合审计失败概率上升0.84至0.94个百分点，占样本均值的7.07%至7.90%），且该效应主要由财报违规处罚`Fail_Viol`驱动，对单独差错重述仅呈方向一致的微弱正向、对常规应计盈余管理无正向影响。同时，高背离样本在披露当期收到交易所年报问询函的概率反而更低，反映出“短期模板粉饰逃逸常规问询、事后暴露重大违规”的一线监管盲区。上述结论经双滞后IV（含控制滞后一期审计失败以缓解序列相关）、签字师5年法定强制轮换多期DID、Poirier双变量Probit、熵平衡/PSM、高维固定效应及剔除2024右删失年份等检验后均保持稳健。第三，机制检验表明，管理层异常乐观语调、审计低价压费（`AbFee<0`）与签字师忙季客户负荷（`Ln_CPA_Busy`）共同加剧`Div_MK`，并伴随KAM篇幅缩水与亏损困境下的风险放大；而在未换所前提下，签字师5年法定强制轮换在轮换当年显著压降`Div_MK`。第四，异质性分析显示，“言审背离”诱发审计失败的风险呈现“中小事务所 > 国内八大 > 国际四大（不显著）”梯队格局，主要集中于低分析师关注企业，且在国有企业与民营企业间具有跨产权普适性。

### （二）政策启示

第一，财政部等准则制定部门可推动CSA 1504与CSA 1521由条款并列走向实质联动。建议在后续审计准则修订与应用指南中，明确要求注册会计师在识别关键审计事项时，将年报MD&A“可能面对的风险”及重大资产负债变动说明所披露的特质高危信号（如大股东资金往来异动、现金流阶段性吃紧、非常规业务切换等）纳入强制性风险评估底稿清单；对于MD&A已明示的重大特质风险却未列为KAM的情形，须在工作底稿中留存充分的职业判断依据，并配套发布KAM模板化表述负面示例，压缩形式化免责套话的生存空间。

第二，中国证监会与沪深证券交易所可将预训练语义正交去模板监测模型嵌入年报智能审阅与监管科技（RegTech）预警体系。针对本文发现的高背离样本“当期更少收到问询函、事后更易暴露违规”的隐蔽盲区，建议在每年年报集中披露期结束后，利用无黑箱参数、可解释性强的`Div_MK`自动生成全市场“高背离—低问询”重点核查清单，优先对中小事务所承接、低分析师覆盖及存在异常压费迹象的高背离企业（同时兼顾国有企业与民营企业，避免跨产权监管死角）启动穿透式年报问询或现场检查；同时，鉴于签字师满5年法定强制轮换对压降`Div_MK`具有显著纠偏效应，监管机构应持续加强轮换合规核查，防范变相延期或“名义换签字师、实质仍由原团队主导”的规避行为。

第三，会计师事务所应着力治理低价恶性竞争与忙季超负荷执业问题。针对异常压费（`AbFee<0`）与忙季负荷过载（`Ln_CPA_Busy`）两大执业诱因，国内大中型及中小事务所应建立与客户风险复杂度刚性挂钩的收费底线和签字合伙人年度承接客户数上限，避免以压缩外勤核查工时换取低价中标；同时在全所项目质量复核（EQCR）环节嵌入“MD&A风险—KAM应对”语义比对工具，对同群模板化率`Rho_Peer_Only`与言审背离度`Div_MK`双高的审计报告草稿触发质量复核红灯与底稿回溯，促使项目组切实回归风险导向审计本源。

---

## 参考文献

[1] 陈建宇, 沈娇, 蔡闫东. 关键审计事项披露能否抑制企业“漂绿”行为？——基于A股重污染上市公司的证据[J]. 审计与经济研究, 2025, 40(1): 59-72.

[2] 陈丽红, 孙梦娜, 冀妮妮, 等. 审计师变更会影响关键审计事项披露模板化吗？[J]. 审计研究, 2023(3): 72-84.

[3] 陈运森, 邓祎璐, 李哲. 证券交易所一线监管的有效性研究：基于财务报告问询函的证据[J]. 管理世界, 2019, 35(3): 169-185.

[4] 郭照蕊, 袁嘉浩, 傅毅. 上市公司“答非所问”程度与审计费用——基于年报问询函与回函的综合研究[J]. 审计研究, 2023(1): 99-111.

[5] 韩冬梅, 张继勋. 关键审计事项披露与审计人员感知的审计责任[J]. 审计研究, 2018(4): 70-76.

[6] 韩冬梅, 张继勋, 杨雪梅. 关键审计事项结论性评价与审计师感知的审计责任——一项实验证据[J]. 审计研究, 2020(6): 51-58.

[7] 胡国强, 邳宇晨, 孙文祥. 审计师变更的“新视角”效应——基于关键审计事项披露的文本证据[J]. 审计研究, 2024(1): 41-52.

[8] 江承鑫, 刘媛媛, 刘婉宙. 年报问询函的审计监管溢出效应——来自文本相似度的证据[J]. 会计研究, 2024(3): 150-163.

[9] 李爽, 吴溪. 审计失败与证券审计市场监管——基于中国证监会处罚公告的思考[J]. 会计研究, 2002(2): 28-36.

[10] 李爽, 吴溪. 签字注册会计师的自然轮换状态与强制轮换政策的初步影响[J]. 会计研究, 2006(1): 36-43.

[11] 林乐, 谢德仁. 分析师荐股更新利用管理层语调吗？——基于业绩说明会的文本分析[J]. 管理世界, 2017(11): 125-145.

[12] 路军, 张金丹. 审计报告中关键审计事项披露的初步研究——来自A+H股上市公司的证据[J]. 会计研究, 2018(2): 83-89.

[13] 王海林, 高永昌, 高颖超. 关键审计事项披露与管理层策略性应对：基于MD&A语调操纵的分析[J]. 会计研究, 2026(3): 179-192.

[14] 王艳艳, 许锐, 王成龙, 等. 关键审计事项段能够提高审计报告的沟通价值吗？[J]. 会计研究, 2018(6): 86-93.

[15] 吴溪. 审计失败中的审计责任认定与监管倾向：经验分析[J]. 会计研究, 2007(7): 53-61.

[16] 谢德仁, 林乐. 管理层语调能预示公司未来业绩吗？——基于我国上市公司年度业绩说明会的文本分析[J]. 会计研究, 2015(2): 20-27.

[17] 杨国超, 院茜, 龚强. 自然语言处理与经济学研究范式变革：一个文本分析、理解与生成的框架[J]. 经济学（季刊）, 2026, 26(3): 343-362.

[18] 叶钦华, 叶凡, 黄世忠. 财务舞弊识别框架构建——基于会计信息系统论及大数据视角[J]. 会计研究, 2022(3): 3-16.

[19] 张继勋, 倪古强, 张广冬. 关键审计事项的结论性评价与投资者的投资判断[J]. 会计研究, 2019(7): 90-96.

[20] BLANKLEY A I, HURTT D N, MACGREGOR J E. Abnormal audit fees and restatements[J]. Auditing: A Journal of Practice & Theory, 2012, 31(1): 79-96.

[21] BROWN S V, TUCKER J W. Large-sample evidence on firms' year-over-year MD&A modifications[J]. Journal of Accounting Research, 2011, 49(2): 309-346.

[22] BURKE J J, HOITASH R, HOITASH U, et al. The disclosure and consequences of U.S. Critical Audit Matters[J]. The Accounting Review, 2023, 98(2): 59-95.

[23] CHEN J, XIAO S, ZHANG P, et al. M3-Embedding: Multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation[C]//Findings of the Association for Computational Linguistics: ACL 2024. Bangkok: Association for Computational Linguistics, 2024: 2318-2335.

[24] CHOI J H, KIM J B, ZANG Y. Do abnormally high audit fees impair audit quality?[J]. Auditing: A Journal of Practice & Theory, 2010, 29(2): 115-140.

[25] DEANGELO L E. Auditor size and audit quality[J]. Journal of Accounting and Economics, 1981, 3(3): 183-199.

[26] DECHOW P M, SLOAN R G, SWEENEY A P. Detecting earnings management[J]. The Accounting Review, 1995, 70(2): 193-225.

[27] DEFOND M, ZHANG J. A review of archival auditing research[J]. Journal of Accounting and Economics, 2014, 58(2): 275-326.

[28] ETHAYARAJH K. How contextual are contextualized word representations? Comparing the geometry of BERT, ELMo, and GPT-2 embeddings[C]//Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP). Hong Kong: Association for Computational Linguistics, 2019: 55-65.

[29] GOODWIN J, WU D. What is the relationship between audit partner busyness and audit quality?[J]. Contemporary Accounting Research, 2016, 33(1): 341-377.

[30] GUTIERREZ E, MINUTTI-MEZA M, TATUM K W, et al. Consequences of adopting an expanded auditor's report in the United Kingdom[J]. Review of Accounting Studies, 2018, 23(4): 1543-1587.

[31] HAINMUELLER J. Entropy balancing for causal effects: A multivariate reweighting method to produce balanced samples in observational studies[J]. Political Analysis, 2012, 20(1): 25-46.

[32] HUANG X, TEOH S H, ZHANG Y. Tone management[J]. The Accounting Review, 2014, 89(3): 1083-1113.

[33] KLEIBERGEN F, PAAP R. Generalized reduced rank tests using the singular value decomposition[J]. Journal of Econometrics, 2006, 133(1): 97-126.

[34] LENNOX C S, SCHMIDT J J, THOMPSON A M. Why are expanded audit reports not informative to investors? Evidence from the United Kingdom[J]. Review of Accounting Studies, 2023, 28(2): 497-532.

[35] LENNOX C S, WU X, ZHANG T. Does mandatory rotation of audit partners improve audit quality?[J]. The Accounting Review, 2014, 89(5): 1775-1803.

[36] LIAO L, MINUTTI-MEZA M, SULCAJ V, et al. Do Key Audit Matters in Hong Kong and Mainland China provide incremental information and improve audit quality?[J]. Contemporary Accounting Research, 2026. DOI: 10.1111/1911-3846.70072.

[37] LOUGHRAN T, MCDONALD B. When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks[J]. The Journal of Finance, 2011, 66(1): 35-65.

[38] POIRIER D J. Partial observability in bivariate probit models[J]. Journal of Econometrics, 1980, 12(2): 209-217.

[39] REID L C, CARCELLO J V, LI C, et al. Impact of auditor report changes on financial reporting quality and audit costs[J]. Contemporary Accounting Research, 2019, 36(3): 1501-1539.

[40] SIMUNIC D A. The pricing of audit services: Theory and evidence[J]. Journal of Accounting Research, 1980, 18(1): 161-190.

[41] SUNDGREN S, SVANSTRÖM T. Auditor-in-charge characteristics and going-concern reporting[J]. Contemporary Accounting Research, 2014, 31(2): 531-550.

[42] WANG T Y. Corporate securities fraud: Insights from a new empirical framework[J]. The Journal of Law, Economics, and Organization, 2013, 29(3): 535-568.

[43] YU F. Analyst coverage and earnings management[J]. Journal of Financial Economics, 2008, 88(2): 245-271.

[44] ZENG Y, ZHANG J H, ZHANG J, et al. Key audit matters reports in China: Their descriptions and implications of audit quality[J]. Accounting Horizons, 2021, 35(2): 162-192.
