"""Centralized temporal cutoffs, feature schemas, audit topic taxonomies, and lexicons.

Strictly aligned with `AGENTS.md` and `docs/research/02_final_topic_decision.md`:
- English Track E (`E1: DeBoil-EDL`): 2017 KAM prior base, 2018-2021 Train, 2022 Val, 2023-2024 Test,
  with May 1 annual screening cutoff T_screen(t) = (t+1)-05-01 and Point-in-Time label masking.
- Chinese Track C (`C1-1: 言审背离与审计失败`): 2017-2024 panel econometric specifications,
  clean-opinion audit failure DVs, dual supply-side IVs, 5-year mandatory rotation DID,
  and Partially Observable Bivariate Probit variables.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# ============================================================================
# 1. Temporal Split & Point-in-Time Screening Protocol (Zero Look-Ahead)
# ============================================================================
PRIOR_BASE_YEARS: Tuple[int, ...] = (2017,)
TRAIN_YEARS: Tuple[int, ...] = (2018, 2019, 2020, 2021)
VAL_YEARS: Tuple[int, ...] = (2022,)
TEST_YEARS: Tuple[int, ...] = (2023, 2024)
C1_PANEL_YEARS: Tuple[int, ...] = (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024)

# Label knowledge truncation cutoffs T_mask (inclusive: FirstAnnounceDate <= T_mask)
MASK_CUTOFF_TRAIN_TUNING: str = "2023-04-30"
MASK_CUTOFF_TRAIN_REFIT_2024: str = "2024-04-30"
MASK_CUTOFF_VAL: str = "2024-04-30"  # Strictly < 2024-05-01 (2023 report screening date)
MASK_CUTOFF_TEST: str = "2026-12-15"

# Sequence length caps for E1 tensors
MAX_MDA_SEGMENTS: int = 32
MAX_KAM_ITEMS: int = 6
BGE_M3_DIM: int = 1024


def feature_freeze_date(fiscal_year: int) -> str:
    """Latest legal annual report disclosure date for fiscal year t: (t+1)-04-30."""
    return f"{int(fiscal_year) + 1}-04-30"


def screening_decision_date(fiscal_year: int) -> str:
    """Annual batch audit & regulatory risk screening date T_screen(t) = (t+1)-05-01."""
    return f"{int(fiscal_year) + 1}-05-01"


def assign_e1_partition(fiscal_year: int) -> str:
    """Map fiscal year to strict Out-of-Time partition without any random split."""
    y = int(fiscal_year)
    if y in PRIOR_BASE_YEARS:
        return "prior_base"
    if y in TRAIN_YEARS:
        return "train"
    if y in VAL_YEARS:
        return "val"
    if y in TEST_YEARS:
        return "test"
    if y < 2017:
        return "pre_sample"
    return "post_sample"


# ============================================================================
# 2. View 2 (28 Financial Ratios) & View 3 (10 Governance Features) Schemas
# ============================================================================
FIN_FEATURE_COLS_28: List[str] = [
    "wc_ta",                # 01. Non-cash working capital / Total assets (Bao et al., 2020)
    "dch_wc",               # 02. Change in non-cash working capital / Avg TA (Bao et al., 2020)
    "ch_rsst",              # 03. RSST accruals / Avg TA (Richardson et al., 2005; Bao et al., 2020)
    "dch_rec",              # 04. Change in receivables / Avg TA (Bao et al., 2020)
    "dch_inv",              # 05. Change in inventory / Avg TA (Bao et al., 2020)
    "soft_assets",          # 06. Soft assets (TA - PPE - Cash) / TA (Bao et al., 2020)
    "ch_cs",                # 07. Percentage change in cash sales (Bao et al., 2020)
    "ch_cm",                # 08. Change in cash gross margin (Bao et al., 2020)
    "ch_roa",               # 09. YoY change in ROA (Bao et al., 2020)
    "roa",                  # 10. Net income / Total assets (ROA)
    "roe",                  # 11. Net income / Total equity (ROE)
    "gross_margin",         # 12. (Revenue - COGS) / Revenue
    "sga_ratio",            # 13. (Selling + Admin expenses) / Revenue
    "fin_exp_ratio",        # 14. Financial expenses / Revenue
    "lev",                  # 15. Total liabilities / Total assets (Lev)
    "lt_debt_ta",           # 16. Long-term debt / Total assets
    "st_debt_ta",           # 17. Short-term interest-bearing debt / Total assets
    "cash_ratio",           # 18. Cash & equivalents / Total assets (CashRatio)
    "current_ratio",        # 19. Current assets / Current liabilities
    "inv_rec_ta",           # 20. (Inventory + Receivables) / Total assets (InvRec)
    "ppe_ta",               # 21. Net PPE / Total assets
    "goodwill_equity",      # 22. Net Goodwill / Total equity (商誉/净资产)
    "rev_growth",           # 23. YoY revenue growth rate (Growth)
    "asset_turnover",       # 24. Revenue / Avg total assets
    "ocf_ta",               # 25. Operating cash flow / Total assets (OCF)
    "rev_ocf_scissors",     # 26. Revenue growth minus OCF-to-TA change / (Rev - OCF)/TA剪刀差
    "high_cash_high_debt",  # 27. Excess cash × excess short-term debt score (存贷双高, 杨国超等 2025)
    "abs_da_mjones",        # 28. Cross-sectional Modified Jones |DA|
]

C1_FIN_CONTROLS: List[str] = [
    "Size",
    "Lev",
    "ROA",
    "Loss",
    "Growth",
    "InvRec",
    "CashRatio",
    "OCF",
    "DA_MJones",
    "Abs_DA",
]

GOV_FEATURE_COLS_10: List[str] = [
    "opinion_code",         # 01. Current audit opinion code (0=Std Unqualified, 1=Unqual+Emphasis, 2=Qualified, 3=Disclaimer/Adverse)
    "ln_audit_fee",         # 02. Ln(Audit Fee)
    "big4",                 # 03. International Big 4 indicator
    "cpa_tenure",           # 04. Max consecutive signing years among current disambiguated signing CPAs
    "firm_switch",          # 05. Audit firm switch indicator
    "ic_weakness",          # 06. Internal control material weakness indicator
    "top1_share",           # 07. Largest shareholder ownership proportion (0-1)
    "indep_ratio",          # 08. Independent director ratio (0-1)
    "inq_lag12_flag",       # 09. Whether firm received annual report inquiry letter in t-1 or t-2 (strictly <= (t+1)-04-30)
    "inq_lag12_ln_qcount",  # 10. Ln(1 + total inquiry question count across t-1 and t-2)
]

# ============================================================================
# 3. Audit Firm Tier Identification Keywords
# ============================================================================
BIG4_KEYWORDS: Tuple[str, ...] = (
    "普华永道",
    "德勤",
    "安永",
    "毕马威",
    "PricewaterhouseCoopers",
    "Deloitte",
    "Ernst & Young",
    "KPMG",
)

DOMESTIC_TOP8_KEYWORDS: Tuple[str, ...] = (
    "立信",
    "天健",
    "容诚",
    "致同",
    "大华",
    "信永中和",
    "天职国际",
    "大信",
    "瑞华",
)

# ============================================================================
# 4. Canonical 12 KAM Audit Topics (tau in {1, ..., 12})
# ============================================================================
# Ordered carefully so more specific topics (e.g. Goodwill, Related Party, Revenue) match cleanly.
KAM_TOPICS_12: List[Tuple[int, str, str, Tuple[str, ...]]] = [
    (1, "rev_recog", "收入确认", (
        "收入确认", "营业收入", "建造合同", "履约义务", "完工百分比", "时段法", "时点法", "销售收入", "总额法", "净额法",
    )),
    (2, "ar_ecl", "应收款项与预期信用损失", (
        "应收账款", "应收款项", "坏账准备", "预期信用损失", "应收票据", "其他应收款", "合同资产减值", "信用减值",
    )),
    (3, "goodwill_impair", "商誉减值", (
        "商誉", "资产组可收回金额", "包含商誉的资产组",
    )),
    (4, "inventory_cost", "存货跌价与成本结转", (
        "存货", "可变现净值", "跌价准备", "营业成本", "生产成本", "生物资产", "房地产开发成本",
    )),
    (5, "ppe_intang_impair", "固定资产在建工程与无形资产减值", (
        "固定资产", "在建工程", "无形资产", "长期资产减值", "投资性房地产", "使用权资产", "采矿权", "折旧",
    )),
    (6, "fin_inst_fv", "金融工具与公允价值计量", (
        "公允价值", "金融工具", "金融资产", "结构性存款", "衍生金融", "其他权益工具", "交易性金融资产",
    )),
    (7, "ltei_ma", "长期股权投资与企业合并", (
        "长期股权投资", "企业合并", "收购", "控制权", "合并财务报表范围", "合并范围", "重大资产重组", "股权转让",
    )),
    (8, "related_party", "关联方交易与资金往来", (
        "关联方", "关联交易", "资金占用", "资金往来", "控股股东", "财务公司存款", "资金归集", "货币资金真实性", "存贷双高",
    )),
    (9, "deferred_tax", "递延所得税与税务事项", (
        "递延所得税", "所得税费用", "可抵扣亏损", "税务", "土地增值税",
    )),
    (10, "contingent_litig", "预计负债或有事项与诉讼", (
        "预计负债", "或有事项", "未决诉讼", "对外担保", "产品质量保证", "仲裁", "行政处罚计提",
    )),
    (11, "rnd_gov_grant", "研发支出资本化与政府补助", (
        "研发支出", "开发支出", "资本化", "政府补助", "递延收益", "搬迁补偿", "销售费用真实性",
    )),
    (12, "going_concern_other", "持续经营与其他特定重大事项", (
        "持续经营", "债务违约", "债务重组", "流动性风险", "破产重整", "其他重大事项",
    )),
]

KAM_TOPIC_ID_TO_NAME: Dict[int, str] = {tid: cname for tid, _, cname, _ in KAM_TOPICS_12}

# ============================================================================
# 5. Canonical 6 CRID Annual Report Inquiry Topics (Train-Only Aux Head)
# ============================================================================
CRID_TOPICS_6: List[Tuple[int, str, str, Tuple[str, ...]]] = [
    (0, "inq_revenue", "收入确认与商业真实性", (
        "营业收入", "收入确认", "前五大客户", "客户集中", "毛利率异常", "第四季度收入", "跨期确认", "退货", "海外收入", "虚增收入",
    )),
    (1, "inq_impairment", "资产与商誉减值计提", (
        "商誉减值", "资产减值", "业绩承诺", "可收回金额", "坏账计提", "预期信用损失", "大额洗澡", "长期资产减值", "在建工程转固",
    )),
    (2, "inq_cash_rp", "货币资金存贷双高与关联占用", (
        "货币资金", "存贷双高", "受限资金", "关联方资金占用", "非经营性资金往来", "预付款项", "其他应收款", "财务公司", "违规担保", "利息收入",
    )),
    (3, "inq_inv_cost", "存货积压跌价与成本核算", (
        "存货跌价", "存货周转", "可变现净值", "库龄", "营业成本", "成本结转", "采购供应商", "前五大供应商",
    )),
    (4, "inq_expense", "期间费用研发与销售费用异常", (
        "销售费用", "管理费用", "研发费用", "研发投入资本化", "推广费", "咨询费", "会议费", "期间费用",
    )),
    (5, "inq_solvency", "偿债能力流动性与持续经营", (
        "偿债能力", "持续经营", "短期借款", "逾期债务", "流动性风险", "资产负债率", "扣非净利润连亏", "现金流持续为负", "债务违约",
    )),
]

CRID_TOPIC_COLS_6: List[str] = [code for _, code, _, _ in CRID_TOPICS_6]

# ============================================================================
# 6. Chinese Financial Risk, Tone & Audit Verification Procedure Lexicons
# ============================================================================
MDA_RISK_HEADER_PATTERNS: Tuple[str, ...] = (
    "可能面对的风险",
    "可能面临的风险",
    "风险因素",
    "重大风险提示",
    "经营风险",
    "财务风险",
    "未来发展的展望",
    "公司未来发展展望",
)

CHINESE_RISK_TERMS: Tuple[str, ...] = (
    "风险", "不确定", "下滑", "亏损", "减值", "逾期", "违约", "诉讼", "仲裁", "冻结合同",
    "回款缓慢", "账龄延长", "坏账", "跌价", "积压", "产能过剩", "资金紧张", "流动性", "偿债压力",
    "减产", "停产", "处罚", "调查", "汇率波动", "毛利率下降", "依赖", "竞争加剧", "政策变动", "受限",
)

CHINESE_POS_TERMS: Tuple[str, ...] = (
    "增长", "提升", "稳健", "突破", "领先", "优化", "盈利", "改善", "创新", "扩张",
    "竞争优势", "高质量发展", "回暖", "超额完成", "丰硕", "充足", "显著提高", "提质增效",
)

CHINESE_NEG_TERMS: Tuple[str, ...] = (
    "亏损", "下滑", "恶化", "减值", "违约", "逾期", "萎缩", "低迷", "压力", "困难",
    "诉讼", "处罚", "短缺", "滞销", "跌价", "停滞", "不利影响", "大幅下降", "暴跌", "风险暴露",
)

AUDIT_PROCEDURE_VERBS: Tuple[str, ...] = (
    "函证", "监盘", "抽凭", "穿行测试", "实地走访", "走访", "重新计算", "穿透核查",
    "独立复核", "控制测试", "细节测试", "截止性测试", "期后回款检查", "外部估值专家",
    "核对银行流水", "查验原始单据", "现场察看", "访谈客户", "分析性程序",
)

# ============================================================================
# 7. Substantive Restatement & Financial Violation Filtering Keywords
# ============================================================================
SUBSTANTIVE_RESTATE_POSITIVE_KW: Tuple[str, ...] = (
    "会计差错", "前期差错", "差错更正", "重大会计差错", "追溯重述", "虚增", "少计", "多计", "错报", "误列", "重分类差错",
)

NON_ERROR_RESTATE_EXCLUDE_KW: Tuple[str, ...] = (
    "会计政策变更", "新收入准则", "新租赁准则", "新金融工具准则", "税率调整", "同一控制下企业合并", "正常合并范围变更", "单纯文字更正", "排版笔误",
)

FINANCIAL_VIOLATION_POSITIVE_KW: Tuple[str, ...] = (
    "P2501", "P2502", "P2503", "P2505", "P2506", "P2515",
    "虚构利润", "虚增利润", "虚增收入", "虚列资产", "虚假记载", "重大遗漏", "误导性陈述",
    "披露不实", "一般会计处理不当", "财务造假", "会计核算不规范", "少计负债", "未按规定计提减值", "定期报告虚假", "年报虚假", "虚增货币资金",
)

NON_FINANCIAL_VIOLATION_EXCLUDE_KW: Tuple[str, ...] = (
    "短线交易", "内幕交易", "增减持违规", "环保处罚", "安全生产", "未及时披露高管变动",
)
