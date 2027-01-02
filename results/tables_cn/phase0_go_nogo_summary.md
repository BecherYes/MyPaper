# Phase 0（Go/No-Go 闸门 1）因变量窄口径清洗、同项目审计追责与 992 条零 KAM 溯源报告

## 一、原始违规事件桥接与原 3,488 例 `Fail_Viol` 构成分解
- `STK_Violation_Main` 原始记录总数：**20,347** 条（涉及 2017–2024 违规年度 **14,905** 条）
- 展开至面板公司-年度事件数：**21,463** 条（清洁意见样本内 **17,356** 条）
- 清洁样本年报披露日来源分布：`{'FRDT': 31841, 'AuditDate': 1001}`
- 清洁样本原 `Fail_Viol == 1` 共 **3,488** 例（与原始 `STK_Violation_Main` 重合 **3,461** 例），逐层拆解如下：
  - `has_AnnualReport_FS_Explicit`：**1,655** 例（占原 `Fail_Viol` 的 **47.4%**）
  - `has_AnnualReport_FS_Explicit_PostFiling`：**1,412** 例（占原 `Fail_Viol` 的 **40.5%**）
  - `has_AnnualReport_General_Explicit_only`：**176** 例（占原 `Fail_Viol` 的 **5.0%**）
  - `has_AmbiguousFS_only`：**1,462** 例（占原 `Fail_Viol` 的 **41.9%**）
  - `purely_Excluded_NonAnnual`：**195** 例（占原 `Fail_Viol` 的 **5.6%**）
  - `not_matched_in_STK_Violation_Main`：**27** 例（占原 `Fail_Viol` 的 **0.8%**）

### 清洁样本各层级窄口径与同项目审计追责计数（N = 32,842）
- `V_Narrow_AnnualFS`：**2,279** 例（占比 6.94%）
- `V_Narrow_AnnualFS_Post`：**1,639** 例（占比 4.99%）
- `V_Narrow_AnnualAll`：**2,538** 例（占比 7.73%）
- `V_Narrow_AnnualAll_Post`：**1,850** 例（占比 5.63%）
- `V_Narrow_InclAmbigFS`：**5,216** 例（占比 15.88%）
- `V_Narrow_InclAmbigFS_Post`：**3,468** 例（占比 10.56%）
- `R_Narrow_AnnualErr`：**2,015** 例（占比 6.14%）
- `R_Narrow_AnnualErr_Post`：**1,713** 例（占比 5.22%）
- `Fail_AnnualFS_Narrow`：**3,656** 例（占比 11.13%）
- `Fail_AnnualFS_Post`：**2,850** 例（占比 8.68%）
- `Fail_AnnualInclAmbig_Post`：**4,453** 例（占比 13.56%）
- `Aud_SameEng_Verified`：**678** 例（占比 2.06%）
- `Aud_SameEng_AdminPunish`：**136** 例（占比 0.41%）
- `Aud_SameEng_SupervLetter`：**566** 例（占比 1.72%）
- `V_Purely_NonAnnual_Only`：**195** 例（占比 0.59%）
- 疑难模糊财报违规事件数（已导出至 `phase0_ambiguous_and_zero_audit.xlsx`）：**6,815** 条
- 随机抽取 100 条原零值样本中在 `STK_Violation_Main` 存在原始违规记录数：**15 / 100**（已导出供核查漏配）

## 二、同样本窄口径 vs 宽口径 vs 证伪对照基准回归（Firm + Year FE，N = 29,941）

| 因变量口径 | 基准样本阳性数 | `Div_MK` 系数 (t值) | `Div_MK_Fwd` 系数 (t值) | `Div_MK_Direct` 系数 (t值) |
| :--- | ---: | :---: | :---: | :---: |
| 原宽口径并集 (AuditFail) (`AuditFail`) | 3,720 | +0.0086*** (+3.32) | +0.0075*** (+2.82) | +0.0074*** (+2.76) |
| 原宽口径违规 (Fail_Viol) (`Fail_Viol`) | 3,318 | +0.0076*** (+3.12) | +0.0065** (+2.58) | +0.0069*** (+2.70) |
| 原宽口径重述 (Fail_Restate) (`Fail_Restate`) | 915 | +0.0019 (+1.25) | +0.0015 (+1.01) | +0.0026* (+1.65) |
| 互斥: 仅违规 (Viol_Only) (`Viol_Only`) | 2,805 | +0.0067*** (+2.96) | +0.0059** (+2.55) | +0.0048** (+2.07) |
| 互斥: 仅重述 (Restate_Only) (`Restate_Only`) | 402 | +0.0010 (+0.95) | +0.0010 (+0.92) | +0.0005 (+0.49) |
| 互斥: 违规且重述 (Both_VR) (`Both_VR`) | 513 | +0.0009 (+0.81) | +0.0006 (+0.49) | +0.0021* (+1.72) |
| 差值: Fail_Viol - Fail_Restate (`Diff_VR`) | -1 | +0.0057** (+2.23) | +0.0049* (+1.88) | +0.0043 (+1.63) |
| ★窄口径1: 明确年报财报违规 (全时点) (`V_Narrow_AnnualFS`) | 2,171 | +0.0038* (+1.74) | +0.0047** (+2.12) | +0.0031 (+1.39) |
| ★窄口径1P: 明确年报财报违规 (披露后新增) (`V_Narrow_AnnualFS_Post`) | 1,559 | +0.0021 (+1.19) | +0.0020 (+1.07) | +0.0022 (+1.20) |
| ★窄口径1并集: 明确年报财报违规或年报差错重述 (`Fail_AnnualFS_Narrow`) | 3,435 | +0.0043 (+1.55) | +0.0037 (+1.30) | +0.0043 (+1.50) |
| ★窄口径1P并集: 明确年报财报违规或重述 (披露后) (`Fail_AnnualFS_Post`) | 2,668 | +0.0034 (+1.36) | +0.0018 (+0.69) | +0.0040 (+1.57) |
| 窄口径1b: 明确年报全部违规 (披露后) (`V_Narrow_AnnualAll_Post`) | 1,758 | +0.0026 (+1.34) | +0.0023 (+1.18) | +0.0023 (+1.15) |
| 窄口径1+2: 含模糊定期财报违规+年报重述 (披露后) (`Fail_AnnualInclAmbig_Post`) | 4,200 | +0.0048* (+1.69) | +0.0037 (+1.27) | +0.0049* (+1.67) |
| 窄口径+行政级别: 明确年报财报且证监会/局处罚或措施 (`V_Narrow_AdminOnly`) | 1,781 | +0.0027 (+1.42) | +0.0036* (+1.80) | +0.0024 (+1.21) |
| 分层: 行政处罚 (AdminPenalty) (`V_Tier_AdminPenalty`) | 1,551 | +0.0019 (+1.05) | +0.0013 (+0.71) | +0.0021 (+1.15) |
| 分层: 行政监管措施 (AdminMeasure) (`V_Tier_AdminMeasure`) | 5,721 | +0.0043 (+1.36) | +0.0038 (+1.22) | +0.0051 (+1.57) |
| 分层: 交易所纪律处分 (SelfReg) (`V_Tier_SelfReg`) | 1,197 | -0.0001 (-0.06) | +0.0002 (+0.11) | +0.0003 (+0.19) |
| 分层: 交易所监管关注 (RegFocus) (`V_Tier_RegFocus`) | 2,846 | -0.0055** (-2.01) | -0.0044 (-1.52) | -0.0059** (-2.13) |
| 证伪对照: 纯非年报/季报/预告/临时违规 (`V_Purely_NonAnnual_Only`) | 190 | +0.0004 (+0.58) | +0.0001 (+0.13) | +0.0010 (+1.32) |
| 证伪对照: 纯业绩预告/快报违规 (`V_Excluded_Forecast`) | 345 | +0.0017* (+1.78) | +0.0014 (+1.44) | +0.0018* (+1.80) |
| 证伪对照: 纯季报/半年报违规 (`V_Excluded_QtrSemi`) | 176 | +0.0007 (+1.04) | +0.0009 (+1.22) | +0.0006 (+0.93) |
| ★同项目审计追责 (证监会处罚+证监局警示函) (`Aud_SameEng_Verified`) | 650 | +0.0006 (+0.45) | +0.0001 (+0.04) | -0.0000 (-0.01) |

### 补充：Firm + Ind×Year FE 窄口径核对

| 因变量口径 | 样本量 N | `Div_MK` 系数 (t值) | `Div_MK_Fwd` 系数 (t值) | `Div_MK_Direct` 系数 (t值) |
| :--- | ---: | :---: | :---: | :---: |
| 原宽口径并集 (AuditFail) | 29,941 | +0.0080*** (+3.10) | +0.0070*** (+2.66) | +0.0068** (+2.53) |
| 原宽口径违规 (Fail_Viol) | 29,941 | +0.0071*** (+2.91) | +0.0060** (+2.41) | +0.0063** (+2.49) |
| 互斥: 仅违规 (Viol_Only) | 29,941 | +0.0063*** (+2.78) | +0.0055** (+2.40) | +0.0044* (+1.90) |
| 互斥: 违规且重述 (Both_VR) | 29,941 | +0.0008 (+0.71) | +0.0005 (+0.43) | +0.0019 (+1.61) |
| ★窄口径1: 明确年报财报违规 (全时点) | 29,941 | +0.0034 (+1.55) | +0.0042* (+1.91) | +0.0026 (+1.16) |
| ★窄口径1P: 明确年报财报违规 (披露后新增) | 29,941 | +0.0018 (+1.02) | +0.0017 (+0.92) | +0.0018 (+1.00) |
| ★窄口径1并集: 明确年报财报违规或年报差错重述 | 29,941 | +0.0037 (+1.33) | +0.0032 (+1.10) | +0.0035 (+1.24) |
| ★窄口径1P并集: 明确年报财报违规或重述 (披露后) | 29,941 | +0.0030 (+1.20) | +0.0015 (+0.60) | +0.0035 (+1.38) |
| 窄口径1+2: 含模糊定期财报违规+年报重述 (披露后) | 29,941 | +0.0042 (+1.46) | +0.0032 (+1.09) | +0.0043 (+1.48) |
| 窄口径+行政级别: 明确年报财报且证监会/局处罚或措施 | 29,941 | +0.0024 (+1.25) | +0.0032 (+1.61) | +0.0020 (+1.01) |
| 证伪对照: 纯非年报/季报/预告/临时违规 | 29,941 | +0.0004 (+0.64) | +0.0001 (+0.19) | +0.0011 (+1.38) |
| ★同项目审计追责 (证监会处罚+证监局警示函) | 29,941 | +0.0007 (+0.52) | +0.0002 (+0.13) | -0.0000 (-0.02) |

## 三、表 8 两案逐事件倒查核验（万达信息 & 盛屯矿业）
```json
{
  "Wanda_300168_2019": {
    "filing_date": "2020-04-29",
    "panel_audit_firm": "立信",
    "violations": [
      {
        "EventID": "4068425",
        "DocumentNumber": "沪证监决〔2019〕189号、191号、192号、193号、194号",
        "EventDate": "2019-12-20",
        "SanctionTier": "AdminMeasure",
        "ReportScope": "Periodic_or_Ambiguous_FS",
        "Strict_PostFiling": 0,
        "PreFiling_TextDate": "",
        "FileName": "关于收到中国证监会上海监管局行政监管措施决定书的公告"
      },
      {
        "EventID": "4072750",
        "DocumentNumber": "沪证监公司字〔2020〕57号",
        "EventDate": "2020-04-29",
        "SanctionTier": "AdminMeasure",
        "ReportScope": "Excluded_NonAnnual_Other",
        "Strict_PostFiling": 0,
        "PreFiling_TextDate": "",
        "FileName": "关于收到中国证监会上海监管局监管关注函的公告"
      },
      {
        "EventID": "4077598",
        "DocumentNumber": "nan",
        "EventDate": "2020-08-05",
        "SanctionTier": "SelfRegDisciplinary",
        "ReportScope": "Excluded_NonAnnual_Other",
        "Strict_PostFiling": 0,
        "PreFiling_TextDate": "2019-08-23",
        "FileName": "关于对万达信息股份有限公司及相关当事人给予纪律处分的决定"
      },
      {
        "EventID": "40109645",
        "DocumentNumber": "沪〔2020〕10号",
        "EventDate": "2020-10-19",
        "SanctionTier": "AdminPenalty",
        "ReportScope": "AnnualReport_FS_Explicit",
        "Strict_PostFiling": 1,
        "PreFiling_TextDate": "",
        "FileName": "中国证券监督管理委员会上海监管局行政处罚决定书沪〔2020〕10号"
      }
    ],
    "restatements": [
      {
        "Source": "AIQ_LCFinRestatY",
        "DeclareDate": "2019-04-26",
        "IsAnnualObj": 0,
        "IsErrorCorrection": 0,
        "PostFiling": 0,
        "Title": "关于会计政策变更的公告"
      },
      {
        "Source": "AIQ_LCFinRestatY",
        "DeclareDate": "2019-08-27",
        "IsAnnualObj": 0,
        "IsErrorCorrection": 0,
        "PostFiling": 0,
        "Title": "关于会计政策变更的公告"
      },
      {
        "Source": "AIQ_LCFinRestatY",
        "DeclareDate": "2019-08-27",
        "IsAnnualObj": 0,
        "IsErrorCorrection": 1,
        "PostFiling": 0,
        "Title": "关于前期会计差错更正的公告"
      },
      {
        "Source": "CNRDS_EIQD",
        "DeclareDate": "2019-12-31",
        "IsAnnualObj": 1,
        "IsErrorCorrection": 1,
        "PostFiling": 0,
        "Title": "EIQD_Year=2019, Occ=2019, WnTax=0"
      }
    ],
    "auditor_sanctions_same_yr": [],
    "auditor_sanctions_all_yrs_for_firm": []
  },
  "Chengtun_600711_2019": {
    "filing_date": "2020-04-25",
    "panel_audit_firm": "中证天通",
    "violations": [
      {
        "EventID": "4085362",
        "DocumentNumber": "[2021]4号",
        "EventDate": "2021-01-07",
        "SanctionTier": "AdminMeasure",
        "ReportScope": "Periodic_or_Ambiguous_FS",
        "Strict_PostFiling": 1,
        "PreFiling_TextDate": "",
        "FileName": "收到厦门证监局责令改正决定书的公告"
      },
      {
        "EventID": "4090763",
        "DocumentNumber": "上证公监函〔2021〕0035号",
        "EventDate": "2021-04-15",
        "SanctionTier": "AdminMeasure",
        "ReportScope": "AnnualReport_FS_Explicit",
        "Strict_PostFiling": 1,
        "PreFiling_TextDate": "",
        "FileName": "关于对盛屯矿业集团股份有限公司及有关责任人予以监管关注的决定"
      }
    ],
    "restatements": [
      {
        "Source": "AIQ_LCFinRestatY",
        "DeclareDate": "2021-01-25",
        "IsAnnualObj": 1,
        "IsErrorCorrection": 1,
        "PostFiling": 1,
        "Title": "关于会计差错更正的公告"
      },
      {
        "Source": "AIQ_LCFinRestatY",
        "DeclareDate": "2021-03-25",
        "IsAnnualObj": 1,
        "IsErrorCorrection": 1,
        "PostFiling": 1,
        "Title": "盛屯矿业集团股份有限公司会计差错更正后的财务报表及附注"
      },
      {
        "Source": "FN_ErrorCorrect_cninfo",
        "DeclareDate": "2021-03-25",
        "IsAnnualObj": 1,
        "IsErrorCorrection": 1,
        "PostFiling": 1,
        "Title": "信永中和会计师事务所（特殊普通合伙）关于盛屯矿业集团股份有限公司2018年度、2019年度财务报表前期差错更正的专项说明"
      }
    ],
    "auditor_sanctions_same_yr": [],
    "auditor_sanctions_all_yrs_for_firm": []
  }
}
```

## 四、992 条清洁意见 `KAM_Num == 0` 精确溯源 & 2016 年先期执行 KAM 核查
- 非金融非 ST 中 `KAM_Num == 0` 共 **1,106** 条，按审计意见代码分布：`{'0': 992, '3': 109, '2': 5}`
- 其中标准无保留意见（`opinion_code == 0`）共 **992** 条，年度分布：`{2017: 179, 2018: 174, 2019: 199, 2020: 230, 2021: 158, 2022: 49, 2023: 2, 2024: 1}`
- **溯源铁证**：上述 992 条清洁意见零 KAM 中，在 CSMAR 原始库 `FIN_Audit_KAM_2016_2025.xlsx` 中实际存在记录的为 **0** 条（按年：`{2017: 0, 2018: 0, 2019: 0, 2020: 0, 2021: 0, 2022: 0, 2023: 0, 2024: 0}`），在预处理 `04_kam_items.parquet` 中存在 **0** 条；其在原始审计意见库 `FIN_Audit_2012_2025.xlsx` 中的原始意见类型为 `{'MISSING': 988, '标准无保留意见': 4}`。
- **2016 年先期执行 KAM 核查（回应 Astra P0-07）**：CSMAR `FIN_Audit_KAM` 中 2016 年度实有 **93** 家公司（**235** 条 KAM），其中进入 2017 年清洁样本的为 **62** 家。