"""Synthetic CSMAR & CNRDS raw dataset generator for smoke tests and anti-leakage unit tests.

Generates realistic multi-table raw files inside a temporary `raw_dir` (NEVER touching `data/raw/`)
with deliberate methodological traps:
1. CSMAR 2-row Chinese metadata sub-headers + integer stock codes missing leading zeros (`1` -> `000001`).
2. `YYYY-01-01` opening balance rows, `Typrep='B'` parent statements, `IfCorrect=1` post-hoc restated
   rows (`DeclareDate > (Year+1)-04-30`), and `FR_Restate_Compare` physical rollback patches.
3. Financial industry firm (`J66`) to verify automatic exclusion.
4. Common-name CPA collision (`"张伟"` in two different firms with distinct `CARD` `CPA_ID`s) and a
   statutory 5-year consecutive signing streak (`2015..2019`) triggering mandatory rotation in `2020`.
5. Cross-major-industry audit firm & signing CPA portfolios for `IV1_CPAPeerDiv` and `IV2_ProvFirmPeerDiv`.
6. Disclaimer of Opinion (`无法表示意见`) with stray KAM placeholder verifying CSA 1504 `L_k = 0`.
7. Late-announced restatements testing exact `May 1` Point-in-Time label masking across Train/Val/Test,
   plus non-error accounting policy restatements that must be excluded.
8. Contemporaneous post-May-1 `CRID` inquiry letters verifying zero leakage into View 3 or Val/Test aux targets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd


def generate_synthetic_raw_dataset(raw_root: Union[str, Path], seed: int = 42) -> Dict[str, object]:
    """Write a complete miniature CSMAR & CNRDS `raw/` directory tree and return expected ground truths."""
    rng = np.random.default_rng(seed)
    root = Path(raw_root)

    subdirs = [
        root / "csmar" / "financials",
        root / "csmar" / "company_profile",
        root / "csmar" / "audit",
        root / "csmar" / "governance",
        root / "csmar" / "restatement_violation",
        root / "cnrds" / "cmda",
        root / "cnrds" / "kamd",
        root / "cnrds" / "card",
        root / "cnrds" / "crid",
        root / "cnrds" / "eiqd",
        root / "cnrds" / "cfnd",
    ]
    for d in subdirs:
        d.mkdir(parents=True, exist_ok=True)

    # 12 non-financial firms across 3 CSRC major sectors (C39, C27, I65, F51) & 2 provinces + 1 financial firm (J66)
    firms_spec: List[Tuple[str, str, str, str, str]] = [
        ("1",      "深科智造", "C39", "广东", "立信会计师事务所(特殊普通合伙)"),       # 000001: 5-yr mandatory rotation in 2020 + 2020 fraud restated 2022-06-15
        ("000002", "粤海医药", "C27", "广东", "立信会计师事务所(特殊普通合伙)"),       # 000002: late restatement on 2021 announced 2023-11-20 (> 2023-04-30 tuning cutoff!)
        ("000003", "南粤云软", "I65", "广东", "立信会计师事务所(特殊普通合伙)"),       # 000003: shares CPA_001 with 000001 (diff major sector I vs C -> IV1 peer!)
        ("000004", "岭南商贸", "F51", "广东", "立信会计师事务所(特殊普通合伙)"),       # 000004: same firm+prov (立信+广东), diff CPA_004, diff major sector F -> IV2 peer!
        ("600005", "沪东装备", "C35", "上海", "天健会计师事务所(特殊普通合伙)"),       # 600005: CPA also named "张伟" but CARD CPA_999! Val 2022 restatement announced 2024-08-10 (> 2024-04-30!)
        ("600006", "浦江数科", "I65", "上海", "天健会计师事务所(特殊普通合伙)"),       # 600006: shares CPA_999 with 600005
        ("600007", "申城百货", "F52", "上海", "天健会计师事务所(特殊普通合伙)"),       # 600007: same firm+prov (天健+上海), CPA_007 -> IV2 peer; Disclaimer opinion in 2023!
        ("600008", "华亭生物", "C27", "上海", "普华永道中天会计师事务所(特殊普通合伙)"), # 600008: Big4 firm, clean
        ("002009", "钱塘信息", "I65", "浙江", "普华永道中天会计师事务所(特殊普通合伙)"), # 002009: Big4 firm, shares CPA_008 with 600008; Test 2023 violation announced 2025-05-20
        ("002010", "之江零售", "F51", "浙江", "容诚会计师事务所(特殊普通合伙)"),       # 002010: Policy-change non-error restatement in 2020 (must NOT be flagged positive!)
        ("300011", "鹏城新材", "C26", "广东", "容诚会计师事务所(特殊普通合伙)"),       # 300011: Test 2024 restatement announced 2026-03-18
        ("300012", "珠江物流", "G54", "广东", "容诚会计师事务所(特殊普通合伙)"),       # 300012: shares CPA_010 with 002010 & 300011
        ("601398", "模拟银行", "J66", "北京", "安永华明会计师事务所(特殊普通合伙)"),   # 601398: Financial industry J -> must be dropped!
    ]

    # Profile rows (2016-2024)
    prof_rows: List[Dict[str, object]] = []
    for stk_raw, name, ind, prov, _ in firms_spec:
        for yr in range(2016, 2025):
            prof_rows.append(
                {
                    "Stkcd": stk_raw,
                    "ShortName": name,
                    "Accper": f"{yr}-12-31",
                    "IndustryCode": ind,
                    "Province": prov,
                    "ListDate": "2010-01-15",
                }
            )
    pd.DataFrame(prof_rows).to_csv(
        root / "csmar" / "company_profile" / "STK_ListedCoInfoAnl_mock.csv", index=False
    )

    # Financial statements (2016-2024) + CSMAR 2-row Chinese metadata header + leakage traps
    bs_rows: List[Dict[str, object]] = [
        {
            "Stkcd": "证券代码", "Accper": "统计截止日期", "Typrep": "报表类型",
            "IfCorrect": "是否更正", "DeclareDate": "信息发布日期",
            "A001101000": "货币资金", "A001111000": "应收账款净额", "A001123000": "存货净额",
            "A001100000": "流动资产合计", "A001212000": "固定资产净额", "A001220000": "商誉净额",
            "A001000000": "资产总计", "A002101000": "短期借款", "A002108000": "应付账款",
            "A002100000": "流动负债合计", "A002201000": "长期借款", "A002000000": "负债合计",
            "A003000000": "所有者权益合计",
        },
        {
            "Stkcd": "没有单位", "Accper": "没有单位", "Typrep": "没有单位",
            "IfCorrect": "没有单位", "DeclareDate": "没有单位",
            "A001101000": "[单位]元", "A001111000": "[单位]元", "A001123000": "[单位]元",
            "A001100000": "[单位]元", "A001212000": "[单位]元", "A001220000": "[单位]元",
            "A001000000": "[单位]元", "A002101000": "[单位]元", "A002108000": "[单位]元",
            "A002100000": "[单位]元", "A002201000": "[单位]元", "A002000000": "[单位]元",
            "A003000000": "[单位]元",
        },
    ]
    is_rows: List[Dict[str, object]] = []
    cf_rows: List[Dict[str, object]] = []

    first_reported_000001_2020_rev = 0.0

    for f_idx, (stk_raw, _, ind, _, _) in enumerate(firms_spec):
        base_ta = (1.5e9 + f_idx * 3.2e8)
        for yr in range(2016, 2025):
            growth_factor = 1.0 + 0.06 * (yr - 2016) + rng.normal(0.0, 0.03)
            ta = round(base_ta * growth_factor, 2)
            cash = round(ta * float(rng.uniform(0.10, 0.28)), 2)
            ar = round(ta * float(rng.uniform(0.10, 0.22)), 2)
            inv = round(ta * float(rng.uniform(0.08, 0.20)), 2)
            ca = round(cash + ar + inv + ta * 0.05, 2)
            ppe = round(ta * float(rng.uniform(0.18, 0.32)), 2)
            gw = round(ta * float(rng.uniform(0.01, 0.08)), 2)
            st_debt = round(ta * float(rng.uniform(0.06, 0.20)), 2)
            ap = round(ta * 0.10, 2)
            cl = round(st_debt + ap + ta * 0.06, 2)
            lt_loan = round(ta * 0.09, 2)
            tl = round(cl + lt_loan + ta * 0.03, 2)
            eq = round(ta - tl, 2)

            rev = round(ta * float(rng.uniform(0.55, 0.95)), 2)
            if stk_raw == "1" and yr == 2020:
                rev = 1_880_000_000.0  # True As-First-Reported inflated revenue!
                first_reported_000001_2020_rev = rev
            cogs = round(rev * float(rng.uniform(0.60, 0.78)), 2)
            sell_e = round(rev * 0.06, 2)
            adm_e = round(rev * 0.05, 2)
            fin_e = round(rev * 0.02, 2)
            op_prof = round(rev - cogs - sell_e - adm_e - fin_e, 2)
            ni = round(op_prof * 0.82, 2)
            ocf = round(ni * float(rng.uniform(0.70, 1.25)), 2)
            dec_dt = f"{yr + 1}-04-15"

            bs_rec = {
                "Stkcd": stk_raw, "Accper": f"{yr}-12-31", "Typrep": "A",
                "IfCorrect": "0", "DeclareDate": dec_dt,
                "A001101000": cash, "A001111000": ar, "A001123000": inv,
                "A001100000": ca, "A001212000": ppe, "A001220000": gw,
                "A001000000": ta, "A002101000": st_debt, "A002108000": ap,
                "A002100000": cl, "A002201000": lt_loan, "A002000000": tl,
                "A003000000": eq,
            }
            is_rec = {
                "Stkcd": stk_raw, "Accper": f"{yr}-12-31", "Typrep": "A",
                "IfCorrect": "0", "DeclareDate": dec_dt,
                "B001100000": rev, "B001101000": rev, "B001201000": cogs,
                "B001209000": sell_e, "B001210000": adm_e, "B001211000": fin_e,
                "B001300000": op_prof, "B001000000": op_prof, "B002000000": ni,
            }
            cf_rec = {
                "Stkcd": stk_raw, "Accper": f"{yr}-12-31", "Typrep": "A",
                "IfCorrect": "0", "DeclareDate": dec_dt,
                "C001101000": round(rev * 0.95, 2), "C001000000": ocf,
                "C002006000": round(ta * 0.04, 2), "C002000000": round(-ta * 0.05, 2),
                "C003000000": round(ta * 0.01, 2),
            }
            bs_rows.append(bs_rec)
            is_rows.append(is_rec)
            cf_rows.append(cf_rec)

            # Inject Landmines on `000001` in `2020`:
            # Trap A: `2020-01-01` opening balance row with bogus huge TA
            # Trap B: `Typrep == 'B'` parent-only row
            # Trap C: Post-hoc restated `IfCorrect == '1'` row announced `2022-06-15` cutting Revenue in half!
            if stk_raw == "1" and yr == 2020:
                trap_jan01 = dict(bs_rec, Accper="2020-01-01", A001000000=9.99e11)
                trap_parent = dict(bs_rec, Typrep="B", A001000000=1.11e8)
                trap_restate_bs = dict(bs_rec, IfCorrect="1", DeclareDate="2022-06-15", A001111000=100.0)
                trap_restate_is = dict(is_rec, IfCorrect="1", DeclareDate="2022-06-15", B001101000=900_000_000.0, B001100000=900_000_000.0)
                bs_rows.extend([trap_jan01, trap_parent, trap_restate_bs])
                is_rows.append(trap_restate_is)

            # Trap D: On `000002` in `2021`, simulate a CSMAR snapshot where original `IfCorrect=0` was
            # overwritten in-place, requiring `FR_Restate_Compare.csv` physical `BeforeAmount` rollback!
            if stk_raw == "000002" and yr == 2021:
                is_rows[-1]["B001101000"] = 555_000_000.0  # Overwritten restated figure

    pd.DataFrame(bs_rows).to_csv(root / "csmar" / "financials" / "FS_Combas_mock.csv", index=False)
    pd.DataFrame(is_rows).to_csv(root / "csmar" / "financials" / "FS_Comins_mock.csv", index=False)
    pd.DataFrame(cf_rows).to_csv(root / "csmar" / "financials" / "FS_Comscfd_mock.csv", index=False)

    # FR_Restate_Compare patch restoring `000002` 2021 As-First-Reported Revenue = 1_234_567_890.0
    pd.DataFrame([
        {
            "Stkcd": "000002",
            "Accper": "2021-12-31",
            "Annodt": "2023-11-20",
            "ItemCode": "B001101000",
            "BeforeAmount": 1_234_567_890.0,
            "AfterAmount": 555_000_000.0,
        }
    ]).to_csv(root / "csmar" / "financials" / "FR_Restate_Compare_mock.csv", index=False)

    # Audit Opinion & CNRDS CARD (2014-2024 so 000001 has 5-year consecutive streak 2015..2019 -> rotates in 2020!)
    audit_rows: List[Dict[str, object]] = []
    card_rows: List[Dict[str, object]] = []
    for stk_raw, _, _, _, firm_name in firms_spec:
        stk_norm = stk_raw.zfill(6)
        for yr in range(2014, 2025):
            if stk_norm in {"000001", "000003"}:
                # 000001 & 000003 share lead CPA "张伟" (CARD: CPA_001) during 2015-2019;
                # On 000001, CPA_001 hits 5 consecutive years (2015,2016,2017,2018,2019) and rotates out in 2020!
                if stk_norm == "000001" and 2015 <= yr <= 2019:
                    cpa1_name, cpa1_id = "张伟", "CPA_001"
                elif stk_norm == "000001" and yr >= 2020:
                    cpa1_name, cpa1_id = "李敏", "CPA_001B"  # Mandatory rotation in 2020 without firm switch!
                elif stk_norm == "000003":
                    cpa1_name, cpa1_id = ("张伟", "CPA_001") if yr < 2020 else ("李敏", "CPA_001B")
                else:
                    cpa1_name, cpa1_id = "王芳", "CPA_000"
                # Second signer rotates every 3 years per realistic engagement partner schedule (never > 5 yrs)
                cpa2_cycle = (yr - 2014) // 3
                cpa2_name, cpa2_id = f"赵强{cpa2_cycle}", f"CPA_101_{cpa2_cycle}"
            elif stk_norm == "000002":
                cpa1_name, cpa1_id = "李敏", "CPA_001B"
                cpa2_name, cpa2_id = "周杰", "CPA_102"
            elif stk_norm == "000004":
                cpa1_name, cpa1_id = "陈静", "CPA_004"
                cpa2_name, cpa2_id = "吴磊", "CPA_104"
            elif stk_norm in {"600005", "600006"}:
                # Name collision trap: ANOTHER person named "张伟" at 天健 with distinct CARD ID `CPA_999`!
                cpa1_name, cpa1_id = "张伟", "CPA_999"
                cpa2_name, cpa2_id = "孙丽", "CPA_199"
            elif stk_norm == "600007":
                cpa1_name, cpa1_id = "郑涛", "CPA_007"
                cpa2_name, cpa2_id = "韩梅", "CPA_107"
            elif stk_norm in {"600008", "002009"}:
                cpa1_name, cpa1_id = "刘洋", "CPA_008"
                cpa2_name, cpa2_id = "黄蓉", "CPA_108"
            else:
                cpa1_name, cpa1_id = "徐鹏", "CPA_010"
                cpa2_name, cpa2_id = "林雪", "CPA_110"

            opinion_str = "标准无保留意见"
            if stk_norm == "600007" and yr == 2023:
                opinion_str = "无法表示意见"  # CSA 1504 Art. 6 test: must force L_k = 0!

            audit_rows.append(
                {
                    "Stkcd": stk_raw,
                    "Accper": f"{yr}-12-31",
                    "Audittyp": opinion_str,
                    "AuditFee": round(float(rng.uniform(800_000, 3_500_000)), 2),
                    "Acctfirm": firm_name,
                    "Cpafirst": cpa1_name,
                    "Cpasecond": cpa2_name,
                    "AuditDate": f"{yr + 1}-03-28",
                }
            )
            card_rows.extend([
                {
                    "Stkcd": stk_raw, "Year": yr, "CPA_ID": cpa1_id,
                    "CPAName": cpa1_name, "SignOrder": 1, "AuditFirm": firm_name,
                },
                {
                    "Stkcd": stk_raw, "Year": yr, "CPA_ID": cpa2_id,
                    "CPAName": cpa2_name, "SignOrder": 2, "AuditFirm": firm_name,
                },
            ])

    pd.DataFrame(audit_rows).to_csv(root / "csmar" / "audit" / "FIN_Audit_mock.csv", index=False)
    pd.DataFrame(card_rows).to_csv(root / "cnrds" / "card" / "CARD_SignCPA_mock.csv", index=False)

    # Governance & IC tables
    cg_rows = []
    sh_rows = []
    ic_rows = []
    for stk_raw, _, _, _, _ in firms_spec:
        for yr in range(2016, 2025):
            cg_rows.append({
                "Stkcd": stk_raw, "Reptdt": f"{yr}-12-31",
                "BoardSize": 9, "IndDirectorNum": 3, "IsDuality": int(yr % 4 == 0),
            })
            sh_rows.append({
                "Stkcd": stk_raw, "Reptdt": f"{yr}-12-31",
                "Shrcr1": round(float(rng.uniform(22.0, 55.0)), 2),
            })
            ic_rows.append({
                "Stkcd": stk_raw, "Accper": f"{yr}-12-31",
                "ICOpinion": "标准无保留",
                "DefectLevel": "重大缺陷" if (stk_raw.zfill(6) == "600007" and yr == 2023) else "无",
            })
    pd.DataFrame(cg_rows).to_csv(root / "csmar" / "governance" / "CG_Ybasic_mock.csv", index=False)
    pd.DataFrame(sh_rows).to_csv(root / "csmar" / "governance" / "CG_Share_mock.csv", index=False)
    pd.DataFrame(ic_rows).to_csv(root / "csmar" / "audit" / "IC_Audit_mock.csv", index=False)

    # Restatements (`EIQD`) & Financial Violations (`VIOL_Main`) testing exact May 1 Point-in-Time Masking
    eiqd_rows = [
        # 1. `000001` fiscal year 2020 restated on `2022-06-15` (<= 2023-04-30 -> visible in Y_train_tuning!)
        {
            "Stkcd": "000001", "AnnounceDate": "2022-06-15", "RestatedYear": "2020",
            "RestateReason": "前期重大会计差错更正：虚增营业收入追溯调减", "ErrorFlag": 1, "NetProfitAdj": -4.5e7,
        },
        # 2. `000002` fiscal year 2021 restated on `2023-11-20`
        #    (> 2023-04-30 -> MUST BE MASKED TO 0 in Y_train_tuning, but 1 in Y_train_refit_2024!)
        {
            "Stkcd": "000002", "AnnounceDate": "2023-11-20", "RestatedYear": "2021",
            "RestateReason": "前期会计差错更正：少计提存货跌价准备", "ErrorFlag": 1, "NetProfitAdj": -2.1e7,
        },
        # 3. `600005` fiscal year 2022 (`val`) restated on `2024-08-10`
        #    (> 2024-04-30 Val cutoff -> MUST BE MASKED TO 0 in Y_val!)
        {
            "Stkcd": "600005", "AnnounceDate": "2024-08-10", "RestatedYear": "2022",
            "RestateReason": "重大会计差错更正", "ErrorFlag": 1, "NetProfitAdj": -3.0e7,
        },
        # 4. `000003` fiscal year 2022 (`val`) restated on `2024-04-10`
        #    (<= 2024-04-30 Val cutoff -> visible 1 in Y_val!)
        {
            "Stkcd": "000003", "AnnounceDate": "2024-04-10", "RestatedYear": "2022",
            "RestateReason": "前期会计差错更正：跨期确认收入", "ErrorFlag": 1, "NetProfitAdj": -1.8e7,
        },
        # 5. `002010` fiscal year 2020 NON-ERROR accounting policy change (MUST BE EXCLUDED -> 0!)
        {
            "Stkcd": "002010", "AnnounceDate": "2021-04-20", "RestatedYear": "2020",
            "RestateReason": "执行新收入准则会计政策变更正常追溯调整", "ErrorFlag": 0, "NetProfitAdj": 0.0,
        },
        # 6. `300011` fiscal year 2024 (`test`) restated on `2026-03-18` (<= 2026-12-15 -> 1 in Y_test!)
        {
            "Stkcd": "300011", "AnnounceDate": "2026-03-18", "RestatedYear": "2024",
            "RestateReason": "前期重大会计差错更正：商誉减值计提差错", "ErrorFlag": 1, "NetProfitAdj": -6.2e7,
        },
    ]
    pd.DataFrame(eiqd_rows).to_csv(root / "cnrds" / "eiqd" / "EIQD_Restatement_mock.csv", index=False)

    viol_rows = [
        # Multi-year financial fraud violation on `002009` affecting `2022;2023`, announced `2025-05-20`:
        # - For 2022 (`val`): `2025-05-20 > 2024-04-30` -> masked to 0 in `Y_val`!
        # - For 2023 (`test`): `2025-05-20 <= 2026-12-15` -> visible 1 in `Y_test`!
        {
            "Stkcd": "002009", "DisposalDate": "2025-05-20", "ViolationYear": "2022;2023",
            "ViolationType": "P2501 虚构利润; P2503 虚假记载", "Supervisor": "中国证监会",
        },
        # Non-financial executive short-swing trade on `600008` (MUST BE EXCLUDED!)
        {
            "Stkcd": "600008", "DisposalDate": "2021-07-01", "ViolationYear": "2020",
            "ViolationType": "高管亲属短线交易违规", "Supervisor": "上海证券交易所",
        },
    ]
    pd.DataFrame(viol_rows).to_csv(root / "csmar" / "restatement_violation" / "VIOL_Main_mock.csv", index=False)

    # Text tables: `CMDA`, `KAMD`, `CRID`
    cmda_rows = []
    kamd_rows = []
    for stk_raw, name, _, _, firm_name in firms_spec:
        stk_norm = stk_raw.zfill(6)
        for yr in range(2017, 2025):
            mda_txt = (
                f"一、经营情况讨论与分析\n"
                f"{yr}年度{name}持续推进主营业务稳健发展，营业收入实现优化提升，研发创新取得突破。\n"
                f"报告期内公司加强供应链管理与客户拓展，生产经营保持增长态势，核心竞争优势稳步增强。\n"
                f"二、公司未来发展的展望与可能面对的风险\n"
                f"1. 应收账款回款缓慢与坏账减值风险：受下游行业景气度下滑与竞争加剧影响，部分大客户账龄延长，面临逾期违约及坏账计提压力。\n"
                f"2. 商誉减值与存货跌价风险：前期并购子公司业绩存在不确定性，部分库存积压面临可变现净值下滑与跌价亏损风险，流动性偿债压力上升。"
            )
            cmda_rows.append({
                "Stkcd": stk_raw,
                "Year": yr,
                "MDAContent": mda_txt,
                "PosWords": 18 + (yr % 5),
                "NegWords": 12 + (int(stk_norm[-1]) % 6),
            })

            if stk_norm == "600007" and yr == 2023:
                # Stray placeholder row on Disclaimer of Opinion firm-year -> must result in L_k = 0!
                kamd_rows.append({
                    "Stkcd": stk_raw, "Year": yr, "AuditFirm": firm_name,
                    "KAMTitle": "不适用", "KAMDesc": "无", "KAMResponse": "",
                })
                continue

            # Add 2 realistic KAM items per firm-year (boilerplated for some firms, specific for others)
            kamd_rows.append({
                "Stkcd": stk_raw, "Year": yr, "AuditFirm": firm_name,
                "KAMTitle": "营业收入确认",
                "KAMDesc": f"公司{yr}年度营业收入金额重大且存在跨期确认固有风险，因此我们将收入确认识别为关键审计事项。",
                "KAMResponse": "了解并执行内部控制穿行测试；抽凭查验销售合同、出库单与签收单；对主要客户执行独立函证与截止性测试。",
            })
            kamd_rows.append({
                "Stkcd": stk_raw, "Year": yr, "AuditFirm": firm_name,
                "KAMTitle": "应收账款预期信用损失与商誉减值",
                "KAMDesc": "管理层对应收账款坏账准备及包含商誉的资产组可收回金额的评估涉及重大判断与不确定性。",
                "KAMResponse": (
                    "复核账龄组合预期信用损失模型，执行期后回款检查与外部估值专家独立复核，重新计算折现率敏感性。"
                    if stk_norm not in {"000001", "000002"}
                    else "按照审计准则规定获取管理层编制的计算表并执行常规复核。"  # Boilerplate weak response!
                ),
            })

    pd.DataFrame(cmda_rows).to_excel(root / "cnrds" / "cmda" / "CMDA_Main_mock.xlsx", index=False)
    pd.DataFrame(kamd_rows).to_excel(root / "cnrds" / "kamd" / "KAMD_Main_mock.xlsx", index=False)

    # CRID Annual Report Inquiry Letters:
    # Include historical 2019 letter (issued 2020-06-10) AND contemporaneous 2022/2023 letters (issued June of t+1 > May 1!)
    crid_rows = [
        {
            "Stkcd": "000001", "LetterType": "年报问询函", "TargetYear": "2019",
            "InquiryDate": "2020-06-10", "QuestionCount": 4,
            "InquiryContent": "请结合前五大客户说明营业收入大幅增长与应收账款坏账计提是否充分，是否存在存贷双高与关联方资金占用。",
        },
        {
            "Stkcd": "000003", "LetterType": "年报问询函", "TargetYear": "2022",
            "InquiryDate": "2023-06-18", "QuestionCount": 3,
            "InquiryContent": "请说明商誉减值测试可收回金额参数合理性及销售费用大幅增长的原因。",
        },
        {
            "Stkcd": "002009", "LetterType": "年报问询函", "TargetYear": "2023",
            "InquiryDate": "2024-06-25", "QuestionCount": 5,
            "InquiryContent": "请说明短期借款逾期、偿债能力与持续经营是否存在重大不确定性。",
        },
    ]
    pd.DataFrame(crid_rows).to_excel(root / "cnrds" / "crid" / "CRID_Inquiry_mock.xlsx", index=False)

    return {
        "first_reported_000001_2020_rev": first_reported_000001_2020_rev,
        "restored_000002_2021_rev": 1_234_567_890.0,
        "expected_non_fin_firms": 12,
        "expected_years": list(range(2017, 2025)),
    }
