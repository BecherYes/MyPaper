### 表4 Panel A：内生性检验（一）——工具变量两阶段最小二乘回归（IV-2SLS）

| 变量 | (1) 第一阶段 (双滞后IV) | (2) 2SLS: AuditFail (Ind×Yr) | (3) 2SLS: Fail_Viol (Ind×Yr) | (4) 2SLS: AuditFail (Ind×Yr+Prov×Yr) | (5) 2SLS: AuditFail (控AF_Lag1防自相关) | (6) 第一阶段 (供给侧同群IV, Firm+Yr) | (7) 2SLS: AuditFail (供给侧IV, Firm+Yr) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Div_MK_Lag1 | 0.3724*** |  |  |  |  |  |  |
|  | (45.46) |  |  |  |  |  |  |
| Div_MK_Lag2 | 0.2120*** |  |  |  |  |  |  |
|  | (26.28) |  |  |  |  |  |  |
| IV1_CPAPeerDiv |  |  |  |  |  | 0.0435*** |  |
|  |  |  |  |  |  | (4.06) |  |
| IV2_ProvFirmPeerDiv |  |  |  |  |  | 0.0590*** |  |
|  |  |  |  |  |  | (2.76) |  |
| Div_MK (Instrumented) |  | 0.0164*** | 0.0172*** | 0.0163*** | 0.0071** |  | -0.0671 |
|  |  | (2.87) | (3.13) | (2.83) | (1.98) |  | (-0.90) |
| 基准文本、财务与治理控制 | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| 控制滞后审计失败 (AuditFail_Lag1) | No | No | No | No | Yes | No | No |
| 同师非同行客户特征 (Peer_Ctrl) | No | No | No | No | No | Yes | Yes |
| Industry × Year FE | Yes | Yes | Yes | Yes | Yes | No | No |
| Province × Year FE | No | No | No | Yes | No | No | No |
| Firm + Year FE | No | No | No | No | No | Yes | Yes |
| Kleibergen-Paap rk LM (p值) | 1331.83 (0.0000) | 1331.83 (0.0000) | 1331.83 (0.0000) | 1308.55 (0.0000) | 1331.92 (0.0000) | 28.80 (0.0000) | 28.80 (0.0000) |
| Kleibergen-Paap rk Wald F | 2826.44 | 2826.44 | 2826.44 | 2721.67 | 2832.07 | 11.82 | 11.82 |
| Hansen J 过度识别 (p值) | — | 0.48 (0.4889) | 0.51 (0.4757) | 0.32 (0.5732) | 1.49 (0.2219) | — | 0.00 (0.9670) |
| 观测值 (N) | 21,500 | 21,500 | 21,500 | 21,497 | 21,385 | 24,583 | 24,583 |

> 注：列(1)–(5)采用严格连续跨期滞后两阶工具变量（Div_MK_Lag1、Div_MK_Lag2），均通过强工具变量检验与 Hansen J 过度识别检验；列(5)进一步控制滞后一期审计失败（AuditFail_Lag1）以阻断跨期违规序列相关（仅以两期滞后 Div_MK_Lag2 为单一 IV 时亦稳健：b=0.0100, t=2.22, KP F=2312.4）；列(6)–(7)补充报告未切分 CARD 唯一签字师代码重建的供给侧双同群 IV（IV1_CPAPeerDiv、IV2_ProvFirmPeerDiv，Firm+Year FE 下 KP F=11.82，Ind×Year FE 下 KP F=60.66，因大型高声誉事务所存在客户正向筛选匹配，其横截面第二阶段易受筛选混淆，故主因果识别结合滞后 IV、强制轮换 DID、部分可观测双变量 Probit 及熵平衡/PSM 共同验证）；括号内为公司聚类稳健 t 值。
