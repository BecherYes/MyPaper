*===============================================================================
* 中文篇 C1-1：《年报“言审背离”与审计失败风险——基于预训练语言模型正交语义解耦的经验证据》
* Stata 独立可运行主实证脚本 (兼容 Stata 16 / 17 / 18，与 01_prepare_c1_panel.py &
* 02_run_c1_empirical.py v2.0 严格同步)
*
* 依赖外部命令 (首次运行可取消下方注释安装):
*   ssc install reghdfe, replace
*   ssc install ftools, replace
*   ssc install ivreg2, replace
*   ssc install ranktest, replace
*   ssc install ivreghdfe, replace
*   ssc install estout, replace
*   ssc install winsor2, replace
*   ssc install ebalance, replace
*   ssc install psmatch2, replace
*   ssc install coefplot, replace
*   ssc install bdiff, replace
*
* 数据说明:
*   默认读取 `results/tables_cn/c1_analysis_panel.dta`（由 `src/empirical_cn/01_prepare_c1_panel.py`
*   从只读底座 `data/embeddings/raw_mda_embs.npy`、`raw_kam_embs.npy`、`panel_c1_div_mk.parquet`、
*   `data/processed/02_audit_governance_panel.parquet` 及官方 CSMAR `CMS_InquiriesSE` /
*   `CMS_CSRCAdminPunish` 生成）：
*   1) 采用 v2.0 双向同群模板正交去模板 `Div_MK`（剥离跨公司事务所/行业模板，消除 v1.0 跨期自复制
*      `Rho_Self_Mean` 范数坍缩混淆），同步保留 `Div_MK_Fwd`、`Div_MK_Bwd`、`Div_MK_lagpeer`、
*      `Div_MK_Direct` 与 `Div_MK_v1` 对照；
*   2) `Inq_Curr_Flag` 合并 CRID 与 CSMAR `CMS_InquiriesSE`，修复 2024 年报问询右删失；
*   3) 由完整未切分 `Signer1_UID/Signer2_UID` 重建 `IV1_CPAPeerDiv`、`IV2_ProvFirmPeerDiv`、
*      `Spillover_PeerInq_Lag1`、`Ln_CPA_Busy`、`AbFee` 及 `AuditFirm_Sanction`。
*===============================================================================

clear all
set more off
set matsize 11000
cap log close

* --- 路径配置 (假设当前工作目录为仓库根目录 wt-paper) ---
global OUT_TAB "results/tables_cn"
global OUT_FIG "results/figures_cn"
cap mkdir "$OUT_TAB"
cap mkdir "$OUT_FIG"
cap mkdir "$OUT_TAB/stata"

log using "$OUT_TAB/stata/run_c1_all.log", replace text

* --- 1. 加载数据与样本筛选 ---
use "$OUT_TAB/c1_analysis_panel.dta", clear

* 确认样本口径: 2017-2024 非金融、非ST、合法披露KAM (L_k >= 1)
keep if Year >= 2017 & Year <= 2024
keep if CSRC_Major != "J"
keep if IsST == 0
keep if KAM_Num >= 1 & !missing(Div_MK)

* 编码高维固定效应标识
capture confirm variable Ind_ID
if _rc != 0 encode CSRC_Ind, gen(Ind_ID)
capture confirm variable IndYear_ID
if _rc != 0 egen IndYear_ID = group(CSRC_Ind Year)
capture confirm variable ProvYear_ID
if _rc != 0 egen ProvYear_ID = group(Province Year)
capture confirm variable Major_ID
if _rc != 0 egen Major_ID = group(CSRC_Major)

* 连续变量说明：`01_prepare_c1_panel.py` 已在 Sample_AllOp (非金融、非ST、KAM>=1) 口径下对全部连续变量
* 执行上下 1% 缩尾（不缩尾 >99% 为零的稀疏变量 Restate_ProfitDown_Mag），此处不再重复 winsor2 避免二次截断。
* 若需对未经预处理的原始数据缩尾，可手动取消下方注释：
* winsor2 Div_MK RawDiv ... , cuts(1 99) replace

* 构造衍生变量
capture gen AuditFail_AllOp = (Fail_Restate_AllOp == 1 | Fail_Viol_AllOp == 1)
capture gen NonCleanOp = (CleanOpinion == 0)
bysort CSRC_Ind Year: egen Div_MK_med = median(Div_MK)
gen High_Div = (Div_MK > Div_MK_med) if !missing(Div_MK)

bysort Year: egen Analyst_med = median(AnalystCov)
gen High_Analyst = (AnalystCov > Analyst_med) if !missing(AnalystCov)
bysort Year: egen Inst_med = median(InstHold)
gen High_InstHold = (InstHold > Inst_med) if !missing(InstHold)
bysort Year: egen Enf_med = median(Prov_Enforce_Intensity)
gen High_Enforce = (Prov_Enforce_Intensity > Enf_med) if !missing(Prov_Enforce_Intensity)

* 控制变量全局宏定义
global TEXT_CTRL  AbTone_MDA TFIDF_Sim KAM_Num KAM_Len
global FINGOV_CTRL Size Lev ROA Loss Growth InvRec CashRatio OCF ///
                   Top1 Indep Dual Big4 Tenure Switch LnFee IC_Weakness
global CONTROLS   $TEXT_CTRL $FINGOV_CTRL
global PEER_CTRL  Peer_Size Peer_Lev Peer_Loss

* 保存全意见样本快照供模块 6 稳健性使用
tempfile allop_sample
save `allop_sample', replace

* 基准回归严格聚焦当期标准无保留意见（清洁意见）样本
keep if CleanOpinion == 1
xtset Stkcd_num Year

* 通用 esttab 输出格式
global ESTOPT "b(4) t(2) star(* 0.10 ** 0.05 *** 0.01) compress nogap noomitted nobaselevels"

*===============================================================================
* 模块 1：描述性统计、单变量分组检验与指标有效性检验（Construct Validity）
*===============================================================================
di as txt "================ MODULE 1: Descriptive, Univariate & Validity ================"

estpost tabstat Div_MK RawDiv Div_MK_Fwd Div_MK_Bwd Div_MK_lagpeer Div_MK_Direct ///
    Rho_Peer_Only Fail_Restate Fail_Viol AuditFail Abs_DA ///
    AbTone_MDA TFIDF_Sim KAM_Num KAM_Len KAM_ProcVerb_Density ///
    AbFee Ln_CPA_Busy ClientImp AbLag Inq_Curr_Flag AuditFirm_Sanction ///
    IV1_CPAPeerDiv IV2_ProvFirmPeerDiv MandatoryRot_Post Spillover_PeerInq_Lag1 ///
    $FINGOV_CTRL InstHold AnalystCov, ///
    statistics(count mean sd p25 p50 p75) columns(statistics)
esttab using "$OUT_TAB/stata/table1a_desc.rtf", ///
    cells("count(fmt(0)) mean(fmt(4)) sd(fmt(4)) p25(fmt(4)) p50(fmt(4)) p75(fmt(4))") ///
    nonumber nomtitle replace title("表1 Panel A：主要变量描述性统计（清洁意见基准样本）")

* 单变量均值/中位数分组检验 (高 vs 低 Div_MK)
foreach v in AuditFail Fail_Viol Fail_Restate Abs_DA AbTone_MDA Rho_Peer_Only TFIDF_Sim KAM_Len LnFee AbFee Ln_CPA_Busy Inq_Curr_Flag {
    di as txt "--- Univariate test for `v' by High_Div ---"
    ttest `v', by(High_Div) unequal
    ranksum `v', by(High_Div)
}

* Pearson 相关系数矩阵
pwcorr Div_MK Div_MK_Fwd Div_MK_Bwd Rho_Peer_Only TFIDF_Sim KAM_Len AbTone_MDA ///
       AbFee Ln_CPA_Busy AuditFail Fail_Viol Fail_Restate Abs_DA, star(0.05)

* 构念有效性（管理层语调粉饰、KAM篇幅、事务所受罚、异常审计费用与增量效度）
global CTRL_NOTONE TFIDF_Sim KAM_Num KAM_Len $FINGOV_CTRL
global CTRL_NOLEN  AbTone_MDA TFIDF_Sim KAM_Num $FINGOV_CTRL
global CTRL_NOFEE  $TEXT_CTRL Size Lev ROA Loss Growth InvRec CashRatio OCF ///
                   Top1 Indep Dual Big4 Tenure Switch IC_Weakness

eststo clear
eststo v1: reghdfe Div_MK        AbTone_MDA         $CTRL_NOTONE, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo v2: reghdfe Div_MK        KAM_Len            $CTRL_NOLEN,  absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo v3: reghdfe Div_MK        AuditFirm_Sanction $CONTROLS,    absorb(IndYear_ID)     vce(cluster Stkcd_num)
eststo v4: reghdfe Div_MK        AbFee              $CTRL_NOFEE,  absorb(IndYear_ID)     vce(cluster Stkcd_num)
eststo v5: reghdfe Inq_Curr_Flag Div_MK             $CONTROLS,    absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo v6: reghdfe AuditFail     Div_MK Div_MK_Direct $CONTROLS,  absorb(Stkcd_num Year) vce(cluster Stkcd_num)

esttab v1 v2 v3 v4 v5 v6 using "$OUT_TAB/stata/table2b_validity.rtf", ///
    $ESTOPT keep(Div_MK Div_MK_Direct AbTone_MDA KAM_Len AuditFirm_Sanction AbFee TFIDF_Sim) ///
    stats(N r2_a, fmt(0 4) labels("N" "Adj. R2")) ///
    mtitles("Div~AbTone" "Div~KAMLen" "Div~Sanction" "Div~AbFee" "Inq(17-24)" "Incremental") ///
    replace title("表2 Panel B：言审背离度（Div_MK）构念有效性与增量效度检验")
esttab v1 v2 v3 v4 v5 v6 using "$OUT_TAB/stata/table2b_validity.tex", ///
    $ESTOPT keep(Div_MK Div_MK_Direct AbTone_MDA KAM_Len AuditFirm_Sanction AbFee TFIDF_Sim) ///
    stats(N r2_a, fmt(0 4)) booktabs replace

*===============================================================================
* 模块 2：基准回归（Firm + Year FE、Industry × Year FE、Panel Logit AME 与消融）
*===============================================================================
di as txt "================ MODULE 2: Baseline Regressions ================"

eststo clear
eststo b1: reghdfe Fail_Restate Div_MK $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo b2: reghdfe Fail_Viol    Div_MK $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo b3: reghdfe AuditFail    Div_MK $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo b4: reghdfe Abs_DA       Div_MK $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)

eststo b5: reghdfe Fail_Restate Div_MK $CONTROLS, absorb(IndYear_ID) vce(cluster Stkcd_num)
eststo b6: reghdfe Fail_Viol    Div_MK $CONTROLS, absorb(IndYear_ID) vce(cluster Stkcd_num)
eststo b7: reghdfe AuditFail    Div_MK $CONTROLS, absorb(IndYear_ID) vce(cluster Stkcd_num)
eststo b8: reghdfe Abs_DA       Div_MK $CONTROLS, absorb(IndYear_ID) vce(cluster Stkcd_num)

esttab b1 b2 b3 b4 b5 b6 b7 b8 using "$OUT_TAB/stata/table3a_baseline.rtf", ///
    $ESTOPT keep(Div_MK $TEXT_CTRL Size Lev ROA Loss Big4 Switch LnFee) ///
    stats(N r2_a, fmt(0 4) labels("N" "Adj. R2")) ///
    mtitles("Restate(FY)" "Viol(FY)" "AuditFail(FY)" "AbsDA(FY)" "Restate(IY)" "Viol(IY)" "AuditFail(IY)" "AbsDA(IY)") ///
    replace title("表3 Panel A：言审背离与审计失败风险——基准回归")
esttab b1 b2 b3 b4 b5 b6 b7 b8 using "$OUT_TAB/stata/table3a_baseline.tex", ///
    $ESTOPT keep(Div_MK $TEXT_CTRL Size Lev ROA Loss Big4 Switch LnFee) ///
    stats(N r2_a, fmt(0 4)) booktabs replace

* 面板 Logit 平均边际效应 (AME)
eststo clear
foreach y in Fail_Restate Fail_Viol AuditFail {
    logit `y' Div_MK $CONTROLS i.Major_ID i.Year, vce(cluster Stkcd_num)
    eststo lg_`y': margins, dydx(Div_MK $TEXT_CTRL Size Lev ROA Loss Big4 Switch LnFee) post
}
esttab lg_Fail_Restate lg_Fail_Viol lg_AuditFail using "$OUT_TAB/stata/table3b_logit_ame.rtf", ///
    b(4) z(2) star(* 0.10 ** 0.05 *** 0.01) compress nogap ///
    mtitles("Logit AME: Restate" "Logit AME: Viol" "Logit AME: AuditFail") ///
    replace title("表3 Panel B：面板 Logit 平均边际效应（AME）")

* 逐步纳入控制变量与正交去模板消融对照
eststo clear
eststo s1: reghdfe AuditFail Div_MK,                         absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo s2: reghdfe AuditFail Div_MK        $FINGOV_CTRL,     absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo s3: reghdfe AuditFail Div_MK        $CONTROLS,        absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo s4: reghdfe AuditFail Div_MK_Direct $CONTROLS,        absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo s5: reghdfe Fail_Viol Div_MK        $CONTROLS,        absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo s6: reghdfe Fail_Viol Div_MK_Direct $CONTROLS,        absorb(Stkcd_num Year) vce(cluster Stkcd_num)
esttab s1 s2 s3 s4 s5 s6 using "$OUT_TAB/stata/table3c_stepwise_ablation.rtf", ///
    $ESTOPT keep(Div_MK Div_MK_Direct $TEXT_CTRL) stats(N r2_a, fmt(0 4)) replace

*===============================================================================
* 模块 3：三重内生性检验（双 IV-2SLS、多期 DID + 平行趋势、双变量 Probit、熵平衡/PSM）
*===============================================================================
di as txt "================ MODULE 3: Triple Endogeneity Tests ================"

* --- 3.1 工具变量 IV-2SLS (ivreghdfe): 严格双滞后 IV (+控滞后失败防自相关) + 供给侧双同群 IV ---
eststo clear
eststo iv_fs_lag: reghdfe Div_MK Div_MK_Lag1 Div_MK_Lag2 $CONTROLS ///
    if !missing(AuditFail), absorb(IndYear_ID) vce(cluster Stkcd_num)
eststo iv_af_iy:  ivreghdfe AuditFail $CONTROLS (Div_MK = Div_MK_Lag1 Div_MK_Lag2), ///
    absorb(IndYear_ID) cluster(Stkcd_num)
eststo iv_vi_iy:  ivreghdfe Fail_Viol $CONTROLS (Div_MK = Div_MK_Lag1 Div_MK_Lag2), ///
    absorb(IndYear_ID) cluster(Stkcd_num)
eststo iv_af_py:  ivreghdfe AuditFail $CONTROLS (Div_MK = Div_MK_Lag1 Div_MK_Lag2), ///
    absorb(IndYear_ID ProvYear_ID) cluster(Stkcd_num)
eststo iv_af_sc:  ivreghdfe AuditFail AuditFail_Lag1 $CONTROLS (Div_MK = Div_MK_Lag1 Div_MK_Lag2), ///
    absorb(IndYear_ID) cluster(Stkcd_num)
eststo iv_fs_peer: reghdfe Div_MK IV1_CPAPeerDiv IV2_ProvFirmPeerDiv $PEER_CTRL $CONTROLS ///
    if !missing(AuditFail), absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo iv_af_peer: ivreghdfe AuditFail $PEER_CTRL $CONTROLS (Div_MK = IV1_CPAPeerDiv IV2_ProvFirmPeerDiv), ///
    absorb(Stkcd_num Year) cluster(Stkcd_num)

esttab iv_fs_lag iv_af_iy iv_vi_iy iv_af_py iv_af_sc iv_fs_peer iv_af_peer using "$OUT_TAB/stata/table4a_iv2sls.rtf", ///
    $ESTOPT keep(Div_MK_Lag1 Div_MK_Lag2 IV1_CPAPeerDiv IV2_ProvFirmPeerDiv Div_MK) ///
    scalars("idstat KP rk LM" "idp KP LM p-val" "widstat KP rk Wald F" "j Hansen J" "jp Hansen J p-val") ///
    sfmt(2 4 2 2 4) replace title("表4 Panel A：工具变量两阶段回归（IV-2SLS）")

* --- 3.2 外生制度冲击多期 DID（强制 5 年轮换 + 问询溢出 + 事务所受罚） ---
* 注：强制轮换样本剔除 Switch==1 及与轮换高度共线的 Tenure
global CTRL_ROT $TEXT_CTRL Size Lev ROA Loss Growth InvRec CashRatio OCF ///
                Top1 Indep Dual Big4 LnFee IC_Weakness

gen Rot_Curr0     = (!missing(EventTime_Rot) & EventTime_Rot == 0)
gen Div_x_Spill   = Div_MK * Spillover_PeerInq_Lag1

eststo clear
eststo d1: reghdfe Div_MK    Rot_Curr0         $CTRL_ROT if Switch == 0, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo d2: reghdfe Div_MK    MandatoryRot_Post $CTRL_ROT if Switch == 0, absorb(IndYear_ID)     vce(cluster Stkcd_num)
eststo d3: reghdfe AuditFail MandatoryRot_Post $CTRL_ROT if Switch == 0, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo d4: reghdfe Div_MK    Spillover_PeerInq_Lag1 $CONTROLS,           absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo d5: reghdfe AuditFail Div_MK Spillover_PeerInq_Lag1 Div_x_Spill $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo d6: reghdfe Div_MK    AuditFirm_Sanction $CONTROLS,               absorb(IndYear_ID)     vce(cluster Stkcd_num)
eststo d7: reghdfe Div_MK    AuditFirm_Sanction $CONTROLS,               absorb(Stkcd_num Year) vce(cluster Stkcd_num)

esttab d1 d2 d3 d4 d5 d6 d7 using "$OUT_TAB/stata/table4b_did.rtf", ///
    $ESTOPT keep(Rot_Curr0 MandatoryRot_Post Spillover_PeerInq_Lag1 Div_x_Spill AuditFirm_Sanction Div_MK) ///
    stats(N r2_a, fmt(0 4)) replace title("表4 Panel B：签字 CPA 法定强制轮换、问询溢出与事务所受罚 DID")

* 强制轮换事前平行趋势事件研究图 (基准期 t = -1)
gen Pre_le_m3  = (!missing(EventTime_Rot) & EventTime_Rot <= -3)
gen Pre_m2     = (!missing(EventTime_Rot) & EventTime_Rot == -2)
gen Curr_0     = (!missing(EventTime_Rot) & EventTime_Rot == 0)
gen Post_p1    = (!missing(EventTime_Rot) & EventTime_Rot == 1)
gen Post_p2    = (!missing(EventTime_Rot) & EventTime_Rot == 2)
gen Post_ge_p3 = (!missing(EventTime_Rot) & EventTime_Rot >= 3)

eststo clear
eststo es1: reghdfe Div_MK    Pre_le_m3 Pre_m2 Curr_0 Post_p1 Post_p2 Post_ge_p3 $CTRL_ROT if Switch == 0, ///
    absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo es2: reghdfe Div_MK    Pre_le_m3 Pre_m2 Curr_0 Post_p1 Post_p2 Post_ge_p3 $CTRL_ROT if Switch == 0, ///
    absorb(IndYear_ID) vce(cluster Stkcd_num)
eststo es3: reghdfe AuditFail Pre_le_m3 Pre_m2 Curr_0 Post_p1 Post_p2 Post_ge_p3 $CTRL_ROT if Switch == 0, ///
    absorb(Stkcd_num Year) vce(cluster Stkcd_num)
esttab es1 es2 es3 using "$OUT_TAB/stata/table4b_event_study.rtf", ///
    $ESTOPT keep(Pre_le_m3 Pre_m2 Curr_0 Post_p1 Post_p2 Post_ge_p3) stats(N r2_a, fmt(0 4)) replace
capture which coefplot
if _rc == 0 {
    estimates restore es1
    coefplot, keep(Pre_le_m3 Pre_m2 Curr_0 Post_p1 Post_p2 Post_ge_p3) vertical yline(0, lpattern(dash)) ///
        xtitle("强制轮换相对年份 (基准期 t=-1)") ytitle("对 Div_MK 的动态处理效应") ///
        title("签字 CPA 法定强制轮换平行趋势检验 (Firm + Year FE)")
    graph export "$OUT_FIG/stata_fig1_event_study.png", replace width(1800)
}

* --- 3.3 部分可观测双变量 Probit (Poirier, 1980) ---
eststo clear
local bp_x1 Div_MK AbTone_MDA TFIDF_Sim KAM_Num KAM_Len Size Lev ROA Loss InvRec OCF Big4 Switch LnFee i.Year
local bp_x2 Prov_Enforce_Intensity Media_Neg_Count Size Lev Loss Big4 AnalystCov InstHold i.Year
capture eststo bp_af:  biprobit (AuditFail    = `bp_x1') (AuditFail    = `bp_x2'), partial vce(cluster Stkcd_num) difficult iterate(100)
capture eststo bp_res: biprobit (Fail_Restate = `bp_x1') (Fail_Restate = `bp_x2'), partial vce(cluster Stkcd_num) difficult iterate(100)
capture eststo bp_vio: biprobit (Fail_Viol    = `bp_x1') (Fail_Viol    = `bp_x2'), partial vce(cluster Stkcd_num) difficult iterate(100)
capture esttab bp_af bp_res bp_vio using "$OUT_TAB/stata/table4c_biprobit.rtf", ///
    b(4) z(2) star(* 0.10 ** 0.05 *** 0.01) keep(Div_MK Prov_Enforce_Intensity Media_Neg_Count) replace

* --- 3.4 熵平衡（Entropy Balancing）与 1:1 倾向得分匹配（PSM） ---
preserve
    keep if !missing(Div_MK, AuditFail, Abs_DA)
    foreach c of global CONTROLS {
        drop if missing(`c')
    }
    capture which ebalance
    if _rc == 0 {
        ebalance High_Div $CONTROLS, targets(2) generate(eb_w)
        eststo clear
        eststo eb1: reghdfe Fail_Restate Div_MK $CONTROLS [pw=eb_w], absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        eststo eb2: reghdfe Fail_Viol    Div_MK $CONTROLS [pw=eb_w], absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        eststo eb3: reghdfe AuditFail    Div_MK $CONTROLS [pw=eb_w], absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        eststo eb4: reghdfe Abs_DA       Div_MK $CONTROLS [pw=eb_w], absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        esttab eb1 eb2 eb3 eb4 using "$OUT_TAB/stata/table4d_ebal.rtf", ///
            $ESTOPT keep(Div_MK $TEXT_CTRL) stats(N r2_a, fmt(0 4)) replace title("表4 Panel D(1)：熵平衡匹配回归")
    }
    capture which psmatch2
    if _rc == 0 {
        set seed 42
        gen _rand = runiform()
        sort _rand
        psmatch2 High_Div $CONTROLS, logit neighbor(1) caliper(0.05) common
        eststo clear
        eststo ps1: reghdfe Fail_Restate Div_MK $CONTROLS [pw=_weight] if _weight != ., absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        eststo ps2: reghdfe Fail_Viol    Div_MK $CONTROLS [pw=_weight] if _weight != ., absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        eststo ps3: reghdfe AuditFail    Div_MK $CONTROLS [pw=_weight] if _weight != ., absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        eststo ps4: reghdfe Abs_DA       Div_MK $CONTROLS [pw=_weight] if _weight != ., absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        esttab ps1 ps2 ps3 ps4 using "$OUT_TAB/stata/table4d_psm.rtf", ///
            $ESTOPT keep(Div_MK $TEXT_CTRL) stats(N r2_a, fmt(0 4)) replace title("表4 Panel D(2)：1:1 PSM 匹配回归")
    }
restore

*===============================================================================
* 模块 4：作用机制检验（语调粉饰、审计费用/忙季负荷/KAM深度、独立性与亏损放大）
*===============================================================================
di as txt "================ MODULE 4: Mechanisms ================"

sum ClientImp, meanonly
gen ClientImp_c     = ClientImp - r(mean)
gen Div_x_ClientImp = Div_MK * ClientImp_c
gen Div_x_Loss      = Div_MK * Loss

eststo clear
eststo m1: reghdfe Div_MK    AbTone_MDA  $CTRL_NOTONE, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo m2: reghdfe Div_MK    AbTone_MDA  $CTRL_NOTONE, absorb(IndYear_ID)     vce(cluster Stkcd_num)
eststo m3: reghdfe Div_MK    AbFee       $CTRL_NOFEE,  absorb(IndYear_ID)     vce(cluster Stkcd_num)
eststo m4: reghdfe Div_MK    Ln_CPA_Busy $CONTROLS,    absorb(IndYear_ID)     vce(cluster Stkcd_num)
eststo m5: reghdfe KAM_Len   Div_MK      $CTRL_NOLEN,  absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo m6: reghdfe KAM_Len   Div_MK      $CTRL_NOLEN,  absorb(IndYear_ID)     vce(cluster Stkcd_num)
eststo m7: reghdfe AuditFail Div_MK ClientImp Div_x_ClientImp $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo m8: reghdfe Fail_Viol Div_MK Div_x_Loss $CONTROLS,               absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo m9: reghdfe AbLag     Div_MK      $CONTROLS,    absorb(Stkcd_num Year) vce(cluster Stkcd_num)

esttab m1 m2 m3 m4 m5 m6 m7 m8 m9 using "$OUT_TAB/stata/table5_mechanisms.rtf", ///
    $ESTOPT keep(AbTone_MDA AbFee Ln_CPA_Busy Div_MK ClientImp Div_x_ClientImp Div_x_Loss) ///
    stats(N r2_a, fmt(0 4)) replace title("表5：作用机制检验")

*===============================================================================
* 模块 5：异质性分析（事务所规模、行业专长、外部监督、财务风险与 Fisher 检验）
*===============================================================================
di as txt "================ MODULE 5: Heterogeneity ================"

local het_dims Big4 Top8_Auditor Auditor_IndSpec High_Analyst High_InstHold High_Enforce Loss
* 产权性质 SOE 来自 RESSET (CACTCTRL/MSHINFO_EXT/STIBLSTKINFO, 严格年末截断 InfoPubDt<=YYYY-12-31)
capture confirm variable SOE
if _rc == 0 {
    local het_dims Big4 Top8_Auditor SOE Auditor_IndSpec High_Analyst High_InstHold High_Enforce Loss
}

foreach yv in AuditFail Fail_Viol {
    foreach g of local het_dims {
        di as txt "--- Heterogeneity Dimension: `g' (`yv') ---"
        local ctrl_g : list global(CONTROLS) - g
        eststo clear
        eststo h0: reghdfe `yv' Div_MK `ctrl_g' if `g' == 0, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        eststo h1: reghdfe `yv' Div_MK `ctrl_g' if `g' == 1, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        gen _Div_x_`g' = Div_MK * `g'
        eststo hint: reghdfe `yv' Div_MK `g' _Div_x_`g' `ctrl_g', absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        esttab h0 h1 hint using "$OUT_TAB/stata/table6_het_`yv'_`g'.rtf", ///
            $ESTOPT keep(Div_MK `g' _Div_x_`g') stats(N r2_a, fmt(0 4)) replace
        drop _Div_x_`g'
        capture which bdiff
        if _rc == 0 {
            bdiff if !missing(`g'), group(`g') model(reghdfe `yv' Div_MK `ctrl_g', absorb(Stkcd_num Year)) reps(300) seed(42) detail
        }
    }
}

*===============================================================================
* 模块 6：稳健性检验（非标全样本、替换测度口径、排除特殊年份、高维 FE、v1.0 对照）
*===============================================================================
di as txt "================ MODULE 6: Robustness Checks ================"

eststo clear
preserve
    use `allop_sample', clear
    xtset Stkcd_num Year
    eststo r1: reghdfe AuditFail_AllOp Div_MK opinion_code $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
    eststo r2: reghdfe Fail_Viol_AllOp Div_MK opinion_code $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
restore

eststo r3:  reghdfe AuditFail RawDiv         $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo r4:  reghdfe AuditFail Div_MK_Fwd     $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo r5:  reghdfe AuditFail Div_MK_Bwd     $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo r6:  reghdfe AuditFail Div_MK_lagpeer $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo r7:  reghdfe AuditFail Div_MK         $CONTROLS if Year != 2020, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo r8:  reghdfe AuditFail Div_MK         $CONTROLS if Year <= 2023, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo r9:  reghdfe AuditFail Div_MK         $CONTROLS, absorb(Stkcd_num IndYear_ID) vce(cluster Stkcd_num)
eststo r10: reghdfe Fail_Viol Div_MK         $CONTROLS, absorb(Stkcd_num IndYear_ID) vce(cluster Stkcd_num)
eststo r11: reghdfe Restate_ProfitDown_Mag Div_MK $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo r12: reghdfe Fail_Viol Div_MK_v1 Rho_Self_Mean $CONTROLS, absorb(IndYear_ID) vce(cluster Stkcd_num)

esttab r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 r12 using "$OUT_TAB/stata/table7_robustness.rtf", ///
    $ESTOPT keep(Div_MK RawDiv Div_MK_Fwd Div_MK_Bwd Div_MK_lagpeer Div_MK_v1 Rho_Self_Mean opinion_code) ///
    stats(N r2_a, fmt(0 4)) replace title("表7：稳健性检验汇总")

log close
di as txt "================ ALL 6 C1-1 MODULES FINISHED SUCCESSFULLY ================"
