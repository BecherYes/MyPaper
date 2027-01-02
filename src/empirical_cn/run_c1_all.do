*===============================================================================
* 中文篇 Track C1（v3.0 路线 B）：《年报风险叙述、关键审计事项与财报违规记录》
* Stata 独立可运行全流程主实证脚本（兼容 Stata 16/17/18，与 Python v3.0 严格 100% 同步）
* 满足《审计与经济研究》2027 年第 1 期起实证附件审核要求（原始口径透明、全日志可复核）
*
* 依赖外部命令（首次运行可取消注释安装）：
*   ssc install reghdfe, replace
*   ssc install ftools, replace
*   ssc install ivreg2, replace
*   ssc install ranktest, replace
*   ssc install ivreghdfe, replace
*   ssc install estout, replace
*   ssc install ebalance, replace
*   ssc install psmatch2, replace
*
* v3.0 核心修正（消除全部 4 处 Python-Stata 复现分歧）：
*   1) 删除旧版第 58 行全局 `keep if !missing(Div_MK)`，严格与 Sample_AllOp 对齐；
*   2) 表 1A 补全 SOE、Inq_Curr_QCount、窄口径年报违规、同项目审计追责与三档互斥事务所；
*   3) 附表 A1 同时输出无放回 1:1 PSM (`noreplacement`) 与唯一行频数加权 PSM (`[pw=_weight]`)，
*      与 Python 严格一致，彻底杜绝重复行膨胀；
*   4) 表 6B/6C 废除无公司聚类的 `bdiff`，改用与 Python 完全等价的合并单交互 + 全交互堆叠
*      公司聚类模型（`reghdfe ... absorb(Stkcd_g Year_g) vce(cluster Stkcd_num)`）；
*   5) 按审稿诊断撤出强制轮换 DID（2014 左截断+跨制）与 Poirier Biprobit（暴露方程无识别）。
*===============================================================================

clear all
set more off
set matsize 11000
cap log close

global OUT_TAB "results/tables_cn"
global OUT_APP "results/tables_cn/appendix"
cap mkdir "$OUT_TAB"
cap mkdir "$OUT_APP"
cap mkdir "$OUT_TAB/stata"

log using "$OUT_TAB/stata/run_c1_all_v3.log", replace text

* --- 1. 加载数据与样本筛选（严禁全局过滤 Div_MK 缺失值！） ---
use "$OUT_TAB/c1_analysis_panel.dta", clear

keep if Year >= 2017 & Year <= 2024
keep if CSRC_Major != "J"
keep if IsST == 0
keep if KAM_Num >= 1 & !missing(RawDiv)

capture confirm variable Ind_ID
if _rc != 0 encode CSRC_Ind, gen(Ind_ID)
capture confirm variable IndYear_ID
if _rc != 0 egen IndYear_ID = group(CSRC_Ind Year)
capture confirm variable ProvYear_ID
if _rc != 0 egen ProvYear_ID = group(Province Year)
capture confirm variable Major_ID
if _rc != 0 egen Major_ID = group(CSRC_Major)
capture confirm variable AuditFirm_ID
if _rc != 0 encode AuditFirmNorm, gen(AuditFirm_ID)

* 衍生分组变量（严格保留缺失值 NaN，绝不静默填 0！）
bysort CSRC_Ind Year: egen Div_MK_med = median(Div_MK)
gen High_Div = (Div_MK > Div_MK_med) if !missing(Div_MK) & !missing(Div_MK_med)

bysort Year: egen Analyst_med = median(AnalystCov)
gen High_Analyst = (AnalystCov > Analyst_med) if !missing(AnalystCov) & !missing(Analyst_med)

bysort Year: egen Inst_med = median(InstHold)
gen High_InstHold = (InstHold > Inst_med) if !missing(InstHold) & !missing(Inst_med)

* 控制变量全局宏
global TEXT_CTRL   AbTone_MDA TFIDF_Sim KAM_Num KAM_Len
global FINGOV_CTRL Size Lev ROA Loss Growth InvRec CashRatio OCF ///
                   Top1 Indep Dual Big4 Tenure Switch LnFee IC_Weakness
global CONTROLS    $TEXT_CTRL $FINGOV_CTRL
global CRISIS_CTRL inq_lag1_flag inq_lag12_flag AuditLag NewLoss ROA_Drop_Large Goodwill_Jump Ln_MDA_SegCnt
global PEER_CTRL   Peer_Size Peer_Lev Peer_Loss

* 保存全意见样本快照供附表 A3 使用
tempfile allop_sample
save `allop_sample', replace

* 主文样本：标准无保留意见（CleanOpinion == 1）
keep if CleanOpinion == 1
xtset Stkcd_num Year

global ESTOPT "b(4) t(2) star(* 0.10 ** 0.05 *** 0.01) compress nogap noomitted nobaselevels"

*===============================================================================
* 表 1：描述性统计与单变量检验（精确并列校正 MWU + 公司聚类均值差）
*===============================================================================
di as txt "================ TABLE 1: Descriptive & Univariate ================"

estpost tabstat Div_MK RawDiv Div_MK_Fwd Div_MK_Bwd Div_MK_PureDir Rho_Peer_Only ///
    AuditFail Fail_Viol Fail_Restate FV_SubstFS_Post V_Narrow_AnnualFS Aud_SameEng_Verified Abs_DA ///
    Inq_Curr_Flag Inq_Curr_QCount AbTone_MDA TFIDF_Sim KAM_Num KAM_Len Ln_MDA_SegCnt ///
    AbFee Ln_CPA_Busy AuditLag $FINGOV_CTRL DomTop8_Only Small_Auditor SOE InstHold AnalystCov, ///
    statistics(count mean sd p25 p50 p75) columns(statistics)
esttab using "$OUT_TAB/stata/table1a_descriptive_stats.rtf", ///
    cells("count(fmt(0)) mean(fmt(4)) sd(fmt(4)) p25(fmt(4)) p50(fmt(4)) p75(fmt(4))") ///
    nonumber nomtitle replace title("表1 Panel A：主要变量描述性统计（v3.0 路线 B）")

foreach v in AuditFail Fail_Viol Fail_Restate FV_SubstFS_Post Aud_SameEng_Verified Abs_DA ///
             Inq_Curr_Flag AbTone_MDA Rho_Peer_Only TFIDF_Sim KAM_Len AbFee Ln_CPA_Busy {
    di as txt "--- Univariate test: `v' by High_Div ---"
    quietly reg `v' High_Div if !missing(High_Div), vce(cluster Stkcd_num)
    di as res "  Clustered diff=" %7.4f _b[High_Div] " t=" %6.2f (_b[High_Div]/_se[High_Div])
    ttest `v' if !missing(High_Div), by(High_Div) unequal
    ranksum `v' if !missing(High_Div), by(High_Div)
}

*===============================================================================
* 表 2：四位小数相关性矩阵
*===============================================================================
di as txt "================ TABLE 2: Correlations (4 decimals) ================"
pwcorr Div_MK Div_MK_Fwd Div_MK_Bwd Div_MK_PureDir Div_MK_JointV2 ///
       Rho_Peer_Only TFIDF_Sim KAM_Len AbTone_MDA ///
       AuditFail Fail_Viol FV_SubstFS_Post Aud_SameEng_Verified Inq_Curr_Flag, sig

*===============================================================================
* 表 3：同样本基准、互斥拆分、窄口径年报违规、同项目追责与非线性核对
*===============================================================================
di as txt "================ TABLE 3: Baseline, Narrow DV & Nonlinear ================"

* 锁定完全相同样本键（与 Python table3a 对齐）
gen byte _t3_samp = !missing(Div_MK, Div_MK_PureDir, AuditFail, Fail_Viol, Fail_Restate)
foreach c of global CONTROLS {
    replace _t3_samp = 0 if missing(`c')
}

eststo clear
eststo t3a1: reghdfe AuditFail               Div_MK $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo t3a2: reghdfe Fail_Viol               Div_MK $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo t3a3: reghdfe Fail_Restate            Div_MK $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo t3a4: reghdfe Viol_Only               Div_MK $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo t3a5: reghdfe Both_VR                 Div_MK $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo t3a6: reghdfe FV_SubstFS_Post         Div_MK $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo t3a7: reghdfe V_Narrow_AnnualFS       Div_MK $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo t3a8: reghdfe V_Purely_NonAnnual_Only Div_MK $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo t3a9: reghdfe Aud_SameEng_Verified    Div_MK $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)

esttab t3a1 t3a2 t3a3 t3a4 t3a5 t3a6 t3a7 t3a8 t3a9 using "$OUT_TAB/stata/table3a_baseline_and_narrow.rtf", ///
    $ESTOPT keep(Div_MK $TEXT_CTRL Big4 Loss IC_Weakness) stats(N r2_a, fmt(0 4)) replace

* Panel B: Firm+Ind×Yr, Two-way cluster (Firm × AuditFirm), Ind+Yr LPM vs Logit AME, Conditional FE Logit
eststo clear
eststo t3b1: reghdfe AuditFail Div_MK $CONTROLS if _t3_samp, absorb(Stkcd_num IndYear_ID) vce(cluster Stkcd_num)
eststo t3b2: reghdfe Fail_Viol Div_MK $CONTROLS if _t3_samp, absorb(Stkcd_num IndYear_ID) vce(cluster Stkcd_num)
eststo t3b3: reghdfe AuditFail Div_MK $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num AuditFirm_ID)
eststo t3b4: reghdfe Fail_Viol Div_MK $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num AuditFirm_ID)
eststo t3b5: reghdfe AuditFail Div_MK $CONTROLS if _t3_samp, absorb(Major_ID Year) vce(cluster Stkcd_num)
eststo t3b6: logit   AuditFail Div_MK $CONTROLS i.Major_ID i.Year if _t3_samp, vce(cluster Stkcd_num)
margins, dydx(Div_MK) post
eststo t3b6_ame
eststo t3b7: clogit  AuditFail Div_MK $CONTROLS i.Year if _t3_samp, group(Stkcd_num) vce(cluster Stkcd_num)
eststo t3b8: clogit  Fail_Viol Div_MK $CONTROLS i.Year if _t3_samp, group(Stkcd_num) vce(cluster Stkcd_num)

esttab t3b1 t3b2 t3b3 t3b4 t3b5 t3b6_ame t3b7 t3b8 using "$OUT_TAB/stata/table3b_nonlinear_and_twoway.rtf", ///
    $ESTOPT keep(Div_MK) stats(N, fmt(0)) replace

*===============================================================================
* 表 4：测度几何消融（分模态中心化、前后向、纯方向去共性与同尺度增量 Δ）
*===============================================================================
di as txt "================ TABLE 4: Geometry & Raw-Scale Increment ================"
gen Delta_PDir_Raw = RawDiv_PDir - RawDiv

eststo clear
eststo g1: reghdfe AuditFail Div_MK $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo g2: reghdfe AuditFail Div_MK_Fwd $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo g3: reghdfe AuditFail Div_MK_Bwd $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo g4: reghdfe AuditFail Div_MK_Fwd Div_MK_Bwd $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo g5: reghdfe AuditFail Div_MK_PureDir $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo g6: reghdfe AuditFail Div_MK_PureDir Rho_Peer_Only Rho_Peer_Max ResidNorm_Mean Ln_MDA_SegCnt $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo g7: reghdfe AuditFail Div_MK_Deboiled $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo g8: reghdfe AuditFail RawDiv Delta_PDir_Raw $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo g9: reghdfe AuditFail Div_MK_JointV2 $CONTROLS if _t3_samp, absorb(Stkcd_num Year) vce(cluster Stkcd_num)

esttab g1 g2 g3 g4 g5 g6 g7 g8 g9 using "$OUT_TAB/stata/table4_geometry_and_directions.rtf", ///
    $ESTOPT keep(Div_MK Div_MK_Fwd Div_MK_Bwd Div_MK_PureDir Div_MK_Deboiled RawDiv Delta_PDir_Raw Div_MK_JointV2) ///
    stats(N r2_a, fmt(0 4)) replace

*===============================================================================
* 表 5：交易所问询时序、可见危机控制与严格 PIT 固定随访检验
*===============================================================================
di as txt "================ TABLE 5: Inquiries, Crisis & Strict PIT ================"
gen NoInq_And_Viol = (Inq_Curr_Flag == 0 & Fail_Viol == 1)
gen Inq_And_Viol   = (Inq_Curr_Flag == 1 & Fail_Viol == 1)

eststo clear
eststo q1: reghdfe Inq_Curr_Flag  Div_MK $CONTROLS,              absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo q2: reghdfe Inq_Curr_Flag  Div_MK $CONTROLS $CRISIS_CTRL, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo q3: reghdfe NoInq_And_Viol Div_MK $CONTROLS $CRISIS_CTRL, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo q4: reghdfe Inq_And_Viol   Div_MK $CONTROLS $CRISIS_CTRL, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo q5: reghdfe AuditFail      Div_MK $CONTROLS $CRISIS_CTRL if Inq_Curr_Flag == 0, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo q6: reghdfe Fail_Viol      Div_MK $CONTROLS $CRISIS_CTRL if Inq_Curr_Flag == 0, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
capture eststo q7: reghdfe Y_AnyViol_24m Div_MK_PIT $CONTROLS,   absorb(Stkcd_num Year) vce(cluster Stkcd_num)
capture eststo q8: reghdfe Y_Narrow_24m  Div_MK_PIT $CONTROLS,   absorb(Stkcd_num Year) vce(cluster Stkcd_num)

esttab q1 q2 q3 q4 q5 q6 q7 q8 using "$OUT_TAB/stata/table5_inquiry_crisis_and_pit.rtf", ///
    $ESTOPT keep(Div_MK Div_MK_PIT inq_lag1_flag AuditLag NewLoss AbTone_MDA) stats(N r2_a, fmt(0 4)) replace

*===============================================================================
* 表 6：相关因素与条件差异（Panel A）+ 全交互堆叠公司聚类治理异质性（Panel B）
*===============================================================================
di as txt "================ TABLE 6: Correlates & Stacked Heterogeneity ================"
global CTRL_NOTONE TFIDF_Sim KAM_Num KAM_Len $FINGOV_CTRL
global CTRL_NOFEE  $TEXT_CTRL Size Lev ROA Loss Growth InvRec CashRatio OCF Top1 Indep Dual Big4 Tenure Switch IC_Weakness
global CTRL_NOLEN  AbTone_MDA TFIDF_Sim KAM_Num $FINGOV_CTRL

sum ClientImp, meanonly
gen ClientImp_c     = ClientImp - r(mean)
gen Div_x_ClientImp = Div_MK * ClientImp_c
gen Div_x_Loss      = Div_MK * Loss

eststo clear
eststo m1: reghdfe Div_MK    AbTone_MDA          $CTRL_NOTONE, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo m2: reghdfe Div_MK    AbFee               $CTRL_NOFEE,  absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo m3: reghdfe Div_MK    AbFee               $CTRL_NOFEE,  absorb(IndYear_ID)     vce(cluster Stkcd_num)
eststo m4: reghdfe Div_MK    AbFee_Pos AbFee_Neg $CTRL_NOFEE,  absorb(IndYear_ID)     vce(cluster Stkcd_num)
eststo m5: reghdfe Div_MK    Ln_CPA_Busy         $CONTROLS,    absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo m6: reghdfe Div_MK    Ln_CPA_Busy         $CONTROLS,    absorb(IndYear_ID)     vce(cluster Stkcd_num)
eststo m7: reghdfe KAM_Len   Div_MK              $CTRL_NOLEN,  absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo m8: reghdfe AuditFail Div_MK ClientImp_c Div_x_ClientImp $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
eststo m9: reghdfe Fail_Viol Div_MK Div_x_Loss   $CONTROLS,    absorb(Stkcd_num Year) vce(cluster Stkcd_num)

esttab m1 m2 m3 m4 m5 m6 m7 m8 m9 using "$OUT_TAB/stata/table6a_correlates_and_conditions.rtf", ///
    $ESTOPT keep(AbTone_MDA AbFee AbFee_Pos AbFee_Neg Ln_CPA_Busy Div_MK ClientImp_c Div_x_ClientImp Loss Div_x_Loss) ///
    stats(N r2_a, fmt(0 4)) replace

* Panel B: 合并单交互 + 全交互堆叠公司聚类模型（完全替代无聚类 bdiff！）
foreach yv in AuditFail Fail_Viol {
    foreach g in Big4 High_Analyst SOE Auditor_IndSpec High_InstHold Loss {
        di as txt "--- Stacked Fully-Interacted Test: `yv' by `g' ---"
        local ctrl_g : list global(CONTROLS) - g
        preserve
            keep if !missing(`g', `yv', Div_MK)
            foreach c of local ctrl_g {
                drop if missing(`c')
            }
            * 1) 合并单交互模型
            reghdfe `yv' c.Div_MK##i.`g' `ctrl_g', absorb(Stkcd_num Year) vce(cluster Stkcd_num)
            * 2) 全交互堆叠模型（保留同一公司跨组聚类标准误，精确复现 b1 - b0！）
            egen _stk_g = group(Stkcd_num `g')
            egen _yr_g  = group(Year `g')
            local int_ctrls ""
            foreach c of local ctrl_g {
                local int_ctrls "`int_ctrls' c.`c'##i.`g'"
            }
            reghdfe `yv' c.Div_MK##i.`g' `int_ctrls', absorb(_stk_g _yr_g) vce(cluster Stkcd_num)
        restore
    }
    * 三档互斥事务所两两比较：Big4 vs Small_Auditor (DomTop8_Only==0) & DomTop8_Only vs Small_Auditor (Big4==0)
    foreach pair in "Big4_vs_Small" "Dom8_vs_Small" {
        preserve
            if "`pair'" == "Big4_vs_Small" {
                keep if DomTop8_Only == 0
                local g "Big4"
            }
            else {
                keep if Big4 == 0
                local g "DomTop8_Only"
            }
            local ctrl_g : list global(CONTROLS) - g
            local b4 "Big4"
            local ctrl_g : list ctrl_g - b4
            keep if !missing(`g', `yv', Div_MK)
            foreach c of local ctrl_g {
                drop if missing(`c')
            }
            egen _stk_g = group(Stkcd_num `g')
            egen _yr_g  = group(Year `g')
            local int_ctrls ""
            foreach c of local ctrl_g {
                local int_ctrls "`int_ctrls' c.`c'##i.`g'"
            }
            di as txt "--- 3-Tier Mutually Exclusive Stacked Test: `yv' (`pair') ---"
            reghdfe `yv' c.Div_MK##i.`g' `int_ctrls', absorb(_stk_g _yr_g) vce(cluster Stkcd_num)
        restore
    }
}

*===============================================================================
* 网络附录 A1–A3：可观测量平衡、冲突工具变量敏感性与稳健性检验
*===============================================================================
di as txt "================ APPENDIX A1: EBal + Fixed Unique-Row PSM ================"
preserve
    keep if !missing(High_Div, Div_MK, AuditFail, Fail_Viol)
    foreach c of global CONTROLS {
        drop if missing(`c')
    }
    capture which ebalance
    if _rc == 0 {
        ebalance High_Div $CONTROLS, targets(2) generate(eb_w)
        reghdfe AuditFail Div_MK $CONTROLS [pw=eb_w], absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        reghdfe Fail_Viol Div_MK $CONTROLS [pw=eb_w], absorb(Stkcd_num Year) vce(cluster Stkcd_num)
    }
    capture which psmatch2
    if _rc == 0 {
        set seed 42
        gen _rand = runiform()
        sort _rand
        * (a) 无放回 1:1 匹配（零重复行）
        psmatch2 High_Div $CONTROLS, logit neighbor(1) caliper(0.05) common noreplacement
        reghdfe AuditFail Div_MK $CONTROLS if _weight == 1, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        reghdfe Fail_Viol Div_MK $CONTROLS if _weight == 1, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        * (b) 有放回唯一控制行频数加权（严禁复制行！）
        psmatch2 High_Div $CONTROLS, logit neighbor(1) caliper(0.05) common
        reghdfe AuditFail Div_MK $CONTROLS [pw=_weight] if _weight != ., absorb(Stkcd_num Year) vce(cluster Stkcd_num)
        reghdfe Fail_Viol Div_MK $CONTROLS [pw=_weight] if _weight != ., absorb(Stkcd_num Year) vce(cluster Stkcd_num)
    }
restore

di as txt "================ APPENDIX A2: Conflicting IV Sensitivity ================"
ivreghdfe AuditFail $CONTROLS (Div_MK = Div_MK_Lag1 Div_MK_Lag2), absorb(IndYear_ID) cluster(Stkcd_num) first
ivreghdfe AuditFail AuditFail_Lag1 $CONTROLS (Div_MK = Div_MK_Lag1 Div_MK_Lag2), absorb(IndYear_ID) cluster(Stkcd_num) first
ivreghdfe AuditFail $CONTROLS $PEER_CTRL (Div_MK = IV1_CPAPeerDiv IV2_ProvFirmPeerDiv), absorb(Stkcd_num Year) cluster(Stkcd_num) first
ivreghdfe AuditFail $CONTROLS $PEER_CTRL (Div_MK = IV1_CPAPeerDiv IV2_ProvFirmPeerDiv), absorb(IndYear_ID) cluster(Stkcd_num) first
local ctrl_nob4 : list global(CONTROLS) - Big4
ivreghdfe AuditFail `ctrl_nob4' $PEER_CTRL (Div_MK = IV1_CPAPeerDiv IV2_ProvFirmPeerDiv) if Big4 == 0, absorb(IndYear_ID) cluster(Stkcd_num) first

di as txt "================ APPENDIX A3: Robustness Checks ================"
preserve
    use `allop_sample', clear
    xtset Stkcd_num Year
    reghdfe AuditFail_AllOp Div_MK i.opinion_code $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
    reghdfe Fail_Viol_AllOp Div_MK i.opinion_code $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
restore
reghdfe AuditFail Div_MK $CONTROLS if Year != 2020, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
reghdfe AuditFail Div_MK $CONTROLS if Year <= 2023, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
reghdfe AuditFail Div_MK $CONTROLS, absorb(Stkcd_num ProvYear_ID) vce(cluster Stkcd_num)
reghdfe AuditFail Div_MK_lagpeer $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)
reghdfe Abs_DA    Div_MK $CONTROLS, absorb(Stkcd_num Year) vce(cluster Stkcd_num)

di as txt "================ ALL v3.0 STATA CHECKS COMPLETE ================"
log close
