# MyPaper 总指挥统筹台账（COMMAND_CENTER.md）

> **最后更新**：2027-01-02（北京时间）  
> **总指挥定位**：统筹 `MyPaper` 主仓及全部 5 个 Git Worktree 的过去与未来对话、阶段进度、Git 归口合并、质量把关与专席派单。  
> **总指挥巡检方式**：每次复盘时通过本地 `ConversationService/ListConversations` 自动扫描全工作区新增对话并读取关键 `transcript.jsonl`，结合各 Worktree `git status / git log` 更新本台账。

---

## 一、“1 主控 + 5 专席” Worktree 拓扑与严格目录边界

| 专席名称 | 目录路径 | Git 分支 | Antigravity `projectId` | 允许修改范围（严格禁止跨树修改） | 当前状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **总指挥（主控台）** | `/Users/becher/Documents/Antigravity/MyPaper` | `main` | `cd75b7bf` | `AGENTS.md`、`docs/COMMAND_CENTER.md`、各分支集成合并、全仓备份推送 | 干净（同步完毕） |
| **数据专席** | `.worktrees/wt-data` | `feat/data-pipeline` | `1331845b` | `src/data_pipeline/`、`notebooks/colab/01_*`、`tests/test_data_pipeline.py` | **100% 冻结**（v1.0 已合入 `main`） |
| **文献专席** | `.worktrees/wt-lit` | `feat/lit-review` | `c8dddf45` | `paper/references.bib`、`docs/research/`、`paper/sections/01–02`（解冻前先合 `main`） | **95%**（已合入 `main`） |
| **英文建模专席** | `.worktrees/wt-model` | `exp/model-core` | `dea06e59` | `src/models/`、`src/evaluation/`、`src/explainability/`、`notebooks/colab/02–03*`、`tests/test_models.py` | **v5 审稿防御补丁已推送 → 待 Colab 实跑** |
| **英文手稿专席** | `.worktrees/wt-paper` | `docs/manuscript` | `e39658df` | **仅限英文篇**：`paper/`、`results/tables/`、`results/figures/` | **已净化归位**（待 `paper_v5` 回来后重写 `01–06`） |
| **中文论文专席** | `.worktrees/wt-cn-paper` | `feat/cn-core-paper` | *(新开会话绑定)* | **仅限中文篇**：`src/empirical_cn/`、`paper_cn/`、`results/tables_cn/`、`results/figures_cn/` | **v3.0 实证 100% 已提交，待正文回流定稿** |

> **共享数据区**：`_shared_data/`（通过各 Worktree 的 `data` 软链接挂载，`raw/` 严格只读；根目录临时下载物 `paper_v3/`、`paper_v4/`、zip 与副本 `.ipynb` 已统一归档至 `_shared_data/archive_downloads/`）。

---

## 二、已拍板的核心战略与节奏（2027-01-02 总指挥对齐）

1. **双轨推进节奏**：已完成全仓 Git 止血归位与物理隔离；本周采用 **双线推进**——主攻 **中文 C1-1 正文回流定稿并抢先首投《审计与经济研究》**，同时 **Colab 异步挂跑英文 E1 `DeBoil-EDL v5` 验证**。
2. **Worktree 防污染铁律**：中文篇彻底迁入独立 `wt-cn-paper`（`feat/cn-core-paper`）；英文手稿留在 `wt-paper`（`docs/manuscript`）；英文建模严格留在 `wt-model`（`exp/model-core`），杜绝跨树改代码。
3. **总指挥运转模式**：全权统筹台账制（持续维护本文件 + 固化 `AGENTS.md` + 每次盘点自动拉取全 Worktree 对话进展 + 把关 Git 合并与专席派单）。
4. **英文 E1 v5 策略**：先在 `wt-model` 打 5 分钟快补丁（跳过 `wo_eb_shrinkage`/`wo_mean_centering` 2 组空跑消融省 GPU + 新增 `wo_adaptive_gate` 静态 `α=0.5` 融合对照 + 打印 `alpha_ev` 与两路 logit 尺度诊断）推送 GitHub，再一次跑完 Colab 出过审版 `paper_v5`。
5. **中文 C1-1 投稿策略**：抢先首投《审计与经济研究》（凭“伪配对 0/25 + 多维客观效度 + 4 案例逐句手算”送审，300 份人工双盲评分留作外审返修弹药）；用户将改写后的正文放回 `wt-cn-paper/paper_cn/` 后，由总指挥派单做数值一致性终核、3 处原件与 2 篇 2026 竞争文献核查、导出匿名 Word 并打包 2027 实证复核附件。

---

## 三、双轨实时任务看板（Next Actions）

### 轨道 A：中文核心篇 C1-1（《年报风险叙述、关键审计事项与财报违规记录》· 首投《审计与经济研究》）

- [x] **Phase 0–3 路线 B 实证重构与单测验收**（分模态中心化 `Div_MK`、`AuditFail +0.0076***`、`Fail_Viol +0.0070***`、伪配对 `0/25`、6 正文表 + 2 图 + 3 附表、Python–Stata 零分歧、4 案例档案、25/300 双盲包、修订蓝图事实卡、多期刊 `export_docx.py`）
- [x] **物理隔离至 `wt-cn-paper` 并清除 60 个废止旧表 + 4 张旧图**（提交 `fa27c59` 并合入 `main`）
- [ ] **[P0 · 当前推进] 正文改写与瘦身回流**（用户通过外部 AI + 独立审改，依据 `wt-cn-paper/paper_cn/revision_blueprint_and_fact_cards.md` 将正文压缩至 1.2–1.5 万字，落盘回 `wt-cn-paper/paper_cn/C1_1_manuscript_full.md` 及 `sections/`）
- [ ] **[P1] 投稿前终极质检与原件核查**（在 `wt-cn-paper` 执行）：
  1. 逐表交叉核验正文/摘要/表注与 `results/tables_cn/table1–6` 及 `appendix/app_a1–a3` 数值 100% 一致，清除所有已撤回旧说法（DID / Biprobit / 审计失职归责）；
  2. 终核 3 处 PDF 原件（`[3]` 陈运森等 2019 页码、`[44]` Zeng et al. 2021 起页、`沪〔2020〕10号` 落款日期）+ 核对 2 篇 2026 竞争文献全文（吴子南等 2026《审计研究》第 6 期、王海林等 2026《会计研究》第 3 期）；
  3. 去 AI 腔复核 + 检查 7 条旧文献勘误与 12 篇必补文献编号。
- [ ] **[P1] 导出匿名 Word 与 2027 实证附件复核包**：运行 `export_docx.py --journal audit_econ`，打包纯净 v3.0 表/图、`c1_analysis_panel.dta`、`run_c1_all.do`、`src/empirical_cn/*.py`、`replication_audit_manifest.json` 与商业数据库版权豁免说明。
- [ ] **[外审返修储备]** 25 份校准 + 300 份双盲评分包（`c1_blind_*_rater1/2.xlsx`）与 `04_score_blind_validity.py` 已就绪待命。

### 轨道 B：英文 SCI/SSCI 篇 E1（`DeBoil-EDL` · 首投 *ESWA*）

- [x] **4 个公平强基线补齐与 `v3/v4` 根因诊断**（明确 `Concat-MLP + Val Platt` 为最强基线 `PR-AUC 0.2303`；挖出 `26.35×` 冲突不确定性动态范围核心武器；完成解耦双路径 `v5` 初版 `bdcdbc3`）
- [x] **[P0 · 已完成] `wt-model` v5 审稿防御快补丁**（已推 `origin/exp/model-core`）：
  1. 在 `deboil_edl.py` / `train_e1.py` / `export_paper_tables.py` 新增 `wo_adaptive_gate`（静态 `α=0.5` 融合对照）并输出 Val/Test 上 `alpha_ev` 分布及两路 raw-logit 尺度/PR-AUC 诊断；
  2. 在 `02_e1_deboil_edl_train.ipynb` Cell 10 跳过 `wo_eb_shrinkage` / `wo_mean_centering` 2 组空跑消融（省 GPU），替换为 `wo_adaptive_gate`；
  3. 更新 `plot_figures.py` Group Shapley 文本聚类标签（适配 v5 双路径）并补齐 15 项本地单测验证。
- [ ] **[P0 · 异步 Colab 实跑]** 运行 Colab Notebook `02`（Cell 1–4 `pytest` 全绿 → Cell 10 输出 `tables_v5`/`checkpoints_v5`）与 Notebook `03`（`MODEL_VERSION='v5'` 输出 `paper_v5`），将 `paper_v5` 同步回仓库供总指挥诊断。
- [ ] **[P1 · 跨轨道排雷 & 真实数据层消融]**（视 `paper_v5` 成绩推进）：
  1. 落实 `docs/track_e1_linkage_memo.md`：修正 `paper/sections/03_methodology.tex:20` 将 992 条零 KAM 误述为 CSA 1504 法定无法表示意见的事实硬伤（实为 109 法定豁免 + 988 `FIN_Audit` 库缺失 + 4 清洁无 KAM）；
  2. 视审稿防御需要，基于 `_shared_data/embeddings/raw_*.npy` 补做真正的无 EB 收缩 / 未中心化离线对照包及窄口径年报违规敏感性测试。
- [ ] **[P2 · `wt-paper` 全稿重写与 Overleaf 定稿]**：合并 `exp/model-core` 终版表图 → 重写 `paper/sections/01–06`（消除 `01–02` 美股实证冲突 + 升级 9 模型与 v5 叙事）→ 新增独立 `title_page.tex` → 重绘 `fig1` → 英文 Referee #2 自审回改 → 上传 Overleaf 编译并回传 PDF + 日志做逐页视觉审查 → 导出最终投稿 ZIP。

---

## 四、全工作区历史对话总索引（已核验）

| 日期（UTC+8） | 所属 Worktree | 对话标题 | Conversation ID | 核心里程碑 / 交付结论 |
| :--- | :--- | :--- | :--- | :--- |
| 2027-01-02 | `main` | AI Workspaces Progress Coordinator | `d8b3dfb2-168a-45d8-bb70-c9350e9d8f06` | 本总指挥会话：全景巡检、拆 `wt-cn-paper`、清理 60 旧表与 10 越界文件、建台账、打 v5 补丁 |
| 2027-01-01 ~ 01-02 | `wt-paper` *(原)* | Paper Revision Plan Based On Review | `dcb678cd-d1c1-45f5-b2c9-f2daa1ff0b84` | C1-1 路线 B Phase 0–3 全部实证重构与验收完结，输出外部 AI 改稿提示词 |
| 2026-12-30 ~ 01-01 | `wt-paper` *(误开)* | Implement E1 Fair Baselines | `b16ed780-428e-405b-8a12-5054d72e288d` | 补 4 个公平基线、诊断 `v3/v4` 输给 `Concat-MLP` 根因、开发并推送 `DeBoil-EDL v5` (`bdcdbc3`) |
| 2026-12-30 | `wt-paper` | DeBoil-EDL Paper Writing Prompts | `2324cc26-de74-48a6-83f9-a2eca0004fe4` | 拍板首投 *ESWA* + 路线 B（只补 4 基线不爬美股）+ Overleaf 目检 + 英文自审；提交 `3d96e48` |
| 2026-12-30 | `wt-paper` | DeBoil-EDL Paper Writing And Compilation | `d8742f5f-4ec6-45b6-9934-5f183d752c43` | 完成 E1 Sections 3–6、Figure 1、QA 脚本与初版 Overleaf ZIP（基于旧 5 模型） |
| 2026-12-30 | `wt-paper` | 中文篇 C1-1 实证分析 | `b09fd5a2-0435-4c27-a4dd-3fc4c4023f63` | 完成初版 C1-1 实证脚本与回归表（已由 v3.0 迭代升级） |
| 2026-12-30 | `wt-lit` | DeBoil-EDL Literature Review And Introduction | `8416da37-84a6-4995-b8cd-676f8406c815` | 完成 52 条核验 BibTeX 与 E1 第 1–2 章（`7151f4c`） |
| 2026-12-30 | `wt-paper` | Chinese Paper Peer Review And Word Export | `da68938c-f8a8-419f-b79e-0b90415b466d` | 初版 Referee #2 自审与 Word 导出（合入 `main @ 072d5ae`） |
| 2026-12-30 | `wt-paper` | 撰写中文论文初稿 C1-1 | `d35f0efd-d454-4ce6-8b0a-b210de839dc5` | 撰写初版 C1-1 完整稿与分节稿 |
| 2026-12-19 ~ 12-30 | `wt-data` | CSMAR 与 CNRDS 数据下载 | `7357226e-a433-4684-888b-3eb1080c7612` | 导出 CSMAR/CNRDS/RESSET 全套原始库，重构 `resset_soe_panel_2017_2024.parquet`（94.85%） |
| 2026-12-29 | `wt-model` | DeBoil-EDL V3 Final Experiment Wrap-up | `251bee7f-584c-4c93-8f07-f9c4fb563602` | 完成 `v3` 5-seed 主实验、10 消融与初版图表 |
| 2026-12-29 | `wt-model` | DeBoil-EDL Model Implementation And Smoke Test | `0ebe9d6d-94c4-4f2d-b6bb-bda69731d5d9` | 实现 DeBoil-EDL 架构与防泄漏单测 |
| 2026-12-28 | `wt-data` | Freeze Data Pipeline V1.0 | `af7af467-1ac4-4747-addc-62e5f607f6d7` | 正式冻结数据底座 v1.0（`43548d1`） |
| 2026-12-28 | `wt-data` | BGE-M3 Embeddings Processing and Verification | `d764389a-e990-4276-8b93-f70acb31d3a4` | 完成 BGE-M3 句段向量解耦校验 |
| 2026-12-28 | `main` | Local Embedding Processing And Verification | `c9332d5d-072e-4094-9f6e-90116d08f56d` | 本地 CPU 后处理 BGE-M3 特征包 |
| 2026-12-27 | `wt-data` | Code Optimization for BGE-M3 | `61db5e78-ef5c-4ebc-b9b4-2697bb02ccdc` | 精简优化 Colab 01 BGE-M3 编码脚本 |
| 2026-12-19 | `wt-data` | CSMAR CNRDS Data Pipeline Setup | `3df8b1db-6b80-413c-a35a-ce0d4a50e7f3` | 搭建 4 步结构化与文本切段流水线 |
| 2026-12-18 | `main` | 双栖审稿及双轨选题定案规划 | `9e974400-f70a-43e4-b61f-72be0bc399bb` | 拍板双轨组合 `E1 (DeBoil-EDL)` + `C1-1` |
| 2026-12-15 | `main` | ML/DL Audit Research Prompt | `4d5c960c-db9c-4b61-9231-e0612462576a` | 项目初始调研与定题访谈 |

---

## 五、总指挥迭代日志（Changelog）

- **2027-01-02**：完成全仓与 18 条历史对话首轮全景核查；归档根目录临时文件至 `_shared_data/archive_downloads/`、归档审稿报告至 `docs/reviews/`；拆分独立中文专席 `wt-cn-paper`（`feat/cn-core-paper` @ `fa27c59`），清除 60 个废止 Dec-2026 中文旧表、4 张旧图与 `wt-paper` 中 10 个 E1 越界文件；合并冻结分支至 `main`；建立本台账并更新 `AGENTS.md`；完成并推送 `wt-model` v5 审稿防御快补丁（`wo_adaptive_gate` + 双路径尺度诊断 + 跳过 2 组空跑消融）。
