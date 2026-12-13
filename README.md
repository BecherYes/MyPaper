# MyPaper — Intelligent Auditing × ML/DL Paper Workspace (中英双轨版)

面向 **英文交叉学科 SCI/SSCI（DSS / ESWA / IJAIS）+ 中文核心期刊（经管审计 CSSCI/北核 & 信管交叉 CSSCI/CSCD/北核）** 的快速冲刺科研工程仓库（支持“一套 CSMAR 数据底座 → 1 篇英文 + 1 篇中文 + 审计硕士大论文”合规联动）。

## 目录导航

- **[AGENTS.md](AGENTS.md)**：跨所有 Git Worktree 自动生效的科研规范（算力解耦、英文预测防跨期泄漏、中文计量实证内生性闭环、零幻觉中英文文献引用、一鱼多吃学术边界铁律）。
- **[prompts/01_gemini_deep_research_prompt.md](prompts/01_gemini_deep_research_prompt.md)**：**阶段一提示词（中英双轨版）**——对 3 大审计场景 × 3 种技术范式进行 2022–2026 中英文文献深度调研，产出九宫格双轨适配表 + **Top 8 具体选题（4 篇英文 SCI/SSCI + 2 篇中文经管核心 + 2 篇中文信管交叉核心）** + 双篇联动方案。
- **[prompts/02_antigravity_feasibility_prompt.md](prompts/02_antigravity_feasibility_prompt.md)**：**阶段二提示词（双轨排雷定题版）**——调用 `Scientific Literature` 插件与联网搜索交叉核验文献真伪与撞车风险，针对英文（跨期泄漏/消融耗时）与中文（指标不可替代性/DID或IV内生性）分别排雷，拍板 **“1 英 + 1 中”终极执行蓝图**。
- **[docs/worktree_guide.md](docs/worktree_guide.md)**：**Antigravity Worktree 分配策略与三端（Mac + Win 3050 + Colab AI Pro）协同指南**。
- **[scripts/manage_worktrees.sh](scripts/manage_worktrees.sh)**：一键创建标准科研 Worktree（及后续中文专席 `wt-cn-paper`）并自动挂载 `_shared_data` 共享数据软链。
- **[paper/main.tex](paper/main.tex)**：Elsevier `elsarticle` 模块化 LaTeX 论文模板。

## 快速启动三步走

1. **第一步（跑阶段一双轨广撒网调研）**：
   - 可将 `prompts/01_gemini_deep_research_prompt.md` 粘贴到 **Gemini 网页版 Deep Research**，跑完粘入 `docs/research/01_deep_research_raw.md`；
   - 或直接在 Antigravity 新会话输入 `/teamwork`（或 `/boost`），让 Agent 按 `prompts/01_gemini_deep_research_prompt.md` 调用学术检索插件直接写入 `docs/research/01_deep_research_raw.md`。
2. **第二步（初始化科研 Worktree）**：
   ```bash
   ./scripts/manage_worktrees.sh init-standard
   ```
3. **第三步（双轨排雷拍板定题）**：在 `wt-lit` 工作树（或新建 Worktree 会话）中发送 `prompts/02_antigravity_feasibility_prompt.md`，生成 `docs/research/02_final_topic_decision.md`。
