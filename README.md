# MyPaper — Intelligent Auditing × ML/DL Paper Workspace

面向 **Elsevier 交叉学科 SCI/SSCI 期刊（DSS / ESWA / IJAIS）** 的 3–4 个月快速冲刺科研工程仓库。

## 目录导航

- **[AGENTS.md](AGENTS.md)**：跨所有 Git Worktree 自动生效的 Antigravity Agent 科研规范（算力解耦、严禁面板数据跨期随机切分、零幻觉文献引用、模块化 LaTeX 协作）。
- **[prompts/01_gemini_deep_research_prompt.md](prompts/01_gemini_deep_research_prompt.md)**：**阶段一提示词**（复制给 Gemini Deep Research，对 3 大审计场景 × 3 种技术范式进行 2022–2026 顶刊文献广撒网调研，产出九宫格评估与 Top 5 候选题目）。
- **[prompts/02_antigravity_feasibility_prompt.md](prompts/02_antigravity_feasibility_prompt.md)**：**阶段二提示词**（将阶段一结果存入 `docs/research/01_deep_research_raw.md` 后，交给 Antigravity Agent 做文献核验、标签延迟与 CSMAR 字段排雷，拍板 Plan A / Plan B 实验蓝图）。
- **[docs/worktree_guide.md](docs/worktree_guide.md)**：**Antigravity Worktree 分配策略与三端（Mac + Win 3050 + Colab AI Pro）协同指南**。
- **[scripts/manage_worktrees.sh](scripts/manage_worktrees.sh)**：一键创建标准科研 Worktree 并自动挂载 `_shared_data` 共享数据软链。
- **[paper/main.tex](paper/main.tex)**：Elsevier `elsarticle` 模块化 LaTeX 论文模板（按章节拆分于 `paper/sections/`，实验表格由 `results/tables/` 自动引入）。

## 快速启动三步走

1. **第一步（跑广撒网调研）**：打开 `prompts/01_gemini_deep_research_prompt.md`，复制提示词到 **Gemini Deep Research** 运行，将输出报告粘贴至 `docs/research/01_deep_research_raw.md`。
2. **第二步（初始化科研 Worktree）**：在终端或让 Agent 运行：
   ```bash
   ./scripts/manage_worktrees.sh init-standard
   ```
3. **第三步（精筛拍板定题）**：在 `wt-lit` 工作树（或当前工作区的新会话）中，发送 `prompts/02_antigravity_feasibility_prompt.md`，生成最终可落地的 `docs/research/02_final_topic_decision.md`。
