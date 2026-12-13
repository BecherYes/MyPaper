# Antigravity 科研论文 Worktree 分配与三端协同全指南

针对 **“3–4 个月单篇冲刺 + 中英文双轨布局（英文交叉 SCI/SSCI 如 DSS/ESWA/IJAIS + 中文核心 CSSCI/北大核心）”** 以及你的硬件组合（**Mac + Windows RTX 3050 + Google Colab & Google AI Pro 2TB 云盘**），本指南为你设计了一套 **“一套数据底座多篇复用、零文件冲突、多 Agent 并行加速”** 的 Worktree 最佳实践方案。

---

## 一、 核心设计原则：为什么发论文要用 Git Worktree？

在 Antigravity 中如果不划分 Worktree，让多个 Agent 会话在同一个目录里同时“查文献写 `.tex`”、“改数据清洗代码”和“调模型跑消融实验”，极易发生：
1. **文件覆盖与抢锁**：Agent A 正在重构 `src/models/`，Agent B 跑基线实验时读到了改了一半报错的代码；
2. **上下文污染**：写论文综述的 Agent 和写 PyTorch 训练循环的 Agent 混在同一工作区状态中；
3. **数据集爆盘陷阱**（最常见痛点）：如果你简单复制 4 个文件夹，CSMAR + 年报文本 + Colab 预抽取向量（动辄 10–30 GB）会被复制 4 份。

**我们的解决方案：Git Worktree 代码隔离 + `_shared_data` 软链接单点共享**
- 每个 Worktree 拥有独立的工作目录和独立 Git 分支，共享同一个 `.git` 数据库；
- 所有原始数据与特征缓存物理上只存放在一处（`_shared_data/`），每个 Worktree 通过根目录下的 `data -> _shared_data` 软链接瞬时挂载，**零额外磁盘占用，且 `.gitignore` 已彻底封堵大文件误提交**。

---

## 二、 推荐的“1 主控 + 4 专席” Worktree 拓扑结构

不要一次性开七八个 Worktree 增加心智负担，整个 14 周冲刺期按阶段维持 **1 个主控分支 + 3~4 个职能 Worktree** 即可：

```mermaid
flowchart TD
    Shared[("_shared_data/\n(CSMAR / SEC / Colab Embeddings)\n物理单点存储 · 全树软链共享")]
    Main["main 主工作区 (MyPaper 根目录)\n角色：干净集成台 / 里程碑合入 / 最终编译校验\n(不在 main 直接让 Agent 做激进实验)"]

    WT1[".worktrees/wt-lit\n分支: feat/lit-review\n专席 Agent 1：文献调研、定题、BibTeX 与前两章撰写"]
    WT2[".worktrees/wt-data\n分支: feat/data-pipeline\n专席 Agent 2：CSMAR 拼表、时间切分与 Colab 特征脚本"]
    WT3[".worktrees/wt-model (及临时 wt-exp-*)\n分支: exp/model-core\n专席 Agent 3：深度学习主模型、消融实验与 XAI 出图出表"]
    WT4[".worktrees/wt-paper\n分支: docs/manuscript\n专席 Agent 4：Elsevier LaTeX 方法论/实验讨论撰写与润色"]

    Main --> WT1
    Main --> WT2
    Main --> WT3
    Main --> WT4

    Shared -. "软链 data/ (只读 raw)" .-> WT2
    Shared -. "软链 data/ (读 embeddings/processed)" .-> WT3
```

### 各 Worktree 严格职责边界（防 Merge 冲突表）

| Worktree 名称 | Git 分支 | 激活时间段 | 允许该 Agent 修改的专属目录 | 严禁触碰的目录 |
| :--- | :--- | :--- | :--- | :--- |
| **`main` (主目录)** | `main` | 全周期 | 仅用于 `git merge` 合入各分支阶段性成果、统筹查看全局进度 | 不直接跑未验证的大改 |
| **`wt-lit`** | `feat/lit-review` | 第 1–14 周 | `docs/research/`、`paper/references.bib`、`paper/sections/01_introduction.tex`、`02_literature_review.tex` | `src/`、`notebooks/` |
| **`wt-data`** | `feat/data-pipeline` | 第 2–4 周 | `src/data_pipeline/`、`notebooks/colab/`、写入 `data/processed/` 与 `data/embeddings/` | `data/raw/`（严格只读）、`paper/` |
| **`wt-model`** | `exp/model-core` | 第 4–10 周 | `src/models/`、`src/evaluation/`、`src/explainability/`、`results/tables/`、`results/figures/` | `src/data_pipeline/`（数据冻结后不乱改口径） |
| **`wt-paper`** | `docs/manuscript` | 第 6–14 周 | `paper/main.tex`、`paper/sections/03_methodology.tex` ~ `06_conclusion.tex` | `src/` |

> **为什么这样切分永远不会起冲突？**
> - 论文按章节拆成了 `paper/sections/01` ~ `06`，`wt-lit` 写第 1、2 章和 `references.bib`，`wt-paper` 写第 3~6 章；
> - `wt-model` 跑完实验直接由 Python 脚本导出标准三线表 `results/tables/tab_main_results.tex`，`wt-paper` 在正文中只需写一句 `\input{../results/tables/tab_main_results.tex}`——**重跑实验更新数字时，连论文 `.tex` 文件都不用改，编译自动刷新！**

---

## 三、 在 Antigravity 中实操 Worktree 的两种姿势

### 姿势 1：使用仓库内置的一键脚本创建长期专席（推荐主力方式）
我们已在 `scripts/manage_worktrees.sh` 中为你写好了自动化脚本（自动建分支 + 自动挂载 `_shared_data` 软链）：

1. **一键初始化上述 4 个标准 Worktree**：
   ```bash
   ./scripts/manage_worktrees.sh init-standard
   ```
2. **按需单独创建实验赛马分支或“中文论文专属 Worktree”**：
   - 例如第 5 周想同时让两个 Agent 赛马对比两种深度学习架构：
     ```bash
     ./scripts/manage_worktrees.sh create wt-exp-attn exp/cross-attention
     ./scripts/manage_worktrees.sh create wt-exp-pugnn exp/pu-gnn
     ```
   - 又如底层 CSMAR 数据与 Colab 语义特征清洗完毕后，你想基于同一套 `_shared_data` 并行开启第二篇**中文核心论文（计量实证或中文信管交叉）**，只需一行命令即可开辟完全隔离且共享全部数据的中文专席：
     ```bash
     ./scripts/manage_worktrees.sh create wt-cn-paper feat/cn-core-paper
     ```
3. **在 Antigravity 界面中并行打开**：
   - 在 Antigravity 左侧边栏 **Projects** 中，将正在推进的 `.worktrees/wt-lit` 或 `.worktrees/wt-model` 添加为独立工作区会话；
   - 每个会话天然自动继承根目录的 `AGENTS.md` 科研规范（包含防跨期随机切分、防幻觉文献等铁律）。

### 姿势 2：使用 Antigravity 原生 Worktree 模式 / 并行 Subagent（适合短平快探索）
- 当你在主项目中新建对话开启 **New worktree mode**，或者在对话中让主 Agent 派生隔离工作区的子智能体（`Workspace: "share"`）时，Antigravity 会自动基于当前 Git 仓库创建临时 Worktree。
- 如果该临时 Worktree 需要读取 `_shared_data` 中的数据，只需让该 Agent 运行一行命令即可挂载数据软链：
  ```bash
  ./scripts/manage_worktrees.sh link-data .
  ```
- **清理习惯**：临时探索分支合并进 `main` 或废弃后，及时运行 `./scripts/manage_worktrees.sh remove <名称>` 或 `git worktree prune`，保持磁盘整洁。

---

## 四、 Mac + Windows RTX 3050 + Google Colab (AI Pro) 三端黄金协同流

你拥有 **Google AI Pro 会员（自带 2TB Google Drive 云盘空间 + 高配 Colab）**，这正好构成一套极其丝滑的三端闭环：

1. **代码与论文同步（GitHub 私有库，体积 `< 50 MB`）**：
   - 在 GitHub 新建一个 **Private** 仓库（如 `MyPaper-Auditing-DL`），将本仓库推送上去。
   - **Mac** 作为总控台（跑 `wt-lit`、`wt-paper` 以及在 `wt-model` 里写代码和用 MPS 跑小样本冒烟测试 `smoke test`）。
   - **Windows (RTX 3050)** 只拉取 `exp/*` 实验分支，专注跑全量样本的多轮训练、10 组消融实验与超参数网格搜索，跑出的 `results/tables/*.tex` 和 `results/figures/*.pdf` 直接 `git commit && git push` 回传给 Mac 编译进论文！
2. **大数据与向量缓存同步（利用你现有的 Google AI Pro 2TB Google Drive）**：
   - 在 Mac 和 Windows 上安装 **Google Drive 桌面版**，在云盘建一个 `MyPaper_SharedData/` 文件夹。
   - **Colab 端**：运行 `notebooks/colab/` 里的脚本时，2 行代码直接挂载同一个 Google Drive 目录（`drive.mount('/content/drive')`），读取清洗好的文本，用 Colab GPU（T4/L4/A100）高速抽完 FinBERT / BGE-M3 / LLM 语义特征或 7B QLoRA 推理结果，直接写出 `.parquet` / `.pt` 到云盘的 `embeddings/` 目录。
   - **Mac & Windows 3050 端**：把仓库里的 `_shared_data` 直接指向本地同步的 Google Drive 数据目录（`ln -sfn "<你的GoogleDrive路径>/MyPaper_SharedData" _shared_data`），Colab 刚跑完特征，你的 RTX 3050 几秒钟后就能无缝开始训练下游 GNN / 跨模态深度学习模型！

---

## 五、 14 周冲刺期分支合入节奏（Git Merge Checklist）

- **第 1 周末**：`wt-lit` 完成阶段一 + 阶段二定题，确认 `docs/research/02_final_topic_decision.md` -> 合并入 `main`。
- **第 3 周末**：`wt-data` 完成 CSMAR/CNRDS 数据对齐、严格跨期切分（Out-of-Time Split）与 Colab 特征预抽取 -> 合并入 `main`（**此后冻结数据集版本 v1.0，所有基线与主模型必须在完全相同的切分上公平对比**）。
- **第 4–8 周**：从冻结数据后的 `main` 切出 `wt-model`（必要时裂变出 `wt-exp-a` / `wt-exp-b` 赛马），同时 `wt-lit` 并行写完 Introduction 与 Literature Review。
- **第 9–12 周**：胜出的实验分支合入 `main`，生成最终图表至 `results/`；`wt-paper` 全力完成 Methodology、Experiments、Discussion 与 XAI 审计案例分析。
- **第 13–14 周**：全分支收拢回 `main`，交叉核对所有 BibTeX DOI 与正文图表数值一致性，导出 Elsevier 投稿 PDF。
