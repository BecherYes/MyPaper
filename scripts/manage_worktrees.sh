#!/usr/bin/env bash
# 一键管理 Antigravity 科研项目 Git Worktree 与共享数据软链
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHARED_DATA_DIR="${REPO_ROOT}/_shared_data"
WORKTREES_DIR="${REPO_ROOT}/.worktrees"

usage() {
  cat <<EOF
用法:
  ./scripts/manage_worktrees.sh init-standard     一键创建论文冲刺标准 4 个 Worktree 并自动挂载共享数据
  ./scripts/manage_worktrees.sh create <name> <branch>  创建单个 Worktree 并自动挂载 _shared_data 软链
  ./scripts/manage_worktrees.sh link-data <path>  为任意已有 Worktree（含 Antigravity 原生创建的 Worktree）挂载共享数据软链
  ./scripts/manage_worktrees.sh list              查看当前所有活跃的 Worktree 与对应分支
  ./scripts/manage_worktrees.sh remove <name>     安全移除 .worktrees/<name> 工作树（保留分支历史）
EOF
}

ensure_shared_data() {
  mkdir -p "${SHARED_DATA_DIR}/raw" "${SHARED_DATA_DIR}/embeddings" "${SHARED_DATA_DIR}/processed"
}

create_wt() {
  local wt_name="$1"
  local branch_name="$2"
  local target_dir="${WORKTREES_DIR}/${wt_name}"

  ensure_shared_data
  mkdir -p "${WORKTREES_DIR}"

  if [ -d "${target_dir}" ]; then
    echo "[跳过] Worktree 已存在: ${target_dir}"
  else
    if git -C "${REPO_ROOT}" show-ref --verify --quiet "refs/heads/${branch_name}"; then
      git -C "${REPO_ROOT}" worktree add "${target_dir}" "${branch_name}"
    else
      git -C "${REPO_ROOT}" worktree add -b "${branch_name}" "${target_dir}" main
    fi
    echo "[成功] 已创建 Worktree: ${target_dir} (分支: ${branch_name})"
  fi

  ln -sfn "${SHARED_DATA_DIR}" "${target_dir}/data"
  echo "[挂载] 已将共享数据区软链至: ${target_dir}/data -> ${SHARED_DATA_DIR}"
}

cmd="${1:-help}"
case "${cmd}" in
  init-standard)
    create_wt "wt-lit"   "feat/lit-review"
    create_wt "wt-data"  "feat/data-pipeline"
    create_wt "wt-model" "exp/model-core"
    create_wt "wt-paper" "docs/manuscript"
    echo ""
    git -C "${REPO_ROOT}" worktree list
    ;;
  create)
    if [ $# -lt 3 ]; then usage; exit 1; fi
    create_wt "$2" "$3"
    ;;
  link-data)
    if [ $# -lt 2 ]; then usage; exit 1; fi
    ensure_shared_data
    target_path="$(cd "$2" && pwd)"
    ln -sfn "${SHARED_DATA_DIR}" "${target_path}/data"
    echo "[挂载] 已将共享数据区软链至: ${target_path}/data -> ${SHARED_DATA_DIR}"
    ;;
  list)
    git -C "${REPO_ROOT}" worktree list
    ;;
  remove)
    if [ $# -lt 2 ]; then usage; exit 1; fi
    git -C "${REPO_ROOT}" worktree remove "${WORKTREES_DIR}/$2"
    git -C "${REPO_ROOT}" worktree prune
    echo "[完成] 已移除 Worktree: $2"
    ;;
  *)
    usage
    ;;
esac
