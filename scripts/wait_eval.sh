#!/usr/bin/env bash
# 等一次 agent-eval 运行结束，然后用 macOS 通知提醒。
# 用法（在 infergate-doctor 目录下，另开一个终端）：
#   ./scripts/wait_eval.sh                       # 等最新的那次运行
#   ./scripts/wait_eval.sh eval-results/<时间>   # 等指定的那次运行
set -u

dir="${1:-$(ls -dt eval-results/*/ 2>/dev/null | head -1)}"
dir="${dir%/}"
if [ -z "$dir" ] || [ ! -d "$dir" ]; then
  echo "找不到 eval-results 下的运行目录" >&2
  exit 1
fi

notify() {  # 标题 正文 提示音
  osascript -e "display notification \"$2\" with title \"$1\" sound name \"$3\""
}

echo "等待 $dir 完成（每 20 秒检查一次，Ctrl-C 退出）..."
while [ ! -f "$dir/summary.txt" ]; do
  # 评估进程已经不在了却没有汇总：多半是中途出错退出
  if ! pgrep -f "agent-eval" >/dev/null; then
    notify "agent-eval 异常结束" "$dir 没有生成 summary.txt，请看运行它的终端" "Basso"
    echo "agent-eval 进程已退出，但没有 summary.txt：请检查运行评估的那个终端" >&2
    exit 1
  fi
  # 显示运行器写的进度（同一行刷新）
  if [ -f "$dir/progress.txt" ]; then
    printf "\r%s" "$(cat "$dir/progress.txt")"
  fi
  sleep 20
done
echo

if grep -q "check_only\": true" "$dir/args.json" 2>/dev/null; then
  checked=$(grep -c " checked " "$dir/summary.txt")
  void=$(grep -c " void " "$dir/summary.txt")
  msg="注入检查完成：通过 $checked 个，作废 $void 个"
else
  msg="评估完成，结果在 $dir"
fi
notify "agent-eval 完成" "$msg" "Glass"
echo "$msg"
echo
cat "$dir/summary.txt"
