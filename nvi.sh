#!/usr/bin/env bash
# GPU 显存与进程占用监控
# 默认持续刷新，Ctrl+C 停止
# 用法:
#   bash nvi.sh          # 每 1 秒刷新
#   bash nvi.sh -n 0.5   # 每 0.5 秒刷新
#   bash nvi.sh --once   # 只运行一次

INTERVAL=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    -n)
      INTERVAL="${2:-1}"
      shift 2
      ;;
    --once)
      ONCE=1
      shift
      ;;
    *)
      echo "用法: $0 [-n 间隔秒数] [--once]" >&2
      exit 1
      ;;
  esac
done

BLUE="\033[34m"
RESET="\033[0m"

# 前 16 张卡分别着色，更多显卡循环使用这组颜色。
GPU_COLORS=(32 33 34 35 36 31 92 93 94 95 96 91 '38;5;208' '38;5;117' '38;5;183' '38;5;155')

gpu_color() {
  local index=$1
  if [[ $index =~ ^[0-9]+$ ]]; then
    printf '\033[%sm' "${GPU_COLORS[10#$index % ${#GPU_COLORS[@]}]}"
  else
    printf '%b' "$BLUE"
  fi
}

show_gpu_status() {
  local -A gpu_by_uuid=()
  printf "%b=== GPU 显存汇总 (Total / Used / Free) ===%b\n" "$BLUE" "$RESET"
  printf "%b%-4s | %12s | %12s | %12s%b\n" "$BLUE" "GPU" "Total(MiB)" "Used(MiB)" "Free(MiB)" "$RESET"
  printf "%b-----+--------------+--------------+--------------%b\n" "$BLUE" "$RESET"

  while IFS=, read -r i uuid t u f; do
    i=${i// /}
    uuid=${uuid// /}
    [[ -n "$uuid" ]] && gpu_by_uuid["$uuid"]=$i
    c=$(gpu_color "$i")
    printf "%b%-4s | %12s | %12s | %12s%b\n" "$c" "$i" "$t MiB" "$u MiB" "$f MiB" "$RESET"
  done < <(nvidia-smi --query-gpu=index,uuid,memory.total,memory.used,memory.free --format=csv,noheader,nounits)

  printf "\n%b=== 进程占用 (user / pid / gpu / used_mem) ===%b\n" "$BLUE" "$RESET"
  printf "%b%-10s | %6s | %-4s | %14s%b\n" "$BLUE" "USER" "PID" "GPU" "USED_MEM(MiB)" "$RESET"
  printf "%b-----------+--------+------+----------------%b\n" "$BLUE" "$RESET"

  nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader |
  while IFS=, read -r pid uuid mem; do
    pid=${pid// /}
    uuid=${uuid// /}

    user=$(ps -o user= -p "$pid" 2>/dev/null | xargs)
    user=${user:-unknown}

    gpu=${gpu_by_uuid[${uuid:-unknown}]:-N/A}
    c=$(gpu_color "$gpu")

    printf "%b%-10s | %6s | %-4s | %14s%b\n" "$c" "$user" "$pid" "$gpu" "$mem" "$RESET"
  done
}

if [[ -n "$ONCE" ]]; then
  show_gpu_status
  exit 0
fi

while true; do
  clear
  show_gpu_status
  sleep "$INTERVAL"
done
