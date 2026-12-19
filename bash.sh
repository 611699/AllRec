#!/usr/bin/env bash
# set -euo pipefail

# 自动加载 Conda 并激活 AllRec 运行环境。
CONDA_ROOT="${CONDA_ROOT:-/opt/miniconda3}"
CONDA_ENV_NAME="AllRec"
CONDA_SETUP_SCRIPT="${CONDA_ROOT}/etc/profile.d/conda.sh"

if [[ ! -f "${CONDA_SETUP_SCRIPT}" ]]; then
  echo "[Error] Conda initialization script not found: ${CONDA_SETUP_SCRIPT}" >&2
  exit 1
fi

source "${CONDA_SETUP_SCRIPT}"
if ! conda activate "${CONDA_ENV_NAME}"; then
  echo "[Error] Failed to activate Conda environment: ${CONDA_ENV_NAME}" >&2
  exit 1
fi

# DeepSpeed 评估时需要单路径 CUDA_HOME；避免 bashrc 里错误拼接残留
# export CUDA_HOME=/usr/local/cuda-12.8
# export PATH="/usr/local/cuda-12.8/bin:${PATH}"

NUM_PROCESSES="${NUM_PROCESSES:-1}"
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# 只需修改这一行选择显卡，例如："1" 或 "0,1"。
GPU_DEVICES="4"
IFS=',' read -r -a GPU_DEVICE_LIST <<< "${GPU_DEVICES}"
NUM_PROCESSES="${#GPU_DEVICE_LIST[@]}"

# 单卡：GPU_DEVICES="0"
# 多卡：GPU_DEVICES="0,1"（进程数会自动匹配显卡数量）
# 数据集可选：Toys_and_Games, Beauty, Sports_and_Outdoors, Home_and_Kitchen

# set -euo pipefail


CUDA_VISIBLE_DEVICES="${GPU_DEVICES}" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
accelerate launch \
  --num_processes="${NUM_PROCESSES}" \
  --num_machines=1 \
  --mixed_precision=no \
  --dynamo_backend=no \
  main.py \
  --model=GenPlugin \
  --category=Home_and_Kitchen \
  --log_dir="logs_GenPlugin"


# 数据集可选：Toys_and_Games, Beauty, Sports_and_Outdoors, Home_and_Kitchen, Cell_Phones_and_Accessories, Video_Games
