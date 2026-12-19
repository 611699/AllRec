import datetime
import os

# PyPI k-means-constrained 0.9.x 的 requires_dist（numpy>=2.1、ortools>=9.15 等）；与仓库 env.yml 可能不同步。
KMEANS_CONSTRAINED_INSTALL_HINT = (
    "LETTER RQ-VAE 需要安装 k-means-constrained。\n"
    "PyPI 当前主线（如 0.9.x）声明依赖 numpy>=2.1、scipy>=1.14、ortools>=9.15。\n"
    "仓库 env.yml 若仍为旧栈，可在当前环境中单独升级，例如：\n"
    "  pip install -U k-means-constrained\n"
    "或显式下限：\n"
    "  pip install -U \"numpy>=2.1.1\" \"scipy>=1.14.1\" \"ortools>=9.15.6755\" \"k-means-constrained>=0.9.0\""
)


def ensure_dir(dir_path: str) -> None:
    os.makedirs(dir_path, exist_ok=True)


def set_color(log: str, color: str, highlight: bool = True) -> str:
    color_set = ["black", "red", "green", "yellow", "blue", "pink", "cyan", "white"]
    try:
        index = color_set.index(color)
    except ValueError:
        index = len(color_set) - 1
    prev_log = "\033["
    prev_log += "1;3" if highlight else "0;3"
    prev_log += str(index) + "m"
    return prev_log + log + "\033[0m"


def get_local_time() -> str:
    cur = datetime.datetime.now()
    return cur.strftime("%b-%d-%Y_%H-%M-%S")
