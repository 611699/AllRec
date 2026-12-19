# 本文件维护 MiniOneRec 默认预训练 LLM 的名称映射:
# base_model 为空时，根据 llm_family/llm_size/llm_variant 自动选择 HF 模型。
from __future__ import annotations


MODEL_REGISTRY = {
    "qwen2.5": {
        "base": {
            "0.5b": "Qwen/Qwen2.5-0.5B",
            "1.5b": "Qwen/Qwen2.5-1.5B",
            "3b": "Qwen/Qwen2.5-3B",
            "7b": "Qwen/Qwen2.5-7B",
        },
        "instruct": {
            "0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
            "1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
            "3b": "Qwen/Qwen2.5-3B-Instruct",
            "7b": "Qwen/Qwen2.5-7B-Instruct",
        },
    }
}


def resolve_base_model(config: dict) -> str:
    # 方法说明：base_model 显式配置优先；为空时根据 llm_family/llm_variant/llm_size 查默认 HF 模型。
    explicit = str(config.get("base_model") or "").strip()
    if explicit:
        return explicit

    family = str(config.get("llm_family", "qwen2.5")).lower()
    variant = str(config.get("llm_variant", "base")).lower()
    size = str(config.get("llm_size", "0.5b")).lower()
    try:
        return MODEL_REGISTRY[family][variant][size]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported MiniOneRec LLM choice: family={family}, "
            f"variant={variant}, size={size}. Available: {MODEL_REGISTRY}"
        ) from exc
