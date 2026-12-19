# MiniOneRec SID text normalization shared by RL rewards and generative eval.
from __future__ import annotations

from contextlib import contextmanager
import re


SID_TOKEN_RE = re.compile(r"<[^<>]+>")


def strip_response_prefix(value) -> str:
    # 方法说明：去掉 prompt 模板残留的 Response: 前缀，只保留模型回答文本。
    return re.split(r"Response:\s*", str(value), maxsplit=1)[-1].strip().strip("\"").strip()


def clean_generated_sid(value) -> str:
    # 方法说明：从生成文本中抽取 SID token 并拼接；若没有尖括号 token，则做空白清理后返回原文本。
    text = strip_response_prefix(value)
    sid_tokens = SID_TOKEN_RE.findall(text)
    if sid_tokens:
        return "".join(sid_tokens)
    return text.replace(" ", "").replace("\n", "").replace("\t", "")


def parse_sid_tokens(value) -> list[str]:
    # 返回 list[str]，每个元素形如 <a_12>；HEPO reward 用它比较逐层 SID 前缀。
    return SID_TOKEN_RE.findall(clean_generated_sid(value))


@contextmanager
def temporary_model_use_cache(model, use_cache: bool):
    # 方法说明：临时切换 model.config.use_cache，生成结束后恢复原值。
    model_config = getattr(model, "config", None)
    if model_config is None or not hasattr(model_config, "use_cache"):
        yield
        return

    original_use_cache = model_config.use_cache
    model_config.use_cache = bool(use_cache)
    try:
        yield
    finally:
        model_config.use_cache = original_use_cache
