"""LETTER 论文官方 RQ-VAE（语义重构 + 协同对比对齐 + diversity），自 LETTER 开源仓库迁入."""

from .inference_semantic_ids import (
    infer_semantic_id_mapping_from_checkpoint,
    load_cf_embedding_matrix,
)

__all__ = [
    "infer_semantic_id_mapping_from_checkpoint",
    "load_cf_embedding_matrix",
]
