from __future__ import annotations

from allrec.model import AbstractModel


class OneRecThink(AbstractModel):
    """
    Placeholder model class for AllRec dynamic discovery.

    OneRecThink uses a model-specific pipeline and HuggingFace checkpoints, so
    the default AllRec nn.Module training path is intentionally unsupported.
    """

    def __init__(self, config, dataset, tokenizer):
        # 方法说明：阻止 OneRecThink 被默认 AllRec Pipeline 直接实例化。
        # 该模型依赖 HuggingFace checkpoint 和三阶段专用 Pipeline，真实训练入口在 OneRecThink_Pipeline。
        super().__init__(config, dataset, tokenizer)
        raise RuntimeError(
            "OneRecThink must be run through OneRecThink_Pipeline. "
            "Use `--model=OneRecThink`; do not instantiate it via the default Pipeline."
        )
