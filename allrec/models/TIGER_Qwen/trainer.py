from .base_trainer import TIGER_Trainer


class TIGER_Qwen_Trainer(TIGER_Trainer):
    """Reuse TIGER's optimizer, evaluation metrics, and SID diagnostics."""

    def _format_token_prefix_stats(self, token_prefix_stats, split):
        formatted = super()._format_token_prefix_stats(token_prefix_stats, split)
        return formatted.replace(
            "[TIGER] SID token prefix stats",
            "[TIGER_Qwen] unconstrained SID token prefix stats",
            1,
        )
