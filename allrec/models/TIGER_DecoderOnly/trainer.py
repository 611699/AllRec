"""Trainer routing for TIGER_DecoderOnly diagnostics."""

from .base_trainer import TIGER_Trainer


class TIGER_DecoderOnly_Trainer(TIGER_Trainer):
    """Use TIGER's target-SID and transition statistics unchanged."""

    def _format_token_prefix_stats(self, token_prefix_stats, split):
        formatted = super()._format_token_prefix_stats(token_prefix_stats, split)
        return formatted.replace(
            "[TIGER] SID token prefix stats",
            "[TIGER_DecoderOnly] target SID token prefix stats",
            1,
        )
