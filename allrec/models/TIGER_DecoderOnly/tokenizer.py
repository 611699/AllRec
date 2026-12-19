"""Tokenizer routing for TIGER_DecoderOnly."""

from .base_tokenizer import TIGER_Tokenizer


class TIGER_DecoderOnly_Tokenizer(TIGER_Tokenizer):
    """Reuse TIGER's semantic IDs without tokenizer-side changes."""

    def __init__(self, config, dataset):
        if config.get("tokenizer_datasets_mode") != "slide_window":
            raise ValueError(
                "TIGER_DecoderOnly supports only tokenizer_datasets_mode="
                "'slide_window'."
            )
        super().__init__(config, dataset)
