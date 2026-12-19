from __future__ import annotations

from allrec.tokenizer import AbstractTokenizer


class OneRecThink_Tokenizer(AbstractTokenizer):
    """
    Placeholder tokenizer class for AllRec dynamic discovery.

    The real tokenizer is a HuggingFace tokenizer prepared inside
    OneRecThink_Pipeline and saved with each HF checkpoint.
    """

    @property
    def max_history_sequence_len(self):
        # 超参数说明：max_item_seq_len 表示构造用户历史 prompt 时最多保留的历史 item 数。
        return self.config["max_item_seq_len"]

    def _init_tokenizer(self):
        # 方法说明：占位 tokenizer 不初始化词表；真实 HF tokenizer 会在 pipeline/trainer 中加载并扩展 SID token。
        raise RuntimeError("OneRecThink uses its dedicated pipeline/cache, not the default tokenizer path.")
