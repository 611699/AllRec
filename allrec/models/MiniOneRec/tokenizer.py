# 本文件只提供 AllRec 动态发现所需的占位 tokenizer:
# MiniOneRec 实际使用 HuggingFace tokenizer，并在 SFT 阶段动态加入 SID token。
from allrec.tokenizer import AbstractTokenizer


class MiniOneRec_Tokenizer(AbstractTokenizer):
    """
    Placeholder tokenizer for AllRec dynamic discovery.

    The real LLM tokenizer is created inside MiniOneRec_Pipeline because it
    depends on the resolved pretrained model and dynamic SID vocabulary.
    """

    @property
    def max_history_sequence_len(self):
        # 超参数说明：max_item_seq_len 表示构造用户历史 prompt 时最多保留的历史 item 数。
        return self.config["max_item_seq_len"]

    def _init_tokenizer(self):
        # 方法说明：占位 tokenizer 不初始化；真实 tokenizer 由 pipeline 根据 HF/compact 模式动态构造。
        return None
