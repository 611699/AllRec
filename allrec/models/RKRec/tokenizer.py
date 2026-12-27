from allrec.tokenizer import AbstractTokenizer


class RKRec_Tokenizer(AbstractTokenizer):
    """右填充滑窗，每个前缀只监督下一件物品。"""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config["tokenizer_datasets_mode"] != "slide_window":
            raise ValueError("RKRec requires tokenizer_datasets_mode='slide_window'.")
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    @property
    def padding_token(self):
        return 0
