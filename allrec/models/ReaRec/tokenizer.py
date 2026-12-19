from logging import getLogger

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class ReaRec_Tokenizer(AbstractTokenizer):
    """Tokenizer for the AllRec ReaRec port.

    ReaRec uses the standard item-id sequential recommendation format. The model
    consumes fixed-length `input_ids`, `attention_mask`, `labels`, and `seq_lens`
    produced by the shared AllRec tokenizer implementation.
    """

    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        self.config = config
        self.dataset = dataset
        self.logger = getLogger()

        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]
        self.ignored_label = -100
        self.collate_fn = {"train": None, "val": None, "test": None}

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]
