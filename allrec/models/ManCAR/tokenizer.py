from logging import getLogger

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class ManCAR_Tokenizer(AbstractTokenizer):
    """Tokenizer for the AllRec ManCAR port.

    ManCAR keeps the regular item-id sequence format used by SASRec-style
    models. Graph prompts and teacher supports are constructed inside the model
    from the batch history and the train-set Swing graph.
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

        # Use PyTorch default_collate. The common tokenizer already emits fixed
        # length tensors for input_ids / attention_mask / labels / seq_lens.
        self.collate_fn = {"train": None, "val": None, "test": None}

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]
