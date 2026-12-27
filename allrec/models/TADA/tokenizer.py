import torch

from allrec.tokenizer import AbstractTokenizer
from .augmentation import TrainingSequences


class TADA_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    def tokenize_datasets(self, datasets):
        # 评估复用公共尾窗。训练每个用户仅保留一条序列，增强在每次抽样时进行。
        splits = super().tokenize_datasets({s: datasets[s] for s in ("val", "test")})
        sequences = [[self.item2id[i] for i in row["item_seq"]]
                     for row in datasets["train"] if len(row["item_seq"]) > 1]
        splits["train"] = TrainingSequences(sequences, self.config)
        return splits


def left_pad(batch):
    ids = batch["input_ids"]
    positions = (torch.arange(ids.size(1), device=ids.device) + batch["seq_lens"].view(-1, 1))
    return ids.gather(1, positions % ids.size(1))
