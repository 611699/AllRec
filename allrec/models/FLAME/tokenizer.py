import torch

from allrec.tokenizer import AbstractTokenizer


class FLAME_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config["tokenizer_datasets_mode"] != "slide_window":
            raise ValueError("FLAME requires slide_window samples.")
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]


def left_pad(batch):
    """复用公共右填充滑窗，在模型入口转换为作者使用的左填充。"""
    ids = batch["input_ids"]
    length = batch["seq_lens"].reshape(-1, 1)
    positions = (torch.arange(ids.size(1), device=ids.device) + length) % ids.size(1)
    return ids.gather(1, positions)


def targets(batch):
    return batch["labels"].gather(1, batch["seq_lens"].reshape(-1, 1) - 1).flatten()
