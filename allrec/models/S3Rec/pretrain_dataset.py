import random

import torch
from torch.utils.data import Dataset

from allrec.dataset import AbstractDataset
from allrec.models.S3Rec.tokenizer import S3Rec_Tokenizer


class S3RecPretrainDataset(Dataset):
    """
    Official-style S3Rec pre-train dataset.

    The construction follows the open-source implementation:
    - each user's training sequence contributes prefixes from its tail
    - MIP and SP negatives are sampled online
    - AAP and MAP use multi-hot attribute targets
    """

    def __init__(self, config: dict, dataset: AbstractDataset, tokenizer: S3Rec_Tokenizer):
        self.config = config
        self.dataset = dataset
        self.tokenizer = tokenizer

        self.max_len = int(config["max_item_seq_len"])
        self.mask_token_id = dataset.n_items
        self.attribute_size = tokenizer.attribute_size
        self.item_id2attributes = tokenizer.item_id2attributes

        self.user_sequences: list[list[int]] = []
        self.long_sequence: list[int] = []
        for item_seq in dataset.all_item_seqs.values():
            seq_ids = [dataset.item2id[item] for item in item_seq[:-2]]
            self.user_sequences.append(seq_ids)
            self.long_sequence.extend(seq_ids)

        self.part_sequences: list[list[int]] = []
        self._split_sequence()

    def _split_sequence(self):
        has_attributes = False
        for seq in self.user_sequences:
            input_ids = seq[-self.max_len :]
            if not has_attributes:
                has_attributes = any(self.item_id2attributes[str(item)] for item in input_ids)
            for i in range(len(input_ids)):
                self.part_sequences.append(input_ids[: i + 1])
        if not has_attributes:
            raise ValueError(
                "S3Rec 预训练序列中没有可用的物品属性，请检查 AmazonReviews2014 "
                "元数据中的 brand 和 categories 字段。"
            )

    def _neg_sample(self, item_set: set[int]) -> int:
        candidates = range(1, self.mask_token_id)
        if len(item_set) >= len(candidates) and item_set.issuperset(candidates):
            raise ValueError("S3Rec 预训练负采样失败：没有可用的真实物品。")
        item_id = random.randrange(1, self.mask_token_id)
        while item_id in item_set:
            item_id = random.randrange(1, self.mask_token_id)
        return item_id

    def __len__(self):
        return len(self.part_sequences)

    def __getitem__(self, index: int):
        sequence = self.part_sequences[index]
        item_set = set(sequence)

        masked_item_sequence: list[int] = []
        neg_items: list[int] = []
        for item_id in sequence[:-1]:
            if random.random() < self.config["mask_p"]:
                masked_item_sequence.append(self.mask_token_id)
                neg_items.append(self._neg_sample(item_set))
            else:
                masked_item_sequence.append(item_id)
                neg_items.append(item_id)

        masked_item_sequence.append(self.mask_token_id)
        neg_items.append(self._neg_sample(item_set))

        if len(sequence) < 2:
            masked_segment_sequence = sequence
            pos_segment = sequence
            neg_segment = sequence
        else:
            sample_length = random.randint(1, len(sequence) // 2)
            start_id = random.randint(0, len(sequence) - sample_length)
            neg_start_id = random.randint(0, len(self.long_sequence) - sample_length)

            pos_segment = sequence[start_id : start_id + sample_length]
            neg_segment = self.long_sequence[neg_start_id : neg_start_id + sample_length]
            masked_segment_sequence = (
                sequence[:start_id]
                + [self.mask_token_id] * sample_length
                + sequence[start_id + sample_length :]
            )
            pos_segment = (
                [self.mask_token_id] * start_id
                + pos_segment
                + [self.mask_token_id] * (len(sequence) - (start_id + sample_length))
            )
            neg_segment = (
                [self.mask_token_id] * start_id
                + neg_segment
                + [self.mask_token_id] * (len(sequence) - (start_id + sample_length))
            )

        pad_len = self.max_len - len(sequence)
        masked_item_sequence = ([0] * pad_len + masked_item_sequence)[-self.max_len :]
        pos_items = ([0] * pad_len + sequence)[-self.max_len :]
        neg_items = ([0] * pad_len + neg_items)[-self.max_len :]
        masked_segment_sequence = ([0] * pad_len + masked_segment_sequence)[-self.max_len :]
        pos_segment = ([0] * pad_len + pos_segment)[-self.max_len :]
        neg_segment = ([0] * pad_len + neg_segment)[-self.max_len :]

        attributes: list[list[int]] = []
        for item_id in pos_items:
            attribute_vec = [0] * self.attribute_size
            for attr_id in self.item_id2attributes.get(str(item_id), []):
                attribute_vec[attr_id] = 1
            attributes.append(attribute_vec)

        return {
            "attributes": torch.tensor(attributes, dtype=torch.long),
            "masked_item_sequence": torch.tensor(masked_item_sequence, dtype=torch.long),
            "pos_items": torch.tensor(pos_items, dtype=torch.long),
            "neg_items": torch.tensor(neg_items, dtype=torch.long),
            "masked_segment_sequence": torch.tensor(masked_segment_sequence, dtype=torch.long),
            "pos_segment": torch.tensor(pos_segment, dtype=torch.long),
            "neg_segment": torch.tensor(neg_segment, dtype=torch.long),
        }
