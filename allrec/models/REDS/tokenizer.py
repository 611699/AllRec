"""REDS 的独立下一物品窗口与训练频率统计。"""
import os

import torch
from datasets import load_from_disk

from allrec.tokenizer import AbstractTokenizer


class REDS_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config["tokenizer_datasets_mode"] != "slide_window":
            raise ValueError("REDS requires slide_window: one next-item label per prefix.")
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]
        self._init_tokenizer()

    @property
    def max_history_sequence_len(self):
        return int(self.config["max_item_seq_len"])

    @property
    def padding_token(self):
        return 0

    def _init_tokenizer(self):
        # 使用真正的训练切分，包含训练目标，但排除验证/测试目标。
        # 先统计原始交互，避免前缀窗口展开导致早期物品被重复计数。
        self.item_freq = torch.zeros(self.dataset.n_items, dtype=torch.long)
        for example in self.dataset.split()["train"]:
            for item in example["item_seq"]:
                item_id = self.item2id[item]
                if item_id != 0:
                    self.item_freq[item_id] += 1

    def slide_window_tokenize_function(self, example, split):
        sequence = example["item_seq"][0]
        result = {"input_ids": [], "attention_mask": [], "labels": [], "seq_lens": []}
        targets = range(1, len(sequence)) if split == "train" else [len(sequence) - 1]
        for target in targets:
            if target < 1:
                continue
            history = sequence[max(0, target - self.max_history_sequence_len):target]
            ids = [self.item2id[item] for item in history]
            length = len(ids)
            padding = self.max_history_sequence_len - length
            result["input_ids"].append(ids + [0] * padding)
            result["attention_mask"].append([1] * length + [0] * padding)
            # 所有切分统一为 [B, 1]，与检索邻居的标签索引一一对应。
            result["labels"].append([self.item2id[sequence[target]]])
            result["seq_lens"].append(length)
        return result

    def tokenize_datasets(self, datasets):
        # 放入模型专属目录，避免与公共 slide_window 的 [B, L] 标签缓存混用。
        cache_name = f"slide_window_len{self.max_history_sequence_len}"
        root = os.path.join(self.dataset.cache_dir, "processed", "REDS", "tokenized_datasets", cache_name)
        os.makedirs(root, exist_ok=True)
        tokenized = {}
        for split, dataset in datasets.items():
            path = os.path.join(root, split)
            if os.path.exists(path):
                tokenized[split] = load_from_disk(path)
                self.log(f"[REDS Tokenizer] Loaded {split} cache from {path}")
            else:
                tokenized[split] = dataset.map(
                    lambda examples: self.slide_window_tokenize_function(examples, split),
                    batched=True,
                    batch_size=1,
                    remove_columns=dataset.column_names,
                    num_proc=None,
                    desc=f"Tokenizing REDS {split}",
                )
                tokenized[split].save_to_disk(path)
                self.log(f"[REDS Tokenizer] Saved {split} cache to {path}")
            tokenized[split].set_format(type="torch")
        return tokenized
