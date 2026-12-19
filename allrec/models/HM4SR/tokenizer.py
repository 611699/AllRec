"""Multimodal feature preparation and sequence tokenization for HM4SR."""

from __future__ import annotations

import json
import math
import os

import torch

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class HM4SR_Tokenizer(AbstractTokenizer):
    """Prepare ID/text/image/category/time inputs used by HM4SR."""

    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        if config.get("split") not in {"leave_one_out", "last_out_out"}:
            raise ValueError("HM4SR requires chronological leave-one-out splitting.")
        if config.get("tokenizer_datasets_mode") != "slide_window":
            raise ValueError(
                "HM4SR requires tokenizer_datasets_mode='slide_window' so each "
                "row has one next-item target."
            )
        if not hasattr(dataset, "all_timestamp_seqs"):
            raise NotImplementedError(
                "HM4SR currently supports AmazonReviews2014 through its "
                "model-local timestamp adapter."
            )
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]
        self._init_tokenizer()

    @property
    def max_history_sequence_len(self) -> int:
        return int(self.config["max_item_seq_len"])

    @property
    def padding_token(self) -> int:
        return 0

    @property
    def cache_dir(self) -> str:
        return os.path.join(self.dataset.cache_dir, "processed", "HM4SR")

    def _init_tokenizer(self):
        feature_dir = os.path.join(self.dataset.cache_dir, "processed")
        text = torch.as_tensor(
            self._encode_text_embs(self.dataset, feature_dir), dtype=torch.float32
        )
        image = torch.as_tensor(
            self._encode_img_embs(self.dataset, feature_dir), dtype=torch.float32
        )
        expected = self.dataset.n_items - 1
        if text.ndim != 2 or text.size(0) != expected:
            raise ValueError(
                f"HM4SR expected {expected} text embeddings, got {tuple(text.shape)}."
            )
        if image.ndim != 2 or image.size(0) != expected:
            raise ValueError(
                f"HM4SR expected {expected} image embeddings, got {tuple(image.shape)}."
            )
        self.text_embeddings = torch.cat(
            [torch.zeros(1, text.size(1), dtype=text.dtype), text], dim=0
        )
        self.image_embeddings = torch.cat(
            [torch.zeros(1, image.size(1), dtype=image.dtype), image], dim=0
        )
        self.item_category_targets, self.category_count = (
            self._build_item_category_targets()
        )
        self.interval_vocab_size = self._calculate_interval_vocab_size()

    @staticmethod
    def _category_values(meta: object) -> list[str]:
        if not isinstance(meta, dict):
            return []
        categories = meta.get("categories", [])
        if not isinstance(categories, list) or not categories:
            return []
        first_path = categories[0] if isinstance(categories[0], list) else categories
        return [str(value) for value in first_path if str(value).strip()]

    def _build_item_category_targets(self) -> tuple[torch.Tensor, int]:
        all_meta = getattr(self.dataset, "item2allmeta", None) or {}
        item_categories = []
        vocabulary = set()
        for item_id in range(1, self.dataset.n_items):
            raw_item = self.id2item[item_id]
            values = self._category_values(all_meta.get(raw_item))
            item_categories.append(values)
            vocabulary.update(values)

        category_names = sorted(vocabulary)
        if not category_names:
            category_names = ["[UNKNOWN]"]
        category2id = {name: index for index, name in enumerate(category_names)}
        targets = torch.zeros(
            self.dataset.n_items, len(category_names), dtype=torch.float32
        )
        for item_id, values in enumerate(item_categories, start=1):
            if values:
                targets[item_id, [category2id[value] for value in values]] = 1.0
            elif "[UNKNOWN]" in category2id:
                targets[item_id, category2id["[UNKNOWN]"]] = 1.0
        return targets, len(category_names)

    def _calculate_interval_vocab_size(self) -> int:
        max_interval = 0
        for values in self.dataset.all_timestamp_seqs.values():
            for previous, current in zip(values, values[1:]):
                max_interval = max(max_interval, max(0, int(current) - int(previous)))
        scale = float(self.config["interval_scale"])
        return int(math.floor(scale * math.log2(max_interval + 1))) + 1

    def _format_example(self, history, timestamps, target):
        if not history:
            raise ValueError("HM4SR cannot predict from an empty history.")
        history = history[-self.max_history_sequence_len :]
        timestamps = timestamps[-self.max_history_sequence_len :]
        padding = self.max_history_sequence_len - len(history)
        return (
            history + [self.padding_token] * padding,
            [1] * len(history) + [0] * padding,
            [target],
            len(history),
            timestamps + [0] * padding,
        )

    def _tokenize_sequence(self, example: dict, split: str) -> dict:
        raw_items = example["item_seq"][0]
        timestamps = [int(value) for value in example["timestamp_seq"][0]]
        item_ids = [self.item2id[item] for item in raw_items]
        if len(item_ids) != len(timestamps):
            raise ValueError("HM4SR received misaligned item and timestamp sequences.")

        rows = []
        if split == "train":
            for target_index in range(1, len(item_ids)):
                start = max(0, target_index - self.max_history_sequence_len)
                rows.append(
                    self._format_example(
                        item_ids[start:target_index],
                        timestamps[start:target_index],
                        item_ids[target_index],
                    )
                )
        else:
            rows.append(
                self._format_example(item_ids[:-1], timestamps[:-1], item_ids[-1])
            )

        input_ids, attention_mask, labels, seq_lens, time_values = zip(*rows)
        return {
            "input_ids": list(input_ids),
            "attention_mask": list(attention_mask),
            "labels": list(labels),
            "seq_lens": list(seq_lens),
            "timestamps": list(time_values),
        }

    def tokenize_datasets(self, datasets: dict) -> dict:
        from datasets import load_from_disk

        tokenized = {}
        os.makedirs(self.cache_dir, exist_ok=True)
        prefix = (
            f"tokenized_slide_window_len{self.max_history_sequence_len}"
            f"_items{self.dataset.n_items - 1}"
        )
        mapping_path = os.path.join(self.cache_dir, f"{prefix}_mapping.json")
        current_mapping = self.dataset.id_mapping["id2item"]
        if os.path.exists(mapping_path):
            with open(mapping_path, "r", encoding="utf-8") as file:
                cached_mapping = json.load(file)
            if cached_mapping != current_mapping:
                raise ValueError(
                    f"HM4SR token cache mapping mismatch at {mapping_path}; "
                    "move the stale HM4SR cache aside and rerun."
                )
        else:
            with open(mapping_path, "w", encoding="utf-8") as file:
                json.dump(current_mapping, file, ensure_ascii=False)

        required = {
            "input_ids",
            "attention_mask",
            "labels",
            "seq_lens",
            "timestamps",
        }
        for split, split_dataset in datasets.items():
            save_path = os.path.join(self.cache_dir, f"{prefix}_{split}")
            if os.path.exists(save_path):
                tokenized[split] = load_from_disk(save_path)
                self.log(f"[HM4SR] Loaded tokenized {split} split from {save_path}")
            else:
                tokenized[split] = split_dataset.map(
                    lambda batch: self._tokenize_sequence(batch, split),
                    batched=True,
                    batch_size=1,
                    remove_columns=split_dataset.column_names,
                    num_proc=None,
                    desc=f"Tokenizing HM4SR {split} set",
                )
                tokenized[split].save_to_disk(save_path)
                self.log(f"[HM4SR] Saved tokenized {split} split to {save_path}")
            missing = required.difference(tokenized[split].column_names)
            if missing:
                raise ValueError(
                    f"Stale HM4SR token cache at {save_path}; missing {sorted(missing)}."
                )
            tokenized[split].set_format(type="torch")
        return tokenized
