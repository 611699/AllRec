import os
from functools import partial

import torch

from .base_tokenizer import TIGER_Tokenizer


def unified_train_collate(
    features: list,
    pad_token: int,
    ignored_label: int,
) -> dict:
    """Dynamically right-pad full user sequences at item granularity."""
    batch_size = len(features)
    lengths = torch.as_tensor(
        [int(torch.as_tensor(row["seq_lens"]).item()) for row in features],
        dtype=torch.long,
    )
    maximum_length = int(lengths.max().item())
    input_ids = torch.full(
        (batch_size, maximum_length),
        pad_token,
        dtype=torch.long,
    )
    attention_mask = torch.zeros_like(input_ids)
    labels = torch.full(
        (batch_size, maximum_length),
        ignored_label,
        dtype=torch.long,
    )

    for row_index, feature in enumerate(features):
        length = int(lengths[row_index].item())
        row_input_ids = torch.as_tensor(
            feature["input_ids"], dtype=torch.long
        ).view(-1)
        row_attention_mask = torch.as_tensor(
            feature["attention_mask"], dtype=torch.long
        ).view(-1)
        row_labels = torch.as_tensor(
            feature["labels"], dtype=torch.long
        ).view(-1)
        if not (
            row_input_ids.numel()
            == row_attention_mask.numel()
            == row_labels.numel()
            == length
        ):
            raise ValueError(
                "Malformed unified feature: input_ids, attention_mask, "
                "labels, and seq_lens must describe the same item count."
            )
        input_ids[row_index, :length] = row_input_ids
        attention_mask[row_index, :length] = row_attention_mask
        labels[row_index, :length] = row_labels

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "seq_lens": lengths,
    }


class TIGER_Qwen_Tokenizer(TIGER_Tokenizer):
    """TIGER SID tokenizer with slide-window or unified train samples."""

    _SUPPORTED_TRAIN_MODES = {"slide_window", "unified"}

    def __init__(self, config, dataset):
        self.train_sample_mode = str(
            config.get("tokenizer_datasets_mode", "slide_window")
        ).lower()
        if self.train_sample_mode not in self._SUPPORTED_TRAIN_MODES:
            raise ValueError(
                f"Unsupported tokenizer_datasets_mode={self.train_sample_mode!r}. "
                f"Expected one of {sorted(self._SUPPORTED_TRAIN_MODES)}."
            )
        super().__init__(config, dataset)
        if self.train_sample_mode == "unified":
            self.collate_fn["train"] = partial(
                unified_train_collate,
                pad_token=self.pad_token,
                ignored_label=self.ignored_label,
            )

    def tokenize_datasets(self, datasets: dict) -> dict:
        """Tokenize with a model-specific cache namespace."""
        from datasets import load_from_disk

        cache_name = (
            f"{self.train_sample_mode}_"
            f"eval_len{self.max_history_sequence_len}"
        )
        save_dir = os.path.join(
            self.dataset.cache_dir,
            "processed",
            "TIGER_Qwen",
            "tokenized_datasets",
            cache_name,
        )
        os.makedirs(save_dir, exist_ok=True)

        tokenized_datasets = {}
        for split, dataset in datasets.items():
            save_path = os.path.join(save_dir, split)
            if os.path.exists(save_path):
                tokenized_datasets[split] = load_from_disk(save_path)
                self.log(
                    f"[TIGER_Qwen_Tokenizer] Loaded cached {cache_name} "
                    f"{split} set from {save_path}"
                )
                continue

            tokenize_function = (
                self.unified_tokenize_function
                if split == "train" and self.train_sample_mode == "unified"
                else self.slide_window_tokenize_function
            )
            tokenized_datasets[split] = dataset.map(
                lambda example: tokenize_function(example, split),
                batched=True,
                batch_size=1,
                remove_columns=dataset.column_names,
                num_proc=None,
                desc=f"Tokenizing {split} set for TIGER_Qwen",
            )
            tokenized_datasets[split].save_to_disk(save_path)
            self.log(
                f"[TIGER_Qwen_Tokenizer] Saved {cache_name} {split} set "
                f"to {save_path}"
            )

        for dataset in tokenized_datasets.values():
            dataset.set_format(type="torch")
        return tokenized_datasets

    def unified_tokenize_function(self, example: dict, split: str) -> dict:
        """Return one full-sequence training row with all later items labeled."""
        if split != "train":
            return self.slide_window_tokenize_function(example, split)

        item_sequence = example["item_seq"][0]
        if len(item_sequence) < 2:
            raise ValueError(
                "TIGER_Qwen unified training requires at least two items per "
                "sequence."
            )

        item_ids = [self.item2id[item] for item in item_sequence]
        labels = [self.ignored_label] + item_ids[1:]
        return {
            "input_ids": [item_ids],
            "attention_mask": [[1] * len(item_ids)],
            "labels": [labels],
            "seq_lens": [len(item_ids)],
        }

    def _unified_train_collate(self, features: list) -> dict:
        return unified_train_collate(
            features,
            pad_token=self.pad_token,
            ignored_label=self.ignored_label,
        )
