import os
from numbers import Integral

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class SASRec_Tokenizer(AbstractTokenizer):
    """
    SASRec 的 tokenizer.

    复用 AllRec 公共的 item-id 序列 tokenization 逻辑, 并保持 SASRec 需要的左 padding.
    """

    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        self.item2id = dataset.item2id
        self.id2item = dataset.id_mapping["id2item"]

        # 直接使用 DataLoader 默认的 `default_collate`.
        self.collate_fn = {"train": None, "val": None, "test": None}

    def _init_tokenizer(self):
        # SASRec 直接建模 item id, 不需要额外词表初始化.
        return None

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    def _get_tokenized_cache_dir(self) -> str:
        cache_name = f"{self.config['tokenizer_datasets_mode']}_len{self.max_history_sequence_len}"
        cache_dir = os.path.join(
            self.dataset.cache_dir,
            "processed",
            "SASRec",
            cache_name,
        )
        os.makedirs(cache_dir, exist_ok=True)
        return cache_dir

    def _validate_cached_tokenized_dataset(self, tokenized_dataset, split: str) -> None:
        column_names = set(tokenized_dataset.column_names)
        required_columns = {"input_ids", "attention_mask", "labels", "seq_lens"}
        missing_columns = sorted(required_columns - column_names)
        if missing_columns:
            raise ValueError(
                "[Tokenizer] Found incompatible cached tokenized dataset for SASRec. "
                f"Split={split}, missing columns: {missing_columns}. "
                "Please delete/regenerate the SASRec tokenized cache."
            )

        if len(tokenized_dataset) > 0:
            sample = tokenized_dataset[0]
            input_ids = sample["input_ids"]
            attention_mask = sample["attention_mask"]
            labels = sample["labels"]
            seq_lens = sample["seq_lens"]
            if not isinstance(input_ids, list) or not isinstance(attention_mask, list) or not isinstance(labels, list):
                raise ValueError(
                    "[Tokenizer] Found malformed SASRec tokenized cache. "
                    f"Split={split}, expected list-like `input_ids`, `attention_mask`, and `labels`, "
                    f"got input_ids={type(input_ids).__name__}, attention_mask={type(attention_mask).__name__}, "
                    f"labels={type(labels).__name__}. "
                    "Please delete/regenerate the SASRec tokenized cache."
                )
            if not isinstance(seq_lens, Integral):
                raise ValueError(
                    "[Tokenizer] Found malformed SASRec tokenized cache. "
                    f"Split={split}, expected integer `seq_lens`, got seq_lens={type(seq_lens).__name__}. "
                    "Please delete/regenerate the SASRec tokenized cache."
                )
            if len(input_ids) != len(attention_mask):
                raise ValueError(
                    "[Tokenizer] Found malformed SASRec tokenized cache. "
                    f"Split={split}, len(input_ids)={len(input_ids)} != len(attention_mask)={len(attention_mask)}. "
                    "Please delete/regenerate the SASRec tokenized cache."
                )

    def tokenize_datasets(self, datasets: dict) -> dict:
        from datasets import load_from_disk

        tokenized_datasets = {}
        save_dir = self._get_tokenized_cache_dir()
        for split in datasets:
            save_path = os.path.join(save_dir, split)
            if os.path.exists(save_path):
                tokenized_dataset = load_from_disk(save_path)
                self._validate_cached_tokenized_dataset(tokenized_dataset, split)
                tokenized_datasets[split] = tokenized_dataset
                self.log(f"[Tokenizer] Loaded cached SASRec tokenized datasets from {save_path}")
                continue

            tokenize_function = (
                self.compression_tokenize_function
                if self.config["tokenizer_datasets_mode"] == "compression"
                else self.slide_window_tokenize_function
            )
            tokenized_dataset = datasets[split].map(
                lambda t: tokenize_function(t, split),
                batched=True,
                batch_size=1,
                remove_columns=datasets[split].column_names,
                num_proc=None,
                desc=f"Tokenizing {split} set",
            )
            tokenized_dataset.save_to_disk(save_path)
            tokenized_datasets[split] = tokenized_dataset
            self.log(f"[Tokenizer] Saved SASRec tokenized datasets to {save_path}")

        for split in datasets:
            tokenized_datasets[split].set_format(type="torch")

        return tokenized_datasets

    def _tokenize_first_n_items(self, item_seq: list) -> tuple:
        """
        SASRec 官方口径使用左 padding, 保证最近行为对齐到序列右侧.
        """
        input_ids = [self.item2id[item] for item in item_seq[:-1]]
        seq_lens = len(input_ids)
        pad_lens = self.max_history_sequence_len - seq_lens

        attention_mask = [0] * pad_lens + [1] * seq_lens
        input_ids = [0] * pad_lens + input_ids

        labels = [self.item2id[item] for item in item_seq[1:]]
        labels = [self.ignored_label] * pad_lens + labels

        return input_ids, attention_mask, labels, seq_lens

    def _tokenize_later_items(self, item_seq: list, pad_labels: bool = True) -> tuple:
        """
        SASRec 官方 sampler 采用左 padding + 右对齐窗口.
        """
        input_ids = [self.item2id[item] for item in item_seq[:-1]]
        seq_lens = len(input_ids)
        if seq_lens == 0:
            self.log(f"[Tokenizer] Warning: seq_lens is 0, item_seq: {item_seq}")
            self.log(f"[Tokenizer] input_ids: {input_ids}")

        labels = [self.ignored_label] * seq_lens
        labels[-1] = self.item2id[item_seq[-1]]

        pad_lens = self.max_history_sequence_len - seq_lens
        attention_mask = [0] * pad_lens + [1] * seq_lens
        input_ids = [0] * pad_lens + input_ids

        if pad_labels:
            labels = [self.ignored_label] * pad_lens + labels

        return input_ids, attention_mask, labels, seq_lens
