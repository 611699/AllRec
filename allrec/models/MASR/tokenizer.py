import hashlib
import json
import os
import random
from numbers import Integral

from datasets import load_from_disk

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class MASR_Tokenizer(AbstractTokenizer):
    """
    MASR 专用 tokenizer.

    设计约束:
    - 只支持 `slide_window`.
    - train:
      - 按作者官方 `create_training_instances` 语义切成长度不超过 `max_item_seq_len` 的文档窗口.
      - 每个窗口缓存 `dupe_factor` 份随机 Cloze 样本.
      - 再额外缓存 1 份 force-last 样本.
    - val/test:
      - 仅生成 force-last 样本.
    - 使用模型专用缓存, 避免与普通 next-item tokenized cache 混淆.
    """

    CACHE_VERSION = 2

    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        self.config = config
        self.dataset = dataset

        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]

        if self.config["tokenizer_datasets_mode"] != "slide_window":
            raise NotImplementedError(
                "MASR_Tokenizer only supports tokenizer_datasets_mode='slide_window'."
            )

        self.mask_token = dataset.n_items
        self.collate_fn = {"train": None, "val": None, "test": None}
        self.ignored_label = -100

        self._init_tokenizer(dataset)

    def _init_tokenizer(self, dataset: AbstractDataset):
        return None

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    @property
    def padding_token(self):
        return 0

    @property
    def vocab_size(self) -> int:
        # item id 0 是 [PAD], 额外再保留 1 个 [MASK] token.
        return self.dataset.n_items + 1

    def _get_tokenized_cache_dir(self) -> str:
        cache_name = (
            f"{self.config['tokenizer_datasets_mode']}_len{self.max_history_sequence_len}"
            f"_mlm{self.config['masked_lm_prob']}_mask{self.config['mask_prob']}"
            f"_dup{self.config['dupe_factor']}_pred{self.config['max_predictions_per_seq']}"
            f"_stride{self.config['prop_sliding_window']}_seed{self.config['rand_seed']}"
        )
        cache_dir = os.path.join(
            self.dataset.cache_dir,
            "processed",
            "MASR",
            "tokenized_datasets",
            cache_name,
        )
        os.makedirs(cache_dir, exist_ok=True)
        return cache_dir

    def _cache_metadata(self) -> dict:
        return {
            "cache_version": self.CACHE_VERSION,
            "model": "MASR",
            "tokenizer_datasets_mode": self.config["tokenizer_datasets_mode"],
            "max_item_seq_len": self.max_history_sequence_len,
            "masked_lm_prob": self.config["masked_lm_prob"],
            "mask_prob": self.config["mask_prob"],
            "dupe_factor": self.config["dupe_factor"],
            "max_predictions_per_seq": self.config["max_predictions_per_seq"],
            "prop_sliding_window": self.config["prop_sliding_window"],
            "rand_seed": self.config["rand_seed"],
            "train_policy": "allrec_bert4rec_windows_plus_dupe_random_cloze_plus_force_last",
            "eval_policy": "force_last_only",
        }

    def _validate_or_write_cache_metadata(self, cache_dir: str) -> None:
        meta_path = os.path.join(cache_dir, "tokenizer_meta.json")
        expected = self._cache_metadata()
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                if json.load(f) != expected:
                    raise ValueError("MASR tokenized cache metadata differs from current settings.")
            return

        with open(meta_path, "w") as f:
            json.dump(expected, f, indent=4, ensure_ascii=False)

    def _validate_cached_tokenized_dataset(self, tokenized_dataset, split: str) -> None:
        column_names = set(tokenized_dataset.column_names)
        required_columns = {"input_ids", "attention_mask", "labels", "seq_lens"}
        missing_columns = sorted(required_columns - column_names)
        if missing_columns:
            raise ValueError(
                "[Tokenizer] Found incompatible cached tokenized dataset for MASR. "
                f"Split={split}, missing columns: {missing_columns}. "
                "Please delete/regenerate the MASR tokenized cache."
            )

        if len(tokenized_dataset) == 0:
            return

        sample = tokenized_dataset[0]
        input_ids = sample["input_ids"]
        attention_mask = sample["attention_mask"]
        labels = sample["labels"]
        seq_lens = sample["seq_lens"]
        if not isinstance(input_ids, list) or not isinstance(attention_mask, list) or not isinstance(labels, list):
            raise ValueError(
                "[Tokenizer] Found malformed MASR tokenized cache. "
                f"Split={split}, expected list-like columns, got "
                f"input_ids={type(input_ids).__name__}, "
                f"attention_mask={type(attention_mask).__name__}, "
                f"labels={type(labels).__name__}. "
                "Please delete/regenerate the MASR tokenized cache."
            )
        if not isinstance(seq_lens, Integral):
            raise ValueError(
                "[Tokenizer] Found malformed MASR tokenized cache. "
                f"Split={split}, expected integer `seq_lens`, got {type(seq_lens).__name__}. "
                "Please delete/regenerate the MASR tokenized cache."
            )
        if len(input_ids) != self.max_history_sequence_len or len(attention_mask) != self.max_history_sequence_len:
            raise ValueError(
                "[Tokenizer] Found malformed MASR tokenized cache. "
                f"Split={split}, expected padded input length {self.max_history_sequence_len}. "
                "Please delete/regenerate the MASR tokenized cache."
            )

    def tokenize_datasets(self, datasets: dict) -> dict:
        tokenized_datasets = {}
        cache_dir = self._get_tokenized_cache_dir()

        self._validate_or_write_cache_metadata(cache_dir)
        for split in datasets:
            save_path = os.path.join(cache_dir, split)
            if os.path.exists(save_path):
                tokenized_datasets[split] = load_from_disk(save_path)
                self.log(f"[Tokenizer] Loaded cached MASR tokenized datasets from {save_path}")
                continue

            tokenized_dataset = datasets[split].map(
                lambda t: self.slide_window_tokenize_function(t, split),
                batched=True,
                batch_size=1,
                remove_columns=datasets[split].column_names,
                num_proc=None,
                desc=f"Tokenizing {split} set",
            )
            tokenized_dataset.save_to_disk(save_path)
            tokenized_datasets[split] = tokenized_dataset
            self._validate_or_write_cache_metadata(cache_dir)
            self.log(f"[Tokenizer] Saved MASR tokenized datasets to {save_path}")

        for split in datasets:
            self._validate_cached_tokenized_dataset(tokenized_datasets[split], split)
            tokenized_datasets[split].set_format(type="torch")

        return tokenized_datasets

    def _make_rng(
        self,
        split: str,
        user: str,
        window_start: int,
        window_end: int,
        sample_kind: str,
        dup_idx: int = 0,
    ) -> random.Random:
        text = (
            f"{self.config['rand_seed']}|{split}|{user}|"
            f"{window_start}|{window_end}|{sample_kind}|{dup_idx}|{self.max_history_sequence_len}"
        )
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
        return random.Random(seed)

    def _pad_sequence(self, input_ids: list[int], attention_mask: list[int], labels: list[int], pad_labels: bool) -> tuple:
        seq_lens = len(input_ids)
        pad_lens = self.max_history_sequence_len - seq_lens
        input_ids = input_ids + [self.padding_token] * pad_lens
        attention_mask = attention_mask + [0] * pad_lens
        if pad_labels:
            labels = labels + [self.ignored_label] * pad_lens
        return input_ids, attention_mask, labels, seq_lens

    def _mask_token_id(self, original_item_id: int, rng: random.Random) -> int:
        if rng.random() < self.config["mask_prob"]:
            return self.mask_token
        if rng.random() < 0.5:
            return original_item_id
        return rng.randint(1, self.dataset.n_items - 1)

    def _build_force_last_sample(self, item_seq: list[str], pad_labels: bool) -> tuple:
        input_ids = [self.item2id[item] for item in item_seq]
        input_ids[-1] = self.mask_token
        attention_mask = [1] * len(item_seq)

        target_id = self.item2id[item_seq[-1]]
        labels = [self.ignored_label] * len(item_seq)
        labels[-1] = target_id

        input_ids, attention_mask, labels, seq_lens = self._pad_sequence(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            pad_labels=pad_labels,
        )
        if not pad_labels:
            labels = [target_id]
        return input_ids, attention_mask, labels, seq_lens

    def _build_random_cloze_sample(
        self,
        item_seq: list[str],
        user: str,
        window_start: int,
        window_end: int,
        dup_idx: int,
    ) -> tuple:
        token_ids = [self.item2id[item] for item in item_seq]
        seq_lens = len(token_ids)
        if seq_lens <= 0:
            raise ValueError("Random Cloze sample requires non-empty sequence.")

        rng = self._make_rng(
            split="train",
            user=user,
            window_start=window_start,
            window_end=window_end,
            sample_kind="random_cloze",
            dup_idx=dup_idx,
        )
        cand_positions = list(range(seq_lens))
        rng.shuffle(cand_positions)

        num_to_predict = max(1, int(round(seq_lens * self.config["masked_lm_prob"])))
        num_to_predict = min(num_to_predict, self.config["max_predictions_per_seq"])
        num_to_predict = min(len(cand_positions), num_to_predict)

        input_ids = list(token_ids)
        attention_mask = [1] * seq_lens
        labels = [self.ignored_label] * seq_lens

        for pos in sorted(cand_positions[:num_to_predict]):
            labels[pos] = token_ids[pos]
            input_ids[pos] = self._mask_token_id(token_ids[pos], rng)

        return self._pad_sequence(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            pad_labels=True,
        )

    def _build_training_windows(self, item_seq: list[str]) -> list[tuple[int, int, list[str]]]:
        max_num_tokens = self.max_history_sequence_len
        if len(item_seq) <= max_num_tokens:
            return [(0, len(item_seq) - 1, item_seq)]

        prop_sliding_window = self.config["prop_sliding_window"]
        if prop_sliding_window == -1.0:
            sliding_step = max_num_tokens
        else:
            sliding_step = int(prop_sliding_window * max_num_tokens)
            if sliding_step <= 0:
                raise ValueError(
                    "MASR official sliding window requires "
                    "int(prop_sliding_window * max_item_seq_len) >= 1."
                )

        begin_indices = list(range(len(item_seq) - max_num_tokens, 0, -sliding_step))
        begin_indices.append(0)
        begin_indices = begin_indices[::-1]

        windows = []
        for start_idx in begin_indices:
            cur_seq = item_seq[start_idx:start_idx + max_num_tokens]
            windows.append((start_idx, start_idx + len(cur_seq) - 1, cur_seq))
        return windows

    def slide_window_tokenize_function(self, example: dict, split: str) -> dict:
        item_seq = example["item_seq"][0]
        if not item_seq:
            raise ValueError("MASR requires a non-empty item sequence.")
        user = example["user"][0]

        all_input_ids = []
        all_attention_mask = []
        all_labels = []
        all_seq_lens = []

        if split == "train":
            for start_idx, end_idx, cur_seq in self._build_training_windows(item_seq):
                for dup_idx in range(self.config["dupe_factor"]):
                    input_ids, attention_mask, labels, seq_lens = self._build_random_cloze_sample(
                        item_seq=cur_seq,
                        user=user,
                        window_start=start_idx,
                        window_end=end_idx,
                        dup_idx=dup_idx,
                    )
                    all_input_ids.append(input_ids)
                    all_attention_mask.append(attention_mask)
                    all_labels.append(labels)
                    all_seq_lens.append(seq_lens)

                input_ids, attention_mask, labels, seq_lens = self._build_force_last_sample(
                    item_seq=cur_seq,
                    pad_labels=True,
                )
                all_input_ids.append(input_ids)
                all_attention_mask.append(attention_mask)
                all_labels.append(labels)
                all_seq_lens.append(seq_lens)
        else:
            tail_seq = item_seq[-self.max_history_sequence_len:]
            input_ids, attention_mask, labels, seq_lens = self._build_force_last_sample(
                item_seq=tail_seq,
                pad_labels=False,
            )
            all_input_ids.append(input_ids)
            all_attention_mask.append(attention_mask)
            all_labels.append(labels)
            all_seq_lens.append(seq_lens)

        return {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_mask,
            "labels": all_labels,
            "seq_lens": all_seq_lens,
        }
