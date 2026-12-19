import os
from logging import getLogger

from datasets import load_from_disk

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class HSTU_Tokenizer(AbstractTokenizer):
    """
    HSTU 专用 tokenizer.

    兼容 AllRec 的 `slide_window` / `compression` 两种训练打包方式,
    并在公共 item 序列之外额外缓存 timestamps / ratings / target_timestamp。
    """

    def __init__(self, config: dict, dataset: AbstractDataset):
        super(HSTU_Tokenizer, self).__init__(config, dataset)
        self.config = config
        self.dataset = dataset
        self.logger = getLogger()

        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]

        self._init_tokenizer(dataset)
        self.ignored_label = -100

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    @property
    def padding_token(self):
        return 0

    def _init_tokenizer(self, dataset: AbstractDataset):
        if not hasattr(dataset, "get_hstu_user_side_info"):
            raise ValueError(
                "HSTU dataset must provide get_hstu_user_side_info(). "
                "Please ensure get_dataset() resolved allrec.models.HSTU.dataset.AmazonReviews2014."
            )

        self.user_side_info, self.side_stats = dataset.get_hstu_user_side_info()
        self.log(
            "[Tokenizer] HSTU side stats: "
            f"missing_timestamp_count={self.side_stats['missing_timestamp_count']}, "
            f"missing_rating_count={self.side_stats['missing_rating_count']}, "
            f"sequence_mismatch_count={self.side_stats['sequence_mismatch_count']}"
        )

        if self.config["tokenizer_datasets_mode"] not in {"slide_window", "compression"}:
            raise NotImplementedError(
                "HSTU_Tokenizer currently only supports tokenizer_datasets_mode in "
                "{'slide_window', 'compression'}."
            )

    def _get_user_side_sequence(self, user: str, item_seq: list) -> tuple[list, list]:
        side = self.user_side_info[user]
        full_item_seq = side["item_seq"]
        seq_len = len(item_seq)
        if full_item_seq[:seq_len] != item_seq:
            raise ValueError(
                f"HSTU side cache prefix mismatch for user {user}: "
                f"expected prefix len {seq_len}."
            )
        return side["timestamps"][:seq_len], side["ratings"][:seq_len]

    def tokenize_datasets(self, datasets: dict) -> dict:
        tokenized_datasets = {}
        cache_name = (
            f"{self.config['tokenizer_datasets_mode']}_len{self.max_history_sequence_len}"
        )
        save_dir = os.path.join(
            self.dataset.cache_dir,
            "processed",
            "HSTU",
            "tokenized_datasets",
            cache_name,
        )
        os.makedirs(save_dir, exist_ok=True)

        for split in datasets:
            save_path = os.path.join(save_dir, split)
            if os.path.exists(save_path):
                tokenized_datasets[split] = load_from_disk(save_path)
                self.log(
                    f"[Tokenizer] Loaded cached {cache_name} tokenized datasets from {save_path}"
                )
                continue

            tokenize_function = (
                self.compression_tokenize_function
                if self.config["tokenizer_datasets_mode"] == "compression"
                else self.slide_window_tokenize_function
            )
            tokenized_datasets[split] = datasets[split].map(
                lambda t: tokenize_function(t, split),
                batched=True,
                batch_size=1,
                remove_columns=datasets[split].column_names,
                num_proc=None,
                desc=f"Tokenizing {split} set",
            )
            tokenized_datasets[split].save_to_disk(save_path)
            self.log(
                f"[Tokenizer] Saved {cache_name} tokenized datasets to {save_path}"
            )

        for split in datasets:
            tokenized_datasets[split].set_format(type="torch")

        return tokenized_datasets

    def _tokenize_window(
        self,
        item_seq: list,
        timestamp_seq: list,
        rating_seq: list,
        split: str,
    ) -> tuple[list, list, list, int, list, list, int, int, int]:
        """
        把单个窗口转成 HSTU 需要的训练/评测字段.

        `item_seq / timestamp_seq / rating_seq` 都是长度为 n+1 的窗口, 最后一个元素为监督目标.
        """
        input_ids = [self.item2id[item] for item in item_seq[:-1]]
        seq_lens = len(input_ids)
        attention_mask = [1] * seq_lens

        labels = [self.ignored_label] * seq_lens
        target_id = self.item2id[item_seq[-1]]
        target_timestamp = int(timestamp_seq[-1])
        target_rating = int(rating_seq[-1])
        labels[-1] = target_id

        input_timestamps = [int(x) for x in timestamp_seq[:-1]]
        input_ratings = [int(x) for x in rating_seq[:-1]]

        pad_lens = self.max_history_sequence_len - seq_lens
        input_ids.extend([0] * pad_lens)
        attention_mask.extend([0] * pad_lens)
        input_timestamps.extend([0] * pad_lens)
        input_ratings.extend([0] * pad_lens)

        if split == "train":
            labels.extend([self.ignored_label] * pad_lens)
        else:
            labels = [target_id]

        return (
            input_ids,
            attention_mask,
            labels,
            seq_lens,
            input_timestamps,
            input_ratings,
            target_id,
            target_timestamp,
            target_rating,
        )

    def _tokenize_first_n_items(
        self,
        item_seq: list,
        timestamp_seq: list,
        rating_seq: list,
    ) -> tuple[list, list, list, int, list, list, int, int, int]:
        """
        compression 模式的首窗口:
        对窗口内每个有效位置都做 next-item 监督.
        """
        input_ids = [self.item2id[item] for item in item_seq[:-1]]
        seq_lens = len(input_ids)
        attention_mask = [1] * seq_lens
        labels = [self.item2id[item] for item in item_seq[1:]]

        input_timestamps = [int(x) for x in timestamp_seq[:-1]]
        input_ratings = [int(x) for x in rating_seq[:-1]]
        target_id = self.item2id[item_seq[-1]]
        target_timestamp = int(timestamp_seq[-1])
        target_rating = int(rating_seq[-1])

        pad_lens = self.max_history_sequence_len - seq_lens
        input_ids.extend([0] * pad_lens)
        attention_mask.extend([0] * pad_lens)
        labels.extend([self.ignored_label] * pad_lens)
        input_timestamps.extend([0] * pad_lens)
        input_ratings.extend([0] * pad_lens)

        return (
            input_ids,
            attention_mask,
            labels,
            seq_lens,
            input_timestamps,
            input_ratings,
            target_id,
            target_timestamp,
            target_rating,
        )

    def compression_tokenize_function(self, example: dict, split: str) -> dict:
        max_item_seq_len = self.config["max_item_seq_len"]
        user = example["user"][0]
        item_seq = example["item_seq"][0]
        timestamp_seq, rating_seq = self._get_user_side_sequence(user, item_seq)

        all_input_ids = []
        all_attention_mask = []
        all_labels = []
        all_seq_lens = []
        all_timestamps = []
        all_ratings = []
        all_target_ids = []
        all_target_timestamps = []
        all_target_ratings = []

        if split == "train":
            n_return_examples = max(len(item_seq) - max_item_seq_len, 1)

            head_end = min(len(item_seq), max_item_seq_len + 1)
            head_items = item_seq[:head_end]
            head_timestamps = timestamp_seq[:head_end]
            head_ratings = rating_seq[:head_end]
            (
                input_ids,
                attention_mask,
                labels,
                seq_lens,
                input_timestamps,
                input_ratings,
                target_id,
                target_timestamp,
                target_rating,
            ) = self._tokenize_first_n_items(
                head_items,
                head_timestamps,
                head_ratings,
            )
            all_input_ids.append(input_ids)
            all_attention_mask.append(attention_mask)
            all_labels.append(labels)
            all_seq_lens.append(seq_lens)
            all_timestamps.append(input_timestamps)
            all_ratings.append(input_ratings)
            all_target_ids.append(target_id)
            all_target_timestamps.append(target_timestamp)
            all_target_ratings.append(target_rating)

            for i in range(1, n_return_examples):
                cur_items = item_seq[i : i + max_item_seq_len + 1]
                cur_timestamps = timestamp_seq[i : i + max_item_seq_len + 1]
                cur_ratings = rating_seq[i : i + max_item_seq_len + 1]
                (
                    input_ids,
                    attention_mask,
                    labels,
                    seq_lens,
                    input_timestamps,
                    input_ratings,
                    target_id,
                    target_timestamp,
                    target_rating,
                ) = self._tokenize_window(
                    cur_items,
                    cur_timestamps,
                    cur_ratings,
                    split=split,
                )
                all_input_ids.append(input_ids)
                all_attention_mask.append(attention_mask)
                all_labels.append(labels)
                all_seq_lens.append(seq_lens)
                all_timestamps.append(input_timestamps)
                all_ratings.append(input_ratings)
                all_target_ids.append(target_id)
                all_target_timestamps.append(target_timestamp)
                all_target_ratings.append(target_rating)
        else:
            tail_seq = item_seq[-(max_item_seq_len + 1) :]
            tail_timestamps = timestamp_seq[-(max_item_seq_len + 1) :]
            tail_ratings = rating_seq[-(max_item_seq_len + 1) :]
            (
                input_ids,
                attention_mask,
                labels,
                seq_lens,
                input_timestamps,
                input_ratings,
                target_id,
                target_timestamp,
                target_rating,
            ) = self._tokenize_window(
                tail_seq,
                tail_timestamps,
                tail_ratings,
                split=split,
            )
            all_input_ids.append(input_ids)
            all_attention_mask.append(attention_mask)
            all_labels.append(labels)
            all_seq_lens.append(seq_lens)
            all_timestamps.append(input_timestamps)
            all_ratings.append(input_ratings)
            all_target_ids.append(target_id)
            all_target_timestamps.append(target_timestamp)
            all_target_ratings.append(target_rating)

        return {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_mask,
            "labels": all_labels,
            "seq_lens": all_seq_lens,
            "timestamps": all_timestamps,
            "ratings": all_ratings,
            "target_ids": all_target_ids,
            "target_timestamps": all_target_timestamps,
            "target_ratings": all_target_ratings,
        }

    def slide_window_tokenize_function(self, example: dict, split: str) -> dict:
        max_item_seq_len = self.config["max_item_seq_len"]
        user = example["user"][0]
        item_seq = example["item_seq"][0]
        timestamp_seq, rating_seq = self._get_user_side_sequence(user, item_seq)

        all_input_ids = []
        all_attention_mask = []
        all_labels = []
        all_seq_lens = []
        all_timestamps = []
        all_ratings = []
        all_target_ids = []
        all_target_timestamps = []
        all_target_ratings = []

        if split == "train":
            for i in range(1, len(item_seq)):
                start_idx = max(0, i - max_item_seq_len)
                cur_items = item_seq[start_idx : i + 1]
                cur_timestamps = timestamp_seq[start_idx : i + 1]
                cur_ratings = rating_seq[start_idx : i + 1]

                (
                    input_ids,
                    attention_mask,
                    labels,
                    seq_lens,
                    input_timestamps,
                    input_ratings,
                    target_id,
                    target_timestamp,
                    target_rating,
                ) = self._tokenize_window(
                    cur_items,
                    cur_timestamps,
                    cur_ratings,
                    split=split,
                )
                all_input_ids.append(input_ids)
                all_attention_mask.append(attention_mask)
                all_labels.append(labels)
                all_seq_lens.append(seq_lens)
                all_timestamps.append(input_timestamps)
                all_ratings.append(input_ratings)
                all_target_ids.append(target_id)
                all_target_timestamps.append(target_timestamp)
                all_target_ratings.append(target_rating)
        else:
            start_idx = max(0, len(item_seq) - (max_item_seq_len + 1))
            cur_items = item_seq[start_idx:]
            cur_timestamps = timestamp_seq[start_idx:]
            cur_ratings = rating_seq[start_idx:]
            (
                input_ids,
                attention_mask,
                labels,
                seq_lens,
                input_timestamps,
                input_ratings,
                target_id,
                target_timestamp,
                target_rating,
            ) = self._tokenize_window(
                cur_items,
                cur_timestamps,
                cur_ratings,
                split=split,
            )
            all_input_ids.append(input_ids)
            all_attention_mask.append(attention_mask)
            all_labels.append(labels)
            all_seq_lens.append(seq_lens)
            all_timestamps.append(input_timestamps)
            all_ratings.append(input_ratings)
            all_target_ids.append(target_id)
            all_target_timestamps.append(target_timestamp)
            all_target_ratings.append(target_rating)

        return {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_mask,
            "labels": all_labels,
            "seq_lens": all_seq_lens,
            "timestamps": all_timestamps,
            "ratings": all_ratings,
            "target_ids": all_target_ids,
            "target_timestamps": all_target_timestamps,
            "target_ratings": all_target_ratings,
        }
