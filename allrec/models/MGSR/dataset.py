"""MGSR-specific Amazon adapter retaining interaction timestamps.

The shared AllRec Amazon dataset intentionally stores only ordered item
sequences. MGSR uses temporal behavior statistics and time-interval embeddings,
so this model-local subclass restores timestamps without changing the shared
dataset scaffold.
"""

from __future__ import annotations

import json
import os

from datasets import Dataset

from allrec.datasets.AmazonReviews2014.dataset import (
    AmazonReviews2014 as AllRecAmazonReviews2014,
)


class AmazonReviews2014(AllRecAmazonReviews2014):
    """The standard Amazon leave-one-out data plus aligned Unix timestamps."""

    def __init__(self, config: dict):
        super().__init__(config)
        self.all_timestamp_seqs = self._load_or_build_timestamp_sequences()

    @property
    def _mgsr_cache_dir(self) -> str:
        return os.path.join(self.cache_dir, "processed", "MGSR")

    def _timestamp_cache_path(self) -> str:
        return os.path.join(self._mgsr_cache_dir, "amazon_interaction_timestamps.json")

    def _timestamp_cache_is_valid(self, timestamps: dict, item_sequences: dict) -> bool:
        if not isinstance(timestamps, dict) or not isinstance(item_sequences, dict):
            return False
        if item_sequences != self.all_item_seqs:
            return False
        if timestamps.keys() != self.all_item_seqs.keys():
            return False
        return all(
            len(timestamps[user]) == len(items)
            for user, items in self.all_item_seqs.items()
        )

    def _load_or_build_timestamp_sequences(self) -> dict:
        cache_path = self._timestamp_cache_path()
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as file:
                    payload = json.load(file)
                timestamps = payload.get("timestamps", {})
                item_sequences = payload.get("item_sequences", {})
                if self._timestamp_cache_is_valid(timestamps, item_sequences):
                    self.log(f"[MGSR] Loaded timestamp sequences from {cache_path}")
                    return timestamps
                self.log(
                    "[MGSR] Timestamp cache does not match current item sequences; rebuilding.",
                    level="warning",
                )
            except (OSError, ValueError, TypeError) as error:
                self.log(
                    f"[MGSR] Failed to read timestamp cache ({error}); rebuilding.",
                    level="warning",
                )

        reviews_path = os.path.join(
            self.cache_dir, "raw", f"reviews_{self.category}_5.json.gz"
        )
        if not os.path.exists(reviews_path):
            reviews_path = self._download_raw(
                os.path.join(self.cache_dir, "raw"), type="reviews"
            )

        rows_by_user = {}
        valid_users = set(self.all_item_seqs)
        valid_items = set(self.item2id)
        for record in self._parse_gz(reviews_path):
            user = record.get("reviewerID")
            item = record.get("asin")
            if user in valid_users and item in valid_items:
                rows_by_user.setdefault(user, []).append(
                    (item, int(record["unixReviewTime"]))
                )

        timestamps = {}
        for user, expected_items in self.all_item_seqs.items():
            rows = sorted(rows_by_user.get(user, []), key=lambda value: value[1])
            observed_items = [item for item, _ in rows]
            if observed_items != expected_items:
                raise ValueError(
                    "MGSR could not align Amazon timestamps with the shared item "
                    f"sequence for user {user!r}."
                )
            timestamps[user] = [timestamp for _, timestamp in rows]

        os.makedirs(self._mgsr_cache_dir, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as file:
            json.dump(
                {
                    "item_sequences": self.all_item_seqs,
                    "timestamps": timestamps,
                },
                file,
                ensure_ascii=False,
            )
        self.log(f"[MGSR] Saved timestamp sequences to {cache_path}")
        return timestamps

    def _leave_one_out(self):
        values = {
            split: {"user": [], "item_seq": [], "timestamp_seq": []}
            for split in ("train", "val", "test")
        }
        for user, items in self.all_item_seqs.items():
            timestamps = self.all_timestamp_seqs[user]
            if len(items) > 1:
                values["test"]["user"].append(user)
                values["test"]["item_seq"].append(items)
                values["test"]["timestamp_seq"].append(timestamps)
            if len(items) > 2:
                values["val"]["user"].append(user)
                values["val"]["item_seq"].append(items[:-1])
                values["val"]["timestamp_seq"].append(timestamps[:-1])
            if len(items) > 3:
                values["train"]["user"].append(user)
                values["train"]["item_seq"].append(items[:-2])
                values["train"]["timestamp_seq"].append(timestamps[:-2])

        datasets = {split: Dataset.from_dict(data) for split, data in values.items()}
        self.log(
            "Leave-One-Out split done for MGSR. "
            + ", ".join(f"#{name}: {len(data):>8}" for name, data in datasets.items())
        )
        return datasets


class MovieLens:
    """在下载数据和提取特征前拒绝缺失图像的 ML-1M。"""

    def __init__(self, config: dict):
        raise NotImplementedError(
            "MGSR 不支持 MovieLens ML-1M：原始数据不含该模型所需的真实电影海报。"
        )
