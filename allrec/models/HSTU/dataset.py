import json
import os
from collections import defaultdict
from typing import Optional
from zipfile import ZipFile

from tqdm import tqdm

from allrec.datasets.AmazonReviews2014.dataset import (
    AmazonReviews2014 as BaseAmazonReviews2014,
)
from allrec.datasets.MovieLens.dataset import MovieLens as BaseMovieLens


class MovieLens(BaseMovieLens):
    """按公共 ML-1M 五核序列补齐 HSTU 的时间戳和原始星级。"""

    def get_hstu_user_side_info(self):
        # 双向五核只删除用户或电影，保留两端均存活且满足评分阈值的记录。
        histories = defaultdict(list)
        stats = dict(missing_timestamp_count=0, missing_rating_count=0,
                     sequence_mismatch_count=0)
        with ZipFile(self.archive) as data, data.open("ml-1m/ratings.dat") as ratings:
            for line in ratings:
                fields = line.decode("ascii").strip().split("::")
                if len(fields) == 3 or (len(fields) == 4 and not fields[2].strip()):
                    stats["missing_rating_count"] += 1
                    continue
                user, item, stars, timestamp = fields
                if stars not in ("1", "2", "3", "4", "5") or int(stars) < self.min_rating:
                    continue
                if user not in self.all_item_seqs or item not in self.item2id:
                    continue
                if not timestamp:
                    stats["missing_timestamp_count"] += 1
                    continue
                histories[user].append((item, int(timestamp), int(stars)))

        side = {}
        for user, sequence in self.all_item_seqs.items():
            history = histories.pop(user, [])
            # 与公共数据集一致，时间相同时按原文件顺序排列。
            history.sort(key=lambda event: event[1])
            if [event[0] for event in history] != sequence:
                raise ValueError(f"HSTU ML-1M side sequence mismatch for user {user}")
            side[user] = {
                "item_seq": sequence,
                "timestamps": [event[1] for event in history],
                "ratings": [event[2] for event in history],
            }
        return side, stats


class AmazonReviews2014(BaseAmazonReviews2014):
    """
    HSTU 专用的 AmazonReviews2014 数据集适配层.

    继承公共 AmazonReviews2014 的原始下载/元数据/主序列处理逻辑,
    仅额外为 HSTU 构建带 timestamps / ratings 的用户侧辅助缓存.
    """

    def __init__(self, config: dict):
        self._hstu_reviews_path: Optional[str] = None
        self._hstu_user_side_info: Optional[dict] = None
        self._hstu_side_stats: Optional[dict] = None
        super().__init__(config)

        raw_data_path = os.path.join(self.cache_dir, "raw")
        self._hstu_reviews_path = self._download_raw(
            path=raw_data_path,
            type="reviews",
        )

    def _parse_review_rating(self, raw_rating) -> tuple[int, bool]:
        """
        将原始评分解析为 int.

        缺失或解析失败时返回 0, 供 HSTU 侧作为 padding / missing token 使用.
        """
        if raw_rating is None:
            return 0, True

        try:
            rating = int(round(float(raw_rating)))
        except (TypeError, ValueError):
            return 0, True

        return max(rating, 0), False

    def _load_reviews_with_aux(self, path: str) -> tuple[list, dict]:
        """
        读取 reviews 并同时保留时间戳与评分.

        返回:
            reviews: [(user, item, timestamp, rating), ...]
            stats: 缺失统计信息
        """
        self.log("[DATASET] Loading reviews with timestamps and ratings for HSTU...")

        reviews = []
        stats = {
            "total_reviews": 0,
            "missing_timestamp_count": 0,
            "missing_rating_count": 0,
            "missing_both_count": 0,
        }

        total_lines = sum(1 for _ in self._parse_gz(path))
        for inter in tqdm(
            self._parse_gz(path),
            total=total_lines,
            desc="Loading HSTU review side data",
        ):
            user = inter["reviewerID"]
            item = inter["asin"]

            raw_timestamp = inter.get("unixReviewTime", None)
            missing_timestamp = raw_timestamp is None
            if missing_timestamp:
                timestamp = 0
            else:
                try:
                    timestamp = int(raw_timestamp)
                except (TypeError, ValueError):
                    timestamp = 0
                    missing_timestamp = True

            rating, missing_rating = self._parse_review_rating(
                inter.get("overall", None)
            )

            stats["total_reviews"] += 1
            if missing_timestamp:
                stats["missing_timestamp_count"] += 1
            if missing_rating:
                stats["missing_rating_count"] += 1
            if missing_timestamp and missing_rating:
                stats["missing_both_count"] += 1

            reviews.append((user, item, timestamp, rating))

        return reviews, stats

    def _build_hstu_side_cache(
        self,
        reviews_path: str,
        output_path: str,
    ) -> tuple[dict, dict]:
        """
        构建 HSTU 专用的用户侧序列缓存.

        缓存内容:
            - user_sequence_features.json
            - sequence_feature_stats.json
        """
        os.makedirs(output_path, exist_ok=True)
        side_info_file = os.path.join(output_path, "user_sequence_features.json")
        side_stats_file = os.path.join(output_path, "sequence_feature_stats.json")

        if os.path.exists(side_info_file) and os.path.exists(side_stats_file):
            self.log("[DATASET] HSTU side cache already exists, loading...")
            with open(side_info_file, "r") as f:
                user_side_info = json.load(f)
            with open(side_stats_file, "r") as f:
                side_stats = json.load(f)
            return user_side_info, side_stats

        reviews_with_aux, side_stats = self._load_reviews_with_aux(reviews_path)
        user_records = defaultdict(list)
        for user, item, timestamp, rating in reviews_with_aux:
            user_records[user].append((item, timestamp, rating))

        user_side_info = {}
        sequence_mismatch_count = 0
        max_sequence_length = 0
        min_sequence_length = None
        total_sequence_length = 0

        for user, item_time_rating in user_records.items():
            item_time_rating.sort(key=lambda x: x[1])
            item_seq = [item for item, _, _ in item_time_rating]
            timestamps = [timestamp for _, timestamp, _ in item_time_rating]
            ratings = [rating for _, _, rating in item_time_rating]

            if user in self.all_item_seqs and self.all_item_seqs[user] != item_seq:
                sequence_mismatch_count += 1

            seq_len = len(item_seq)
            max_sequence_length = max(max_sequence_length, seq_len)
            min_sequence_length = (
                seq_len
                if min_sequence_length is None
                else min(min_sequence_length, seq_len)
            )
            total_sequence_length += seq_len

            user_side_info[user] = {
                "item_seq": item_seq,
                "timestamps": timestamps,
                "ratings": ratings,
            }

        side_stats["unique_user_count"] = len(user_side_info)
        side_stats["unique_item_count"] = len(self.item2id) - 1
        side_stats["sequence_mismatch_count"] = sequence_mismatch_count
        side_stats["max_sequence_length"] = max_sequence_length
        side_stats["min_sequence_length"] = (
            0 if min_sequence_length is None else min_sequence_length
        )
        side_stats["avg_sequence_length"] = (
            float(total_sequence_length) / max(len(user_side_info), 1)
        )

        with open(side_info_file, "w") as f:
            json.dump(user_side_info, f, indent=4, ensure_ascii=False)
        with open(side_stats_file, "w") as f:
            json.dump(side_stats, f, indent=4, ensure_ascii=False)

        self.log(
            "[DATASET] HSTU side cache built: "
            f"missing_timestamp_count={side_stats['missing_timestamp_count']}, "
            f"missing_rating_count={side_stats['missing_rating_count']}, "
            f"sequence_mismatch_count={sequence_mismatch_count}"
        )
        return user_side_info, side_stats

    def get_hstu_user_side_info(self) -> tuple[dict, dict]:
        """
        按需构建并返回 HSTU 专用的用户侧辅助序列缓存.

        不改变公共 `split()` 输出, 只供 HSTU tokenizer / model 使用.
        """
        if (
            self._hstu_user_side_info is not None
            and self._hstu_side_stats is not None
        ):
            return self._hstu_user_side_info, self._hstu_side_stats

        if self._hstu_reviews_path is None:
            raise RuntimeError(
                "HSTU review side cache is unavailable because reviews path is not initialized."
            )

        hstu_cache_dir = os.path.join(self.cache_dir, "processed", "HSTU")
        self._hstu_user_side_info, self._hstu_side_stats = (
            self._build_hstu_side_cache(
                reviews_path=self._hstu_reviews_path,
                output_path=hstu_cache_dir,
            )
        )
        return self._hstu_user_side_info, self._hstu_side_stats
