"""Yelp Open Dataset 适配器。"""

from __future__ import annotations

from array import array
import ast
from contextlib import contextmanager
import json
import os
import re
import tarfile
import zipfile

import numpy as np
from tqdm import tqdm

from allrec.dataset import AbstractDataset
from .download import YELP_TAR_MEMBER, download_yelp_json


BUSINESS_MEMBER = "yelp_academic_dataset_business.json"
REVIEW_MEMBER = "yelp_academic_dataset_review.json"
TEXT_FIELDS = (
    "name",
    "address",
    "city",
    "state",
    "postal_code",
    "stars",
    "review_count",
    "attributes",
    "categories",
)
YELP_K_CORE = 5


class Yelp(AbstractDataset):
    """把 Yelp 评论按时间组织成 AllRec 使用的用户交互序列。"""

    def __init__(self, config: dict):
        super().__init__(config)

        self.category = config["category"]
        if self.category != "Yelp":
            raise ValueError(
                f'Yelp only supports category="Yelp", got '
                f'{self.category!r}'
            )

        # Yelp 固定使用用户、商家双边迭代 5-core，不开放关闭选项。
        self.k_core = YELP_K_CORE

        self.cache_dir = os.path.join(
            config["cache_dir"],
            "Yelp",
            self.category,
        )
        self.cache_tag = f"k_core_{self.k_core}"
        self.log(f"[DATASET] Yelp | fixed k_core={self.k_core}")
        self._download_and_process_raw()

    @contextmanager
    def _open_json_member(self, archive_path: str, filename: str):
        """从官方 ZIP 内部的 gzip-tar 流中打开指定 JSONL 文件。"""
        with zipfile.ZipFile(archive_path) as outer_archive:
            with outer_archive.open(YELP_TAR_MEMBER) as compressed_tar:
                with tarfile.open(
                    fileobj=compressed_tar,
                    mode="r|gz",
                ) as inner_archive:
                    for member in inner_archive:
                        if os.path.basename(member.name) != filename:
                            continue
                        binary_stream = inner_archive.extractfile(member)
                        if binary_stream is None:
                            break
                        try:
                            # tarfile 的流式 ``r|gz`` 模式返回不可 seek 的
                            # ExFileObject；直接逐行解码，避免 TextIOWrapper
                            # 初始化时调用底层 ``_Stream.seekable()``。
                            yield (
                                line.decode("utf-8")
                                for line in binary_stream
                            )
                        finally:
                            binary_stream.close()
                        return
        raise FileNotFoundError(
            f"Yelp archive member {filename!r} was not found"
        )

    @staticmethod
    def _time_key(value: str) -> int:
        """把 ``YYYY-MM-DD HH:MM:SS`` 转成可排序整数。"""
        return int(
            value[0:4]
            + value[5:7]
            + value[8:10]
            + value[11:13]
            + value[14:16]
            + value[17:19]
        )

    def _load_interactions(self, archive_path: str):
        """流式读取评论，并用紧凑整数数组保存交互。"""
        self.log("[DATASET] Loading Yelp reviews...")
        raw_users = []
        raw_items = []
        user_lookup = {}
        item_lookup = {}
        user_ids = array("I")
        item_ids = array("I")
        timestamps = array("q")

        with self._open_json_member(
            archive_path,
            REVIEW_MEMBER,
        ) as stream:
            for line in tqdm(stream, desc="Loading Yelp reviews"):
                review = json.loads(line)
                raw_user = review["user_id"]
                raw_item = review["business_id"]

                user_id = user_lookup.get(raw_user)
                if user_id is None:
                    user_id = len(raw_users)
                    user_lookup[raw_user] = user_id
                    raw_users.append(raw_user)

                item_id = item_lookup.get(raw_item)
                if item_id is None:
                    item_id = len(raw_items)
                    item_lookup[raw_item] = item_id
                    raw_items.append(raw_item)

                user_ids.append(user_id)
                item_ids.append(item_id)
                timestamps.append(self._time_key(review["date"]))

        return (
            raw_users,
            raw_items,
            np.frombuffer(user_ids, dtype=np.uint32),
            np.frombuffer(item_ids, dtype=np.uint32),
            np.frombuffer(timestamps, dtype=np.int64),
        )

    def _k_core_mask(
        self,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        n_users: int,
        n_items: int,
    ) -> np.ndarray:
        """迭代执行用户、物品双边 k-core 过滤。"""
        active = np.ones(len(user_ids), dtype=bool)

        iteration = 0
        while True:
            iteration += 1
            user_counts = np.bincount(
                user_ids[active],
                minlength=n_users,
            )
            item_counts = np.bincount(
                item_ids[active],
                minlength=n_items,
            )
            next_active = active.copy()
            next_active[active] = (
                (user_counts[user_ids[active]] >= self.k_core)
                & (item_counts[item_ids[active]] >= self.k_core)
            )
            remaining = int(next_active.sum())
            self.log(
                f"[DATASET] Yelp {self.k_core}-core iteration "
                f"{iteration}: {remaining} interactions remain"
            )
            if np.array_equal(next_active, active):
                return active
            active = next_active

    def _build_sequences(
        self,
        raw_users: list[str],
        raw_items: list[str],
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        timestamps: np.ndarray,
        active: np.ndarray,
    ) -> tuple[dict, dict]:
        """对过滤后的交互按用户、时间和原文件顺序稳定排序。"""
        active_indices = np.flatnonzero(active)
        if active_indices.size == 0:
            raise ValueError(
                f"Yelp {self.k_core}-core filtering removed all interactions"
            )

        order = np.lexsort(
            (
                active_indices,
                timestamps[active_indices],
                user_ids[active_indices],
            )
        )
        sorted_indices = active_indices[order]

        for index in tqdm(
            sorted_indices,
            desc="Building Yelp sequences",
        ):
            raw_user = raw_users[int(user_ids[index])]
            raw_item = raw_items[int(item_ids[index])]

            if raw_user not in self.all_item_seqs:
                self.all_item_seqs[raw_user] = []
                self.id_mapping["user2id"][raw_user] = len(
                    self.id_mapping["id2user"]
                )
                self.id_mapping["id2user"].append(raw_user)

            if raw_item not in self.id_mapping["item2id"]:
                self.id_mapping["item2id"][raw_item] = len(
                    self.id_mapping["id2item"]
                )
                self.id_mapping["id2item"].append(raw_item)

            self.all_item_seqs[raw_user].append(raw_item)

        return self.all_item_seqs, self.id_mapping

    def _process_reviews(self, archive_path: str, output_path: str):
        seq_path = os.path.join(
            output_path,
            f"all_item_seqs.{self.cache_tag}.json",
        )
        mapping_path = os.path.join(
            output_path,
            f"id_mapping.{self.cache_tag}.json",
        )
        if os.path.isfile(seq_path) and os.path.isfile(mapping_path):
            self.log("[DATASET] Loading processed Yelp interactions...")
            with open(seq_path, encoding="utf-8") as stream:
                self.all_item_seqs = json.load(stream)
            with open(mapping_path, encoding="utf-8") as stream:
                self.id_mapping = json.load(stream)
            return self.all_item_seqs, self.id_mapping

        (
            raw_users,
            raw_items,
            user_ids,
            item_ids,
            timestamps,
        ) = self._load_interactions(archive_path)
        active = self._k_core_mask(
            user_ids,
            item_ids,
            len(raw_users),
            len(raw_items),
        )
        self._build_sequences(
            raw_users,
            raw_items,
            user_ids,
            item_ids,
            timestamps,
            active,
        )

        with open(seq_path, "w", encoding="utf-8") as stream:
            json.dump(
                self.all_item_seqs,
                stream,
                indent=4,
                ensure_ascii=False,
            )
        with open(mapping_path, "w", encoding="utf-8") as stream:
            json.dump(
                self.id_mapping,
                stream,
                indent=4,
                ensure_ascii=False,
            )
        return self.all_item_seqs, self.id_mapping

    @staticmethod
    def _humanize_key(key: str) -> str:
        """通用拆分下划线、驼峰和字母数字边界。"""
        key = key.replace("_", " ")
        value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", key)
        value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
        value = re.sub(r"([A-Za-z])([0-9])", r"\1 \2", value)
        return value[0].upper() + value[1:] if value else value

    @staticmethod
    def _clean_text(value: str) -> str:
        """去除首尾空白，并把换行、制表符和连续空格合并。"""
        return " ".join(value.split())

    @staticmethod
    def _metadata_line(label: str, value: str) -> str:
        """给清洗后的字段补充英文标签和必要的句末标点。"""
        suffix = "" if value.endswith((".", "!", "?")) else "."
        return f"{label}: {value}{suffix}"

    @classmethod
    def _parse_attribute_value(cls, value):
        """解析 Yelp 中以字符串保存的布尔值、枚举和嵌套字典。"""
        if not isinstance(value, str):
            return value
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return value

    @classmethod
    def _format_attribute_value(cls, value):
        value = cls._parse_attribute_value(value)
        if isinstance(value, bool):
            return "yes" if value else "no"
        if cls._is_missing_metadata_value(value):
            return None
        if isinstance(value, dict):
            parts = []
            for key, nested_value in sorted(value.items()):
                formatted_value = cls._format_attribute_value(nested_value)
                if formatted_value is None:
                    continue
                parts.append(
                    f"{cls._humanize_key(str(key))}: {formatted_value}"
                )
            return ", ".join(parts) or None
        if isinstance(value, (list, tuple, set)):
            parts = []
            for nested_value in value:
                formatted_value = cls._format_attribute_value(nested_value)
                if formatted_value is not None:
                    parts.append(formatted_value)
            return ", ".join(parts) or None
        if isinstance(value, str):
            value = cls._clean_text(value)
            return value.replace("_", " ") or None
        return str(value)

    @classmethod
    def _serialize_metadata(cls, metadata: dict) -> str:
        """把用户选定字段整理成供 Sentence-T5 编码的英文上下文。"""
        lines = []
        name = metadata.get("name")
        if isinstance(name, str):
            name = cls._clean_text(name)
            if name:
                lines.append(cls._metadata_line("Business name", name))

        address = metadata.get("address")
        if isinstance(address, str):
            address = cls._clean_text(address)
            if address:
                lines.append(cls._metadata_line("Street address", address))

        city = metadata.get("city")
        if isinstance(city, str):
            city = cls._clean_text(city)
            if city:
                lines.append(cls._metadata_line("City", city))

        state = metadata.get("state")
        if isinstance(state, str):
            state = cls._clean_text(state)
            if state:
                lines.append(cls._metadata_line("State or region", state))

        postal_code = metadata.get("postal_code")
        if isinstance(postal_code, str):
            postal_code = cls._clean_text(postal_code)
            if postal_code:
                lines.append(cls._metadata_line("Postal code", postal_code))

        stars = metadata.get("stars")
        if stars is not None:
            lines.append(f"Average star rating: {stars} out of 5.")

        review_count = metadata.get("review_count")
        if review_count is not None:
            lines.append(f"Number of reviews: {review_count}.")

        categories = metadata.get("categories")
        if isinstance(categories, str):
            categories = ", ".join(
                category
                for category in (
                    cls._clean_text(category)
                    for category in categories.split(",")
                )
                if category
            )
            if categories:
                lines.append(
                    cls._metadata_line("Business categories", categories)
                )

        attributes = metadata.get("attributes")
        if attributes:
            attribute_parts = []
            for key in sorted(attributes):
                formatted_value = cls._format_attribute_value(
                    attributes[key]
                )
                if formatted_value is None:
                    continue
                attribute_parts.append(
                    f"{cls._humanize_key(key)}: {formatted_value}"
                )
            if attribute_parts:
                lines.append(
                    cls._metadata_line(
                        "Business attributes",
                        "; ".join(attribute_parts),
                    )
                )

        return "\n".join(lines)

    @staticmethod
    def _is_missing_metadata_value(value) -> bool:
        """统一识别元数据顶层字段的空值。"""
        if value is None:
            return True
        if isinstance(value, str):
            return not value.strip()
        if isinstance(value, (dict, list, tuple, set)):
            return len(value) == 0
        return False

    def _log_metadata_missing_stats(
        self,
        item2allmeta: dict,
        selected_items: set,
    ) -> None:
        """记录各文本字段的缺失数量和比例。"""
        total = len(selected_items)
        for field in TEXT_FIELDS:
            missing = sum(
                1
                for item_id in selected_items
                if item_id not in item2allmeta
                or self._is_missing_metadata_value(
                    item2allmeta[item_id].get(field)
                )
            )
            ratio = missing / total if total else 0.0
            self.log(
                f"[DATASET] Yelp metadata missing | field={field} | "
                f"missing={missing}/{total} | ratio={ratio:.2%}"
            )

    @staticmethod
    def _prepare_text_cache(item2meta: dict) -> dict:
        """把多行文本保存为逐行列表，使 JSON 缓存可直接阅读。"""
        return {
            item_id: text.split("\n")
            for item_id, text in item2meta.items()
        }

    @staticmethod
    def _restore_text_cache(cached_item2meta: dict):
        """把逐行列表还原为所有模型统一使用的多行字符串。"""
        if not isinstance(cached_item2meta, dict) or not all(
            isinstance(lines, list)
            and all(isinstance(line, str) for line in lines)
            for lines in cached_item2meta.values()
        ):
            return None
        return {
            item_id: "\n".join(lines)
            for item_id, lines in cached_item2meta.items()
        }

    def _process_metadata(self, archive_path: str, output_path: str):
        text_path = os.path.join(
            output_path,
            f"metadata.coretext.{self.cache_tag}.json",
        )
        allmeta_path = os.path.join(
            output_path,
            f"metadata.allmeta.{self.cache_tag}.json",
        )
        selected_items = set(self.item2id) - {"[PAD]"}
        if os.path.isfile(allmeta_path):
            self.log("[DATASET] Loading processed Yelp metadata...")
            with open(allmeta_path, encoding="utf-8") as stream:
                cached_allmeta = json.load(stream)

            expected_fields = set(TEXT_FIELDS)
            cached_items = set(cached_allmeta)
            coverage_matches = cached_items == selected_items
            if not coverage_matches:
                self.log(
                    "[DATASET] Yelp metadata cache item coverage changed | "
                    f"missing={len(selected_items - cached_items)} | "
                    f"extra={len(cached_items - selected_items)}",
                    level="warning",
                )

            schema_matches = coverage_matches and all(
                isinstance(cached_allmeta[item_id], dict)
                and set(cached_allmeta[item_id]) == expected_fields
                for item_id in selected_items
            )
            can_rebuild = selected_items.issubset(cached_items) and all(
                isinstance(cached_allmeta[item_id], dict)
                and expected_fields.issubset(cached_allmeta[item_id])
                for item_id in selected_items
            )

            item2meta = None
            if schema_matches and os.path.isfile(text_path):
                with open(text_path, encoding="utf-8") as stream:
                    cached_item2meta = json.load(stream)
                item2meta = self._restore_text_cache(cached_item2meta)
                if (
                    item2meta is not None
                    and set(item2meta) != selected_items
                ):
                    self.log(
                        "[DATASET] Yelp text cache item coverage changed; "
                        "rebuilding it from allmeta...",
                        level="warning",
                    )
                    item2meta = None

            if schema_matches and item2meta is not None:
                item2allmeta = cached_allmeta
            elif can_rebuild:
                self.log(
                    "[DATASET] Rebuilding Yelp text metadata from cached "
                    "fields because the selected fields or cleaning format "
                    "changed..."
                )
                item2allmeta = {
                    item_id: {
                        field: metadata.get(field)
                        for field in TEXT_FIELDS
                    }
                    for item_id, metadata in cached_allmeta.items()
                    if item_id in selected_items
                }
                item2meta = {
                    item_id: self._serialize_metadata(metadata)
                    for item_id, metadata in item2allmeta.items()
                }
                with open(text_path, "w", encoding="utf-8") as stream:
                    json.dump(
                        self._prepare_text_cache(item2meta),
                        stream,
                        indent=4,
                        ensure_ascii=False,
                    )
                with open(allmeta_path, "w", encoding="utf-8") as stream:
                    json.dump(
                        item2allmeta,
                        stream,
                        indent=4,
                        ensure_ascii=False,
                    )
            else:
                self.log(
                    "[DATASET] Cached Yelp metadata lacks required text "
                    "fields; rebuilding it from the official archive...",
                    level="warning",
                )
                item2meta = None
                item2allmeta = None

            if item2meta is not None and item2allmeta is not None:
                self._log_metadata_missing_stats(
                    item2allmeta,
                    selected_items,
                )
                self.item2meta = item2meta
                self.item2imgUrl = {}
                self.item2allmeta = item2allmeta
                return self.item2meta, self.item2imgUrl, self.item2allmeta

        item2meta = {}
        item2allmeta = {}
        with self._open_json_member(
            archive_path,
            BUSINESS_MEMBER,
        ) as stream:
            for line in tqdm(stream, desc="Loading Yelp businesses"):
                business = json.loads(line)
                business_id = business["business_id"]
                if business_id not in selected_items:
                    continue
                selected_metadata = {
                    field: business.get(field)
                    for field in TEXT_FIELDS
                }
                item2allmeta[business_id] = selected_metadata
                item2meta[business_id] = self._serialize_metadata(
                    selected_metadata
                )

        missing = len(selected_items - set(item2meta))
        self.log(
            f"[DATASET] Yelp text metadata: total_items={len(selected_items)}, "
            f"missing_business_records={missing}"
        )
        self._log_metadata_missing_stats(item2allmeta, selected_items)
        with open(text_path, "w", encoding="utf-8") as stream:
            json.dump(
                self._prepare_text_cache(item2meta),
                stream,
                indent=4,
                ensure_ascii=False,
            )
        with open(allmeta_path, "w", encoding="utf-8") as stream:
            json.dump(
                item2allmeta,
                stream,
                indent=4,
                ensure_ascii=False,
            )

        self.item2meta = item2meta
        self.item2imgUrl = {}
        self.item2allmeta = item2allmeta
        return self.item2meta, self.item2imgUrl, self.item2allmeta

    def _download_and_process_raw(self):
        raw_path = os.path.join(self.cache_dir, "raw")
        processed_path = os.path.join(self.cache_dir, "processed")
        os.makedirs(raw_path, exist_ok=True)
        os.makedirs(processed_path, exist_ok=True)

        with self.accelerator.main_process_first():
            archive_path = download_yelp_json(raw_path, self.log)

        self._process_reviews(archive_path, processed_path)
        self._process_metadata(archive_path, processed_path)


__all__ = ["Yelp"]
