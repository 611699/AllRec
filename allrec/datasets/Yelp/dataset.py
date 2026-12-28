"""Yelp Open Dataset 适配器。"""

from __future__ import annotations

from array import array
import ast
from contextlib import contextmanager
from html import unescape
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


class Yelp(AbstractDataset):
    """把 Yelp 评论按时间组织成 AllRec 使用的用户交互序列。"""

    def __init__(self, config: dict):
        super().__init__(config)
        if config.get("modality") in ("image", "multimodal"):
            raise ValueError(
                f"Yelp 不支持 modality={config['modality']!r}，当前适配器未提供图片，请选择不依赖图片的模型或配置。"
            )

        self.category = config["category"]
        if self.category != "Yelp":
            raise ValueError(
                f'Yelp only supports category="Yelp", got '
                f'{self.category!r}'
            )

        self.k_core = config["k_core"]
        if type(self.k_core) is not int or self.k_core < 1:
            raise ValueError("Yelp 的 k_core 必须为正整数，例如 --k_core=5。")

        self._set_cache_dirs("Yelp", self.category, f"core{self.k_core}")
        self.log(f"[DATASET] Yelp | k_core={self.k_core}")
        self._download_and_process_raw()

    def preprocessing_args(self):
        return [f"--k_core={self.k_core}"]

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
            "all_item_seqs.json",
        )
        mapping_path = os.path.join(
            output_path,
            "id_mapping.json",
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

    @classmethod
    def _humanize_key(cls, key: str) -> str:
        """通用拆分下划线、驼峰和字母数字边界。"""
        key = cls._clean_text(str(key)).replace("_", " ")
        value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", key)
        value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
        value = re.sub(r"([A-Za-z])([0-9])", r"\1 \2", value)
        return value[0].upper() + value[1:] if value else value

    @classmethod
    def _clean_text(cls, value) -> str:
        """展开 Yelp 列表和字符串化列表，去除 HTML 并保留商家名称中的普通符号。"""
        if isinstance(value, str):
            value = value.strip()
            if value.startswith(("[", "(")) and value.endswith(("]", ")")):
                parsed = cls._parse_attribute_value(value)
                if isinstance(parsed, (list, tuple)):
                    value = parsed
        if isinstance(value, (list, tuple)):
            return ", ".join(filter(None, map(cls._clean_text, value)))
        if not isinstance(value, str):
            return ""
        value = unescape(value).replace("\u200b", "").replace("\ufeff", "")
        value = re.sub(r"<!--.*?-->|<(script|style)\b[^>]*>.*?</\1\s*>",
                       " ", value, flags=re.I | re.S)
        value = re.sub(r"""</?[a-zA-Z][\w:-]*(?:\s+(?:"[^"]*"|'[^']*'|[^'">])*)?/?>""",
                       " ", value)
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
            # 部分属性使用 JSON 的 true、false 和 null。
            try:
                return json.loads(value)
            except ValueError:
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
        for field, label in (
            ("name", "Business name"),
            ("address", "Street address"),
            ("city", "City"),
            ("state", "State or region"),
            ("postal_code", "Postal code"),
        ):
            value = cls._clean_text(metadata.get(field))
            if value:
                lines.append(cls._metadata_line(label, value))

        stars = metadata.get("stars")
        if stars is not None:
            lines.append(f"Average star rating: {stars} out of 5.")

        review_count = metadata.get("review_count")
        if review_count is not None:
            lines.append(f"Number of reviews: {review_count}.")

        categories = cls._clean_text(metadata.get("categories"))
        categories = ", ".join(filter(None, map(str.strip, categories.split(","))))
        if categories:
            lines.append(cls._metadata_line("Business categories", categories))

        attributes = cls._parse_attribute_value(metadata.get("attributes"))
        if isinstance(attributes, dict):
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
        elif attributes:
            value = cls._format_attribute_value(attributes)
            if value:
                lines.append(cls._metadata_line("Business attributes", value))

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
            "metadata.coretext.json",
        )
        allmeta_path = os.path.join(
            output_path,
            "metadata.allmeta.json",
        )
        selected_items = set(self.item2id) - {"[PAD]"}
        if os.path.isfile(text_path) and os.path.isfile(allmeta_path):
            self.log("[DATASET] Loading processed Yelp metadata...")
            with open(text_path, encoding="utf-8") as stream:
                item2meta = self._restore_text_cache(json.load(stream))
            with open(allmeta_path, encoding="utf-8") as stream:
                item2allmeta = json.load(stream)
            if item2meta is not None and item2meta.keys() == item2allmeta.keys() == selected_items:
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
        raw_path = self.source_raw_dir
        processed_path = self.processed_dir
        os.makedirs(raw_path, exist_ok=True)
        os.makedirs(processed_path, exist_ok=True)

        # 公共 Pipeline 已在 main_process_first 中完成数据集加载和缓存构建。
        archive_path = download_yelp_json(raw_path, self.log)

        self._process_reviews(archive_path, processed_path)
        self._process_metadata(archive_path, processed_path)


__all__ = ["Yelp"]
