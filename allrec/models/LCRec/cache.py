"""Shared TIGER-style SID cache and LCRec-only DeepSeek augmentation caches."""

from __future__ import annotations

import ast
import gc
import gzip
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from allrec.tokenizer import AbstractTokenizer

from .prompts import DEEPSEEK_INTENTION_PROMPT, DEEPSEEK_PREFERENCE_PROMPT
from .RQ_Kmeans import RQ_Kmeans


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-").lower()


def _json_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


@dataclass(frozen=True)
class LCRecCacheBundle:
    root: Path
    item_indices: dict[str, tuple[str, ...]]
    augmentations: dict[str, dict]
    item_texts: dict[str, dict[str, str]]
    data_signature: str


class LCRecCacheManager:
    """Reuse shared text/SID caches and keep DeepSeek augmentation LCRec-only."""

    def __init__(self, config: dict, dataset, logger):
        self.config = config
        self.dataset = dataset
        self.logger = logger
        self.root = Path(dataset.processed_dir) / "LCRec"
        self.root.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(
            f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
            if torch.cuda.is_available()
            else "cpu"
        )

    def log(self, message: str) -> None:
        self.logger.info(message)

    def prepare(self) -> LCRecCacheBundle:
        item_texts = self._collect_item_texts()
        data_signature = _json_hash(
            {
                "id2item": self.dataset.id_mapping["id2item"],
                "sequences": self.dataset.all_item_seqs,
            }
        )
        item_indices = self._prepare_item_indices()
        tasks = {str(task).lower() for task in self.config["tasks"]}
        augmentations = {}
        if tasks.intersection({"itemsearch", "preferenceobtain"}):
            augmentations = self._prepare_deepseek_augmentations(item_texts, data_signature)
        return LCRecCacheBundle(
            root=self.root,
            item_indices=item_indices,
            augmentations=augmentations,
            item_texts=item_texts,
            data_signature=data_signature,
        )

    def _collect_item_texts(self) -> dict[str, dict[str, str]]:
        all_meta = self.dataset.item2allmeta or {}
        core_meta = self.dataset.item2meta or {}
        item_texts: dict[str, dict[str, str]] = {}
        for raw_item in self.dataset.id_mapping["id2item"][1:]:
            metadata = all_meta.get(raw_item, {}) or {}
            title = str(metadata.get("title") or "").strip()
            description = metadata.get("description") or ""
            if isinstance(description, list):
                description = " ".join(str(value) for value in description)
            description = str(description).strip()
            if not title:
                fallback = str(core_meta.get(raw_item, "")).strip()
                title = fallback.split(". ", 1)[0] if fallback else raw_item
            title = title.strip().strip(".!?,;:`")
            if not description:
                description = str(core_meta.get(raw_item, title)).strip()
            item_texts[raw_item] = {"title": title, "description": description}
        return item_texts

    def _prepare_item_indices(self) -> dict[str, tuple[str, ...]]:
        """Reuse TIGER's text SID JSON, or build the same residual-KMeans IDs."""
        levels = int(self.config["n_codebook"])
        codebook_size = int(self.config["codebook_size"])
        if levels < 2:
            raise ValueError("LCRec needs at least one KMeans level and one collision digit.")
        extractor_name = str(self.config["text_feature_extractor"]).replace("/", "-")
        index_path = Path(self.dataset.processed_dir) / (
            f"{extractor_name}_text_short_{levels}_{codebook_size}_col_sem_ids.json"
        )
        raw_items = self.dataset.id_mapping["id2item"][1:]
        if index_path.exists():
            item_codes = json.loads(index_path.read_text(encoding="utf-8"))
            self.log(f"[LCRec] Loaded TIGER semantic-ID cache: {index_path}")
        else:
            embeddings = self._encode_item_texts()
            training_items = {
                item
                for sequence in self.dataset.split_data["train"]["item_seq"]
                for item in sequence
            }
            training_mask = np.asarray([item in training_items for item in raw_items])
            quantizer = RQ_Kmeans(
                config=self.config,
                codebook_size_list=[codebook_size] * (levels - 1),
                max_iter=int(self.config["train_RQ_KMeans_max_iter"]),
                random_state=int(self.config["train_RQ_KMeans_random_state"]),
                n_init=int(self.config["train_RQ_KMeans_n_init"]),
            )
            quantizer.fit(embeddings[training_mask])
            cluster_indices = quantizer.generate(embeddings)
            # Match TIGER: the last digit numbers items sharing a KMeans SID.
            group_counts: dict[tuple[int, ...], int] = {}
            item_codes = {}
            for raw_item, row in zip(raw_items, cluster_indices):
                prefix = tuple(int(value) for value in row)
                collision_id = group_counts.get(prefix, 0)
                if collision_id >= codebook_size:
                    raise ValueError(
                        "Collision bit overflow: a SID conflict group exceeds "
                        f"codebook_size={codebook_size}."
                    )
                group_counts[prefix] = collision_id + 1
                item_codes[raw_item] = [*prefix, collision_id]
            _atomic_json(index_path, item_codes)
            self.log(f"[LCRec] Saved TIGER-style semantic-ID cache: {index_path}")

        prefixes = "abcdefghijklmnopqrstuvwxyz"
        if levels > len(prefixes):
            raise ValueError("n_codebook exceeds the supported semantic-token prefixes.")
        item_indices = {}
        for raw_item in raw_items:
            codes = [int(value) for value in item_codes[raw_item]]
            if len(codes) != levels or any(code < 0 or code >= codebook_size for code in codes):
                raise ValueError(f"Invalid SID length or codebook value for {raw_item}: {index_path}")
            item_indices[raw_item] = tuple(
                f"<{prefixes[level]}_{int(code)}>"
                for level, code in enumerate(codes)
            )
        return item_indices

    def _encode_item_texts(self) -> np.ndarray:
        """Reuse AllRec's shared frozen sentence-T5 item representation cache."""
        self.log(
            f"[LCRec] Loading shared T5 item embeddings with "
            f"{self.config['text_feature_extractor']}."
        )
        shared_tokenizer = AbstractTokenizer(self.config, self.dataset)
        embeddings = shared_tokenizer._encode_text_embs(
            self.dataset,
            str(Path(self.dataset.processed_dir)),
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)
        expected_rows = len(self.dataset.id_mapping["id2item"]) - 1
        if embeddings.ndim != 2 or embeddings.shape[0] != expected_rows:
            raise ValueError(
                "LCRec shared T5 embeddings must have shape [n_items, dim], got "
                f"{embeddings.shape}; expected rows={expected_rows}."
            )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return embeddings

    def _augmentation_path(self, manifest: dict) -> Path:
        settings = (
            f"thinking{int(manifest['thinking'])}_temp{manifest['temperature']}"
            f"_tokens{manifest['max_tokens']}"
        )
        return (
            self.root / "deepseek_augmentation" / _safe_name(manifest["base_url"])
            / _safe_name(manifest["model"]) / settings / f"{manifest['data_signature']}.jsonl"
        )

    def _prepare_deepseek_augmentations(
        self,
        item_texts: dict[str, dict[str, str]],
        data_signature: str,
    ) -> dict[str, dict]:
        expected_manifest = {
            "data_signature": data_signature,
            "model": self.config["deepseek_model"],
            "base_url": self.config["deepseek_base_url"],
            "thinking": bool(self.config.get("deepseek_thinking", False)),
            "temperature": float(self.config["deepseek_temperature"]),
            "max_tokens": int(self.config["deepseek_max_tokens"]),
        }
        output_path = self._augmentation_path(expected_manifest)
        manifest_path = output_path.with_suffix(".manifest.json")
        if manifest_path.exists():
            stored = json.loads(manifest_path.read_text(encoding="utf-8"))
            if stored != expected_manifest:
                raise RuntimeError(
                    f"LCRec DeepSeek cache manifest failed validation: {manifest_path}"
                )
        elif output_path.exists():
            raise RuntimeError(
                f"LCRec 缓存 {output_path} 缺少 {manifest_path}。"
            )
        else:
            _atomic_json(manifest_path, expected_manifest)

        records: dict[str, dict] = {}
        if output_path.exists():
            with output_path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        records[str(record["user"])] = record
                    except (KeyError, json.JSONDecodeError) as exc:
                        raise RuntimeError(
                            f"Invalid LCRec DeepSeek cache line {line_number}: {output_path}"
                        ) from exc

        users = list(self.dataset.all_item_seqs)
        if len(records) == len(users) and all(
            self._augmentation_record_complete(records[user]) for user in users
        ):
            self.log(f"[LCRec] Loaded complete DeepSeek augmentation cache: {output_path}")
            return records

        api_key = str(self.config.get("deepseek_api_key") or "").strip()
        if not api_key:
            raise ValueError(
                "LCRec needs DeepSeek augmentation, but no key was provided. Pass "
                "--deepseek_api_key=... on the command line. "
                f"Partial cache, if any: {output_path}"
            )
        reviews = self._load_needed_reviews()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("a", encoding="utf-8") as handle:
            dirty_records: dict[str, dict] = {}
            successful_fragments = 0
            batch_size = max(int(self.config.get("deepseek_cache_batch_size", 16)), 1)

            def mark_success(user: str, record: dict) -> None:
                nonlocal successful_fragments
                records[user] = record
                dirty_records[user] = record
                successful_fragments += 1
                if successful_fragments >= batch_size:
                    self._flush_augmentation_records(handle, dirty_records)
                    successful_fragments = 0

            try:
                for offset, user in enumerate(users, start=1):
                    record = records.get(user) or {
                        "user": user,
                        "preferences": {},
                        "intentions": {},
                    }
                    record.setdefault("preferences", {})
                    record.setdefault("intentions", {})
                    sequence = self.dataset.all_item_seqs[user]
                    if len(sequence) < 3:
                        raise ValueError(
                            f"LCRec augmentation requires at least 3 interactions: {user}"
                        )
                    if not self._preference_complete(record.get("preferences")):
                        preference_history = sequence[:-3][
                            -int(self.config["max_item_seq_len"]) :
                        ]
                        titles = [item_texts[item]["title"] for item in preference_history]
                        record["preferences"] = self._deepseek_json(
                            api_key,
                            DEEPSEEK_PREFERENCE_PROMPT.format(
                                category=str(self.config["category"]).replace("_", " "),
                                titles="; ".join(titles),
                            ),
                            required={
                                "overall_preference",
                                "long_term_preference",
                                "short_term_preference",
                            },
                        )
                        mark_success(user, record)

                    # ItemSearch is a training-only alignment task in this
                    # adapter.  Final evaluation is SeqRec-only, so generating
                    # a separate test intention would consume API quota without
                    # contributing to any reported metric.
                    for split, target_position, history_end in (("train", -3, -3),):
                        if self._intention_complete(record["intentions"].get(split)):
                            continue
                        target = sequence[target_position]
                        review = reviews.get((user, target), "")
                        result = self._deepseek_json(
                            api_key,
                            DEEPSEEK_INTENTION_PROMPT.format(
                                category=str(self.config["category"]).replace("_", " "),
                                title=item_texts[target]["title"],
                                review=review or "No review text was provided.",
                            ),
                            required={
                                "user_related_intention",
                                "item_related_intention",
                            },
                        )
                        record["intentions"][split] = {
                            "item": target,
                            "inters": sequence[:history_end][
                                -int(self.config["max_item_seq_len"]) :
                            ],
                            **result,
                        }
                        mark_success(user, record)
                    self.log(f"[LCRec][DeepSeek] completed user {offset}/{len(users)}")
            finally:
                # Quota exhaustion or interruption must not discard successful
                # fragments that have not yet filled a complete write batch.
                self._flush_augmentation_records(handle, dirty_records)
        return records

    @staticmethod
    def _preference_complete(value: Any) -> bool:
        required = {
            "overall_preference",
            "long_term_preference",
            "short_term_preference",
        }
        return isinstance(value, dict) and required.issubset(value)

    @staticmethod
    def _intention_complete(value: Any) -> bool:
        required = {
            "item",
            "inters",
            "user_related_intention",
            "item_related_intention",
        }
        return isinstance(value, dict) and required.issubset(value)

    @classmethod
    def _augmentation_record_complete(cls, record: Any) -> bool:
        if not isinstance(record, dict):
            return False
        intentions = record.get("intentions")
        return (
            cls._preference_complete(record.get("preferences"))
            and isinstance(intentions, dict)
            and cls._intention_complete(intentions.get("train"))
        )

    @staticmethod
    def _flush_augmentation_records(handle, dirty_records: dict[str, dict]) -> None:
        if not dirty_records:
            return
        for record in dirty_records.values():
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        dirty_records.clear()

    def _load_needed_reviews(self) -> dict[tuple[str, str], str]:
        wanted = set()
        for user, sequence in self.dataset.all_item_seqs.items():
            if len(sequence) >= 3:
                wanted.add((user, sequence[-3]))
        review_path = Path(self.dataset.source_raw_dir) / f"reviews_{self.config['category']}_5.json.gz"
        reviews: dict[tuple[str, str], str] = {}
        with gzip.open(review_path, "rb") as handle:
            for raw_line in handle:
                try:
                    decoded = raw_line.decode("utf-8")
                    try:
                        value = json.loads(decoded)
                    except json.JSONDecodeError:
                        decoded = re.sub(r"\btrue\b", "True", decoded)
                        decoded = re.sub(r"\bfalse\b", "False", decoded)
                        decoded = re.sub(r"\bnull\b", "None", decoded)
                        value = ast.literal_eval(decoded)
                except (SyntaxError, ValueError, UnicodeDecodeError):
                    continue
                key = (str(value.get("reviewerID", "")), str(value.get("asin", "")))
                if key in wanted:
                    reviews[key] = str(value.get("reviewText") or value.get("summary") or "").strip()
        return reviews

    def _deepseek_json(self, api_key: str, prompt: str, required: set[str]) -> dict[str, str]:
        endpoint = str(self.config["deepseek_base_url"]).rstrip("/") + "/chat/completions"
        payload = {
            "model": self.config["deepseek_model"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(self.config["deepseek_temperature"]),
            "max_tokens": int(self.config["deepseek_max_tokens"]),
            "thinking": {
                "type": (
                    "enabled"
                    if bool(self.config.get("deepseek_thinking", False))
                    else "disabled"
                )
            },
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(int(self.config["deepseek_max_retries"])):
            try:
                with urllib.request.urlopen(
                    request, timeout=float(self.config["deepseek_timeout_seconds"])
                ) as response:
                    result = json.loads(response.read().decode("utf-8"))
                content = result["choices"][0]["message"]["content"].strip()
                if content.startswith("```"):
                    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I)
                parsed = json.loads(content)
                missing = required.difference(parsed)
                if missing:
                    raise ValueError(f"DeepSeek JSON misses fields: {sorted(missing)}")
                return {key: str(parsed[key]).strip() for key in required}
            except urllib.error.HTTPError as exc:
                error_body = exc.read().decode("utf-8", errors="replace").lower()
                if exc.code in {401, 402, 403} or "insufficient balance" in error_body:
                    raise RuntimeError(
                        "DeepSeek key is invalid or has insufficient balance. "
                        "Successful LCRec fragments have been checkpointed; recharge "
                        "and rerun to resume from the cache."
                    ) from exc
                last_error = exc
                if attempt + 1 < int(self.config["deepseek_max_retries"]):
                    time.sleep(min(2 ** attempt, 30))
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                if attempt + 1 < int(self.config["deepseek_max_retries"]):
                    time.sleep(min(2 ** attempt, 30))
        raise RuntimeError("DeepSeek generation failed after all configured retries.") from last_error
