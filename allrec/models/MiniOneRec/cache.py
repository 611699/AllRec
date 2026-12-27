# 本文件负责 MiniOneRec 的专用缓存:
# 1) 复用 AllRec 公用文本/图像/协同特征缓存构造 SID;
# 2) 生成 MiniOneRec 专用 SID JSON、prefix/info 文件和 JSONL prompt cache;
# 3) 为每次运行提供独立的 prompt 与辅助产物目录；模型 checkpoint 统一保存到 ckpt_dir。
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np

from allrec.models.MiniOneRec.data import (
    FUSION_SEQ_REC_INSTRUCTION,
    ITEM_IDENTIFICATION_INSTRUCTION,
    SID_RECOMMEND_INSTRUCTION,
    build_user_prompt,
    normalize_rl_reward_types,
)
from allrec.models.MiniOneRec.rq_sid import build_rqkmeans_plus_index, build_rqvae_index


SID_TOKEN_RE = re.compile(r"<[^<>]+>")
DEFAULT_SFT_TASKS = ("seq_sid", "item_title_sid", "fusion_seq_title")
DEFAULT_RL_TASKS = ("seq_sid", "title_sid", "seq_title_sid")
ALLOWED_SFT_TASKS = set(DEFAULT_SFT_TASKS)
ALLOWED_RL_TASKS = set(DEFAULT_RL_TASKS)
SID_SIGNATURE_CONFIG_KEYS = [
    "modality",
    "text_feature_extractor",
    "image_feature_extractor",
    "use_pca",
    "PCA_n_components",
    "norm_collaborative_embs",
    "sid_method",
    "n_codebook",
    "codebook_size",
    "rq_epochs",
    "rq_batch_size",
    "rq_lr",
    "rq_weight_decay",
    "rq_eval_step",
    "rq_e_dim",
    "rq_layers",
    "rq_dropout_prob",
    "rq_bn",
    "rq_loss_type",
    "rq_quant_loss_weight",
    "rq_beta",
    "rq_kmeans_init",
    "rq_kmeans_iters",
    "rq_sk_epsilons",
    "rq_sk_iters",
    "rqvae_code_offset",
    "rqkmeans_plus_max_iter",
    "rqkmeans_plus_epochs",
    "rqkmeans_plus_lr",
    "rqkmeans_plus_use_constrained",
    "rqkmeans_plus_code_offset",
]
# SID_SIGNATURE_CONFIG_KEYS 只包含影响 item->SID 的配置。
# tasks/rl_tasks 不在这里，因为它们只影响 prompt cache，不应导致重新训练 RQ SID。


def _clean_text(raw_text: Any) -> str:
    if isinstance(raw_text, list):
        text = ", ".join(map(str, raw_text))
    else:
        text = str(raw_text)
    text = html.unescape(text).strip()
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[\n\t]", " ", text)
    text = re.sub(r" +", " ", text)
    text = re.sub(r"[^\x00-\x7F]", " ", text)
    return text


@dataclass
class MiniOneRecCacheBundle:
    # 路径集合：sid_dir 是可共享的 SID 索引目录，prompt_dir/hf_run_dir 是本次运行私有目录。
    cache_root: str
    processed_dir: str
    sid_hash: str
    sid_dir: str
    prompt_dir: str
    hf_run_dir: str
    index_path: str
    item_path: str
    info_path: str
    sid_to_item_id_path: str
    item_id_to_sid_path: str
    train_jsonl: str
    val_jsonl: str
    test_jsonl: str
    sft_train_jsonl: str
    rl_train_jsonl: str
    semantic_reward_emb_path: str
    manifest_path: str


@dataclass
class MiniOneRecCachePlan:
    # 缓存计划包含路径、签名和参与 SID 构造的 item_id 列表。
    paths: MiniOneRecCacheBundle
    sid_signature: dict
    prompt_signature: dict
    item_ids: list[int]


def _json_dump(path: str, value: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)


def _json_load(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:12]


def _safe_name(value: Any, max_len: int = 48) -> str:
    token = str(value).strip().lower()
    token = token.replace("/", "-")
    token = re.sub(r"[^a-z0-9._-]+", "-", token)
    token = token.strip("._-")
    if not token:
        token = "na"
    return token[:max_len]


def _extractor_name(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "na"
    return _safe_name(text.split("/")[-1])


def _sid_cache_name(config: dict) -> str:
    parts = [
        f"sid-{_safe_name(config.get('sid_method', 'rqvae'))}",
        f"l{int(config.get('n_codebook', 3))}",
        f"k{int(config.get('codebook_size', 256))}",
    ]
    return "__".join(_safe_name(part, max_len=64) for part in parts)


def _prompt_cache_name(config: dict, sid_name: str) -> str:
    return sid_name


def _hf_run_cache_name(config: dict) -> str:
    mode = str(config.get("scratch_vocab_mode", "hf")).strip().lower()
    if not mode:
        mode = "hf"
    return f"vocab-{_safe_name(mode, max_len=32)}"


def _signature_config(config: dict) -> dict:
    sid_method = str(config.get("sid_method", "rqvae")).lower()
    if sid_method not in {"rqvae", "rqkmeans_plus"}:
        raise ValueError("MiniOneRec sid_method must be one of: rqvae, rqkmeans_plus")

    # SID 缓存跟语义表征、PCA 和量化训练参数绑定，避免参数变化时误用旧 SID。
    # 数据集/category 已经体现在 dataset.cache_dir 目录层级里，不再重复写入 signature。
    return {key: config.get(key) for key in SID_SIGNATURE_CONFIG_KEYS}


def _sid_string(tokens: list[str]) -> str:
    return "".join(tokens)

def _normalize_task_list(value: Any, default: tuple[str, ...], allowed: set[str], name: str) -> list[str]:
    # 方法说明：规范化 tasks/rl_tasks，去掉重复任务并校验是否在允许集合内。
    # 返回 list[str]，顺序保留用户配置顺序；后续 manifest 会记录这个顺序。
    if value is None:
        tasks = list(default)
    elif isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"none", "null", "[]"}:
            tasks = []
        else:
            tasks = [part.strip() for part in text.split(",") if part.strip()]
    elif isinstance(value, (list, tuple, set)):
        tasks = [str(part).strip() for part in value if str(part).strip()]
    else:
        raise TypeError(f"MiniOneRec {name} must be a list or comma-separated string.")

    deduped = []
    for task in tasks:
        if task not in allowed:
            raise ValueError(f"MiniOneRec {name} contains unsupported task '{task}'. Allowed: {sorted(allowed)}")
        if task not in deduped:
            deduped.append(task)
    if not deduped:
        raise ValueError(f"MiniOneRec {name} cannot be empty.")
    return deduped


def _write_jsonl(path: str, records: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _clone_task_record(record: dict, task: str, history_key: str | None = None) -> dict:
    out = dict(record)
    out["task"] = task
    if history_key is not None:
        out["history_key"] = history_key
    return out


def resolve_semantic_reward_modality(config: dict) -> str | None:
    """仅在 RL 使用语义奖励时解析实际向量模态。"""
    stage = str(config.get("train_stage", "sft_rl")).strip().lower()
    if stage not in {"sft_rl", "rl"} or "semantic" not in normalize_rl_reward_types(config.get("rl_reward_type")):
        return None
    modality = str(config.get("rl_semantic_reward_modality", "text")).strip().lower()
    if modality == "same_as_sid":
        modality = str(config.get("modality", "text")).strip().lower()
    if modality not in {"text", "image", "multimodal", "collaborative"}:
        raise ValueError(
            f"MiniOneRec 不支持 rl_semantic_reward_modality={modality!r}，"
            "可选值为 same_as_sid、text、image、multimodal、collaborative。"
        )
    return modality


class MiniOneRecCacheManager:
    def __init__(self, config: dict, dataset, split_datasets: dict, logger):
        self.config = config
        self.dataset = dataset
        self.split_datasets = split_datasets
        self.logger = logger
        self.reward_modality = resolve_semantic_reward_modality(config)
        self.base_cache_root = os.path.join(dataset.processed_dir, "MiniOneRec")
        self.shared_cache_root = os.path.join(self.base_cache_root, "shared")
        run_id = str(config.get("minionerec_run_id") or "").strip()
        if not run_id:
            accelerator = config.get("accelerator")
            if accelerator is not None and getattr(accelerator, "num_processes", 1) > 1:
                raise ValueError(
                    "MiniOneRec multi-process cache requires a shared minionerec_run_id. "
                    "The pipeline should create it on the main process and broadcast it to all workers."
                )
            run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            self.config["minionerec_run_id"] = run_id
        self.run_id = _safe_name(run_id, max_len=64)
        self.cache_root = os.path.join(self.base_cache_root, self.run_id)

    def prepare(self) -> MiniOneRecCacheBundle:
        # 方法说明：检查或构建 SID cache、prompt cache，以及 RL semantic reward embedding cache。
        os.makedirs(self.cache_root, exist_ok=True)
        accelerator = self.config.get("accelerator")
        if accelerator is None or accelerator.is_main_process:
            self._log(f"[MiniOneRec] Run cache root: {self.cache_root}")
        plan = self._build_cache_plan()
        paths = plan.paths

        if self._sid_cache_ready(paths, plan.sid_signature):
            self._log(f"[MiniOneRec] Loaded SID cache: {paths.sid_dir}")
        else:
            self._build_sid_cache(paths, plan.sid_signature, plan.item_ids)

        if self._prompt_cache_ready(paths, plan.prompt_signature):
            self._log(f"[MiniOneRec] Loaded prompt cache: {paths.prompt_dir}")
        else:
            self._build_prompt_cache(paths, plan.prompt_signature)
        if self.reward_modality is not None:
            self._prepare_semantic_reward_cache(paths)
        return paths

    def wait_until_ready(
        self,
        timeout_seconds: float = 8 * 60 * 60,
        poll_interval_seconds: float = 10.0,
    ) -> MiniOneRecCacheBundle:
        # 方法说明：非主进程轮询等待主进程构建完成全部必要缓存。
        plan = self._build_cache_plan()
        start_time = time.time()
        last_log_time = 0.0
        while True:
            if self._cache_ready(plan):
                return plan.paths
            elapsed = time.time() - start_time
            if elapsed > timeout_seconds:
                raise TimeoutError(
                    "Timed out waiting for MiniOneRec cache built by the main process. "
                    f"cache_root={self.cache_root}, waited={elapsed:.1f}s, timeout={timeout_seconds:.1f}s"
                )
            if elapsed - last_log_time >= 60:
                self._log(
                    f"[MiniOneRec] Waiting for main-process cache build: "
                    f"{elapsed:.0f}s elapsed, cache_root={self.cache_root}"
                )
                last_log_time = elapsed
            time.sleep(float(poll_interval_seconds))

    def _build_cache_plan(self) -> MiniOneRecCachePlan:
        # item_ids 为 AllRec 内部 item id，排除 0 号 padding item；长度为 n_items-1。
        item_ids = list(range(1, self.dataset.n_items))
        data_sig = {
            "n_users": self.dataset.n_users,
            "n_items": self.dataset.n_items,
            "n_interactions": self.dataset.n_interactions,
            "id2item_hash": _stable_hash(self.dataset.id_mapping.get("id2item", [])),
        }
        sid_config = _signature_config(self.config)
        sid_config["item_feature_hash"] = self._item_feature_signature_hash(item_ids)
        sid_signature = {
            "config": sid_config,
            "data": data_sig,
        }
        # sid_hash 绑定数据规模、item 特征和 SID/RQ 超参数；变化后自动进入新共享目录。
        sid_name = _sid_cache_name(self.config)
        sid_hash = f"{sid_name}__{_stable_hash(sid_signature)}"
        prompt_name = _prompt_cache_name(self.config, sid_hash)
        sid_dir = os.path.join(self.shared_cache_root, "sid", sid_hash)
        prompt_dir = os.path.join(self.cache_root, "prompts", prompt_name)
        hf_run_dir = os.path.join(self.cache_root, "hf_runs", sid_hash, _hf_run_cache_name(self.config))
        reward_path = ""
        if self.reward_modality is not None:
            reward_path = os.path.join(
                self.base_cache_root, "semantic_reward", sid_hash, self.reward_modality,
                "semantic_reward_embs.npy",
            )

        paths = MiniOneRecCacheBundle(
            cache_root=self.cache_root,
            processed_dir=self.dataset.processed_dir,
            sid_hash=sid_hash,
            sid_dir=sid_dir,
            prompt_dir=prompt_dir,
            hf_run_dir=hf_run_dir,
            index_path=os.path.join(sid_dir, "index.json"),
            item_path=os.path.join(sid_dir, "item.json"),
            info_path=os.path.join(sid_dir, "info.txt"),
            sid_to_item_id_path=os.path.join(sid_dir, "sid_to_item_id.json"),
            item_id_to_sid_path=os.path.join(sid_dir, "item_id_to_sid.json"),
            train_jsonl=os.path.join(prompt_dir, "train.jsonl"),
            val_jsonl=os.path.join(prompt_dir, "val.jsonl"),
            test_jsonl=os.path.join(prompt_dir, "test.jsonl"),
            sft_train_jsonl=os.path.join(prompt_dir, "sft_train.jsonl"),
            rl_train_jsonl=os.path.join(prompt_dir, "rl_train.jsonl"),
            semantic_reward_emb_path=reward_path,
            manifest_path=os.path.join(sid_dir, "manifest.json"),
        )
        # paths 中的 *_jsonl 是后续 trainer 直接读取的文件：
        # - train/val/test_jsonl: 基础 seq_sid 评估样本。
        # - sft_train_jsonl: 多任务 SFT 样本。
        # - rl_train_jsonl: GRPO/RL 样本，额外保留 history_key/history_item_ids 供 reward 使用。

        prompt_signature = {
            "sid_hash": sid_hash,
            "tokenizer_datasets_mode": self.config.get("tokenizer_datasets_mode"),
            "max_item_seq_len": self.config.get("max_item_seq_len"),
            "minionerec_prompt_max_history": self.config.get("minionerec_prompt_max_history"),
            "tasks": _normalize_task_list(
                self.config.get("tasks"), DEFAULT_SFT_TASKS, ALLOWED_SFT_TASKS, "tasks"
            ),
            "rl_tasks": _normalize_task_list(
                self.config.get("rl_tasks"), DEFAULT_RL_TASKS, ALLOWED_RL_TASKS, "rl_tasks"
            ),
        }
        # prompt_signature 绑定 max history、任务集合和 SID hash；任务配置变化时只重建 prompt cache。
        return MiniOneRecCachePlan(
            paths=paths,
            sid_signature=sid_signature,
            prompt_signature=prompt_signature,
            item_ids=item_ids,
        )

    def _item_feature_signature_hash(self, item_ids: list[int]) -> str:
        core_meta = getattr(self.dataset, "item2meta", None) or {}
        all_meta = getattr(self.dataset, "item2allmeta", None) or {}
        image_urls = getattr(self.dataset, "item2imgUrl", None) or {}
        payload = []
        for item_id in item_ids:
            raw_item = self.dataset.id_mapping["id2item"][item_id]
            payload.append({
                "raw_item": raw_item,
                "text_meta": core_meta.get(raw_item) if isinstance(core_meta, dict) else None,
                "all_meta": all_meta.get(raw_item) if isinstance(all_meta, dict) else None,
                "image_url": image_urls.get(raw_item) if isinstance(image_urls, dict) else None,
            })
        return _stable_hash(payload)

    def _cache_ready(self, plan: MiniOneRecCachePlan) -> bool:
        if not self._sid_cache_ready(plan.paths, plan.sid_signature):
            return False
        if not self._prompt_cache_ready(plan.paths, plan.prompt_signature):
            return False
        if self.reward_modality is not None and not os.path.exists(plan.paths.semantic_reward_emb_path):
            return False
        return True

    def _sid_cache_ready(self, paths: MiniOneRecCacheBundle, signature: dict) -> bool:
        required = [
            paths.index_path,
            paths.item_path,
            paths.info_path,
            paths.sid_to_item_id_path,
            paths.item_id_to_sid_path,
            paths.manifest_path,
        ]
        if not all(os.path.exists(path) for path in required):
            return False
        try:
            manifest = _json_load(paths.manifest_path)
        except (OSError, json.JSONDecodeError):
            return False
        return manifest.get("signature") == signature

    def _prompt_cache_ready(self, paths: MiniOneRecCacheBundle, signature: dict) -> bool:
        manifest_path = os.path.join(paths.prompt_dir, "manifest.json")
        required = [
            paths.train_jsonl,
            paths.val_jsonl,
            paths.test_jsonl,
            paths.sft_train_jsonl,
            paths.rl_train_jsonl,
            manifest_path,
        ]
        if not all(os.path.exists(path) for path in required):
            return False
        try:
            manifest = _json_load(manifest_path)
        except (OSError, json.JSONDecodeError):
            return False
        return manifest.get("signature") == signature

    def _build_sid_cache(self, paths: MiniOneRecCacheBundle, signature: dict, item_ids: list[int]) -> None:
        # 方法说明：用 text/image/multimodal/collaborative embedding 训练 RQ SID，并写出 SID 映射文件。
        os.makedirs(paths.sid_dir, exist_ok=True)
        item_meta = self._build_item_meta(item_ids)
        _json_dump(paths.item_path, item_meta)

        sid_method = str(self.config.get("sid_method", "rqvae")).lower()
        embeddings = self._load_or_encode_embeddings(item_ids)
        # embeddings: np.ndarray[float32]，形状 [n_items-1, d]；每行对应 item_ids 中的一个非 padding item。
        rq_checkpoint_dir = os.path.join(paths.sid_dir, "rq_checkpoints")
        if sid_method == "rqvae":
            item_id_to_tokens = build_rqvae_index(
                embeddings,
                item_ids,
                self.config,
                checkpoint_dir=rq_checkpoint_dir,
                logger=self.logger,
            )
        elif sid_method == "rqkmeans_plus":
            item_id_to_tokens = build_rqkmeans_plus_index(
                embeddings,
                item_ids,
                self.config,
                checkpoint_dir=rq_checkpoint_dir,
                logger=self.logger,
            )
        else:
            raise ValueError("MiniOneRec sid_method must be one of: rqvae, rqkmeans_plus")

        # item_id_to_tokens: dict[str, list[str]]，value 是分层 SID token 列表，例如 ["<a_1>", "<b_9>", "<c_4>"]。
        _json_dump(paths.index_path, item_id_to_tokens)
        item_id_to_sid = {str(item): _sid_string(tokens) for item, tokens in item_id_to_tokens.items()}
        # item_id_to_sid: dict[str, str]；sid_to_item_id: dict[str, int]，用于生成后映射回推荐 item。
        sid_to_item_id = {sid: int(item) for item, sid in item_id_to_sid.items()}
        _json_dump(paths.item_id_to_sid_path, item_id_to_sid)
        _json_dump(paths.sid_to_item_id_path, sid_to_item_id)
        self._write_info(paths.info_path, item_meta, item_id_to_sid)
        _json_dump(paths.manifest_path, {"signature": signature, "sid_hash": paths.sid_hash})
        self._log(f"[MiniOneRec] Built SID cache: {paths.sid_dir}")

    def _build_item_meta(self, item_ids: list[int]) -> dict[str, dict[str, Any]]:
        # 方法说明：整理 item title/description，用于 title 相关任务和 info.txt。
        out = {}
        allmeta = getattr(self.dataset, "item2allmeta", None) or {}
        core = getattr(self.dataset, "item2meta", None) or {}
        for item_id in item_ids:
            raw_item = self.dataset.id_mapping["id2item"][item_id]
            meta = allmeta.get(raw_item, {}) if isinstance(allmeta, dict) else {}
            title = meta.get("title") if isinstance(meta, dict) else None
            description = meta.get("description") if isinstance(meta, dict) else None
            if isinstance(description, list):
                description = " ".join(str(x) for x in description if x)
            clean_title = _clean_text(title or "")
            has_title = bool(clean_title)
            if not has_title:
                clean_title = _clean_text(raw_item) or str(raw_item)
            if not description:
                description = core.get(raw_item, "") if isinstance(core, dict) else ""
            out[str(item_id)] = {
                "raw_item": str(raw_item),
                "title": clean_title,
                "has_title": has_title,
                "description": _clean_text(str(description or "")),
            }
        return out

    def _load_or_encode_embeddings(self, item_ids: list[int]) -> np.ndarray:
        embeddings = self._prepare_modality_embeddings()
        self._check_embedding_rows(embeddings, len(item_ids), "MiniOneRec SID modality embeddings")
        return embeddings.astype(np.float32, copy=False)

    def _shared_feature_encoder(self):
        try:
            from allrec.tokenizer import AbstractTokenizer
        except ImportError as exc:
            raise ImportError(
                "MiniOneRec needs AllRec's shared feature encoder for text/image embeddings. "
                "Install the AllRec dependencies, including torch, transformers and sentence-transformers."
            ) from exc

        class SharedFeatureEncoder(AbstractTokenizer):
            @property
            def max_history_sequence_len(self):
                return self.config["max_item_seq_len"]

            def _init_tokenizer(self):
                return None

        encoder = SharedFeatureEncoder(dict(self.config), self.dataset)
        return encoder

    @staticmethod
    def _l2norm_rows(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

    @staticmethod
    def _check_embedding_rows(embeddings: np.ndarray, expected: int, name: str) -> None:
        if embeddings.shape[0] != expected:
            raise ValueError(f"{name} row mismatch: got {embeddings.shape[0]}, expected {expected}.")

    def _load_collaborative_embeddings(self, processed_dir: str) -> np.ndarray:
        # 方法说明：读取共享协同 item embedding，可接受 [n_items, d] 或 [n_items-1, d]。
        path = os.path.join(processed_dir, "SASRec_plus_item_collaborative_embs.json")
        if not os.path.exists(path):
            raise FileNotFoundError(
                "MiniOneRec modality='collaborative' requires shared collaborative embeddings at "
                f"{path}. Generate them first with SASRec_plus and save_item_collaborative_embs=True, "
                "or choose modality=text/image/multimodal."
            )
        embs = np.array(_json_load(path), dtype=np.float32)
        if embs.ndim != 2 or not embs.shape[1] or not np.isfinite(embs).all():
            raise ValueError(f"{path} 协同向量必须为有限值二维矩阵，实际形状 {embs.shape}")
        if embs.shape[0] == self.dataset.n_items:
            embs = embs[1:]
        self._check_embedding_rows(embs, self.dataset.n_items - 1, "collaborative embeddings")
        if bool(self.config.get("norm_collaborative_embs", True)):
            embs = self._l2norm_rows(embs)
        return embs.astype(np.float32, copy=False)

    def _apply_pca(self, embeddings: np.ndarray, n_components: int, name: str) -> np.ndarray:
        # 方法说明：PCA 降维并 L2 normalize；输入/输出形状为 [n_items-1, d] -> [n_items-1, n_components]。
        try:
            from sklearn.decomposition import PCA
        except ImportError as exc:
            raise ImportError("MiniOneRec use_pca=True requires scikit-learn.") from exc
        max_components = min(embeddings.shape[0], embeddings.shape[1])
        if n_components > max_components:
            self._log(
                f"[MiniOneRec] PCA_n_components={n_components} exceeds {name} max={max_components}; "
                f"use {max_components} instead."
            )
            n_components = max_components
        pca = PCA(n_components=n_components, whiten=True, random_state=int(self.config.get("rand_seed", 2026)))
        out = pca.fit_transform(embeddings).astype(np.float32, copy=False)
        return self._l2norm_rows(out)

    def _prepare_modality_embeddings(self) -> np.ndarray:
        # 方法说明：按 modality 选择 SID 构造输入 embedding。
        modality = str(self.config.get("modality", "text")).lower()
        # 超参数说明：modality 选择 text/image/multimodal/collaborative；use_pca/PCA_n_components 控制降维。
        if modality not in {"text", "image", "multimodal", "collaborative"}:
            raise ValueError("MiniOneRec modality must be one of: text, image, multimodal, collaborative.")

        processed_dir = self.dataset.processed_dir
        os.makedirs(processed_dir, exist_ok=True)
        encoder = None

        def text_embeddings() -> np.ndarray:
            nonlocal encoder
            if encoder is None:
                encoder = self._shared_feature_encoder()
            return encoder._encode_text_embs(self.dataset, processed_dir).astype(np.float32, copy=False)

        def image_embeddings() -> np.ndarray:
            nonlocal encoder
            if encoder is None:
                encoder = self._shared_feature_encoder()
            return encoder._encode_img_embs(self.dataset, processed_dir).astype(np.float32, copy=False)

        if modality == "text":
            embs = text_embeddings()
            if bool(self.config.get("use_pca", False)):
                embs = self._apply_pca(embs, int(self.config.get("PCA_n_components", 512)), "text")
            return embs

        if modality == "image":
            embs = image_embeddings()
            if bool(self.config.get("use_pca", False)):
                embs = self._apply_pca(embs, int(self.config.get("PCA_n_components", 512)), "image")
            return embs

        if modality == "collaborative":
            embs = self._load_collaborative_embeddings(processed_dir)
            if bool(self.config.get("use_pca", False)):
                embs = self._apply_pca(embs, int(self.config.get("PCA_n_components", 512)), "collaborative")
            return embs

        text = text_embeddings()
        image = image_embeddings()
        if bool(self.config.get("use_pca", False)):
            # multimodal + PCA 时文本和图像各取一半维度后拼接。
            half = max(1, int(self.config.get("PCA_n_components", 512)) // 2)
            text = self._apply_pca(text, half, "multimodal-text")
            image = self._apply_pca(image, half, "multimodal-image")
        else:
            text = self._l2norm_rows(text)
            image = self._l2norm_rows(image)
        return np.concatenate([text, image], axis=1).astype(np.float32, copy=False)

    def _prepare_reward_modality_embeddings(self) -> np.ndarray:
        # 方法说明：为 semantic reward 准备 item embedding，可与 SID 构造 modality 不同。
        modality = self.reward_modality
        if modality is None:
            raise RuntimeError("MiniOneRec 当前未启用 RL 语义奖励。")

        processed_dir = self.dataset.processed_dir
        os.makedirs(processed_dir, exist_ok=True)
        encoder = None

        def text_embeddings() -> np.ndarray:
            nonlocal encoder
            if encoder is None:
                encoder = self._shared_feature_encoder()
            return encoder._encode_text_embs(self.dataset, processed_dir).astype(np.float32, copy=False)

        def image_embeddings() -> np.ndarray:
            nonlocal encoder
            if encoder is None:
                encoder = self._shared_feature_encoder()
            return encoder._encode_img_embs(self.dataset, processed_dir).astype(np.float32, copy=False)

        if modality == "text":
            return text_embeddings()
        if modality == "image":
            return image_embeddings()
        if modality == "collaborative":
            return self._load_collaborative_embeddings(processed_dir)

        text = self._l2norm_rows(text_embeddings())
        image = self._l2norm_rows(image_embeddings())
        return np.concatenate([text, image], axis=1).astype(np.float32, copy=False)

    def _prepare_semantic_reward_cache(self, paths: MiniOneRecCacheBundle) -> None:
        # 方法说明：写出带 padding 第 0 行的 reward embedding，形状 [n_items, d]，便于按 item_id 直接索引。
        if os.path.exists(paths.semantic_reward_emb_path):
            self._log(f"[MiniOneRec] Loaded semantic reward embedding cache: {paths.semantic_reward_emb_path}")
            return
        embeddings = self._prepare_reward_modality_embeddings()
        self._check_embedding_rows(embeddings, self.dataset.n_items - 1, "semantic reward embeddings")
        embeddings = self._l2norm_rows(embeddings)
        with_padding = np.zeros((self.dataset.n_items, embeddings.shape[1]), dtype=np.float32)
        # embeddings: [n_items-1, d]，不含 padding；with_padding: [n_items, d]，第 0 行全 0。
        # reward 函数后续可直接用 AllRec item_id 索引 with_padding[item_id]，不用再做 item_id-1 偏移。
        with_padding[1:] = embeddings.astype(np.float32, copy=False)
        os.makedirs(os.path.dirname(paths.semantic_reward_emb_path), exist_ok=True)
        tmp_path = f"{paths.semantic_reward_emb_path}.{self.run_id}.tmp.npy"
        np.save(tmp_path, with_padding)
        os.replace(tmp_path, paths.semantic_reward_emb_path)
        self._log(
            f"[MiniOneRec] Saved semantic reward embeddings {with_padding.shape} "
            f"to {paths.semantic_reward_emb_path}"
        )

    def _write_info(self, path: str, item_meta: dict, item_id_to_sid: dict[str, str]) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for item_id in sorted(item_id_to_sid, key=lambda x: int(x)):
                meta = item_meta[item_id]
                f.write(f"{item_id_to_sid[item_id]}\t{meta['title']}\t{item_id}\n")

    def _build_prompt_cache(self, paths: MiniOneRecCacheBundle, signature: dict) -> None:
        # 方法说明：先构造基础 seq_sid split records，再扩展成 SFT 多任务和 RL 多任务 JSONL。
        os.makedirs(paths.prompt_dir, exist_ok=True)
        item_id_to_sid = _json_load(paths.item_id_to_sid_path)
        item_meta = _json_load(paths.item_path)

        train_records = self._build_split_records("train", item_id_to_sid, item_meta)
        val_records = self._build_split_records("val", item_id_to_sid, item_meta)
        test_records = self._build_split_records("test", item_id_to_sid, item_meta)
        # train/val/test_records: list[dict]；每个 dict 代表一个 next-item 预测样本。
        # train 可能由滑窗扩展成多个样本，val/test 通常每个用户一条尾部预测样本。
        _write_jsonl(paths.train_jsonl, train_records)
        _write_jsonl(paths.val_jsonl, val_records)
        _write_jsonl(paths.test_jsonl, test_records)

        train_tasks = signature["tasks"]
        rl_tasks = signature["rl_tasks"]
        sft_records, sft_counts = self._build_sft_task_records(train_records, item_id_to_sid, item_meta, train_tasks)
        rl_records, rl_counts = self._build_rl_task_records(train_records, item_id_to_sid, item_meta, rl_tasks)
        _write_jsonl(paths.sft_train_jsonl, sft_records)
        _write_jsonl(paths.rl_train_jsonl, rl_records)

        counts = {
            "seq_train": len(train_records),
            "seq_val": len(val_records),
            "seq_test": len(test_records),
            "sft_train": len(sft_records),
            "rl_train": len(rl_records),
            "tasks": sft_counts,
            "rl_tasks": rl_counts,
        }
        _json_dump(os.path.join(paths.prompt_dir, "manifest.json"), {
            "signature": signature,
            "counts": counts,
        })
        self._log(f"[MiniOneRec] Built prompt cache: {paths.prompt_dir}, counts={counts}")

    def _build_split_records(self, split: str, item_id_to_sid: dict, item_meta: dict) -> list[dict]:
        # 方法说明：把 AllRec 序列样本转成 MiniOneRec next-SID prompt；train 默认滑窗，val/test 用尾部预测。
        max_history = self.config.get("minionerec_prompt_max_history")
        if max_history is None:
            max_history = self.config.get("max_item_seq_len")
        max_history = int(max_history)

        def emit_record(user, history_raw, target_raw):
            # history_raw/target_raw 是原始 item id；转换为 AllRec 内部 item_id 后过滤无 SID 的历史。
            history_ids = [int(self.dataset.item2id[x]) for x in history_raw if x in self.dataset.item2id]
            target_id = int(self.dataset.item2id[target_raw])
            # history_ids: list[int]，长度 <= max_history；target_id: int，当前窗口要预测的下一个 item。
            if str(target_id) not in item_id_to_sid:
                return None
            history_ids = [x for x in history_ids if str(x) in item_id_to_sid]
            if not history_ids:
                return None
            history_sids = [item_id_to_sid[str(x)] for x in history_ids]
            target_sid = item_id_to_sid[str(target_id)]
            history_text = ", ".join(history_sids)
            # history_sids: list[str]，与 history_ids 等长且顺序一致；
            # history_key: str，把 history_sids 用 "::" 拼起来，RL 阶段用它从 prompt 反查 target。
            return {
                # JSONL 记录结构：history_item_ids/list[int] 与 history_item_sids/list[str] 用于 prompt/reward；
                # target_item_id 是标量 int，target_sid 是 completion 监督目标。
                "user": str(user),
                "history_raw_items": [str(x) for x in history_raw],
                "history_item_ids": history_ids,
                "history_item_sids": history_sids,
                "history_titles": [item_meta[str(x)]["title"] for x in history_ids],
                "history_key": "::".join(history_sids),
                "target_raw_item": str(target_raw),
                "target_item_id": target_id,
                "target_sid": target_sid,
                "target_title": item_meta[str(target_id)]["title"],
                "instruction": SID_RECOMMEND_INSTRUCTION,
                "prompt": build_user_prompt(history_text),
                "completion": target_sid + "\n",
            }

        records = []
        for row in self.split_datasets[split]:
            user = row["user"]
            item_seq = list(row["item_seq"])
            if split == "train":
                for i in range(1, len(item_seq)):
                    start = max(0, i - max_history)
                    record = emit_record(user, item_seq[start:i], item_seq[i])
                    if record is not None:
                        records.append(record)
            else:
                tail = item_seq[-(max_history + 1):]
                if len(tail) >= 2:
                    record = emit_record(user, tail[:-1], tail[-1])
                    if record is not None:
                        records.append(record)
        return records

    @staticmethod
    def _has_title(item_meta: dict, item_id: int | str) -> bool:
        meta = item_meta.get(str(item_id), {})
        if "has_title" in meta:
            return bool(meta["has_title"])
        return bool(_clean_text(meta.get("title") or ""))

    @staticmethod
    def _title2sid_prompt(title: str) -> str:
        return (
            "### User Input: \n"
            f"Which item has the title: {title}?\n\n"
            "### Response:\n"
        )

    @staticmethod
    def _sid2title_prompt(sid: str) -> str:
        return (
            "### User Input: \n"
            f"What is the title of item \"{sid}\"?\n\n"
            "### Response:\n"
        )

    @staticmethod
    def _fusion_seq_title_prompt(history_sid_text: str) -> str:
        return (
            "### User Input: \n"
            f"The user has sequentially interacted with items {history_sid_text}. "
            "Can you recommend the next item for him? Tell me the title of the item\n\n"
            "### Response:\n"
        )

    @staticmethod
    def _seq_title2sid_prompt(history_titles: list[str]) -> str:
        title_text = ", ".join(f"\"{title}\"" for title in history_titles)
        return (
            "### User Input: \n"
            f"Given the title sequence of user historical interactive items: {title_text}, "
            "can you recommend a suitable next item for the user?\n\n"
            "### Response:\n"
        )

    def _build_sft_task_records(
        self,
        seq_records: list[dict],
        item_id_to_sid: dict,
        item_meta: dict,
        tasks: list[str],
    ) -> tuple[list[dict], dict[str, int]]:
        # 方法说明：按 tasks 扩展监督任务：序列推荐、title<->SID 识别、SID 序列到 title 融合推荐。
        # 输入 seq_records 是基础 next-item 样本；输出 records 是多任务混合样本。
        # 每条输出样本都至少包含 task/prompt/completion/target_item_id/target_sid，便于同一个 SFT Dataset 读取。
        records: list[dict] = []
        counts = {task: 0 for task in tasks}

        if "seq_sid" in tasks:
            seq_task_records = [_clone_task_record(record, "seq_sid") for record in seq_records]
            records.extend(seq_task_records)
            counts["seq_sid"] = len(seq_task_records)

        if "item_title_sid" in tasks:
            title_records = []
            # item_title_sid 会生成两个方向的识别任务：
            # - item_title2sid: 给 title 生成 SID。
            # - item_sid2title: 给 SID 生成 title。
            # 第二个方向不直接用于推荐指标，但帮助 LLM 建立 SID 与自然语言 item 语义之间的双向关联。
            for item_id in sorted(item_id_to_sid, key=lambda x: int(x)):
                if not self._has_title(item_meta, item_id):
                    continue
                sid = item_id_to_sid[str(item_id)]
                title = item_meta[str(item_id)]["title"]
                title_records.append({
                    "task": "item_title2sid",
                    "history_key": f"item_title2sid::{item_id}",
                    "target_item_id": int(item_id),
                    "target_sid": sid,
                    "target_title": title,
                    "instruction": ITEM_IDENTIFICATION_INSTRUCTION,
                    "prompt": self._title2sid_prompt(title),
                    "completion": sid + "\n",
                })
                title_records.append({
                    "task": "item_sid2title",
                    "history_key": f"item_sid2title::{item_id}",
                    "target_item_id": int(item_id),
                    "target_sid": sid,
                    "target_title": title,
                    "instruction": ITEM_IDENTIFICATION_INSTRUCTION,
                    "prompt": self._sid2title_prompt(sid),
                    "completion": title + "\n",
                })
            records.extend(title_records)
            counts["item_title_sid"] = len(title_records)

        if "fusion_seq_title" in tasks:
            fusion_records = []
            # fusion_seq_title 仍以历史 SID 为输入，但 completion 是 target title；
            # 目的是让模型不仅会生成离散 SID，也能把 SID 序列和 item 文本空间对齐。
            for record in seq_records:
                target_id = int(record["target_item_id"])
                if not self._has_title(item_meta, target_id):
                    continue
                history_sid_text = ", ".join(record["history_item_sids"])
                fusion_records.append({
                    **record,
                    "task": "fusion_seq_title",
                    "history_key": f"fusion_seq_title::{record['history_key']}",
                    "instruction": FUSION_SEQ_REC_INSTRUCTION,
                    "prompt": self._fusion_seq_title_prompt(history_sid_text),
                    "completion": item_meta[str(target_id)]["title"] + "\n",
                })
            records.extend(fusion_records)
            counts["fusion_seq_title"] = len(fusion_records)

        return records, counts

    def _build_rl_task_records(
        self,
        seq_records: list[dict],
        item_id_to_sid: dict,
        item_meta: dict,
        tasks: list[str],
    ) -> tuple[list[dict], dict[str, int]]:
        # 方法说明：按 rl_tasks 构造 GRPO prompt；reward 函数会基于 target_sid/target_item_id/history_item_ids 打分。
        # RL 记录会保留 history_key 和 history_item_ids：
        # - rule/ranking/hepo 主要依赖 target_sid。
        # - semantic/collaborative reward 需要 target_item_id 或 history_item_ids 来索引 embedding。
        records: list[dict] = []
        counts = {task: 0 for task in tasks}

        if "seq_sid" in tasks:
            seq_task_records = [_clone_task_record(record, "seq_sid") for record in seq_records]
            records.extend(seq_task_records)
            counts["seq_sid"] = len(seq_task_records)

        if "title_sid" in tasks:
            title_records = []
            for item_id in sorted(item_id_to_sid, key=lambda x: int(x)):
                if not self._has_title(item_meta, item_id):
                    continue
                sid = item_id_to_sid[str(item_id)]
                title = item_meta[str(item_id)]["title"]
                title_records.append({
                    "task": "title_sid",
                    "history_key": f"title_sid::{item_id}",
                    "target_item_id": int(item_id),
                    "target_sid": sid,
                    "target_title": title,
                    "prompt": self._title2sid_prompt(title),
                    "completion": sid + "\n",
                })
            records.extend(title_records)
            counts["title_sid"] = len(title_records)

        if "seq_title_sid" in tasks:
            seq_title_records = []
            for record in seq_records:
                history_item_ids = [int(item_id) for item_id in record["history_item_ids"]]
                if not all(self._has_title(item_meta, item_id) for item_id in history_item_ids):
                    continue
                seq_title_records.append({
                    **record,
                    "task": "seq_title_sid",
                    "history_key": f"seq_title_sid::{record['history_key']}",
                    "prompt": self._seq_title2sid_prompt(record["history_titles"]),
                    "completion": record["target_sid"] + "\n",
                })
            records.extend(seq_title_records)
            counts["seq_title_sid"] = len(seq_title_records)

        return records, counts

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger.info(message)
