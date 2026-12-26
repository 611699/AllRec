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

from .rq_sid import build_rqkmeans_plus_index, build_rqvae_index
from allrec.models.OneRecThink.data import write_jsonl


SID_PREFIXES = ["s_a", "s_b", "s_c", "s_d"]
# OneRecThink 官方 SID 固定 4 层，每层 token 前缀分别是 s_a/s_b/s_c/s_d。
# 每个 item 的 SID 最终写成 <|sid_begin|><s_a_i><s_b_j><s_c_k><s_d_l><|sid_end|>。
MISSING_TEXT = "missing"
ITEM_TEXT_FORMAT_VERSION = "explicit-labels-v2"
PROMPT_FORMAT_VERSION = "onerecthink-prompts-v2"
SID_SIGNATURE_CONFIG_KEYS = [
    "rand_seed",
    "sid_method",
    "modality",
    "text_feature_extractor",
    "image_feature_extractor",
    "item_text_format_version",
    "item_text_fields",
    "item_title_max_chars",
    "item_categories_max_chars",
    "item_price_max_chars",
    "use_pca",
    "PCA_n_components",
    "norm_collaborative_embs",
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
# 这些 key 都会影响 SID 的实际结果，而不会影响后续 SFT/RL 的训练超参数。
# 例如 rq_epochs/codebook_size/modality 改了，item->SID 会变；rec_epochs/micro_batch_size 改了，SID 不应重建。


@dataclass
class OneRecThinkCacheBundle:
    # 路径集合：SID cache 是可共享的 item->SID 索引，prompt cache 是本次数据划分对应的训练/评测 JSONL。
    # 重要文件关系：
    # - index_path: item_id -> ["<s_a_i>", "<s_b_j>", ...]，保留分层 token 列表，便于检查每层 code。
    # - item_id_to_sid_path: item_id -> 完整 SID 字符串，是训练/评测 prompt 使用的形式。
    # - sid_to_item_id_path: 完整 SID 字符串 -> item_id，是生成后计算推荐指标的反查表。
    # - info_path: 每行 "SID<TAB>title<TAB>item_id"，供人工检查和部分约束解码逻辑使用。
    cache_root: str
    processed_dir: str
    sid_dir: str
    prompt_dir: str
    index_path: str
    item_path: str
    prompt_item_path: str
    info_path: str
    item_id_to_sid_path: str
    sid_to_item_id_path: str
    manifest_path: str
    alignment_train_jsonl: str
    alignment_val_jsonl: str
    alignment_test_jsonl: str
    rec_train_jsonl: str
    rec_val_jsonl: str
    rec_test_jsonl: str
    ra_train_jsonl: str
    ra_val_jsonl: str
    ra_test_jsonl: str


def _json_dump(path: str, value: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp_path = f"{path}.tmp.{os.getpid()}"
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(value, f, indent=2, ensure_ascii=False)
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def _json_load(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _stable_hash(value: Any) -> str:
    # value 可以是 dict/list/标量；先用 sort_keys=True 序列化，保证同样内容在不同进程得到同一 hash。
    # 返回 12 位 md5 前缀，用于目录名和 manifest，不用于安全校验。
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:12]


def _hash_file(path: str) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_name(value: Any, max_len: int = 64) -> str:
    # 把任意配置值转成可作为目录名的短字符串；主要用于 sid-rqvae__l4__k256 这类 cache 目录。
    token = str(value).strip().lower().replace("/", "-")
    token = re.sub(r"[^a-z0-9._-]+", "-", token).strip("._-")
    return (token or "na")[:max_len]


def _clean_text(raw_text: Any) -> str:
    # raw_text 可能来自 Amazon metadata，类型可能是 str/list/None。
    # 清洗目标是得到纯 ASCII、无 HTML tag、无换行制表符的短文本，避免 prompt 和 embedding cache 不稳定。
    if raw_text is None:
        return ""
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


def _format_categories(value: Any) -> str:
    # categories 在不同数据集中可能是 list[str]、list[list[str]] 或字符串；
    # 统一成 "A > B > C" 形式，便于 SentenceTransformer 编码和 prompt 展示。
    if value is None:
        return ""
    if isinstance(value, list):
        if value and isinstance(value[0], list):
            return " > ".join(str(x) for x in value[0])
        return " > ".join(str(x) for x in value)
    return _clean_text(value)


def _is_blank_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) == 0
    return False


def _format_price(value: Any) -> str:
    if _is_blank_value(value):
        return ""
    if isinstance(value, list):
        for item in value:
            price = _format_price(item)
            if price:
                return price
        return ""
    if isinstance(value, dict):
        for key in ("price", "value", "amount"):
            if key in value:
                price = _format_price(value[key])
                if price:
                    return price
        return _clean_text(value)
    return _clean_text(value)


def _clip_text(value: Any, max_chars: int) -> str:
    text = _clean_text(value)
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip()


def _sid_cache_name(config: dict) -> str:
    # 目录名只放最核心、可读的 SID 参数；完整签名仍在 manifest.json 中保存。
    return "__".join([
        f"sid-{_safe_name(config.get('sid_method', 'rqkmeans_plus'))}",
        f"l{int(config.get('n_codebook', 4))}",
        f"k{int(config.get('codebook_size', 256))}",
    ])


def _sid_signature_config(config: dict) -> dict[str, Any]:
    # 方法说明：只把会影响 SID 构造的超参数放入签名，参数变化时自动重建 SID cache。
    out = {key: config.get(key) for key in SID_SIGNATURE_CONFIG_KEYS}
    out["item_text_format_version"] = ITEM_TEXT_FORMAT_VERSION
    return out


def _hf_run_name(config: dict) -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


class OneRecThinkCacheManager:
    def __init__(self, config: dict, dataset, split_datasets: dict, logger):
        self.config = config
        self.dataset = dataset
        self.split_datasets = split_datasets
        self.logger = logger
        self.base_cache_root = os.path.join(dataset.processed_dir, "OneRecThink")
        # shared_cache_root 跨运行复用 SID 和可共享 prompt；cache_root 带 run_id，保存本次运行独立产物。
        self.shared_cache_root = os.path.join(self.base_cache_root, "shared")
        self._item_text_signature_hash_cache: str | None = None
        self._split_signature_hash_cache: str | None = None
        run_id = str(config.get("onerecthink_run_id") or "").strip()
        if not run_id:
            run_id = _hf_run_name(config)
            self.config["onerecthink_run_id"] = run_id
        self.run_id = _safe_name(run_id)
        self.cache_root = os.path.join(self.base_cache_root, self.run_id)

    def prepare(self) -> OneRecThinkCacheBundle:
        # 方法说明：按签名检查并构建 SID cache 与 prompt cache，多进程时由主进程先完成。
        # cache 分两层：
        # 1. SID cache 只依赖 item 特征和 SID/RQ 超参数，通常可以跨 run 共享。
        # 2. prompt cache 还依赖 split、max_item_seq_len、prompt 格式和 item_text_fields，变化更频繁。
        # 这种拆分避免每次只改训练 batch/epoch 时重新训练 RQ 或重新编码 item embedding。
        os.makedirs(self.cache_root, exist_ok=True)
        paths, sid_signature, prompt_signature = self._build_paths_and_signatures()
        self._log(f"[OneRecThink] Run cache root: {self.cache_root}")
        sid_built = self._load_or_build_cache(
            label="SID",
            lock_path=os.path.join(paths.sid_dir, ".build.lock"),
            ready=lambda: self._sid_cache_ready(paths, sid_signature),
            build=lambda: self._build_sid_cache(paths, sid_signature),
        )
        if self._sid_cache_ready(paths, sid_signature):
            if not sid_built:
                self._log(f"[OneRecThink] Loaded SID cache: {paths.sid_dir}")

        prompt_built = self._load_or_build_cache(
            label="prompt",
            lock_path=os.path.join(paths.prompt_dir, ".build.lock"),
            ready=lambda: self._prompt_cache_ready(paths, prompt_signature),
            build=lambda: self._build_prompt_cache(paths, prompt_signature),
        )
        if self._prompt_cache_ready(paths, prompt_signature):
            if not prompt_built:
                self._log(f"[OneRecThink] Loaded prompt cache: {paths.prompt_dir}")
            self._log_cached_item_missing_stats(paths)
        return paths

    def _load_or_build_cache(
        self,
        label: str,
        lock_path: str,
        ready,
        build,
        timeout_seconds: float = 8 * 60 * 60,
        poll_interval_seconds: float = 10.0,
    ) -> bool:
        # 方法说明：用原子 lock 文件保护共享 cache，避免多进程/多任务同时构建同一份缓存。
        if ready():
            return False
        os.makedirs(os.path.dirname(lock_path), exist_ok=True)
        try:
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            # 已有 lock 说明其他进程/任务正在构建同一 cache。
            # 这里不抢锁，只轮询 ready()；ready 通过 manifest 和文件 hash 判断缓存是否真正可用。
            start = time.time()
            last_log = 0.0
            while not ready():
                elapsed = time.time() - start
                if elapsed > timeout_seconds:
                    raise TimeoutError(
                        f"Timed out waiting for OneRecThink {label} cache lock: "
                        f"{lock_path}. If no process is building this cache, remove the stale lock."
                    )
                if elapsed - last_log >= 60:
                    self._log(
                        f"[OneRecThink] Waiting for shared {label} cache build: "
                        f"{elapsed:.0f}s elapsed, lock={lock_path}"
                    )
                    last_log = elapsed
                time.sleep(poll_interval_seconds)
            return False

        built = False
        try:
            os.write(lock_fd, str(os.getpid()).encode("ascii"))
            os.close(lock_fd)
            if not ready():
                # 当前进程拿到锁后再次检查 ready，避免在等待创建锁期间缓存已经被其他进程建好。
                build()
                built = True
            if not ready():
                raise RuntimeError(
                    f"OneRecThink {label} cache build completed but cache validation failed."
                )
        finally:
            try:
                os.close(lock_fd)
            except OSError:
                pass
            try:
                os.remove(lock_path)
            except FileNotFoundError:
                pass
        return built

    def wait_until_ready(
        self,
        timeout_seconds: float = 8 * 60 * 60,
        poll_interval_seconds: float = 10.0,
    ) -> OneRecThinkCacheBundle:
        # 方法说明：非主进程轮询等待主进程完成 SID 和 prompt cache。
        paths, sid_signature, prompt_signature = self._build_paths_and_signatures()
        start = time.time()
        last_log = 0.0
        while True:
            if self._sid_cache_ready(paths, sid_signature) and self._prompt_cache_ready(paths, prompt_signature):
                return paths
            elapsed = time.time() - start
            if elapsed > timeout_seconds:
                raise TimeoutError(f"Timed out waiting for OneRecThink cache: {self.cache_root}")
            if elapsed - last_log > 60:
                self._log(f"[OneRecThink] Waiting for main-process cache build: {elapsed:.0f}s")
                last_log = elapsed
            time.sleep(poll_interval_seconds)

    def _build_paths_and_signatures(self):
        # data_sig 描述 AllRec 数据规模与 id2item 映射；split_hash 描述 train/val/test 序列内容。
        data_sig = {
            "n_users": self.dataset.n_users,
            "n_items": self.dataset.n_items,
            "n_interactions": self.dataset.n_interactions,
            "id2item_hash": _stable_hash(self.dataset.id_mapping.get("id2item", [])),
        }
        modality = str(self.config.get("modality", "text")).lower()
        sid_config = _sid_signature_config(self.config)
        sid_config.update(self._modality_source_signature(modality))
        # sid_config 是 SID cache 的“内容指纹”：包含 RQ 训练参数、modality 来源 hash、item 文本格式版本等。
        # 只要这个指纹不变，即使换一个训练 run，也可以安全复用同一份 SID cache。
        sid_signature = {
            "data": data_sig,
            "config": sid_config,
        }
        # sid_hash 决定共享 SID 目录；同一数据与 SID 超参数完全一致时复用。
        sid_hash = f"{_sid_cache_name(self.config)}__{_stable_hash(sid_signature)}"
        sid_dir = os.path.join(self.shared_cache_root, "sid", sid_hash)
        prompt_signature = {
            "sid_hash": sid_hash,
            "prompt_format_version": PROMPT_FORMAT_VERSION,
            "tokenizer_datasets_mode": self.config.get("tokenizer_datasets_mode"),
            "max_item_seq_len": self.config.get("max_item_seq_len"),
            "item_text_fields": self.config.get("item_text_fields"),
            "item_title_max_chars": self.config.get("item_title_max_chars"),
            "item_categories_max_chars": self.config.get("item_categories_max_chars"),
            "item_price_max_chars": self.config.get("item_price_max_chars"),
            "item_text_hash": self._item_text_signature_hash(),
            "split_hash": self._split_signature_hash(),
        }
        # prompt_signature 比 sid_signature 更细，它还关心 split 和 prompt 文本格式。
        # 因此同一份 SID 可以对应多份 prompt cache，例如 max_item_seq_len 或 slide_window 设置不同时。
        # prompt_hash 绑定 SID、prompt 格式、历史长度、item 文本字段和 split，避免错用旧 JSONL。
        prompt_hash = f"prompt-{_stable_hash(prompt_signature)}"
        if bool(self.config.get("onerecthink_shared_prompt_cache", True)):
            prompt_dir = os.path.join(self.shared_cache_root, "prompts", prompt_hash)
        else:
            prompt_dir = os.path.join(self.cache_root, "prompts", prompt_hash)
        paths = OneRecThinkCacheBundle(
            cache_root=self.cache_root,
            processed_dir=self.dataset.processed_dir,
            sid_dir=sid_dir,
            prompt_dir=prompt_dir,
            index_path=os.path.join(sid_dir, "index.json"),
            item_path=os.path.join(sid_dir, "item.json"),
            prompt_item_path=os.path.join(prompt_dir, "item.json"),
            info_path=os.path.join(sid_dir, "info.txt"),
            item_id_to_sid_path=os.path.join(sid_dir, "item_id_to_sid.json"),
            sid_to_item_id_path=os.path.join(sid_dir, "sid_to_item_id.json"),
            manifest_path=os.path.join(sid_dir, "manifest.json"),
            alignment_train_jsonl=os.path.join(prompt_dir, "alignment_train.jsonl"),
            alignment_val_jsonl=os.path.join(prompt_dir, "alignment_val.jsonl"),
            alignment_test_jsonl=os.path.join(prompt_dir, "alignment_test.jsonl"),
            rec_train_jsonl=os.path.join(prompt_dir, "rec_train.jsonl"),
            rec_val_jsonl=os.path.join(prompt_dir, "rec_val.jsonl"),
            rec_test_jsonl=os.path.join(prompt_dir, "rec_test.jsonl"),
            ra_train_jsonl=os.path.join(prompt_dir, "ra_train.jsonl"),
            ra_val_jsonl=os.path.join(prompt_dir, "ra_val.jsonl"),
            ra_test_jsonl=os.path.join(prompt_dir, "ra_test.jsonl"),
        )
        return paths, sid_signature, prompt_signature

    def _sid_cache_ready(self, paths: OneRecThinkCacheBundle, signature: dict) -> bool:
        # 方法说明：检查必要 SID 文件、manifest 签名和可选文件 hash。
        cache_files = self._sid_cache_files(paths)
        required = cache_files + [paths.manifest_path]
        if not all(os.path.exists(path) for path in required):
            return False
        try:
            manifest = _json_load(paths.manifest_path)
        except (OSError, json.JSONDecodeError):
            return False
        if manifest.get("signature") != signature:
            return False
        if not bool(self.config.get("onerecthink_verify_cache_hashes", True)):
            return True
        # onerecthink_verify_cache_hashes=True 时，不仅检查签名，还检查每个产物文件内容 hash；
        # 这样可以发现写到一半中断、手动改文件或跨进程竞争导致的损坏缓存。
        expected = manifest.get("files")
        if not isinstance(expected, dict):
            return False
        try:
            return all(
                expected.get(os.path.basename(path)) == _hash_file(path)
                for path in cache_files
            )
        except OSError:
            return False

    def _prompt_cache_ready(self, paths: OneRecThinkCacheBundle, signature: dict) -> bool:
        # 方法说明：检查 alignment/rec/RA 三组 JSONL 及 prompt item metadata 是否与当前签名一致。
        manifest_path = os.path.join(paths.prompt_dir, "manifest.json")
        cache_files = self._prompt_cache_files(paths)
        required = cache_files + [manifest_path]
        if not all(os.path.exists(path) for path in required):
            return False
        try:
            manifest = _json_load(manifest_path)
        except (OSError, json.JSONDecodeError):
            return False
        if manifest.get("signature") != signature:
            return False
        if not bool(self.config.get("onerecthink_verify_cache_hashes", True)):
            return True
        # prompt cache 的 hash 校验覆盖 9 个 JSONL 和 prompt_item_path；
        # 若其中任一 split 记录被截断或错配，会触发重建。
        expected = manifest.get("files")
        if not isinstance(expected, dict):
            return False
        try:
            return all(
                expected.get(os.path.basename(path)) == _hash_file(path)
                for path in cache_files
            )
        except OSError:
            return False

    @staticmethod
    def _sid_cache_files(paths: OneRecThinkCacheBundle) -> list[str]:
        return [
            paths.index_path,
            paths.item_path,
            paths.info_path,
            paths.item_id_to_sid_path,
            paths.sid_to_item_id_path,
        ]

    @staticmethod
    def _prompt_cache_files(paths: OneRecThinkCacheBundle) -> list[str]:
        return [
            paths.alignment_train_jsonl,
            paths.alignment_val_jsonl,
            paths.alignment_test_jsonl,
            paths.rec_train_jsonl,
            paths.rec_val_jsonl,
            paths.rec_test_jsonl,
            paths.ra_train_jsonl,
            paths.ra_val_jsonl,
            paths.ra_test_jsonl,
            paths.prompt_item_path,
        ]

    def _build_sid_cache(self, paths: OneRecThinkCacheBundle, signature: dict) -> None:
        # 方法说明：为全部非 padding item 生成 4 层 SID，并写出 index/item_id_to_sid/sid_to_item_id。
        # 具体过程：
        # 1. item_ids = [1, ..., n_items-1]，AllRec 的 0 号 item 是 padding，不分配 SID。
        # 2. _build_item_meta 清洗 title/categories/price，供文本 embedding 和 prompt 使用。
        # 3. _prepare_modality_embeddings 生成 [n_items-1, d] 的连续向量。
        # 4. RQVAE/RQKMeans+ 把连续向量量化成 [n_items-1, n_codebook] 的离散 code。
        # 5. _to_onerecthink_index 转成官方 4 层 token，并处理 SID 碰撞。
        # 可以把 SID 理解成“给每个 item 起一个可被 LLM 逐 token 生成的离散名字”：
        # 连续 item embedding 先经 RQ/RQKMeans+ 量化成多层 code，再映射到 <s_a_*>...<s_d_*>；
        # 推荐时模型不直接输出内部 item_id，而是输出这串 token，最后再反查回 item_id。
        os.makedirs(paths.sid_dir, exist_ok=True)
        item_ids = list(range(1, self.dataset.n_items))
        # item_ids: list[int]，长度 n_items-1；值是 AllRec 内部连续 item_id，0 号 padding 被排除。
        item_meta = self._build_item_meta(item_ids)
        # item_meta: dict[str, dict]，key 是字符串 item_id；
        # value 至少包含 raw_item/title/categories/price/missing/item_text_fields。
        self._log_item_missing_stats(item_meta)
        if not any(not meta["missing"][field] for meta in item_meta.values()
                   for field in meta["item_text_fields"]):
            raise ValueError("OneRecThink 所选 item_text_fields 在所有物品上均为空。")
        embeddings = self._prepare_modality_embeddings(item_meta)
        # embeddings: np.ndarray[float32]，形状 [n_items-1, d]；第 0 行 padding item 不参与 SID 构造。
        self._check_embedding_rows(embeddings, len(item_ids), "OneRecThink SID embeddings")
        rq_checkpoint_dir = os.path.join(paths.sid_dir, "rq_checkpoints")
        sid_method = str(self.config.get("sid_method", "rqkmeans_plus")).lower()
        if sid_method == "rqvae":
            # RQ-VAE 路线：先学一个自编码器，把 item embedding 压到 latent，再用残差量化得到多层 code。
            mini_index = build_rqvae_index(
                embeddings.astype(np.float32, copy=False),
                item_ids,
                self.config,
                checkpoint_dir=rq_checkpoint_dir,
                logger=self.logger,
            )
        elif sid_method == "rqkmeans_plus":
            # RQ-KMeans+ 路线：直接在 embedding 空间做残差聚类/均衡分配，省去神经自编码器训练。
            mini_index = build_rqkmeans_plus_index(
                embeddings.astype(np.float32, copy=False),
                item_ids,
                self.config,
                checkpoint_dir=rq_checkpoint_dir,
                logger=self.logger,
            )
        else:
            raise ValueError("OneRecThink sid_method must be one of: rqvae, rqkmeans_plus")

        index = self._to_onerecthink_index(mini_index)
        # mini_index/index: dict[str, list[str]]，key 是字符串 item_id；
        # mini_index value 是 RQ 输出 token，index value 固定为 4 个 OneRecThink token。
        item_id_to_sid = {item_id: self._sid_string(tokens) for item_id, tokens in index.items()}
        # item_id_to_sid: dict[str, str]；sid_to_item_id: dict[str, int]，评测时把生成 SID 映射回 AllRec item_id。
        sid_to_item_id = {sid: int(item_id) for item_id, sid in item_id_to_sid.items()}
        if len(sid_to_item_id) != len(item_id_to_sid):
            self._log(
                "[OneRecThink] Warning: SID collision remains after 4-level conversion; "
                "some generated SIDs may map to the last collided item."
            )
        _json_dump(paths.item_path, item_meta)
        _json_dump(paths.index_path, index)
        _json_dump(paths.item_id_to_sid_path, item_id_to_sid)
        _json_dump(paths.sid_to_item_id_path, sid_to_item_id)
        self._write_info(paths.info_path, item_meta, item_id_to_sid)
        cache_files = self._sid_cache_files(paths)
        _json_dump(paths.manifest_path, {
            "signature": signature,
            "files": {os.path.basename(path): _hash_file(path) for path in cache_files},
        })
        self._log(f"[OneRecThink] Built SID cache: {paths.sid_dir}")

    def _to_onerecthink_index(self, mini_index: dict[str, list[str]]) -> dict[str, list[str]]:
        # 方法说明：把 MiniOneRec/RQ 输出的层级 token 转成 OneRecThink 官方 4 层 SID token。
        # mini_index 的 token 形如 <a_12>/<b_7>，而 OneRecThink 官方要求 <s_a_12>/<s_b_7>。
        # 如果 RQ 产生的 code 超过 codebook_size，会取模映射回该层合法范围；
        # 如果多个 item 映射到同一个 4 层 SID，则在整个 code 空间里顺序探测一个未使用组合。
        n_codebook = int(self.config.get("n_codebook", 4))
        # 超参数说明：n_codebook 必须为 4，才能对应 s_a/s_b/s_c/s_d 四级 token。
        if n_codebook != 4:
            raise ValueError("OneRecThink currently expects n_codebook=4 to match official SID tokens.")
        codebook_size = int(self.config.get("codebook_size", 256))
        # 超参数说明：codebook_size 是每一级离散码本大小，总 SID 空间为 codebook_size ** n_codebook。
        total_space = codebook_size ** n_codebook
        out: dict[str, list[str]] = {}
        used: set[str] = set()
        collision_adjusted = 0
        for item_id in sorted(mini_index, key=lambda x: int(x)):
            values = []
            # values: list[int]，长度目标为 n_codebook=4；表示每个 codebook 层的离散 code。
            for token in mini_index[item_id][:n_codebook]:
                match = re.search(r"_(\d+)>$", str(token))
                if not match:
                    raise ValueError(f"Malformed MiniOneRec SID token: {token}")
                values.append(int(match.group(1)) % codebook_size)
            if len(values) < n_codebook:
                # RQ 输出层数不足时用 0 补齐，保证后续 token 列表始终是 4 层。
                # 正常配置 n_codebook=4 时不会触发；这里是防御式兼容。
                values.extend([0] * (n_codebook - len(values)))
            tokens = [f"<{SID_PREFIXES[level]}_{values[level]}>" for level in range(n_codebook)]
            # tokens: list[str]，固定 4 个元素，例如 ["<s_a_1>", "<s_b_2>", "<s_c_3>", "<s_d_4>"]。
            sid = self._sid_string(tokens)
            if sid in used:
                # 碰撞处理：把 4 级 code 看作一个线性编号，顺序探测下一个未占用组合，保证 SID 唯一。
                base_id = self._codes_to_linear_id(values, codebook_size)
                for offset in range(1, total_space):
                    candidate_id = (base_id + offset) % total_space
                    candidate_values = self._linear_id_to_codes(candidate_id, codebook_size, n_codebook)
                    # candidate_values: list[int]，长度 4；表示顺序探测得到的候选 SID code。
                    tokens = [f"<{SID_PREFIXES[level]}_{candidate_values[level]}>" for level in range(n_codebook)]
                    sid = self._sid_string(tokens)
                    if sid not in used:
                        collision_adjusted += 1
                        break
                else:
                    raise RuntimeError("OneRecThink SID code space is exhausted; cannot assign unique SIDs.")
            used.add(sid)
            out[str(item_id)] = tokens
        if collision_adjusted:
            self._log(f"[OneRecThink] Adjusted {collision_adjusted} duplicated SIDs by probing the 4-level code space.")
        return out

    @staticmethod
    def _codes_to_linear_id(values: list[int], codebook_size: int) -> int:
        # 方法说明：把 [c0,c1,c2,c3] 视为 codebook_size 进制数，便于碰撞顺序探测。
        out = 0
        for value in values:
            out = out * codebook_size + int(value)
        return out

    @staticmethod
    def _linear_id_to_codes(value: int, codebook_size: int, n_codebook: int) -> list[int]:
        # 方法说明：把线性编号还原为 n_codebook 级离散 code。
        codes = [0] * n_codebook
        for idx in range(n_codebook - 1, -1, -1):
            codes[idx] = int(value % codebook_size)
            value //= codebook_size
        return codes

    @staticmethod
    def _sid_string(tokens: list[str]) -> str:
        return "<|sid_begin|>" + "".join(tokens) + "<|sid_end|>"

    def _build_item_meta(self, item_ids: list[int]) -> dict[str, dict[str, Any]]:
        # 方法说明：清洗原始 metadata，输出 item_meta[item_id]，字段包含 title/categories/price/missing。
        allmeta = getattr(self.dataset, "item2allmeta", None) or {}
        text_fields = self._item_text_fields()
        # 超参数说明：*_max_chars 控制写入 prompt 和文本 embedding 前的字段截断长度。
        title_max = int(self.config.get("item_title_max_chars", 160))
        categories_max = int(self.config.get("item_categories_max_chars", 160))
        price_max = int(self.config.get("item_price_max_chars", 48))
        item_meta: dict[str, dict[str, Any]] = {}
        for item_id in item_ids:
            raw_item = self.dataset.id_mapping["id2item"][item_id]
            # raw_item 是数据集原始 item 标识；item_id 是 AllRec 内部重映射后的整数。
            meta = allmeta.get(raw_item, {}) if isinstance(allmeta, dict) else {}
            title = meta.get("title") if isinstance(meta, dict) else ""
            categories = meta.get("categories") if isinstance(meta, dict) else ""
            if isinstance(meta, dict) and _is_blank_value(categories):
                categories = meta.get("category", "")
            price = meta.get("price") if isinstance(meta, dict) else ""
            clean_title = _clip_text(title, title_max)
            clean_categories = _clip_text(_format_categories(categories), categories_max)
            clean_price = _clip_text(_format_price(price), price_max)
            item_meta[str(item_id)] = {
                "raw_item": str(raw_item),
                "title": clean_title or MISSING_TEXT,
                "categories": clean_categories or MISSING_TEXT,
                "price": clean_price or MISSING_TEXT,
                "missing": {
                    "title": not bool(clean_title),
                    "categories": not bool(clean_categories),
                    "price": not bool(clean_price),
                },
                "item_text_fields": text_fields,
                "item_text_format_version": ITEM_TEXT_FORMAT_VERSION,
            }
        return item_meta

    def _log_item_missing_stats(self, item_meta: dict[str, dict[str, Any]]) -> None:
        # item_meta 的 missing 字段记录每个 item 的 title/categories/price 是否为空；
        # 这里统计缺失比例，便于判断 RA thinking 的 category 模板是否有足够信息。
        total = len(item_meta)
        missing_counts = {"title": 0, "categories": 0, "price": 0}
        for meta in item_meta.values():
            missing = meta.get("missing") if isinstance(meta, dict) else None
            for field in missing_counts:
                value = missing.get(field) if isinstance(missing, dict) else meta.get(field)
                if value is True or _clean_text(value) == "" or _clean_text(value).lower() == MISSING_TEXT:
                    missing_counts[field] += 1
        pieces = []
        for field, count in missing_counts.items():
            ratio = count / total if total else 0.0
            pieces.append(f"{field}_missing={count}/{total} ({ratio:.2%})")
        self._log("[OneRecThink] Item text missing stats: " + ", ".join(pieces))

    def _log_cached_item_missing_stats(self, paths: OneRecThinkCacheBundle) -> None:
        try:
            item_meta = _json_load(paths.prompt_item_path)
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(item_meta, dict):
            self._log_item_missing_stats(item_meta)

    def _item_text_fields(self) -> list[str]:
        # 超参数说明：item_text_fields 指定用于 item 描述和文本 embedding 的字段集合，可选 title/categories/price。
        raw = self.config.get("item_text_fields", ["title", "categories", "price"])
        if isinstance(raw, str):
            values = [part.strip().lower() for part in raw.split(",")]
        else:
            values = [str(part).strip().lower() for part in raw]
        allowed = {"title", "categories", "price"}
        fields = [field for field in values if field in allowed]
        return fields or ["title", "categories", "price"]

    def _item_text_signature_hash(self) -> str:
        # item_text_signature_hash 只关注会进入 prompt/文本 embedding 的 title/categories/price；
        # raw_item 变化但文本字段不变时，不必重建文本相关 cache。
        if self._item_text_signature_hash_cache is not None:
            return self._item_text_signature_hash_cache
        item_meta = self._build_item_meta(list(range(1, self.dataset.n_items)))
        payload = {
            item_id: {
                "title": meta.get("title"),
                "categories": meta.get("categories"),
                "price": meta.get("price"),
            }
            for item_id, meta in item_meta.items()
        }
        self._item_text_signature_hash_cache = _stable_hash(payload)
        return self._item_text_signature_hash_cache

    def _modality_source_signature(self, modality: str) -> dict[str, Any]:
        # 方法说明：把不同 modality 的原始来源写入签名，文本/图像/协同特征变化时重建 SID。
        signature: dict[str, Any] = {}
        if modality in {"text", "multimodal"}:
            signature["item_text_hash"] = self._item_text_signature_hash()
        if modality in {"image", "multimodal"}:
            image_urls = getattr(self.dataset, "item2imgUrl", None) or {}
            signature["item_image_hash"] = _stable_hash([
                {
                    "raw_item": self.dataset.id_mapping["id2item"][item_id],
                    "image_url": image_urls.get(self.dataset.id_mapping["id2item"][item_id])
                    if isinstance(image_urls, dict)
                    else None,
                }
                for item_id in range(1, self.dataset.n_items)
            ])
        if modality == "collaborative":
            collaborative_path = os.path.join(
                self.dataset.processed_dir,
                "SASRec_plus_item_collaborative_embs.json",
            )
            signature["collaborative_embedding_hash"] = (
                _hash_file(collaborative_path)
                if os.path.exists(collaborative_path)
                else "missing"
            )
        return signature

    def _split_signature_hash(self) -> str:
        # 方法说明：对 train/val/test 的 user 与 item_seq 做 hash，数据划分变化时重建 prompt cache。
        if self._split_signature_hash_cache is not None:
            return self._split_signature_hash_cache
        digest = hashlib.md5()
        for split in ("train", "val", "test"):
            digest.update(split.encode("utf-8"))
            for row in self.split_datasets[split]:
                payload = {
                    "user": row.get("user"),
                    "item_seq": list(row.get("item_seq", [])),
                }
                digest.update(
                    json.dumps(
                        payload,
                        sort_keys=True,
                        ensure_ascii=False,
                        default=str,
                    ).encode("utf-8")
                )
                digest.update(b"\n")
        self._split_signature_hash_cache = digest.hexdigest()[:12]
        return self._split_signature_hash_cache

    def _build_prompt_cache(self, paths: OneRecThinkCacheBundle, signature: dict) -> None:
        # 方法说明：基于 item_id_to_sid 构造 alignment、rec 和 RA 三类 JSONL prompt。
        # 三类 JSONL 的区别：
        # - alignment_*.jsonl: 只训练语言模型复述富文本 item 历史，不直接预测 next item。
        # - rec_*.jsonl: description 主要由历史 SID 串组成，completion 是 target SID，贴近生成式推荐。
        # - ra_*.jsonl: description 使用富文本历史，completion 是 thinking + target SID，服务推理激活阶段。
        os.makedirs(paths.prompt_dir, exist_ok=True)
        item_id_to_sid = _json_load(paths.item_id_to_sid_path)
        item_ids = sorted(int(item_id) for item_id in item_id_to_sid.keys())
        item_meta = self._build_item_meta(item_ids)
        self._log_item_missing_stats(item_meta)
        _json_dump(paths.prompt_item_path, item_meta)

        alignment_counts = {}
        rec_counts = {}
        ra_counts = {}
        # *_counts: dict[str, int]，统计 train/val/test 每个 split 写出的 JSONL 行数，写入 manifest 便于排查缓存。
        for split in ("train", "val", "test"):
            alignment_records = self._build_alignment_records(split, item_id_to_sid, item_meta)
            rec_records = self._build_rec_records(split, item_id_to_sid, item_meta, rich_history=False)
            ra_records = self._build_rec_records(split, item_id_to_sid, item_meta, rich_history=True)
            # alignment_records: 只含 description；rec_records: history_sid -> target_sid；
            # ra_records: rich history description -> thinking + target_sid。
            write_jsonl(getattr(paths, f"alignment_{split}_jsonl"), alignment_records)
            write_jsonl(getattr(paths, f"rec_{split}_jsonl"), rec_records)
            write_jsonl(getattr(paths, f"ra_{split}_jsonl"), ra_records)
            alignment_counts[split] = len(alignment_records)
            rec_counts[split] = len(rec_records)
            ra_counts[split] = len(ra_records)

        prompt_files = self._prompt_cache_files(paths)
        _json_dump(os.path.join(paths.prompt_dir, "manifest.json"), {
            "signature": signature,
            "counts": {
                "alignment": alignment_counts,
                "rec": rec_counts,
                "ra": ra_counts,
            },
            "files": {os.path.basename(path): _hash_file(path) for path in prompt_files},
        })
        self._log(
            f"[OneRecThink] Built prompt cache: {paths.prompt_dir}, "
            f"alignment={alignment_counts}, rec={rec_counts}, ra={ra_counts}"
        )

    def _history_limit(self) -> int:
        # 超参数说明：max_item_seq_len 是 prompt 中最多保留的历史交互 item 数。
        return int(self.config.get("max_item_seq_len", 50))

    def _build_alignment_records(self, split: str, item_id_to_sid: dict, item_meta: dict) -> list[dict]:
        # 方法说明：把用户历史中的 item 富文本描述串起来，用于 Itemic Alignment 语言建模。
        # alignment 不预测 next item，而是让 LLM 看到 “Semantic ID + item metadata” 的自然语言上下文。
        # 这样新增 SID token 的 embedding 能在 item 语义附近被初始化/调整，后续 rec 阶段更容易学习 SID 生成。
        records = []
        for row in self.split_datasets[split]:
            item_seq = list(row["item_seq"])
            item_ids = [int(self.dataset.item2id[item]) for item in item_seq if item in self.dataset.item2id]
            item_ids = [item_id for item_id in item_ids if str(item_id) in item_id_to_sid]
            if not item_ids:
                continue
            descriptions = [
                self._rich_item_description(item_id, item_id_to_sid, item_meta)
                for item_id in item_ids[-self._history_limit():]
            ]
            # descriptions: list[str]，每个元素是单个历史 item 的富文本描述；长度最多 max_item_seq_len。
            records.append({
                "user": str(row["user"]),
                "description": "The user has purchased the following items: " + "; ".join(descriptions) + ";",
            })
        return records

    def _build_rec_records(
        self,
        split: str,
        item_id_to_sid: dict,
        item_meta: dict,
        rich_history: bool,
    ) -> list[dict]:
        # 方法说明：构造序列推荐样本；train 可滑窗增广，val/test 默认只取每个用户尾部预测样本。
        # 当 rich_history=False 时，历史只写 SID，适合 rec SFT 学习从 SID 序列到 target SID。
        # 当 rich_history=True 时，历史写 "Semantic ID + Title/Price/Categories"，适合 RA 阶段生成 thinking。
        # 这两个阶段共享 target_item_id/target_sid 字段，因此评估代码可以共用同一套 SID 反查逻辑。
        max_history = self._history_limit()
        records = []

        def emit(user, history_raw, target_raw):
            # history_raw/target_raw 是原始 item id；这里转换成 AllRec 内部 item_id 并过滤无 SID 的 item。
            if target_raw not in self.dataset.item2id:
                return
            target_id = int(self.dataset.item2id[target_raw])
            if str(target_id) not in item_id_to_sid:
                return
            history_ids = [
                int(self.dataset.item2id[item])
                for item in history_raw
                if item in self.dataset.item2id and str(int(self.dataset.item2id[item])) in item_id_to_sid
            ]
            # history_ids: list[int]，已过滤掉未出现在 SID 映射中的历史 item；顺序仍保持用户交互时间顺序。
            if not history_ids:
                return
            if rich_history:
                history_text = "; ".join(
                    self._rich_item_description(item_id, item_id_to_sid, item_meta)
                    for item_id in history_ids
                )
            else:
                history_text = "; ".join(item_id_to_sid[str(item_id)] for item_id in history_ids)
            target_meta = item_meta[str(target_id)]
            # target_id: int，监督目标 item；target_sid: str，LLM 需要生成的目标序列。
            records.append({
                # JSONL 记录结构：description 是 LLM 输入；history_item_ids 为 list[int]；
                # target_item_id 是标量 int，target_sid 是监督生成目标。
                "user": str(user),
                "description": "The user has purchased the following items: " + history_text + ";",
                "history_item_ids": history_ids,
                "target_item_id": target_id,
                "target_sid": item_id_to_sid[str(target_id)],
                "target_title": target_meta.get("title", ""),
                "target_categories": target_meta.get("categories", ""),
                "reasoning_enabled": True,
            })

        slide_train = str(self.config.get("tokenizer_datasets_mode", "slide_window")) == "slide_window"
        # 超参数说明：tokenizer_datasets_mode=slide_window 时，训练集每个位置都作为 next-item 目标。
        for row in self.split_datasets[split]:
            user = row["user"]
            item_seq = list(row["item_seq"])
            if split == "train" and slide_train:
                for i in range(1, len(item_seq)):
                    start = max(0, i - max_history)
                    emit(user, item_seq[start:i], item_seq[i])
            else:
                tail = item_seq[-(max_history + 1):]
                if len(tail) >= 2:
                    emit(user, tail[:-1], tail[-1])
        return records

    def _rich_item_description(self, item_id: int, item_id_to_sid: dict, item_meta: dict) -> str:
        # 方法说明：把单个 item 写成 "Semantic ID + title/price/categories" 的富文本片段。
        # RA 和 alignment 都依赖这个片段把离散 SID 与可读 item 语义绑在一起；
        # 对大模型来说，"Semantic ID: <...>" 后接 title/category，比单独出现一串陌生 token 更容易学习。
        meta = item_meta[str(item_id)]
        sid = item_id_to_sid[str(item_id)]
        fields = meta.get("item_text_fields") or self._item_text_fields()
        parts = [f"Semantic ID: {sid}"]
        if "title" in fields:
            parts.append(f"Title: {meta.get('title') or MISSING_TEXT}")
        if "price" in fields:
            parts.append(f"Price: {meta.get('price') or MISSING_TEXT}")
        if "categories" in fields:
            parts.append(f"Categories: {meta.get('categories') or MISSING_TEXT}")
        return "; ".join(parts)

    def _shared_feature_encoder(self):
        from allrec.tokenizer import AbstractTokenizer

        class SharedFeatureEncoder(AbstractTokenizer):
            @property
            def max_history_sequence_len(self):
                return self.config["max_item_seq_len"]

            def _init_tokenizer(self):
                return None

        return SharedFeatureEncoder(dict(self.config), self.dataset)

    @staticmethod
    def _l2norm_rows(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

    @staticmethod
    def _check_embedding_rows(embeddings: np.ndarray, expected: int, name: str) -> None:
        if embeddings.shape[0] != expected:
            raise ValueError(f"{name} row mismatch: got {embeddings.shape[0]}, expected {expected}.")

    def _load_collaborative_embeddings(self, processed_dir: str) -> np.ndarray:
        # 方法说明：读取 SASRec_plus 生成的协同 item embedding。
        path = os.path.join(processed_dir, "SASRec_plus_item_collaborative_embs.json")
        if not os.path.exists(path):
            raise FileNotFoundError(
                "OneRecThink modality='collaborative' requires SASRec_plus_item_collaborative_embs.json. "
                "Generate it with SASRec_plus first, or choose modality=text/image/multimodal."
            )
        embs = np.asarray(_json_load(path), dtype=np.float32)
        # 支持 [n_items, d] 或 [n_items-1, d]；若包含 padding 行，则丢弃第 0 行。
        if embs.ndim != 2 or not embs.shape[1] or not np.isfinite(embs).all():
            raise ValueError(f"{path} 协同向量必须为有限值二维矩阵，实际形状 {embs.shape}")
        if embs.shape[0] == self.dataset.n_items:
            embs = embs[1:]
        self._check_embedding_rows(embs, self.dataset.n_items - 1, "collaborative embeddings")
        if bool(self.config.get("norm_collaborative_embs", True)):
            # 协同向量通常来自推荐模型表示，尺度可能不稳定；归一化后更适合作为 KMeans/RQ 输入。
            embs = self._l2norm_rows(embs)
        return embs.astype(np.float32, copy=False)

    def _apply_pca(self, embeddings: np.ndarray, n_components: int, name: str) -> np.ndarray:
        # 方法说明：PCA 降维后再按行 L2 normalize；输入/输出形状分别是 [n_items-1, d] 和 [n_items-1, n_components]。
        from sklearn.decomposition import PCA

        max_components = min(embeddings.shape[0], embeddings.shape[1])
        if n_components > max_components:
            self._log(f"[OneRecThink] PCA_n_components={n_components} exceeds {name} max={max_components}; use {max_components}.")
            n_components = max_components
        pca = PCA(n_components=n_components, whiten=True, random_state=int(self.config.get("rand_seed", 2026)))
        return self._l2norm_rows(pca.fit_transform(embeddings).astype(np.float32, copy=False))

    def _item_text_for_embedding(self, meta: dict[str, Any]) -> str:
        fields = meta.get("item_text_fields") or self._item_text_fields()
        parts = []
        if "title" in fields:
            parts.append(f"Title: {meta.get('title') or MISSING_TEXT}")
        if "price" in fields:
            parts.append(f"Price: {meta.get('price') or MISSING_TEXT}")
        if "categories" in fields:
            parts.append(f"Categories: {meta.get('categories') or MISSING_TEXT}")
        return "\n".join(parts)

    def _encode_onerecthink_text_embs(self, item_meta: dict[str, dict[str, Any]], processed_dir: str) -> np.ndarray:
        # 方法说明：用 SentenceTransformer 编码 title/categories/price 文本，并按签名缓存。
        # 这里的 SentenceTransformer 不是最终推荐 LLM，而是 SID 构造阶段的 item encoder；
        # 它输出连续语义向量，后续 RQ/RQKMeans+ 再把连续向量压成离散 SID token。
        from sentence_transformers import SentenceTransformer

        extractor = str(self.config["text_feature_extractor"])
        item_text_hash = _stable_hash({
            str(item_id): {
                "title": item_meta[str(item_id)].get("title"),
                "categories": item_meta[str(item_id)].get("categories"),
                "price": item_meta[str(item_id)].get("price"),
            }
            for item_id in range(1, self.dataset.n_items)
        })
        cache_sig = {
            "extractor": extractor,
            "format": ITEM_TEXT_FORMAT_VERSION,
            "fields": self._item_text_fields(),
            "item_title_max_chars": self.config.get("item_title_max_chars"),
            "item_categories_max_chars": self.config.get("item_categories_max_chars"),
            "item_price_max_chars": self.config.get("item_price_max_chars"),
            "n_items": self.dataset.n_items,
            "id2item_hash": _stable_hash(self.dataset.id_mapping.get("id2item", [])),
            "item_text_hash": item_text_hash,
        }
        text_cache_dir = os.path.join(self.shared_cache_root, "text_embs")
        os.makedirs(text_cache_dir, exist_ok=True)
        text_emb_file = os.path.join(
            text_cache_dir,
            f"{_safe_name(extractor)}__{_stable_hash(cache_sig)}_text_emb.json",
        )
        if os.path.exists(text_emb_file):
            with open(text_emb_file, "r", encoding="utf-8") as f:
                text_embs = np.asarray(json.load(f), dtype=np.float32)
            # text_embs: [n_items-1, d_text]，缓存顺序固定为 item_id=1..n_items-1。
            self._log(f"[OneRecThink] Loaded three-attribute text embeddings {text_embs.shape} from {text_emb_file}")
            return text_embs

        texts = [
            self._item_text_for_embedding(item_meta[str(item_id)])
            for item_id in range(1, self.dataset.n_items)
        ]
        self._log(
            f"[OneRecThink] Encoding three-attribute text embeddings with {extractor}; "
            f"items={len(texts)}, cache={text_emb_file}"
        )
        model = SentenceTransformer(extractor).to(self.config["device"])
        text_embs = model.encode(
            texts,
            convert_to_numpy=True,
            # 超参数说明：text_embedding_batch_size 是文本 encoder 推理 batch size，只影响缓存构建速度/显存。
            batch_size=int(self.config.get("text_embedding_batch_size", 64)),
            show_progress_bar=True,
            device=self.config["device"],
        ).astype(np.float32, copy=False)
        # SentenceTransformer 返回的行顺序与 texts 一致，因此第 r 行对应内部 item_id=r+1。
        del model
        _json_dump(text_emb_file, text_embs.tolist())
        self._log(f"[OneRecThink] Saved three-attribute text embeddings {text_embs.shape} to {text_emb_file}")
        return text_embs

    def _prepare_modality_embeddings(self, item_meta: dict[str, dict[str, Any]]) -> np.ndarray:
        # 方法说明：按 modality 选择 text/image/collaborative/multimodal item 表征作为 SID 量化输入。
        modality = str(self.config.get("modality", "text")).lower()
        # 超参数说明：modality 决定 SID 构造使用的语义来源；use_pca/PCA_n_components 控制是否降维。
        if modality not in {"text", "image", "multimodal", "collaborative"}:
            raise ValueError("OneRecThink modality must be one of: text, image, multimodal, collaborative.")
        processed_dir = self.dataset.processed_dir
        os.makedirs(processed_dir, exist_ok=True)
        encoder = None

        def text_embeddings():
            return self._encode_onerecthink_text_embs(item_meta, processed_dir).astype(np.float32, copy=False)

        def image_embeddings():
            nonlocal encoder
            if encoder is None:
                encoder = self._shared_feature_encoder()
            return encoder._encode_img_embs(self.dataset, processed_dir).astype(np.float32, copy=False)

        if modality == "text":
            embs = text_embeddings()
            # embs: [n_items-1, d_text]，每行对应 item_id=1..n_items-1。
            return self._apply_pca(embs, int(self.config.get("PCA_n_components", 512)), "text") if self.config.get("use_pca") else embs
        if modality == "image":
            embs = image_embeddings()
            # embs: [n_items-1, d_image]，来自 AllRec 共享图像 encoder/cache。
            return self._apply_pca(embs, int(self.config.get("PCA_n_components", 512)), "image") if self.config.get("use_pca") else embs
        if modality == "collaborative":
            embs = self._load_collaborative_embeddings(processed_dir)
            # embs: [n_items-1, d_cf]，来自 SASRec_plus 的 item collaborative embedding。
            return self._apply_pca(embs, int(self.config.get("PCA_n_components", 512)), "collaborative") if self.config.get("use_pca") else embs

        text = text_embeddings()
        image = image_embeddings()
        # text/image: 两个 [n_items-1, d] 矩阵，拼接后仍按同一 item 行对齐。
        if self.config.get("use_pca"):
            # multimodal 且 use_pca=True 时，文本和图像各占 PCA_n_components/2 维，拼接后约为 PCA_n_components。
            half = max(1, int(self.config.get("PCA_n_components", 512)) // 2)
            text = self._apply_pca(text, half, "multimodal-text")
            image = self._apply_pca(image, half, "multimodal-image")
        else:
            text = self._l2norm_rows(text)
            image = self._l2norm_rows(image)
        return np.concatenate([text, image], axis=1).astype(np.float32, copy=False)

    def _write_info(self, path: str, item_meta: dict, item_id_to_sid: dict) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for item_id in sorted(item_id_to_sid, key=lambda x: int(x)):
                meta = item_meta[str(item_id)]
                f.write(f"{item_id_to_sid[item_id]}\t{meta.get('title', '')}\t{item_id}\n")

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger.info(message)
