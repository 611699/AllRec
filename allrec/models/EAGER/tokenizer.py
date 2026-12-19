import json
import os

import numpy as np
import torch

from allrec.models.EAGER.Tree_Model import Tree
from allrec.tokenizer import AbstractTokenizer


class EAGER_Tokenizer(AbstractTokenizer):
    """
    EAGER 适配 tokenizer:
    - 支持官方风格双流:
      1) collaborative 分支
      2) text 分支
    - 两个分支各自生成语义ID并缓存, 供 EAGER 模型双分支训练/推理
    """

    def __init__(self, config: dict, dataset):
        super().__init__(config, dataset)
        self.config = config
        self.dataset = dataset

        self.n_codebook_bits = self._get_codebook_bits(self.config["codebook_size"])
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping['id2item']

        self.item2tokens = self._init_tokenizer(dataset)
        self.pt_tokens = torch.tensor(
            list(self.item2tokens.values()), dtype=torch.long, device=self.config['device']
        )
        self.compute_semantic_conflicts_and_utilization(self.pt_tokens.cpu().numpy())

        self.eos_token = self.n_digit * self.codebook_size + 1
        self.bos_token = 0
        self.pad_token = 0
        self.ignored_label = -100

    @property
    def n_digit(self):
        return self.config['n_codebook']

    @property
    def n_codebook(self):
        return self.config['n_codebook']

    @property
    def codebook_size(self):
        return self.config['codebook_size']

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    @property
    def vocab_size(self) -> int:
        return self.eos_token + 1

    def _get_codebook_bits(self, n_codebook):
        import math

        x = math.log2(n_codebook)
        assert x.is_integer() and x >= 0, "Invalid value for n_codebook"
        return int(x)

    def _load_collaborative_embs(self, emb_dir: str) -> np.ndarray:
        with open(os.path.join(emb_dir, "item_collaborative_embs.json"), "r") as f:
            item_collaborative_embs = np.array(json.load(f), dtype=np.float32)
        # 第 0 行对应 PAD, 与其他 tokenizer 保持一致,去掉后与真实 item 对齐.
        item_collaborative_embs = item_collaborative_embs[1:]
        if self.config.get("norm_collaborative_embs", False):
            item_collaborative_embs = item_collaborative_embs / (
                np.linalg.norm(item_collaborative_embs, axis=1, keepdims=True) + 1e-12
            )
        return item_collaborative_embs

    def compute_semantic_conflicts_and_utilization(self, semantic_ids: np.ndarray):
        """
        EAGER 内部语义码是官方原始树码:
        - 每层 token 直接落在 [0, codebook_size-1]
        - 不能沿用 LIGER 的偏移 token 统计方式
        """
        unique_semantic_ids = np.unique(semantic_ids, axis=0)
        conflict_rate = 1 - (len(unique_semantic_ids) / semantic_ids.shape[0])
        self.logger.info(f"Semantic ID conflict rate: {conflict_rate:.4f}")

        codebook_utilization = {}
        for digit in range(self.n_codebook):
            codebook_utilization[digit] = {}
            level_tokens = semantic_ids[:, digit].astype(np.int64)
            valid = (0 <= level_tokens) & (level_tokens < self.codebook_size)
            if not np.all(valid):
                invalid_count = int((~valid).sum())
                self.logger.warning(
                    f"Codebook {digit} has {invalid_count} invalid raw tree codes outside [0, {self.codebook_size - 1}]."
                )
            level_tokens = level_tokens[valid]

            token_usage = np.zeros(self.codebook_size, dtype=np.float64)
            if level_tokens.size > 0:
                np.add.at(token_usage, level_tokens, 1)
                utilization = np.unique(level_tokens).shape[0] / self.codebook_size
                token_usage = token_usage / semantic_ids.shape[0]
            else:
                utilization = 0.0

            codebook_utilization[digit]['utilization'] = utilization
            codebook_utilization[digit]['token_usage'] = token_usage
            self.logger.info(f"Codebook {digit} utilization: {utilization:.4f}")

            sorted_token_usage = sorted(
                enumerate(codebook_utilization[digit]['token_usage']),
                key=lambda x: x[1],
                reverse=True,
            )
            self.logger.info(f"Top 10 most used tokens in Codebook {digit}:")
            for token, usage in sorted_token_usage[:10]:
                self.logger.info(f"Token {token}: {usage:.4f}")

        return conflict_rate, codebook_utilization

    @staticmethod
    def _sanitize_dense_features(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        # 统一处理 NaN/Inf，避免后续 KMeans 或模型前向出现异常.
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _l2norm_rows(x: np.ndarray) -> np.ndarray:
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

    def _align_two_branch_features(
        self,
        collab: np.ndarray,
        text: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        对齐双分支数据格式与统计偏差:
        - shape 对齐到 [n_items-1, d]
        - 清理 NaN/Inf
        - 行为分支尽量贴近官方 EAGER, 不额外做逐行归一化
        - 文本分支保持逐行归一化, 更接近官方已归一化的 T5 特征
        """
        collab = self._sanitize_dense_features(collab)
        text = self._sanitize_dense_features(text)
        if collab.shape[0] != text.shape[0]:
            raise ValueError(
                f"Branch item count mismatch: collab={collab.shape[0]}, text={text.shape[0]}"
            )
        text = self._l2norm_rows(text)
        return collab, text

    def _normalize_semantic_codes(self, item2sem_ids: dict) -> dict:
        """
        EAGER 分支内部始终使用官方原始树码:
        - 每位取值范围都是 [0, codebook_size-1]
        - 兼容旧缓存里可能残留的 LIGER 偏移 token 形式,自动转回原始树码
        - 若缓存本身已损坏,直接报错而不是随机修补,避免静默破坏复现
        """
        normalized = {}
        shifted_items = 0
        malformed_items = []
        for item, codes in item2sem_ids.items():
            codes = [int(x) for x in codes]
            raw_ok = len(codes) == self.n_codebook and all(
                0 <= codes[digit] < self.codebook_size for digit in range(self.n_codebook)
            )
            shifted_ok = len(codes) == self.n_codebook and all(
                self.codebook_size * digit + 1
                <= codes[digit]
                <= self.codebook_size * (digit + 1)
                for digit in range(self.n_codebook)
            )
            if raw_ok:
                normalized[item] = tuple(codes)
                continue
            if shifted_ok:
                normalized[item] = tuple(
                    codes[digit] - self.codebook_size * digit - 1
                    for digit in range(self.n_codebook)
                )
                shifted_items += 1
                continue

            malformed_items.append((item, tuple(codes)))

        if shifted_items > 0:
            self.log(
                f"[Tokenizer] Detected {shifted_items} items with shifted semantic tokens; converted them back to raw tree codes."
            )
        if malformed_items:
            preview = ", ".join(f"{item}:{codes}" for item, codes in malformed_items[:5])
            raise ValueError(
                "[Tokenizer] Found malformed cached semantic IDs for EAGER. "
                f"Expected {self.n_codebook} raw tree codes in [0, {self.codebook_size - 1}]. "
                f"Examples: {preview}. Please delete/regenerate the EAGER semantic-ID cache."
            )
        return normalized

    def _load_or_build_semantic_tokens(
        self,
        sem_ids_path: str,
        embeddings: np.ndarray,
    ) -> dict:
        if os.path.exists(sem_ids_path):
            with open(sem_ids_path, "r") as f:
                item2sem_ids = json.load(f)
            self.log(f"[Tokenizer] Loaded cached semantic IDs from {sem_ids_path}")
            item2sem_ids = self._normalize_semantic_codes(item2sem_ids)
            return item2sem_ids

        encoding_mode = self.config.get("semantic_id_encoding", "official_tree")
        if encoding_mode not in {"tree_path", "official_tree"}:
            raise ValueError(
                f"EAGER only supports semantic_id_encoding in {{'official_tree', 'tree_path'}}, got {encoding_mode}."
            )
        self._generate_tree_path_semantic_ids(embeddings, sem_ids_path)
        self.log(f"[Tokenizer] Saved semantic IDs to {sem_ids_path}")
        with open(sem_ids_path, "r") as f:
            item2sem_ids = json.load(f)
        item2sem_ids = self._normalize_semantic_codes(item2sem_ids)
        return item2sem_ids

    def _generate_tree_path_semantic_ids(
        self,
        embeddings: np.ndarray,
        sem_ids_path: str,
    ):
        # 优先使用本地化官方 Tree_Model/KmeansTree 流程构建路径码.
        tree = Tree(
            data=embeddings,
            max_iters=self.config.get('train_RQ_KMeans_max_iter', 300),
            feature_ratio=self.config.get('tree_feature_ratio', 1.0),
            item_num=embeddings.shape[0],
            k=self.codebook_size,
            init_way='embkm',
            construct=True,
            parall=self.config.get('tree_parall', 4),
            tree_height=self.config['n_codebook'],
        )
        codes = tree.item_to_code.cpu().numpy()  # [n_items, n_codebook]
        item2sem_ids = {}
        for i in range(codes.shape[0]):
            item = self.id2item[i + 1]  # id 从 1 开始, 0 是 PAD
            item2sem_ids[item] = tuple(int(x) for x in codes[i].tolist())
        with open(sem_ids_path, "w") as f:
            json.dump(item2sem_ids, f, indent=4, ensure_ascii=False)

    def _init_tokenizer(self, dataset):
        from sklearn.decomposition import PCA

        modality = self.config["modality"]
        emb_dir = os.path.join(dataset.cache_dir, "processed")

        if modality == "collaborative_text":
            eager_cache_dir = os.path.join(
                emb_dir,
                "EAGER",
                f"{self.config['tokenizer_datasets_mode']}_len{self.max_history_sequence_len}"
            )
            os.makedirs(eager_cache_dir, exist_ok=True)
            collab_sem_ids_path = os.path.join(
                eager_cache_dir,
                f"EAGER_collaborative_short_{self.config['n_codebook']}_{self.codebook_size}_sem_ids.json"
            )
            text_sem_ids_path = os.path.join(
                eager_cache_dir,
                f"EAGER_{self.config['text_feature_extractor'].replace('/', '-')}_text_short_{self.config['n_codebook']}_{self.codebook_size}_sem_ids.json",
            )
        else:
            raise ValueError(f"EAGER only supports modality='collaborative_text', got {modality}")

        item_collaborative_embs = self._load_collaborative_embs(emb_dir)
        text_embs = self._encode_text_embs(dataset, emb_dir)
        item_collaborative_embs, text_embs = self._align_two_branch_features(
            item_collaborative_embs,
            text_embs
        )
        self.item_dense_features_collaborative = item_collaborative_embs
        self.item_dense_features_text = text_embs
        # 主分支默认使用协同流, 以兼容父类假设的 item_dense_features 字段.
        self.item_dense_features = self.item_dense_features_collaborative

        collab_embs = self.item_dense_features_collaborative
        text_embs_for_ids = self.item_dense_features_text
        if self.config["use_pca"]:
            pca = PCA(
                n_components=self.config["PCA_n_components"],
                whiten=True,
                random_state=2026,
            )
            collab_embs = pca.fit_transform(collab_embs)
            collab_embs = collab_embs / (np.linalg.norm(collab_embs, axis=1, keepdims=True) + 1e-12)
            pca = PCA(
                n_components=self.config["PCA_n_components"],
                whiten=True,
                random_state=2026,
            )
            text_embs_for_ids = pca.fit_transform(text_embs_for_ids)
            text_embs_for_ids = text_embs_for_ids / (np.linalg.norm(text_embs_for_ids, axis=1, keepdims=True) + 1e-12)
            self.log(
                f"[Tokenizer] PCA applied, collab shape:{collab_embs.shape}, text shape:{text_embs_for_ids.shape}"
            )

        self.item2tokens_collaborative = self._load_or_build_semantic_tokens(collab_sem_ids_path, collab_embs)
        self.item2tokens_text = self._load_or_build_semantic_tokens(text_sem_ids_path, text_embs_for_ids)
        self.pt_tokens_collaborative = torch.tensor(
            list(self.item2tokens_collaborative.values()), dtype=torch.long, device=self.config['device']
        )
        self.pt_tokens_text = torch.tensor(
            list(self.item2tokens_text.values()), dtype=torch.long, device=self.config['device']
        )
        # 默认字段保留协同分支, 兼容公共流程.
        self.item2tokens = self.item2tokens_collaborative
        self.pt_tokens = self.pt_tokens_collaborative
        return self.item2tokens
