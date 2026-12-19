import json
import os

import numpy as np
import torch

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class VQRec_Tokenizer(AbstractTokenizer):
    """
    单数据集版 VQRec tokenizer.

    仅负责两件事:
    1. 复用基类缓存的 text/image embedding.
    2. 为每个 item 生成并缓存 PQ code, 供模型做 code embedding lookup.
    """

    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        self.config = config
        self.dataset = dataset

        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]

        self.n_codebook_bits = self._get_codebook_bits(self.config["codebook_size"])
        self.item2pq_codes = self._init_tokenizer(dataset)
        self.item_pq_codes = self._build_item_pq_code_tensor(self.item2pq_codes)

        # 直接复用 DataLoader 默认的 collate.
        self.collate_fn = {"train": None, "val": None, "test": None}

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    def _get_codebook_bits(self, codebook_size: int) -> int:
        import math

        bits = math.log2(codebook_size)
        assert bits.is_integer() and bits >= 0, "codebook_size must be a power of 2"
        return int(bits)

    def _get_items_for_training(self, dataset: AbstractDataset) -> np.ndarray:
        """
        只用训练集出现过的 item 训练 OPQ/PQ 量化器, 但为全量 item 生成 code.
        """
        items_for_training = set()
        for item_seq in dataset.split_data["train"]["item_seq"]:
            for item in item_seq:
                items_for_training.add(item)

        mask = np.zeros(dataset.n_items - 1, dtype=bool)
        for item in items_for_training:
            mask[dataset.item2id[item] - 1] = True
        return mask

    @staticmethod
    def _sanitize_dense_features(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    def _normalize_dense_features(self, x: np.ndarray) -> np.ndarray:
        x = self._sanitize_dense_features(x)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

    def _get_cache_path(self, emb_dir: str) -> str:
        cache_dir = os.path.join(emb_dir, "VQRec")
        os.makedirs(cache_dir, exist_ok=True)
        modality = self.config["modality"]
        safe_text_name = self.config["text_feature_extractor"].replace("/", "-")

        if modality == "text":
            feature_name = f"{safe_text_name}_text"
        elif modality == "image":
            safe_image_name = self.config["image_feature_extractor"].replace("/", "-")
            feature_name = f"{safe_image_name}_image"
        elif modality == "multimodal":
            safe_image_name = self.config["image_feature_extractor"].replace("/", "-")
            feature_name = f"{safe_text_name}_{safe_image_name}_multimodal"
        else:
            raise ValueError(f"Invalid modality: {modality}")

        pca_tag = (
            f"pca{self.config['PCA_n_components']}"
            if self.config["use_pca"]
            else "nopca"
        )
        filename = (
            f"{feature_name}_{pca_tag}_n_codebook{self.config['n_codebook']}"
            f"_codebook_size{self.config['codebook_size']}_pq_codes.json"
        )
        return os.path.join(cache_dir, filename)

    def _normalize_or_validate_pq_codes(self, item2pq_codes: dict) -> dict:
        normalized = {}
        malformed_items = []

        expected_items = self.id2item[1:]
        expected_item_set = set(expected_items)
        cached_item_set = set(item2pq_codes.keys())
        missing_items = sorted(expected_item_set - cached_item_set)
        extra_items = sorted(cached_item_set - expected_item_set)
        if missing_items or extra_items:
            preview_missing = ", ".join(missing_items[:5])
            preview_extra = ", ".join(extra_items[:5])
            raise ValueError(
                "[Tokenizer] Found mismatched cached PQ codes for VQRec. "
                f"Missing items: [{preview_missing}] "
                f"Extra items: [{preview_extra}]. "
                "Please delete/regenerate the VQRec PQ-code cache."
            )

        for item in expected_items:
            codes = [int(code) for code in item2pq_codes[item]]
            valid = len(codes) == self.config["n_codebook"] and all(
                0 <= code < self.config["codebook_size"] for code in codes
            )
            if valid:
                normalized[item] = tuple(codes)
            else:
                malformed_items.append((item, tuple(codes)))

        if malformed_items:
            preview = ", ".join(f"{item}:{codes}" for item, codes in malformed_items[:5])
            raise ValueError(
                "[Tokenizer] Found malformed cached PQ codes for VQRec. "
                f"Expected {self.config['n_codebook']} codes in [0, {self.config['codebook_size'] - 1}]. "
                f"Examples: {preview}. Please delete/regenerate the VQRec PQ-code cache."
            )
        return normalized

    def _extract_pq_codes_from_index(self, index) -> np.ndarray:
        import faiss

        ivf_index = faiss.downcast_index(index.index)
        invlists = faiss.extract_index_ivf(ivf_index).invlists
        list_size = invlists.list_size(0)

        pq_codes = faiss.rev_swig_ptr(
            invlists.get_codes(0),
            list_size * invlists.code_size,
        )
        pq_codes = pq_codes.reshape(-1, invlists.code_size)

        raw_codes = []
        n_bytes = pq_codes.shape[1]
        for u8code in pq_codes:
            bit_reader = faiss.BitstringReader(faiss.swig_ptr(u8code), n_bytes)
            code = []
            for _ in range(self.config["n_codebook"]):
                code.append(bit_reader.read(self.n_codebook_bits))
            raw_codes.append(code)
        return np.asarray(raw_codes, dtype=np.int32)

    def _generate_pq_codes_opq(
        self,
        dense_features: np.ndarray,
        cache_path: str,
        train_mask: np.ndarray,
    ) -> None:
        """
        单数据集版只缓存最终 PQ code.
        不缓存完整 FAISS index, 因为当前训练流程不需要跨域对齐或在线重排。
        """
        import faiss

        n_codebook = self.config["n_codebook"]
        codebook_size = self.config["codebook_size"]
        index_factory = f"OPQ{n_codebook},IVF1,PQ{n_codebook}x{self.n_codebook_bits}"

        if self.config["opq_use_gpu"]:
            res = faiss.StandardGpuResources()
            res.setTempMemory(1024 * 1024 * 512)
            co = faiss.GpuClonerOptions()
            co.useFloat16 = n_codebook >= 56

        faiss.omp_set_num_threads(self.config["faiss_omp_num_threads"])
        index = faiss.index_factory(dense_features.shape[1], index_factory, faiss.METRIC_INNER_PRODUCT)

        if self.config["opq_use_gpu"]:
            index = faiss.index_cpu_to_gpu(res, self.config["opq_gpu_id"], index, co)

        train_embs = np.ascontiguousarray(dense_features[train_mask], dtype=np.float32)
        if train_embs.shape[0] == 0:
            raise ValueError("[Tokenizer] No training items found for VQRec PQ training.")
        index.train(train_embs)

        all_embs = np.ascontiguousarray(dense_features, dtype=np.float32)
        index.add(all_embs)

        if self.config["opq_use_gpu"]:
            index = faiss.index_gpu_to_cpu(index)

        pq_codes = self._extract_pq_codes_from_index(index)
        item2pq_codes = {}
        for item_idx in range(pq_codes.shape[0]):
            item = self.id2item[item_idx + 1]
            item2pq_codes[item] = tuple(int(code) for code in pq_codes[item_idx].tolist())

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(item2pq_codes, f, indent=4, ensure_ascii=False)

    def _build_item_pq_code_tensor(self, item2pq_codes: dict) -> torch.LongTensor:
        """
        缓存中存 raw PQ code, 模型里使用按位偏移后的单表 token id.
        """
        item_pq_codes = torch.zeros(
            (self.dataset.n_items, self.config["n_codebook"]),
            dtype=torch.long,
        )
        codebook_span = self.config["codebook_size"]

        for item, raw_codes in item2pq_codes.items():
            item_id = self.item2id[item]
            flattened_codes = [
                int(code) + digit * codebook_span + 1
                for digit, code in enumerate(raw_codes)
            ]
            item_pq_codes[item_id] = torch.tensor(flattened_codes, dtype=torch.long)
        return item_pq_codes

    def _load_modality_features(self, dataset: AbstractDataset, emb_dir: str) -> np.ndarray:
        modality = self.config["modality"]

        if modality == "image":
            img_embs = self._normalize_dense_features(self._encode_img_embs(dataset, emb_dir))
            return img_embs
        if modality == "text":
            text_embs = self._normalize_dense_features(self._encode_text_embs(dataset, emb_dir))
            return text_embs
        if modality == "multimodal":
            text_embs = self._normalize_dense_features(self._encode_text_embs(dataset, emb_dir))
            img_embs = self._normalize_dense_features(self._encode_img_embs(dataset, emb_dir))
            return np.concatenate([text_embs, img_embs], axis=1)

        raise ValueError(f"Invalid modality: {modality}")

    def _load_modality_features_with_pca(self, dataset: AbstractDataset, emb_dir: str) -> np.ndarray:
        from sklearn.decomposition import PCA

        modality = self.config["modality"]
        n_components = self.config["PCA_n_components"]

        if modality == "text":
            text_embs = self._normalize_dense_features(self._encode_text_embs(dataset, emb_dir))
            pca = PCA(n_components=n_components, whiten=True, random_state=2026)
            text_embs = self._sanitize_dense_features(pca.fit_transform(text_embs))
            self.log(f"[Tokenizer] PCA applied, text_embs shape:{text_embs.shape}")
            return text_embs

        if modality == "image":
            img_embs = self._normalize_dense_features(self._encode_img_embs(dataset, emb_dir))
            pca = PCA(n_components=n_components, whiten=True, random_state=2026)
            img_embs = self._sanitize_dense_features(pca.fit_transform(img_embs))
            self.log(f"[Tokenizer] PCA applied, img_embs shape:{img_embs.shape}")
            return img_embs

        if modality == "multimodal":
            if n_components % 2 != 0:
                raise ValueError("PCA_n_components must be even when modality is multimodal.")

            text_embs = self._normalize_dense_features(self._encode_text_embs(dataset, emb_dir))
            img_embs = self._normalize_dense_features(self._encode_img_embs(dataset, emb_dir))

            branch_components = n_components // 2
            pca = PCA(n_components=branch_components, whiten=True, random_state=2026)
            text_embs = self._normalize_dense_features(pca.fit_transform(text_embs))
            self.log(f"[Tokenizer] PCA applied, text_embs shape:{text_embs.shape}")

            pca = PCA(n_components=branch_components, whiten=True, random_state=2026)
            img_embs = self._normalize_dense_features(pca.fit_transform(img_embs))
            self.log(f"[Tokenizer] PCA applied, img_embs shape:{img_embs.shape}")

            return np.concatenate([text_embs, img_embs], axis=1)

        raise ValueError(f"Invalid modality: {modality}")

    def _init_tokenizer(self, dataset: AbstractDataset):
        emb_dir = os.path.join(dataset.cache_dir, "processed")
        cache_path = self._get_cache_path(emb_dir)

        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                item2pq_codes = json.load(f)
            self.log(f"[Tokenizer] Loaded cached VQRec PQ codes from {cache_path}")
            return self._normalize_or_validate_pq_codes(item2pq_codes)

        if self.config["use_pca"]:
            dense_features = self._load_modality_features_with_pca(dataset, emb_dir)
        else:
            dense_features = self._load_modality_features(dataset, emb_dir)
        dense_features = self._sanitize_dense_features(dense_features)
        self.log(f"[Tokenizer] VQRec dense features shape:{dense_features.shape}")

        train_mask = self._get_items_for_training(dataset)
        self._generate_pq_codes_opq(dense_features, cache_path, train_mask)
        self.log(f"[Tokenizer] Saved VQRec PQ codes to {cache_path}")

        with open(cache_path, "r", encoding="utf-8") as f:
            item2pq_codes = json.load(f)
        return self._normalize_or_validate_pq_codes(item2pq_codes)
