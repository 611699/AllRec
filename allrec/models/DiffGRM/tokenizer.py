import json
import math
import os

import numpy as np

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class DiffGRM_Tokenizer(AbstractTokenizer):
    """
    DiffGRM tokenizer.

    1. 用 Sentence-T5 + OPQ/PQ 做论文里的 PSE, 为每个 item 生成 n_digit 个 SID digits.
    2. 训练/评估阶段完全复用 AllRec 默认的 slide_window tokenized cache 字段:
       input_ids / attention_mask / labels / seq_lens.
       SID 映射放到模型里在线完成, 这样可以直接共享 processed/tokenized_datasets/... 缓存.
    """

    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        self.item2id = dataset.item2id
        self.id2item = dataset.id_mapping["id2item"]

        self.pad_token = 0
        self.bos_token = 1
        self.eos_token = 2
        self.mask_token = -1
        self.sid_offset = 3

        if self.use_conflict_digit and self.n_digit % 2 != 1:
            raise ValueError(
                "use_conflict_digit=true requires n_digit to be odd "
                "(so that PSE part n_digit - 1 is even and OPQ-friendly), "
                f"but got n_digit={self.n_digit}."
            )

        self.n_codebook_bits = self._get_codebook_bits(self.codebook_size)
        self.index_factory = (
            f"OPQ{self.pse_n_digit},IVF1,PQ{self.pse_n_digit}x{self.n_codebook_bits}"
        )

        self.item2codebooks = self._init_tokenizer(dataset)

    @property
    def n_digit(self) -> int:
        return int(self.config["n_digit"])

    @property
    def use_conflict_digit(self) -> bool:
        return bool(self.config.get("use_conflict_digit", False))

    @property
    def pse_n_digit(self) -> int:
        """PSE / OPQ 量化使用的位数. 启用 conflict digit 时为 n_digit - 1, 否则等于 n_digit."""
        return self.n_digit - 1 if self.use_conflict_digit else self.n_digit

    @property
    def codebook_size(self) -> int:
        return int(self.config["codebook_size"])

    @property
    def modality(self) -> str:
        return str(self.config["modality"])

    @property
    def max_history_sequence_len(self) -> int:
        return int(self.config["max_item_seq_len"])

    @property
    def vocab_size(self) -> int:
        return self.sid_offset + self.n_digit * self.codebook_size

    def _get_codebook_bits(self, codebook_size: int) -> int:
        bits = math.log2(codebook_size)
        if not bits.is_integer() or bits < 0:
            raise ValueError(
                f"codebook_size must be a power of 2, but got {codebook_size}."
            )
        return int(bits)

    def _model_cache_dir(self) -> str:
        cache_dir = os.path.join(
            self.dataset.processed_dir, "DiffGRM",
            f"pca{self.config['sent_emb_pca']}_norm{int(self.config['normalize_after_pca'])}",
        )
        os.makedirs(cache_dir, exist_ok=True)
        return cache_dir

    def _processed_cache_dir(self) -> str:
        cache_dir = self.dataset.processed_dir
        os.makedirs(cache_dir, exist_ok=True)
        return cache_dir

    def _text_feature_extractor_tag(self) -> str:
        return self.config["text_feature_extractor"].replace("/", "-")

    def _image_feature_extractor_tag(self) -> str:
        return self.config["image_feature_extractor"].replace("/", "-")

    def _semantic_cache_stem(self) -> str:
        conflict_tag = "_conflict" if self.use_conflict_digit else ""
        if self.modality == "text":
            return (
                f"DiffGRM_{self._text_feature_extractor_tag()}_text"
                f"_{self.n_digit}_{self.codebook_size}{conflict_tag}"
            )
        if self.modality == "image":
            return (
                f"DiffGRM_{self._image_feature_extractor_tag()}_image"
                f"_{self.n_digit}_{self.codebook_size}{conflict_tag}"
            )
        if self.modality == "multimodal":
            return (
                f"DiffGRM_{self._text_feature_extractor_tag()}_"
                f"{self._image_feature_extractor_tag()}_multimodal"
                f"_{self.n_digit}_{self.codebook_size}{conflict_tag}"
            )
        raise ValueError(
            f"DiffGRM only supports modality in {{'text', 'image', 'multimodal'}}, got {self.modality}."
        )

    def _semantic_cache_metadata(self) -> dict:
        metadata = {
            "cache_type": "semantic_ids",
            "model": "DiffGRM",
            "modality": self.modality,
            "n_digit": self.n_digit,
            "codebook_size": self.codebook_size,
            "sent_emb_pca": int(self.config["sent_emb_pca"]),
            "normalize_after_pca": bool(self.config["normalize_after_pca"]),
            "use_conflict_digit": self.use_conflict_digit,
        }
        if self.modality in {"text", "multimodal"}:
            metadata["text_feature_extractor"] = self.config["text_feature_extractor"]
        if self.modality in {"image", "multimodal"}:
            metadata["image_feature_extractor"] = self.config["image_feature_extractor"]
        return metadata

    def _semantic_cache_meta_path(self) -> str:
        return os.path.join(
            self._model_cache_dir(),
            f"{self._semantic_cache_stem()}_sem_ids.meta.json",
        )

    def _write_cache_metadata(self, meta_path: str, metadata: dict) -> None:
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=4, ensure_ascii=False)

    def _is_cache_metadata_compatible(
        self,
        meta_path: str,
        expected_metadata: dict,
        cache_name: str,
    ) -> bool:
        if not os.path.exists(meta_path):
            self.log(
                f"[Tokenizer] Missing {cache_name} cache metadata at {meta_path}; treat cache as stale.",
                level="warning",
            )
            return False

        with open(meta_path, "r") as f:
            cached_metadata = json.load(f)

        if cached_metadata != expected_metadata:
            self.log(
                f"[Tokenizer] {cache_name} cache metadata mismatch at {meta_path}; regenerate cache. "
                f"cached={cached_metadata}, expected={expected_metadata}",
                level="warning",
            )
            return False
        return True

    def _get_items_for_training(self, dataset: AbstractDataset) -> np.ndarray:
        items_for_training = set()
        for item_seq in dataset.split_data["train"]["item_seq"]:
            for item in item_seq:
                items_for_training.add(item)

        mask = np.zeros(dataset.n_items - 1, dtype=bool)
        for item in items_for_training:
            mask[dataset.item2id[item] - 1] = True
        self.log(
            f"[Tokenizer] Items used to train PSE codebooks: {int(mask.sum())} / {dataset.n_items - 1}"
        )
        return mask

    def _semantic_id_path(self) -> str:
        return os.path.join(
            self._model_cache_dir(),
            f"{self._semantic_cache_stem()}_sem_ids.json",
        )

    @staticmethod
    def _l2_normalize_rows(features: np.ndarray) -> np.ndarray:
        return features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)

    def _load_text_embeddings(self, dataset: AbstractDataset) -> np.ndarray:
        return self._encode_text_embs(dataset, self._processed_cache_dir()).astype(np.float32, copy=False)

    def _load_image_embeddings(self, dataset: AbstractDataset) -> np.ndarray:
        return self._encode_img_embs(dataset, self._processed_cache_dir()).astype(np.float32, copy=False)

    def _apply_branch_pca(
        self,
        features: np.ndarray,
        train_mask: np.ndarray,
        n_components: int,
        branch_name: str,
    ) -> np.ndarray:
        if n_components <= 0:
            return features

        from sklearn.decomposition import PCA

        pca = PCA(
            n_components=n_components,
            whiten=True,
            random_state=int(self.config["rand_seed"]),
        )
        pca.fit(features[train_mask])
        projected = pca.transform(features).astype(np.float32, copy=False)
        if bool(self.config["normalize_after_pca"]):
            projected = self._l2_normalize_rows(projected)
        self.log(f"[Tokenizer] PCA-applied {branch_name} embeddings shape: {projected.shape}")
        return projected

    def _prepare_pse_embeddings(self, dataset: AbstractDataset) -> np.ndarray:
        train_mask = self._get_items_for_training(dataset)
        pca_dim = int(self.config["sent_emb_pca"])

        if self.modality == "text":
            text_embeddings = self._load_text_embeddings(dataset)
            text_embeddings = self._l2_normalize_rows(text_embeddings)
            return self._apply_branch_pca(text_embeddings, train_mask, pca_dim, "text")

        if self.modality == "image":
            image_embeddings = self._load_image_embeddings(dataset)
            image_embeddings = self._l2_normalize_rows(image_embeddings)
            return self._apply_branch_pca(image_embeddings, train_mask, pca_dim, "image")

        if self.modality == "multimodal":
            text_embeddings = self._load_text_embeddings(dataset)
            image_embeddings = self._load_image_embeddings(dataset)
            text_embeddings = self._l2_normalize_rows(text_embeddings)
            image_embeddings = self._l2_normalize_rows(image_embeddings)

            if pca_dim > 0:
                if pca_dim < 2:
                    raise ValueError(
                        "DiffGRM multimodal requires sent_emb_pca >= 2 so text/image branches can each keep at least 1 dimension."
                    )
                text_pca_dim = pca_dim // 2
                image_pca_dim = pca_dim - text_pca_dim
                text_embeddings = self._apply_branch_pca(
                    text_embeddings,
                    train_mask,
                    text_pca_dim,
                    "multimodal-text",
                )
                image_embeddings = self._apply_branch_pca(
                    image_embeddings,
                    train_mask,
                    image_pca_dim,
                    "multimodal-image",
                )

            multimodal_embeddings = np.concatenate([text_embeddings, image_embeddings], axis=1)
            self.log(
                f"[Tokenizer] Built multimodal PSE embeddings shape: {multimodal_embeddings.shape}"
            )
            return multimodal_embeddings.astype(np.float32, copy=False)

        raise ValueError(
            f"DiffGRM only supports modality in {{'text', 'image', 'multimodal'}}, got {self.modality}."
        )

    def _generate_semantic_ids(
        self,
        sentence_embeddings: np.ndarray,
        semantic_id_path: str,
        train_mask: np.ndarray,
    ) -> None:
        import faiss

        if bool(self.config["opq_use_gpu"]):
            gpu_resources = faiss.StandardGpuResources()
            gpu_resources.setTempMemory(1024 * 1024 * 512)
            gpu_cloner = faiss.GpuClonerOptions()
            gpu_cloner.useFloat16 = self.pse_n_digit >= 56

        faiss.omp_set_num_threads(int(self.config["faiss_omp_num_threads"]))
        index = faiss.index_factory(
            sentence_embeddings.shape[1],
            self.index_factory,
            faiss.METRIC_INNER_PRODUCT,
        )

        if bool(self.config["opq_use_gpu"]):
            index = faiss.index_cpu_to_gpu(
                gpu_resources,
                int(self.config["opq_gpu_id"]),
                index,
                gpu_cloner,
            )

        self.log("[Tokenizer] Training OPQ/PQ index for PSE...")
        train_embeddings = np.ascontiguousarray(sentence_embeddings[train_mask], dtype=np.float32)
        all_embeddings = np.ascontiguousarray(sentence_embeddings, dtype=np.float32)
        index.train(train_embeddings)
        index.add(all_embeddings)

        if bool(self.config["opq_use_gpu"]):
            index = faiss.index_gpu_to_cpu(index)

        if isinstance(index, faiss.IndexPreTransform):
            ivf_index = faiss.downcast_index(index.index)
        else:
            ivf_index = faiss.downcast_index(index)

        invlists = faiss.extract_index_ivf(ivf_index).invlists
        list_size = invlists.list_size(0)
        pq_codes_u8 = faiss.rev_swig_ptr(
            invlists.get_codes(0),
            list_size * invlists.code_size,
        ).reshape(-1, invlists.code_size)
        item_ids_zero_based = faiss.rev_swig_ptr(invlists.get_ids(0), list_size).copy()

        semantic_ids = []
        for code_bytes in pq_codes_u8:
            bit_reader = faiss.BitstringReader(
                faiss.swig_ptr(code_bytes),
                invlists.code_size,
            )
            semantic_ids.append(
                [bit_reader.read(self.n_codebook_bits) for _ in range(self.pse_n_digit)]
            )

        item2codebooks_pse = {}
        for position, item_id_zero_based in enumerate(item_ids_zero_based):
            item = self.id2item[int(item_id_zero_based) + 1]
            item2codebooks_pse[item] = tuple(int(value) for value in semantic_ids[position])

        if self.use_conflict_digit:
            item2codebooks = self._apply_conflict_digit(item2codebooks_pse)
        else:
            item2codebooks = item2codebooks_pse

        with open(semantic_id_path, "w") as f:
            json.dump(item2codebooks, f, indent=4, ensure_ascii=False)
        self.log(f"[Tokenizer] Saved semantic IDs to {semantic_id_path}")

    def _apply_conflict_digit(
        self,
        item2codebooks_pse: dict[str, tuple[int, ...]],
    ) -> dict[str, tuple[int, ...]]:
        """
        给每个 item 的 PSE SID 追加 1 位 conflict digit, 把共享 PSE SID 的 item 区分开.

        分配规则:
            - 按 PSE SID 分组, 组内按 item_id 升序排序, 依次分配 conflict_id = 0, 1, 2, ...
            - 若组大小超过 codebook_size, conflict_id = position % codebook_size,
              超出部分仍会与组内前段 item 共享相同的完整 SID (残余冲突), 触发 warning,
              后续 lookup 走 eval_conflict_random 兜底.
        """
        from collections import defaultdict

        pse_to_items: dict[tuple[int, ...], list[tuple[int, str]]] = defaultdict(list)
        for item, pse_sid in item2codebooks_pse.items():
            item_id = self.item2id[item]
            pse_to_items[pse_sid].append((item_id, item))

        item2codebooks_full: dict[str, tuple[int, ...]] = {}
        overflow_groups = 0
        residual_collision_items = 0
        max_group_size = 0
        for pse_sid, items in pse_to_items.items():
            items.sort()
            group_size = len(items)
            max_group_size = max(max_group_size, group_size)
            if group_size > self.codebook_size:
                overflow_groups += 1
                residual_collision_items += group_size - self.codebook_size
            for position, (_, item) in enumerate(items):
                conflict_id = position % self.codebook_size
                item2codebooks_full[item] = pse_sid + (conflict_id,)

        self.log(
            f"[Tokenizer] Applied conflict digit. PSE groups: {len(pse_to_items)}, "
            f"max group size: {max_group_size}, codebook_size: {self.codebook_size}."
        )
        if overflow_groups > 0:
            self.log(
                f"[Tokenizer] Warning: {overflow_groups} PSE group(s) exceed codebook_size="
                f"{self.codebook_size}, leaving {residual_collision_items} item(s) with residual "
                "SID collisions. These will fall back to eval_conflict_random handling.",
                level="warning",
            )
        return item2codebooks_full

    def _load_item2codebooks(self, semantic_id_path: str) -> dict[str, tuple[int, ...]]:
        with open(semantic_id_path, "r") as f:
            loaded = json.load(f)
        item2codebooks = {
            item: tuple(int(code) for code in codes)
            for item, codes in loaded.items()
        }
        return item2codebooks

    def _init_tokenizer(
        self,
        dataset: AbstractDataset,
    ) -> dict[str, tuple[int, ...]]:
        semantic_id_path = self._semantic_id_path()
        semantic_meta_path = self._semantic_cache_meta_path()
        has_compatible_semantic_cache = (
            os.path.exists(semantic_id_path)
            and self._is_cache_metadata_compatible(
                semantic_meta_path,
                self._semantic_cache_metadata(),
                "DiffGRM semantic-id",
            )
        )

        if not has_compatible_semantic_cache:
            sentence_embeddings = self._prepare_pse_embeddings(dataset)
            train_mask = self._get_items_for_training(dataset)
            self._generate_semantic_ids(sentence_embeddings, semantic_id_path, train_mask)
            self._write_cache_metadata(semantic_meta_path, self._semantic_cache_metadata())
        else:
            self.log(f"[Tokenizer] Loaded cached semantic IDs from {semantic_id_path}")

        item2codebooks = self._load_item2codebooks(semantic_id_path)
        return item2codebooks

    def tokenize_datasets(self, datasets: dict) -> dict:
        if self.config["tokenizer_datasets_mode"] != "slide_window":
            raise ValueError(
                "DiffGRM currently only supports tokenizer_datasets_mode='slide_window'. "
                "The original paper/code train with sliding-window augmentation."
            )
        return super().tokenize_datasets(datasets)
