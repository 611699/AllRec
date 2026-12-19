import json
import math
import os
from numbers import Integral

import numpy as np
import torch

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class RecJPQ_Tokenizer(AbstractTokenizer):
    """
    RecJPQ 的 tokenizer.

    1. 复用 SASRec 的左 padding item-id 序列 tokenization.
    2. 额外为每个 item 构建固定的 sub-item code, 供 RecJPQ embedding layer 使用.
    """

    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        self.item2id = dataset.item2id
        self.id2item = dataset.id_mapping["id2item"]
        self.collate_fn = {"train": None, "val": None, "test": None}

        self.n_codebook_bits = self._get_codebook_bits(self.codebook_size)
        self.index_factory = (
            f"OPQ{self.n_codebook},IVF1,PQ{self.n_codebook}x{self.n_codebook_bits}"
        )
        self.item_code_matrix = self._init_tokenizer(dataset)

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    @property
    def n_codebook(self) -> int:
        return int(self.config["n_codebook"])

    @property
    def codebook_size(self) -> int:
        return int(self.config["codebook_size"])

    @property
    def item_code_init_strategy(self) -> str:
        return str(self.config.get("item_code_init_strategy", "random")).lower()

    def _get_codebook_bits(self, codebook_size: int) -> int:
        bits = math.log2(codebook_size)
        if not bits.is_integer() or bits < 0:
            raise ValueError(
                f"codebook_size must be a power of 2, but got {codebook_size}."
            )
        return int(bits)

    def _get_items_for_training(self, dataset: AbstractDataset) -> np.ndarray:
        items_for_training = set()
        for item_seq in dataset.split_data["train"]["item_seq"]:
            for item in item_seq:
                items_for_training.add(item)

        mask = np.zeros(dataset.n_items - 1, dtype=bool)
        for item in items_for_training:
            mask[dataset.item2id[item] - 1] = True
        self.log(f"Items for codebook training: {int(mask.sum())} / {dataset.n_items - 1}")
        return mask

    def _code_cache_dir(self) -> str:
        cache_dir = os.path.join(
            self.dataset.cache_dir,
            "processed",
            "RecJPQ",
            (
                f"tokenizer_datasets_mode={self.config['tokenizer_datasets_mode']}"
                f"_max_item_seq_len={self.max_history_sequence_len}"
            ),
        )
        os.makedirs(cache_dir, exist_ok=True)
        return cache_dir

    def _get_code_cache_path(self) -> str:
        strategy = self.item_code_init_strategy
        base_name = (
            f"item_code_init_strategy={strategy}"
            f"_n_codebook={self.n_codebook}"
            f"_codebook_size={self.codebook_size}"
        )
        if strategy == "random":
            return os.path.join(
                self._code_cache_dir(),
                f"RecJPQ_{base_name}_rand_seed={self.config['rand_seed']}_codes.json",
            )
        if strategy == "text":
            return os.path.join(
                self._code_cache_dir(),
                (
                    f"RecJPQ_text_feature_extractor={self.config['text_feature_extractor'].replace('/', '-')}"
                    f"_{base_name}_codes.json"
                ),
            )
        if strategy == "collaborative":
            return os.path.join(
                self._code_cache_dir(),
                f"RecJPQ_{base_name}_codes.json",
            )
        raise ValueError(
            f"Unsupported item_code_init_strategy: {strategy}. "
            "Expected one of: random, text, collaborative."
        )

    def _item2codes_to_matrix(self, item2codes: dict[str, list[int] | tuple[int, ...]]) -> torch.Tensor:
        matrix = torch.zeros((self.dataset.n_items, self.n_codebook), dtype=torch.long)
        for item, codes in item2codes.items():
            item_id = self.dataset.item2id[item]
            matrix[item_id] = torch.tensor(codes, dtype=torch.long)
        return matrix

    def _build_random_codes(self) -> dict[str, list[int]]:
        rng = np.random.default_rng(self.config["rand_seed"])
        item2codes = {}
        for item_id in range(1, self.dataset.n_items):
            item = self.id2item[item_id]
            codes = rng.integers(
                low=0,
                high=self.codebook_size,
                size=self.n_codebook,
                dtype=np.int64,
            )
            item2codes[item] = codes.tolist()
        return item2codes

    def _load_collaborative_embeddings(self) -> np.ndarray:
        emb_path = os.path.join(
            self.dataset.cache_dir,
            "processed",
            "item_collaborative_embs.json",
        )
        if not os.path.exists(emb_path):
            raise FileNotFoundError(
                "Collaborative item embeddings are missing. "
                f"Expected file: {emb_path}"
            )
        with open(emb_path, "r") as f:
            item_collaborative_embs = np.array(json.load(f), dtype=np.float32)
        if item_collaborative_embs.shape[0] != self.dataset.n_items:
            raise ValueError(
                "Collaborative embedding count does not match dataset.n_items. "
                f"Got {item_collaborative_embs.shape[0]} vs {self.dataset.n_items}."
            )
        item_collaborative_embs = item_collaborative_embs[1:]
        if self.config.get("norm_collaborative_embs", True):
            item_collaborative_embs = item_collaborative_embs / (
                np.linalg.norm(item_collaborative_embs, axis=1, keepdims=True) + 1e-12
            )
        return item_collaborative_embs

    def _prepare_code_embeddings(self, dataset: AbstractDataset) -> np.ndarray:
        emb_dir = os.path.join(dataset.cache_dir, "processed")
        strategy = self.item_code_init_strategy

        if strategy == "text":
            text_embs = self._encode_text_embs(dataset, emb_dir)
            text_embs = text_embs / (
                np.linalg.norm(text_embs, axis=1, keepdims=True) + 1e-12
            )
            all_embs = text_embs
        elif strategy == "collaborative":
            all_embs = self._load_collaborative_embeddings()
        else:
            raise ValueError(f"Strategy {strategy} does not need dense embeddings.")

        if self.config.get("use_pca", False):
            from sklearn.decomposition import PCA

            n_components = int(self.config["PCA_n_components"])
            pca = PCA(n_components=n_components, whiten=True, random_state=self.config["rand_seed"])
            all_embs = pca.fit_transform(all_embs)
            all_embs = all_embs / (
                np.linalg.norm(all_embs, axis=1, keepdims=True) + 1e-12
            )
            self.log(f"[Tokenizer] PCA applied for {strategy} codes, shape: {all_embs.shape}")

        return np.asarray(all_embs, dtype=np.float32)

    def _generate_opq_codes(
        self,
        item_embeddings: np.ndarray,
        train_mask: np.ndarray,
    ) -> dict[str, list[int]]:
        import faiss

        if self.config["opq_use_gpu"]:
            res = faiss.StandardGpuResources()
            res.setTempMemory(1024 * 1024 * 512)
            co = faiss.GpuClonerOptions()
            co.useFloat16 = self.n_codebook >= 56

        faiss.omp_set_num_threads(int(self.config["faiss_omp_num_threads"]))
        index = faiss.index_factory(
            item_embeddings.shape[1],
            self.index_factory,
            faiss.METRIC_INNER_PRODUCT,
        )

        if self.config["opq_use_gpu"]:
            index = faiss.index_cpu_to_gpu(res, int(self.config["opq_gpu_id"]), index, co)

        train_embs = np.ascontiguousarray(item_embeddings[train_mask], dtype=np.float32)
        all_embs = np.ascontiguousarray(item_embeddings, dtype=np.float32)
        self.log("[Tokenizer] Training OPQ/PQ index for item codes...")
        index.train(train_embs)
        index.add(all_embs)

        if self.config["opq_use_gpu"]:
            index = faiss.index_gpu_to_cpu(index)

        ivf_index = faiss.downcast_index(index.index)
        invlists = faiss.extract_index_ivf(ivf_index).invlists
        list_size = invlists.list_size(0)
        pq_codes = faiss.rev_swig_ptr(
            invlists.get_codes(0),
            list_size * invlists.code_size,
        ).reshape(-1, invlists.code_size)

        item2codes = {}
        for row_idx, u8code in enumerate(pq_codes):
            bs = faiss.BitstringReader(faiss.swig_ptr(u8code), pq_codes.shape[1])
            codes = [bs.read(self.n_codebook_bits) for _ in range(self.n_codebook)]
            item = self.id2item[row_idx + 1]
            item2codes[item] = codes
        return item2codes

    def _build_dense_codes(self, dataset: AbstractDataset) -> dict[str, list[int]]:
        train_mask = self._get_items_for_training(dataset)
        dense_embeddings = self._prepare_code_embeddings(dataset)
        return self._generate_opq_codes(dense_embeddings, train_mask)

    def _init_tokenizer(self, dataset: AbstractDataset):
        code_cache_path = self._get_code_cache_path()
        if os.path.exists(code_cache_path):
            with open(code_cache_path, "r") as f:
                item2codes = json.load(f)
            self.log(f"[Tokenizer] Loaded cached item codes from {code_cache_path}")
            return self._item2codes_to_matrix(item2codes)

        if self.item_code_init_strategy == "random":
            item2codes = self._build_random_codes()
        else:
            item2codes = self._build_dense_codes(dataset)

        with open(code_cache_path, "w") as f:
            json.dump(item2codes, f, indent=4, ensure_ascii=False)
        self.log(f"[Tokenizer] Saved item codes to {code_cache_path}")
        return self._item2codes_to_matrix(item2codes)

    def _get_tokenized_cache_dir(self) -> str:
        # RecJPQ 采用左 padding, 但仍保留模型专有 tokenized cache,
        # 并沿用最初的 RecJPQ 目录层级，避免与其他模型在缓存语义上互相耦合。
        # item code / semantic ID 同样保留在 RecJPQ 私有缓存下.
        cache_name = f"{self.config['tokenizer_datasets_mode']}_len{self.max_history_sequence_len}"
        cache_dir = os.path.join(
            self.dataset.cache_dir,
            "processed",
            "RecJPQ",
            "tokenized_datasets",
            cache_name,
        )
        os.makedirs(cache_dir, exist_ok=True)
        return cache_dir

    def _validate_cached_tokenized_dataset(self, tokenized_dataset, split: str) -> None:
        column_names = set(tokenized_dataset.column_names)
        required_columns = {"input_ids", "attention_mask", "labels", "seq_lens"}
        missing_columns = sorted(required_columns - column_names)
        if missing_columns:
            raise ValueError(
                "[Tokenizer] Found incompatible cached tokenized dataset for RecJPQ. "
                f"Split={split}, missing columns: {missing_columns}. "
                "Please delete/regenerate the RecJPQ tokenized cache."
            )

        if len(tokenized_dataset) > 0:
            sample = tokenized_dataset[0]
            input_ids = sample["input_ids"]
            attention_mask = sample["attention_mask"]
            labels = sample["labels"]
            seq_lens = sample["seq_lens"]
            if not isinstance(input_ids, list) or not isinstance(attention_mask, list) or not isinstance(labels, list):
                raise ValueError(
                    "[Tokenizer] Found malformed RecJPQ tokenized cache. "
                    f"Split={split}, expected list-like tensors, got "
                    f"input_ids={type(input_ids).__name__}, "
                    f"attention_mask={type(attention_mask).__name__}, "
                    f"labels={type(labels).__name__}."
                )
            if not isinstance(seq_lens, Integral):
                raise ValueError(
                    "[Tokenizer] Found malformed RecJPQ tokenized cache. "
                    f"Split={split}, expected integer seq_lens, got {type(seq_lens).__name__}."
                )

    def tokenize_datasets(self, datasets: dict) -> dict:
        from datasets import load_from_disk

        tokenized_datasets = {}
        save_dir = self._get_tokenized_cache_dir()
        for split in datasets:
            save_path = os.path.join(save_dir, split)
            if os.path.exists(save_path):
                tokenized_dataset = load_from_disk(save_path)
                self._validate_cached_tokenized_dataset(tokenized_dataset, split)
                tokenized_datasets[split] = tokenized_dataset
                self.log(f"[Tokenizer] Loaded cached RecJPQ tokenized datasets from {save_path}")
                continue

            tokenize_function = (
                self.compression_tokenize_function
                if self.config["tokenizer_datasets_mode"] == "compression"
                else self.slide_window_tokenize_function
            )
            tokenized_dataset = datasets[split].map(
                lambda t: tokenize_function(t, split),
                batched=True,
                batch_size=1,
                remove_columns=datasets[split].column_names,
                num_proc=None,
                desc=f"Tokenizing {split} set",
            )
            tokenized_dataset.save_to_disk(save_path)
            tokenized_datasets[split] = tokenized_dataset
            self.log(f"[Tokenizer] Saved RecJPQ tokenized datasets to {save_path}")

        for split in datasets:
            tokenized_datasets[split].set_format(type="torch")
        return tokenized_datasets

    def _tokenize_first_n_items(self, item_seq: list) -> tuple:
        input_ids = [self.item2id[item] for item in item_seq[:-1]]
        seq_lens = len(input_ids)
        pad_lens = self.max_history_sequence_len - seq_lens

        attention_mask = [0] * pad_lens + [1] * seq_lens
        input_ids = [0] * pad_lens + input_ids

        labels = [self.item2id[item] for item in item_seq[1:]]
        labels = [self.ignored_label] * pad_lens + labels
        return input_ids, attention_mask, labels, seq_lens

    def _tokenize_later_items(self, item_seq: list, pad_labels: bool = True) -> tuple:
        input_ids = [self.item2id[item] for item in item_seq[:-1]]
        seq_lens = len(input_ids)
        if seq_lens == 0:
            self.log(f"[Tokenizer] Warning: seq_lens is 0, item_seq: {item_seq}")

        labels = [self.ignored_label] * seq_lens
        labels[-1] = self.item2id[item_seq[-1]]

        pad_lens = self.max_history_sequence_len - seq_lens
        attention_mask = [0] * pad_lens + [1] * seq_lens
        input_ids = [0] * pad_lens + input_ids
        if pad_labels:
            labels = [self.ignored_label] * pad_lens + labels
        return input_ids, attention_mask, labels, seq_lens
