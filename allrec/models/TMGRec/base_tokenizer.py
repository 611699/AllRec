# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 TMGRec contributors.

"""Semantic-ID tokenization and frozen item-feature preparation."""


from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import json
import requests
from sklearn.decomposition import NMF
import torch
from tqdm import tqdm
import os
from logging import getLogger
from allrec.utils import log
from einops import pack
from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer
from .RQ_Kmeans import RQ_Kmeans


class SemanticIDTokenizer(AbstractTokenizer):
    """Construct semantic IDs, feature tensors, and tokenized sequence datasets."""
    def __init__(self, config: dict, dataset: AbstractDataset):
        super(SemanticIDTokenizer, self).__init__(config, dataset)
        self.config = config
        self.dataset = dataset

        self.n_codebook_bits = self._get_codebook_bits(
            self.config["codebook_size"])

        self.logger = getLogger()

        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping['id2item']

        self.item2tokens = self._init_tokenizer(dataset)

        self.pt_tokens = torch.tensor(
            list(self.item2tokens.values()), dtype=torch.long, device=self.config['device'])
        self.compute_semantic_conflicts_and_utilization(self.pt_tokens.cpu().numpy())
        self.eos_token = self.n_digit*self.codebook_size+1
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
        return self.eos_token+1

    def _get_codebook_bits(self, n_codebook):
        import math
        """Return log2(codebook_size), requiring a positive power-of-two size."""


        x = math.log2(n_codebook)


        assert x.is_integer() and x >= 0, "Invalid value for n_codebook"


        return int(x)

    def _get_items_for_training(self, dataset: AbstractDataset) -> np.ndarray:
        """Return a [n_items - 1] mask of items appearing in the training split."""
        items_for_training = set()


        for item_seq in dataset.split_data["train"]["item_seq"]:
            for item in item_seq:
                items_for_training.add(item)

        self.log(
            f"Items for training:{len(items_for_training)} of {dataset.n_items-1}")


        mask = np.zeros(dataset.n_items-1, dtype=bool)


        for item in items_for_training:

            mask[dataset.item2id[item] - 1] = True

        return mask  # shape: (n_items-1, ), dtype: bool

    def generate_short_semantic_ID(self, sent_embs, sem_ids_path, train_mask):
        use_collision_bit = self.config.get('use_collision_bit', False)
        # Reserve the final SID position for collision IDs when enabled.
        n_cluster_codebook = self.config['n_codebook'] - 1 if use_collision_bit else self.config['n_codebook']

        rq_kmeans_model = RQ_Kmeans(
            config=self.config,
            codebook_size_list=[self.codebook_size]*n_cluster_codebook,
            max_iter=self.config['train_RQ_KMeans_max_iter'],
            random_state=self.config['train_RQ_KMeans_random_state'],
            n_init=self.config['train_RQ_KMeans_n_init']
        )
        train_embeddings = sent_embs[train_mask]

        rq_kmeans_model.fit(train_embeddings)
        all_item_indices = rq_kmeans_model.generate(sent_embs) # [n_items, n_cluster_codebook]


        item2sem_ids = {}
        for i in range(all_item_indices.shape[0]):
            item = self.id2item[i + 1]
            sem_id_tuple = tuple(all_item_indices[i].tolist())
            item2sem_ids[item] = sem_id_tuple

        if not use_collision_bit:
            # Without a collision position, equal SIDs are resolved during item decoding.
            self.log(f"[Tokenizer] use_collision_bit=False, no collision position, quantization codebooks={n_cluster_codebook}")
            self.log(f"[Tokenizer] Saving semantic IDs to {sem_ids_path}...")
            with open(sem_ids_path, "w") as f:
                json.dump(item2sem_ids, f, indent=4, ensure_ascii=False)
            return item2sem_ids

        # Append within-group collision IDs to distinguish equal quantization codes.
        sem_id_to_items = {}
        for item, sem_id_tuple in item2sem_ids.items():
            if sem_id_tuple not in sem_id_to_items:
                sem_id_to_items[sem_id_tuple] = []
            sem_id_to_items[sem_id_tuple].append(item)

        max_conflict_group_size = max(map(len, sem_id_to_items.values()), default=0)
        if max_conflict_group_size > self.codebook_size:
            raise ValueError(
                f"短 SID 消歧位容量不足，最大冲突组有 {max_conflict_group_size} 个物品，"
                f"超过 codebook_size={self.codebook_size}。"
            )

        # Resolve conflicts by adding a conflict identifier to items with the same semantic ID
        item_conflict_id = {}
        conflict_count = 0  # Used to track the conflict groups

        for sem_id, items in sem_id_to_items.items():
            if len(items) > 1:  # Only handle items with conflicts (more than one item has the same semantic ID)
                for j, item in enumerate(items):
                    item_conflict_id[item] = j  # Assign conflict id (0, 1, 2, ...) to each item in the conflict group
                    conflict_count += 1
            else:
                item_conflict_id[items[0]] = 0

        # Add the conflict identifiers to the semantic IDs
        item2sem_ids_with_conflict = {}
        for item, sem_id in item2sem_ids.items():
            conflict_id = item_conflict_id.get(item, 0)
            item2sem_ids_with_conflict[item] = sem_id + (conflict_id,)  # Append the conflict id to the semantic ID

        self.log(f"[Tokenizer] use_collision_bit=True, quantization codebooks={n_cluster_codebook}, colliding items={conflict_count}")
        self.log(f"[Tokenizer] Saving semantic IDs to {sem_ids_path}...")
        with open(sem_ids_path, "w") as f:
            json.dump(item2sem_ids_with_conflict, f, indent=4, ensure_ascii=False)
        return item2sem_ids_with_conflict


    def _init_tokenizer(self, dataset: AbstractDataset):
        import numpy as np
        use_collision_bit = self.config.get('use_collision_bit', False)
        collision_tag = "col" if use_collision_bit else "nocol"
        sem_ids_path = os.path.join(
            dataset.processed_dir,
            f"{self.config['text_feature_extractor'].replace('/', '-')}_text_short_"
            f"{self.config['n_codebook']}_{self.codebook_size}_{collision_tag}_sem_ids.json",
        )
        emb_dir = dataset.processed_dir

        # Load dense item features as NumPy arrays.
        text_embs = self._encode_text_embs(dataset, emb_dir)
        self.item_dense_features = text_embs / (np.linalg.norm(text_embs, axis=1, keepdims=True)+1e-12)

        if os.path.exists(sem_ids_path):
            with open(sem_ids_path, "r") as f:
                item2sem_ids = json.load(f)
            self.log(
                f"[Tokenizer] Loaded cached semantic IDs from {sem_ids_path}")
            return self._sem_ids_to_tokens(item2sem_ids)

        training_item_mask = self._get_items_for_training(dataset)
        if self.config["use_pca"]:
            from sklearn.decomposition import PCA
            n_components = self.config["PCA_n_components"]
            pca = PCA(n_components=n_components,
                      whiten=True, random_state=2026)
            text_embs = pca.fit_transform(text_embs)
            self.log(
                f"[Tokenizer] PCA applied, text_embs shape:{text_embs.shape}")
            all_embs = text_embs
        else:
            all_embs = text_embs
        self.generate_short_semantic_ID(
            all_embs, sem_ids_path, training_item_mask)
        self.log(f"[Tokenizer] Saved semantic IDs to {sem_ids_path}")
        with open(sem_ids_path, "r") as f:
            item2sem_ids = json.load(f)
        return self._sem_ids_to_tokens(item2sem_ids)

    def _sem_ids_to_tokens(self, item2sem_ids: dict) -> dict:
        for item in item2sem_ids:
            tokens = list(item2sem_ids[item])
            if any(code < 0 or code >= self.codebook_size for code in tokens):
                raise ValueError(
                    f"物品 {item!r} 的短 SID {tokens} 越界，每位必须在 [0, {self.codebook_size - 1}] 内。"
                )
            for digit in range(self.n_codebook):
                tokens[digit] += self.codebook_size*digit+1
            item2sem_ids[item] = tuple(tokens)
        return item2sem_ids

    @torch.no_grad()

    def exists_prefix(self, sem_id_prefix: torch.Tensor) -> torch.Tensor:
        BATCH_SIZE = 256
        # =========================================================


        #


        #


        # =========================================================


        prefix_length = sem_id_prefix.shape[-1]


        #


        #

        prefix_cache = self.pt_tokens[:, :prefix_length]


        out = torch.zeros(
            *sem_id_prefix.shape[:-1],
            dtype=bool,
            device=sem_id_prefix.device
        )

        # =========================================================


        # =========================================================
        import math
        batches = math.ceil(sem_id_prefix.shape[0] / BATCH_SIZE)

        for i in range(batches):


            # prefixes: [B, L]
            prefixes = sem_id_prefix[i*BATCH_SIZE:min(
                (i+1)*BATCH_SIZE, sem_id_prefix.shape[0]), ...]
            #
            matches = (
                (prefixes.unsqueeze(-2) == prefix_cache.unsqueeze(-3))
                .all(axis=-1)
                .any(axis=-1)
            )


            out[i*BATCH_SIZE:min((i+1)*BATCH_SIZE,
                                 sem_id_prefix.shape[0]), ...] = matches
        return out


    def compute_semantic_conflicts_and_utilization(self, semantic_ids: np.ndarray):
        """Report SID collisions and per-codebook token utilization."""

        unique_semantic_ids = np.unique(semantic_ids, axis=0)
        conflict_rate = 1 - (len(unique_semantic_ids) / semantic_ids.shape[0])

        self.logger.info(f"Semantic ID conflict rate: {conflict_rate:.4f}")


        codebook_utilization = {}


        for digit in range(self.n_codebook):
            codebook_utilization[digit] = {}


            level_tokens = semantic_ids[:, digit]


            codebook_utilization[digit]['utilization'] = np.unique(level_tokens).shape[0] / self.codebook_size


            token_usage = np.zeros(self.codebook_size)
            for i in range(semantic_ids.shape[0]):
                token_usage[level_tokens[i]-self.codebook_size*digit-1] += 1
            codebook_utilization[digit]['token_usage'] = token_usage / semantic_ids.shape[0]


            self.logger.info(f"Codebook {digit} utilization: {codebook_utilization[digit]['utilization']:.4f}")


            sorted_token_usage = sorted(enumerate(codebook_utilization[digit]['token_usage']), key=lambda x: x[1], reverse=True)
            self.logger.info(f"Top 10 most used tokens in Codebook {digit}:")
            for token, usage in sorted_token_usage[:10]:
                self.logger.info(f"Token {token}: {usage:.4f}")

        return conflict_rate, codebook_utilization
