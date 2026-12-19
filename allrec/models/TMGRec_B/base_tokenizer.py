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
import random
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
        from sklearn.decomposition import PCA
        use_collision_bit = self.config.get('use_collision_bit', False)
        collision_tag = "col" if use_collision_bit else "nocol"
        if self.config["modality"] == "multimodal":
            sem_ids_path = os.path.join(
                dataset.cache_dir, "processed", f"{self.config['text_feature_extractor'].replace('/', '-')}_{self.config['image_feature_extractor'].replace('/', '-')}_multimodal_short_{self.config['n_codebook']}_{self.codebook_size}_{collision_tag}_sem_ids.json")
        elif self.config["modality"] == "text":
            sem_ids_path = os.path.join(
                dataset.cache_dir, "processed", f"{self.config['text_feature_extractor'].replace('/', '-')}_text_short_{self.config['n_codebook']}_{self.codebook_size}_{collision_tag}_sem_ids.json")
        elif self.config["modality"] == "image":
            sem_ids_path = os.path.join(
                dataset.cache_dir, "processed", f"{self.config['image_feature_extractor'].replace('/', '-')}_image_short_{self.config['n_codebook']}_{self.codebook_size}_{collision_tag}_sem_ids.json")
        elif self.config["modality"] == "collaborative":
            sem_ids_path = os.path.join(
                dataset.cache_dir, "processed", f"collaborative_short_{self.config['n_codebook']}_{self.codebook_size}_{collision_tag}_sem_ids.json")
        emb_dir = os.path.join(dataset.cache_dir, "processed")


        # Load dense item features as NumPy arrays.
        if self.config["modality"] == "image":
            img_embs = self._encode_img_embs(dataset, emb_dir)
            self.item_dense_features = img_embs / (np.linalg.norm(img_embs, axis=1, keepdims=True)+1e-12)
        elif self.config["modality"] == "text":
            text_embs = self._encode_text_embs(dataset, emb_dir)
            self.item_dense_features = text_embs / (np.linalg.norm(text_embs, axis=1, keepdims=True)+1e-12)
        elif self.config["modality"] == "multimodal":
            img_embs = self._encode_img_embs(dataset, emb_dir)
            text_embs = self._encode_text_embs(dataset, emb_dir)
            self.item_dense_features = np.concatenate([text_embs / (np.linalg.norm(text_embs, axis=1, keepdims=True)+1e-12), img_embs / (np.linalg.norm(img_embs, axis=1, keepdims=True)+1e-12)], axis=1)
        elif self.config["modality"] == "collaborative":
            with open(os.path.join(emb_dir, "item_collaborative_embs.json"), "r") as f:
                item_collaborative_embs = np.array(json.load(f), dtype=np.float32)
            # Exclude the padding row from quantization.
            item_collaborative_embs = item_collaborative_embs[1:]
            if self.config["norm_collaborative_embs"]:
                item_collaborative_embs = item_collaborative_embs / \
                    (np.linalg.norm(item_collaborative_embs, axis=1, keepdims=True)+1e-12)
            self.item_dense_features = item_collaborative_embs
        else:
            raise ValueError(f"Invalid modality: {self.config['modality']}")


        if os.path.exists(sem_ids_path):
            with open(sem_ids_path, "r") as f:
                item2sem_ids = json.load(f)
            self.log(
                f"[Tokenizer] Loaded cached semantic IDs from {sem_ids_path}")
            if any(max(item2sem_ids[item]) >= 256 for item in item2sem_ids):
                overflow_items = [item for item in item2sem_ids if max(item2sem_ids[item]) >= 256]
                self.log("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                self.log(f"item2sem_ids contains tokens >= 256,overflow count={len(overflow_items)},fraction={len(overflow_items)/len(item2sem_ids):.4f}")
                self.log("Replacing overflow tokens with random values in [0,255]")
                for item in overflow_items:
                    item2sem_ids[item] = tuple(
                        token if token < 256 else random.randint(0, 255)
                        for token in item2sem_ids[item]
                    )
                self.log(f"Overflow handling complete.")
                self.log("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            return self._sem_ids_to_tokens(item2sem_ids)

        training_item_mask = self._get_items_for_training(dataset)
        if self.config["use_pca"]:
            from sklearn.decomposition import PCA
            n_components = self.config["PCA_n_components"]
            pca_modality = self.config["modality"]
            if pca_modality == "text":
                pca = PCA(n_components=n_components,
                          whiten=True, random_state=2026)
                text_embs = pca.fit_transform(text_embs)
                self.log(
                    f"[Tokenizer] PCA applied, text_embs shape:{text_embs.shape}")
                all_embs = text_embs
            elif pca_modality == "image":
                pca = PCA(n_components=n_components,
                          whiten=True, random_state=2026)
                img_embs = pca.fit_transform(img_embs)
                self.log(
                    f"[Tokenizer] PCA applied, img_embs shape:{img_embs.shape}")
                all_embs = img_embs
            elif pca_modality == "multimodal":
                pca = PCA(n_components=n_components//2,
                          whiten=True, random_state=2026)
                text_embs = pca.fit_transform(text_embs)
                text_embs = text_embs / \
                    (np.linalg.norm(text_embs, axis=1, keepdims=True)+1e-12)
                self.log(
                    f"[Tokenizer] PCA applied, text_embs shape:{text_embs.shape}")
                pca = PCA(n_components=n_components//2,
                          whiten=True, random_state=2026)
                img_embs = pca.fit_transform(img_embs)
                img_embs = img_embs / \
                    (np.linalg.norm(img_embs, axis=1, keepdims=True)+1e-12)
                self.log(
                    f"[Tokenizer] PCA applied, img_embs shape:{img_embs.shape}")
                all_embs = np.concatenate([text_embs, img_embs], axis=1)
            elif pca_modality == "collaborative":
                pca = PCA(n_components=n_components,
                          whiten=True, random_state=2026)
                item_collaborative_embs = pca.fit_transform(item_collaborative_embs)
                item_collaborative_embs = item_collaborative_embs / \
                    (np.linalg.norm(item_collaborative_embs, axis=1, keepdims=True)+1e-12)
                self.log(
                    f"[Tokenizer] PCA applied, item_collaborative_embs shape:{item_collaborative_embs.shape}")
                all_embs = item_collaborative_embs
        else:
            if self.config["modality"] == "text":
                all_embs = text_embs
            elif self.config["modality"] == "image":
                all_embs = img_embs
            elif self.config["modality"] == "collaborative":
                all_embs = item_collaborative_embs
            elif self.config["modality"] == "multimodal":
                all_embs = np.concatenate([text_embs, img_embs], axis=1)
        self.generate_short_semantic_ID(
            all_embs, sem_ids_path, training_item_mask)
        self.log(f"[Tokenizer] Saved semantic IDs to {sem_ids_path}")
        with open(sem_ids_path, "r") as f:
            item2sem_ids = json.load(f)
        if any(max(item2sem_ids[item]) >= 256 for item in item2sem_ids):
                overflow_items = [item for item in item2sem_ids if max(item2sem_ids[item]) >= 256]
                self.log("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                self.log(f"item2sem_ids contains tokens >= 256,overflow count={len(overflow_items)},fraction={len(overflow_items)/len(item2sem_ids):.4f}")
                self.log("Replacing overflow tokens with random values in [0,255]")
                for item in overflow_items:
                    item2sem_ids[item] = tuple(
                        token if token < 256 else random.randint(0, 255)
                        for token in item2sem_ids[item]
                    )
                self.log(f"Overflow handling complete.")
                self.log("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        return self._sem_ids_to_tokens(item2sem_ids)

    def _sem_ids_to_tokens(self, item2sem_ids: dict) -> dict:
        for item in item2sem_ids:
            tokens = list(item2sem_ids[item])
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
