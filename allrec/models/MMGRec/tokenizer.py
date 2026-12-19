"""AllRec adapter for MMGRec Rec-ID assignment and leave-one-out samples."""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Dict

import numpy as np
import torch

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer
from allrec.models.MMGRec.preprocessing import (
    append_popularity_tokens,
    isolated_random_state,
    train_graph_fusion,
    train_rqvae,
)


class MMGRec_Tokenizer(AbstractTokenizer):
    """Build MMGRec Rec-IDs while preserving AllRec's leave-one-out protocol."""

    # RQ-VAE initialization changed: never silently reuse older Rec-IDs.
    CACHE_VERSION = 5

    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        if config.get("tokenizer_datasets_mode") not in {
            "slide_window", "compression", "mmgrec_set"
        }:
            raise ValueError(
                "MMGRec supports tokenizer_datasets_mode='slide_window', "
                "'compression', or 'mmgrec_set'."
            )
        if int(config["max_item_seq_len"]) <= 0:
            raise ValueError("max_item_seq_len must be positive.")
        if config.get("split") not in {"leave_one_out", "last_out_out"}:
            raise ValueError("MMGRec currently supports only leave-one-out splitting.")
        # Both cache-hit and cache-miss paths leave the generator's RNG intact.
        with isolated_random_state(int(config["rand_seed"])):
            self.item_rec_ids, self.user_representations, self.item_representations = (
                self._init_tokenizer(dataset)
            )
        self.rec_id_length = int(self.item_rec_ids.size(1))
        self.max_rec_token = int(self.item_rec_ids.max().item())
        self.pad_token = 0
        self.bos_token = self.max_rec_token + 1
        self.eos_token = self.bos_token + 1
        self.vocab_size = self.eos_token + 1
        self.ignored_label = -100

    @property
    def max_history_sequence_len(self):
        return int(self.config["max_item_seq_len"])

    @property
    def n_digit(self):
        return self.rec_id_length

    @staticmethod
    def _filename_value(value):
        value = str(value).replace(".", "p").replace("+", "")
        return re.sub(r"[^A-Za-z0-9_-]+", "-", value).strip("-")

    @staticmethod
    def _stable_hash(value):
        payload = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    @classmethod
    def _model_filename_component(cls, value):
        raw = str(value)
        basename = cls._filename_value(raw.rsplit("/", 1)[-1])
        # Keep the longest preprocessing filename below common 255-byte
        # filesystem limits even when both extractor names are very long.
        if len(basename) > 24:
            basename = basename[:24]
        return f"{basename}-{cls._stable_hash(raw)[:8]}"

    def _interaction_fingerprint(self):
        """Hash the mapped user sequences without materializing one huge JSON."""
        hasher = hashlib.sha256()
        id2user = self.dataset.id_mapping["id2user"]
        for user_id, raw_user in enumerate(id2user[1:], start=1):
            sequence = self.dataset.all_item_seqs[raw_user]
            mapped_items = [self.item2id[item] for item in sequence]
            payload = json.dumps(
                [user_id, mapped_items], separators=(",", ":")
            ).encode("utf-8")
            hasher.update(len(payload).to_bytes(8, "little"))
            hasher.update(payload)
        return hasher.hexdigest()[:12]

    def _cache_descriptor(self):
        item_mapping_hash = self._stable_hash(self.dataset.id_mapping["id2item"])
        user_mapping_hash = self._stable_hash(self.dataset.id_mapping["id2user"])
        interaction_hash = self._interaction_fingerprint()
        relevant = {
            "version": self.CACHE_VERSION,
            "n_users": self.dataset.n_users,
            "n_items": self.dataset.n_items,
            "id2item_hash": item_mapping_hash,
            "id2user_hash": user_mapping_hash,
            "interaction_hash": interaction_hash,
            "text_feature_extractor": self.config["text_feature_extractor"],
            "image_feature_extractor": self.config["image_feature_extractor"],
            "graph_embedding_dim": self.config["graph_embedding_dim"],
            "graph_pretrain_epochs": self.config["graph_pretrain_epochs"],
            "graph_negative_ratio": self.config["graph_negative_ratio"],
            "graph_bpr_batch_size": self.config["graph_bpr_batch_size"],
            "graph_first_dropout": self.config["graph_first_dropout"],
            "graph_second_dropout": self.config["graph_second_dropout"],
            "graph_lr": self.config["graph_lr"],
            "graph_weight_decay": self.config["graph_weight_decay"],
            "n_semantic_tokens": self.config["n_semantic_tokens"],
            "codebook_size": self.config["codebook_size"],
            "rqvae_hidden_dim": self.config["rqvae_hidden_dim"],
            "rqvae_latent_dim": self.config["rqvae_latent_dim"],
            "rqvae_pretrain_epochs": self.config["rqvae_pretrain_epochs"],
            "rqvae_batch_size": self.config["rqvae_batch_size"],
            "rqvae_lr": self.config["rqvae_lr"],
            "rqvae_weight_decay": self.config["rqvae_weight_decay"],
            "rqvae_commitment_weight": self.config["rqvae_commitment_weight"],
            "rand_seed": self.config["rand_seed"],
            "split": self.config["split"],
        }
        text_model = self._model_filename_component(
            self.config["text_feature_extractor"]
        )
        image_model = self._model_filename_component(
            self.config["image_feature_extractor"]
        )
        value = self._filename_value
        graph_tag = (
            f"g{value(self.config['graph_embedding_dim'])}"
            f"-e{value(self.config['graph_pretrain_epochs'])}"
            f"-n{value(self.config['graph_negative_ratio'])}"
            f"-b{value(self.config['graph_bpr_batch_size'])}"
            f"-lr{value(self.config['graph_lr'])}"
            f"-w{value(self.config['graph_weight_decay'])}"
            f"-d{value(self.config['graph_first_dropout'])}"
            f"-{value(self.config['graph_second_dropout'])}"
        )
        rq_tag = (
            f"rq{value(self.config['n_semantic_tokens'])}x"
            f"{value(self.config['codebook_size'])}"
            f"-h{value(self.config['rqvae_hidden_dim'])}"
            f"-z{value(self.config['rqvae_latent_dim'])}"
            f"-e{value(self.config['rqvae_pretrain_epochs'])}"
            f"-b{value(self.config['rqvae_batch_size'])}"
            f"-lr{value(self.config['rqvae_lr'])}"
            f"-w{value(self.config['rqvae_weight_decay'])}"
            f"-bt{value(self.config['rqvae_commitment_weight'])}"
        )
        descriptor = (
            f"v{self.CACHE_VERSION}__t-{text_model}__i-{image_model}"
            f"__n{self.dataset.n_users}-{self.dataset.n_items}"
            f"-m{item_mapping_hash}-d{interaction_hash}__{graph_tag}__{rq_tag}"
            f"__loo-s{value(self.config['rand_seed'])}"
        )
        return descriptor, relevant

    def _cache_paths(self):
        descriptor, metadata = self._cache_descriptor()
        cache_dir = os.path.join(self.dataset.cache_dir, "processed", "MMGRec")
        return (
            cache_dir,
            os.path.join(cache_dir, f"{descriptor}__rec_ids.json"),
            os.path.join(cache_dir, f"{descriptor}__graph_representations.pt"),
            os.path.join(cache_dir, f"{descriptor}__metadata.json"),
            metadata,
        )

    def _load_cached_assignment(
        self,
        rec_id_path,
        representation_path,
        metadata_path,
        expected_metadata,
    ):
        required_paths = (rec_id_path, representation_path, metadata_path)
        if not all(os.path.exists(path) for path in required_paths):
            return None
        try:
            with open(metadata_path, "r", encoding="utf-8") as file:
                cached_metadata = json.load(file)
            mismatched = {
                key: (cached_metadata.get(key), expected)
                for key, expected in expected_metadata.items()
                if cached_metadata.get(key) != expected
            }
            if mismatched:
                self.log(
                    f"[MMGRec] Cache metadata mismatch: {mismatched}; rebuilding.",
                    level="warning",
                )
                return None
            with open(rec_id_path, "r", encoding="utf-8") as file:
                serialized = json.load(file)
        except (OSError, ValueError, TypeError) as error:
            self.log(
                f"[MMGRec] Failed to read preprocessing cache ({error}); rebuilding.",
                level="warning",
            )
            return None
        expected_items = [str(i) for i in range(1, self.dataset.n_items)]
        if not isinstance(serialized, dict) or list(serialized.keys()) != expected_items:
            self.log(
                "[MMGRec] Cached Rec-IDs do not match the current item mapping; rebuilding.",
                level="warning",
            )
            return None
        expected_length = int(self.config["n_semantic_tokens"]) + 1
        rec_ids = torch.zeros(
            (self.dataset.n_items, expected_length), dtype=torch.long
        )
        try:
            for item_id, tokens in serialized.items():
                if not isinstance(tokens, list) or len(tokens) != expected_length:
                    raise ValueError(f"invalid Rec-ID for item {item_id}")
                rec_ids[int(item_id)] = torch.tensor(tokens, dtype=torch.long)
        except (TypeError, ValueError, RuntimeError) as error:
            self.log(
                f"[MMGRec] Cached Rec-ID data are malformed ({error}); rebuilding.",
                level="warning",
            )
            return None
        semantic_tokens = rec_ids[1:, :-1]
        popularity_tokens = rec_ids[1:, -1]
        if (
            torch.any(rec_ids[1:] <= 0)
            or torch.any(semantic_tokens > int(self.config["codebook_size"]))
            or torch.any(popularity_tokens >= self.dataset.n_items)
        ):
            self.log(
                "[MMGRec] Cached Rec-ID shape/token range is invalid; rebuilding.",
                level="warning",
            )
            return None
        if torch.unique(rec_ids[1:], dim=0).size(0) != self.dataset.n_items - 1:
            self.log(
                "[MMGRec] Cached Rec-IDs are not unique; rebuilding.",
                level="warning",
            )
            return None
        try:
            try:
                representations = torch.load(
                    representation_path, map_location="cpu", weights_only=True
                )
            except TypeError:
                representations = torch.load(
                    representation_path, map_location="cpu"
                )
            user_repr = representations["user_representations"]
            item_repr = representations["item_representations"]
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            self.log(
                f"[MMGRec] Failed to load graph representation cache ({error}); rebuilding.",
                level="warning",
            )
            return None
        embedding_dim = int(self.config["graph_embedding_dim"])
        if (
            not torch.is_tensor(user_repr)
            or not torch.is_tensor(item_repr)
            or user_repr.shape != (self.dataset.n_users, embedding_dim)
            or item_repr.shape != (self.dataset.n_items, embedding_dim)
            or not torch.isfinite(user_repr).all()
            or not torch.isfinite(item_repr).all()
        ):
            self.log(
                "[MMGRec] Cached graph representations have stale dimensions; rebuilding.",
                level="warning",
            )
            return None
        self.log(f"[MMGRec] Loaded Rec-ID assignment from {rec_id_path}")
        return rec_ids, user_repr.float(), item_repr.float()

    def _init_tokenizer(self, dataset: AbstractDataset):
        cache_dir, rec_id_path, representation_path, metadata_path, metadata = (
            self._cache_paths()
        )
        cached = self._load_cached_assignment(
            rec_id_path, representation_path, metadata_path, metadata
        )
        if cached is not None:
            return cached

        feature_dir = os.path.join(dataset.cache_dir, "processed")
        self.log("[MMGRec] Loading/extracting text and image features.")
        # The released implementation concatenates the extractor outputs
        # directly before the learned projection; it does not normalize each
        # modality independently.
        # Feature extraction can itself be warm or cold. Isolate each modality
        # so model construction / missing-image vectors cannot shift graph RNG.
        with isolated_random_state(int(self.config["rand_seed"])):
            text_features = np.asarray(
                self._encode_text_embs(dataset, feature_dir), dtype=np.float32
            )
        with isolated_random_state(int(self.config["rand_seed"])):
            image_features = np.asarray(
                self._encode_img_embs(dataset, feature_dir), dtype=np.float32
            )
        expected = dataset.n_items - 1
        if text_features.shape[0] != expected or image_features.shape[0] != expected:
            raise ValueError(
                "MMGRec feature/item mismatch: expected "
                f"{expected} rows, got text={text_features.shape[0]}, "
                f"image={image_features.shape[0]}."
            )
        multimodal = np.concatenate([text_features, image_features], axis=1)
        # GraphFusion follows AllRec's 1-based IDs, so row zero is explicit padding.
        multimodal = np.concatenate(
            [np.zeros((1, multimodal.shape[1]), dtype=np.float32), multimodal],
            axis=0,
        )

        device = torch.device(self.config["device"])
        user_repr, item_repr, popularity = train_graph_fusion(
            multimodal, dataset, self.config, device, self.log
        )
        semantic_codes = train_rqvae(item_repr, self.config, device, self.log)
        rec_ids_without_padding, max_collision = append_popularity_tokens(
            semantic_codes, popularity
        )
        rec_ids = torch.zeros(
            (dataset.n_items, rec_ids_without_padding.shape[1]), dtype=torch.long
        )
        rec_ids[1:] = torch.from_numpy(rec_ids_without_padding)
        unique_count = torch.unique(rec_ids[1:], dim=0).size(0)
        if unique_count != dataset.n_items - 1:
            raise RuntimeError(
                "MMGRec popularity tokens failed to make every Rec-ID unique: "
                f"{unique_count}/{dataset.n_items - 1}."
            )

        os.makedirs(cache_dir, exist_ok=True)
        serialized: Dict[str, list] = {
            str(item_id): rec_ids[item_id].tolist()
            for item_id in range(1, dataset.n_items)
        }
        with open(rec_id_path, "w", encoding="utf-8") as file:
            json.dump(serialized, file, ensure_ascii=False)
        torch.save(
            {
                "user_representations": user_repr.cpu(),
                "item_representations": item_repr.cpu(),
            },
            representation_path,
        )
        metadata.update(
            {
                "modalities": ["text", "image"],
                "rec_id_length": int(rec_ids.size(1)),
                "max_collision_group_size": int(max_collision),
                "graph_edges": "chronological_sequence_without_last_two",
                "popularity": "chronological_sequence_without_last_two",
            }
        )
        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2)
        self.log(
            f"[MMGRec] Saved {dataset.n_items - 1} unique Rec-IDs to "
            f"{rec_id_path}; largest collision group={max_collision}."
        )
        return rec_ids, user_repr.float(), item_repr.float()

    def _sample_history(self, item_ids, user_id: int, target_index: int, split: str):
        """Apply MMGRec's fixed-size random set sampling deterministically."""
        max_length = self.max_history_sequence_len
        if len(item_ids) <= max_length:
            return list(item_ids)
        seed_payload = {
            "seed": int(self.config["rand_seed"]),
            "split": split,
            "user": int(user_id),
            "target_index": int(target_index),
            "items": item_ids,
        }
        seed = int(self._stable_hash(seed_payload), 16) % (2**32)
        rng = np.random.default_rng(seed)
        selected = np.sort(rng.choice(len(item_ids), max_length, replace=False))
        return [item_ids[int(index)] for index in selected]

    def _format_example(self, history, target_item: int, user_id: int):
        if not history:
            raise ValueError("MMGRec cannot predict an item from an empty history set.")
        padding = self.max_history_sequence_len - len(history)
        return (
            history + [self.pad_token] * padding,
            [1] * len(history) + [0] * padding,
            [target_item],
            len(history),
            user_id,
        )

    def _tokenize_with_user(self, example: dict, split: str):
        """Use AllRec's sample construction and retain relation-aware user IDs.

        The default mmgrec_set mode uses target-excluded unordered sets.
        Explicit slide_window and compression modes delegate to AbstractTokenizer;
        the generator expands compression's multi-target records into causal
        prefixes before its non-causal encoder sees them.
        """
        mode = self.config["tokenizer_datasets_mode"]
        if mode != "mmgrec_set":
            tokenize = (
                super().compression_tokenize_function
                if mode == "compression"
                else super().slide_window_tokenize_function
            )
            result = tokenize(example, split)
            result["user_ids"] = [self.user2id[example["user"][0]]] * len(
                result["input_ids"]
            )
            return result

        raw_items = example["item_seq"][0]
        user_id = self.user2id[example["user"][0]]
        item_ids = [self.item2id[item] for item in raw_items]
        rows = []
        if split == "train":
            for target_index, target_item in enumerate(item_ids):
                history = item_ids[:target_index] + item_ids[target_index + 1 :]
                history = self._sample_history(
                    history, user_id, target_index, split
                )
                rows.append(
                    self._format_example(history, target_item, user_id)
                )
        else:
            history = self._sample_history(
                item_ids[:-1], user_id, len(item_ids) - 1, split
            )
            rows.append(self._format_example(history, item_ids[-1], user_id))

        input_ids, attention_mask, labels, seq_lens, user_ids = zip(*rows)
        return {
            "input_ids": list(input_ids),
            "attention_mask": list(attention_mask),
            "labels": list(labels),
            "seq_lens": list(seq_lens),
            "user_ids": list(user_ids),
        }

    def tokenize_datasets(self, datasets: dict) -> dict:
        """Keep user-aware samples separate by the selected public data mode."""
        from datasets import load_from_disk

        tokenized = {}
        mapping_hash = self._stable_hash(self.dataset.id_mapping["id2item"])
        interaction_hash = self._interaction_fingerprint()
        cache_dir = os.path.join(
            self.dataset.cache_dir, "processed", "MMGRec"
        )
        os.makedirs(cache_dir, exist_ok=True)
        for split, split_dataset in datasets.items():
            cache_name = (
                f"tokenized_v{self.CACHE_VERSION}_{self.config['tokenizer_datasets_mode']}"
                f"_len{self.max_history_sequence_len}"
                f"_seed{self.config['rand_seed']}"
                f"_map{mapping_hash}_data{interaction_hash}_{split}"
            )
            save_path = os.path.join(cache_dir, cache_name)
            if os.path.exists(save_path):
                tokenized[split] = load_from_disk(save_path)
                self.log(f"[MMGRec] Loaded tokenized {split} split from {save_path}")
            else:
                tokenized[split] = split_dataset.map(
                    lambda batch: self._tokenize_with_user(batch, split),
                    batched=True,
                    batch_size=1,
                    remove_columns=split_dataset.column_names,
                    num_proc=None,
                    desc=f"Tokenizing MMGRec {split} set",
                )
                tokenized[split].save_to_disk(save_path)
                self.log(f"[MMGRec] Saved tokenized {split} split to {save_path}")
            required = {"input_ids", "attention_mask", "labels", "seq_lens", "user_ids"}
            missing = required.difference(tokenized[split].column_names)
            if missing:
                raise ValueError(
                    f"Stale MMGRec token cache at {save_path}; missing {sorted(missing)}."
                )
            tokenized[split].set_format(type="torch")
        return tokenized
