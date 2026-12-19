import json
import os
import random
from logging import getLogger

import numpy as np
import torch

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer
from allrec.models.SEATER.tree import (
    build_hierarchical_clustering_tree,
    save_readable_tree_cache,
)


class SEATER_Tokenizer(AbstractTokenizer):
    """SEATER tokenizer for AllRec slide_window data flow."""

    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        self.config = config
        self.dataset = dataset
        self.logger = getLogger()

        if self.config.get("tokenizer_datasets_mode") != "slide_window":
            raise ValueError("SEATER only supports tokenizer_datasets_mode='slide_window'.")

        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]
        self.ignored_label = -100

        (
            self.item_id_to_tree_index_id,
            self.prefix_allowed_token,
        ) = self._init_tokenizer(dataset)
        self.tree_nodes_num = int(self.prefix_allowed_token.shape[0])
        self.item_num = int(dataset.n_items)
        self.max_tree_len = int(self.item_id_to_tree_index_id.shape[1])
        self.tree_branch_num = int(self.config["tree_branch_num"])
        self.requested_rk_num_neg = int(self.config["rk_num_neg"])
        self.rk_num_neg = min(self.requested_rk_num_neg, max(0, self.max_tree_len - 2))
        if self.rk_num_neg < self.requested_rk_num_neg:
            self.log(
                "[SEATER] Adjust effective rk_num_neg from "
                f"{self.requested_rk_num_neg} to {self.rk_num_neg} because "
                f"max_tree_len={self.max_tree_len}. Prefix-aware ranking negatives "
                "can only be sampled from target_tree_ids[:-2]."
            )

        self.start_token = self.item_num
        self.end_token = self.item_num + 1
        self.pad_token = self.item_num + 2

        self._construct_prefix_aware_item_index_groups()
        self.collate_fn = {
            "train": self._collate_train,
            "val": self._collate_eval,
            "test": self._collate_eval,
        }

    @property
    def max_history_sequence_len(self):
        return int(self.config["max_item_seq_len"])

    @property
    def vocab_size(self) -> int:
        return self.tree_nodes_num

    def _seater_cache_dir(self, dataset: AbstractDataset) -> str:
        cache_name = (
            f"branch{self.config['tree_branch_num']}_"
            f"{self.config['tokenizer_datasets_mode']}_len{self.max_history_sequence_len}"
        )
        cache_dir = os.path.join(dataset.cache_dir, "processed", "SEATER", cache_name)
        os.makedirs(cache_dir, exist_ok=True)
        return cache_dir

    def _load_collaborative_embs(self, emb_dir: str) -> np.ndarray:
        emb_path = os.path.join(emb_dir, "item_collaborative_embs.json")
        if not os.path.exists(emb_path):
            raise FileNotFoundError(
                "SEATER requires collaborative item embeddings at "
                f"{emb_path}. Please run SASRec_plus first with "
                "save_item_collaborative_embs=True for this dataset/category, "
                "then rerun SEATER."
            )
        with open(emb_path, "r") as f:
            embs = np.array(json.load(f), dtype=np.float32)
        if embs.shape[0] != self.dataset.n_items:
            raise ValueError(
                "SEATER collaborative embedding row count mismatch: "
                f"got {embs.shape[0]}, expected dataset.n_items={self.dataset.n_items}. "
                "Regenerate item_collaborative_embs.json with the current dataset cache."
            )
        return np.nan_to_num(embs, nan=0.0, posinf=0.0, neginf=0.0)

    def _init_tokenizer(self, dataset: AbstractDataset):
        cache_dir = self._seater_cache_dir(dataset)
        mapping_path = os.path.join(cache_dir, "itemID_2_tree_indexID.npy")
        prefix_path = os.path.join(cache_dir, "tree_node_allowed_next_tokens.npy")
        meta_path = os.path.join(cache_dir, "tree_meta.json")
        emb_npy_path = os.path.join(cache_dir, "item_collaborative_embs.npy")

        expected_meta = {
            "cache_version": int(self.config.get("seater_cache_version", 1)),
            "n_items": int(dataset.n_items),
            "tree_branch_num": int(self.config["tree_branch_num"]),
            "tree_is_balanced": bool(self.config.get("tree_is_balanced", True)),
        }

        if os.path.exists(mapping_path) and os.path.exists(prefix_path) and os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                found_meta = json.load(f)
            for key, value in expected_meta.items():
                if found_meta.get(key) != value:
                    raise ValueError(
                        f"Found incompatible SEATER tree cache at {cache_dir}: "
                        f"meta[{key}]={found_meta.get(key)!r}, expected {value!r}. "
                        "Delete/regenerate this SEATER cache."
                    )
            self.log(f"[SEATER] Loaded cached tree identifiers from {cache_dir}")
            mapping = np.load(mapping_path)
            prefix = np.load(prefix_path)
            save_readable_tree_cache(
                output_file_path=cache_dir,
                item_id_to_tree_index_id=mapping,
                tree_node_allowed_next_tokens=prefix,
                max_json_elements=self.config.get("seater_readable_cache_max_elements", 1_000_000),
            )
            return mapping, prefix

        emb_dir = os.path.join(dataset.cache_dir, "processed")
        embs = self._load_collaborative_embs(emb_dir)
        np.save(emb_npy_path, embs)
        self.log(
            f"[SEATER] Building tree identifiers with branch={self.config['tree_branch_num']} "
            f"from collaborative embeddings {embs.shape}."
        )
        build_hierarchical_clustering_tree(
            item_emb_path=emb_npy_path,
            output_file_path=cache_dir,
            vocab_size=int(self.config["tree_branch_num"]),
            is_balanced=bool(self.config.get("tree_is_balanced", True)),
            readable_json_max_elements=self.config.get(
                "seater_readable_cache_max_elements", 1_000_000
            ),
        )
        with open(meta_path, "w") as f:
            json.dump(expected_meta, f, indent=4, ensure_ascii=False)
        self.log(f"[SEATER] Saved tree identifiers to {cache_dir}")
        return np.load(mapping_path), np.load(prefix_path)

    def _construct_prefix_aware_item_index_groups(self):
        self.item_index_groups = [[] for _ in range(self.tree_nodes_num)]
        for item_index in self.item_id_to_tree_index_id[1:, :]:
            for node in item_index[:-1]:
                self.item_index_groups[int(node)].append(item_index)
        self.item_index_groups = [np.array(group, dtype=np.int64) for group in self.item_index_groups]

    def _neg_sample(self, target_tree_ids: np.ndarray) -> np.ndarray:
        if self.rk_num_neg == 0:
            return np.empty((0, len(target_tree_ids)), dtype=np.int64)

        sample_nodes = target_tree_ids[:-2]
        sample_nodes = sample_nodes[-self.rk_num_neg :]
        if len(sample_nodes) != self.rk_num_neg:
            raise ValueError(
                "SEATER ranking negatives require max_tree_len >= rk_num_neg + 2. "
                f"Got max_tree_len={self.max_tree_len}, effective rk_num_neg={self.rk_num_neg}."
            )

        neg_item_index_ls = []
        for node in sample_nodes:
            candidates = self.item_index_groups[int(node)]
            if len(candidates) <= 1:
                raise ValueError(
                    f"SEATER cannot sample a ranking negative for tree node {int(node)} "
                    "because it contains fewer than two items."
                )
            neg_item = random.choice(candidates)
            while np.all(neg_item == target_tree_ids):
                neg_item = random.choice(candidates)
            neg_item_index_ls.append(neg_item)
        return np.array(neg_item_index_ls, dtype=np.int64)

    def tokenize_datasets(self, datasets: dict) -> dict:
        from datasets import load_from_disk

        tokenized_datasets = {}
        cache_dir = os.path.join(self._seater_cache_dir(self.dataset), "tokenized_datasets")
        os.makedirs(cache_dir, exist_ok=True)
        for split, raw_dataset in datasets.items():
            save_path = os.path.join(cache_dir, split)
            if os.path.exists(save_path):
                tokenized_datasets[split] = load_from_disk(save_path)
                self.log(f"[SEATER] Loaded cached tokenized {split} dataset from {save_path}")
                continue
            tokenized_datasets[split] = raw_dataset.map(
                lambda t: self._slide_window_tokenize_function(t, split),
                batched=True,
                batch_size=1,
                remove_columns=raw_dataset.column_names,
                num_proc=None,
                desc=f"Tokenizing {split} set for SEATER",
            )
            tokenized_datasets[split].save_to_disk(save_path)
            self.log(f"[SEATER] Saved tokenized {split} dataset to {save_path}")

        for split in tokenized_datasets:
            tokenized_datasets[split].set_format(type="torch")
        return tokenized_datasets

    def _tokenize_later_items(self, item_seq: list, pad_labels: bool = True) -> tuple:
        input_ids = [self.item2id[item] for item in item_seq[:-1]]
        seq_lens = len(input_ids)
        attention_mask = [1] * seq_lens
        if seq_lens == 0:
            raise ValueError(f"SEATER received an empty history window: {item_seq}")

        labels = [self.ignored_label] * seq_lens
        labels[-1] = self.item2id[item_seq[-1]]

        pad_lens = self.max_history_sequence_len - seq_lens
        input_ids.extend([0] * pad_lens)
        attention_mask.extend([0] * pad_lens)
        if pad_labels:
            labels.extend([self.ignored_label] * pad_lens)
        return input_ids, attention_mask, labels, seq_lens

    def _slide_window_tokenize_function(self, example: dict, split: str) -> dict:
        max_item_seq_len = self.max_history_sequence_len
        item_seq = example["item_seq"][0]

        if split == "train":
            all_input_ids = []
            all_attention_mask = []
            all_labels = []
            all_seq_lens = []
            all_target_tree_ids = []
            for i in range(1, len(item_seq)):
                start_idx = max(0, i - max_item_seq_len)
                cur_seq = item_seq[start_idx : i + 1]
                input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(cur_seq)
                target_item_id = self.item2id[cur_seq[-1]]
                all_input_ids.append(input_ids)
                all_attention_mask.append(attention_mask)
                all_labels.append(labels)
                all_seq_lens.append(seq_lens)
                all_target_tree_ids.append(self.item_id_to_tree_index_id[target_item_id].tolist())
            return {
                "input_ids": all_input_ids,
                "attention_mask": all_attention_mask,
                "labels": all_labels,
                "seq_lens": all_seq_lens,
                "target_tree_ids": all_target_tree_ids,
            }

        tail_seq = item_seq[-(max_item_seq_len + 1) :]
        input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(
            tail_seq, pad_labels=False
        )
        return {
            "input_ids": [input_ids],
            "attention_mask": [attention_mask],
            "labels": [labels[-1:]],
            "seq_lens": [seq_lens],
        }

    @staticmethod
    def _stack(features, key):
        return torch.stack([f[key] for f in features], dim=0).long()

    def _collate_train(self, features):
        target_tree_ids = self._stack(features, "target_tree_ids")
        batch = {
            "input_ids": self._stack(features, "input_ids"),
            "attention_mask": self._stack(features, "attention_mask"),
            "labels": self._stack(features, "labels"),
            "seq_lens": self._stack(features, "seq_lens").view(-1),
            "target_tree_ids": target_tree_ids,
        }
        if self.rk_num_neg > 0:
            neg_tree_ids = [
                torch.tensor(self._neg_sample(target.cpu().numpy()), dtype=torch.long)
                for target in target_tree_ids
            ]
            batch["negative_tree_ids"] = torch.stack(neg_tree_ids, dim=0)
        else:
            batch["negative_tree_ids"] = torch.empty(
                (target_tree_ids.size(0), 0, target_tree_ids.size(1)), dtype=torch.long
            )
        return batch

    def _collate_eval(self, features):
        return {
            "input_ids": self._stack(features, "input_ids"),
            "attention_mask": self._stack(features, "attention_mask"),
            "labels": self._stack(features, "labels"),
            "seq_lens": self._stack(features, "seq_lens").view(-1),
        }
