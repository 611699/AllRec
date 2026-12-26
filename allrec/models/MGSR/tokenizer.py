"""MGSR preprocessing and sequential sample construction for AllRec."""

from __future__ import annotations

import json
import os
import re

import torch

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer
from allrec.models.MGSR.multimodal_tokenizer import MultimodalSemanticIDTokenizer


class MGSR_Tokenizer(AbstractTokenizer):
    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        if config.get("split") not in {"leave_one_out", "last_out"}:
            raise ValueError("MGSR currently supports only chronological leave-one-out.")
        if config.get("tokenizer_datasets_mode") != "slide_window":
            raise ValueError(
                "MGSR requires tokenizer_datasets_mode='slide_window' so every "
                "training row has exactly one next-item target."
            )
        if config.get("semantic_id_assignment") != "unique_codebook_v1":
            raise ValueError(
                "MGSR requires semantic_id_assignment='unique_codebook_v1' to "
                "prevent indistinguishable items caused by SID collisions."
            )
        if not hasattr(dataset, "all_timestamp_seqs"):
            raise NotImplementedError(
                "MGSR currently requires its model-local AmazonReviews2014 "
                "dataset adapter because the sequence model uses interaction timestamps."
            )
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.ignored_label = -100
        self.item_category_ids, self.category_count = self._build_item_categories()
        self.catalog_semantic_ids = self._load_or_train_semantic_ids()

    @property
    def max_history_sequence_len(self):
        return int(self.config["max_item_seq_len"])

    @property
    def padding_token(self):
        return 0

    @property
    def cache_dir(self):
        return os.path.join(self.dataset.processed_dir, "MGSR")

    @staticmethod
    def _filename_value(value):
        value = str(value).rsplit("/", 1)[-1].replace(".", "p").replace("+", "")
        return re.sub(r"[^A-Za-z0-9_-]+", "-", value).strip("-")

    def _semantic_id_filename(self):
        value = self._filename_value
        return (
            f"semantic_ids_text-{value(self.config['text_feature_extractor'])}"
            f"_image-{value(self.config['image_feature_extractor'])}"
            f"_coarse{value(self.config['coarse_vocab_size'])}"
            f"_fine{value(self.config['fine_vocab_size'])}"
            f"_dim{value(self.config['multimodal_embedding_dim'])}"
            f"_cat{value(self.config['category_feature_dim'])}"
            f"_heads{value(self.config['tokenizer_attention_heads'])}"
            f"_drop{value(self.config['tokenizer_dropout'])}"
            f"_align{value(self.config['alignment_temperature'])}"
            f"_commit{value(self.config['vq_commitment_cost'])}"
            f"_decay{value(self.config['vq_decay'])}"
            f"_epochs{value(self.config['semantic_tokenizer_epochs'])}"
            f"_batch{value(self.config['semantic_tokenizer_batch_size'])}"
            f"_lr{value(self.config['semantic_tokenizer_lr'])}"
            f"_wd{value(self.config['semantic_tokenizer_weight_decay'])}"
            f"_assign-{value(self.config['semantic_id_assignment'])}"
            f"_seed{value(self.config['rand_seed'])}.json"
        )

    @staticmethod
    def _category_name(meta):
        if not isinstance(meta, dict):
            return "[UNKNOWN]"
        categories = meta.get("categories")
        if isinstance(categories, list) and categories:
            first = categories[0]
            if isinstance(first, list) and first:
                return " > ".join(str(value) for value in first)
            return str(first)
        return "[UNKNOWN]"

    def _build_item_categories(self):
        item_names = ["[PAD]"]
        all_meta = getattr(self.dataset, "item2allmeta", None) or {}
        for item_id in range(1, self.dataset.n_items):
            raw_item = self.dataset.id_mapping["id2item"][item_id]
            item_names.append(self._category_name(all_meta.get(raw_item)))
        names = sorted(set(item_names[1:]) - {"[UNKNOWN]"})
        category2id = {"[UNKNOWN]": 0}
        category2id.update({name: index + 1 for index, name in enumerate(names)})
        category_ids = torch.tensor(
            [0] + [category2id.get(name, 0) for name in item_names[1:]],
            dtype=torch.long,
        )
        return category_ids, len(category2id)

    def _cache_settings(self):
        keys = (
            "text_feature_extractor",
            "image_feature_extractor",
            "multimodal_embedding_dim",
            "category_feature_dim",
            "coarse_vocab_size",
            "fine_vocab_size",
            "tokenizer_attention_heads",
            "tokenizer_dropout",
            "alignment_temperature",
            "vq_commitment_cost",
            "vq_decay",
            "semantic_tokenizer_epochs",
            "semantic_tokenizer_batch_size",
            "semantic_tokenizer_lr",
            "semantic_tokenizer_weight_decay",
            "semantic_id_assignment",
            "rand_seed",
        )
        return {key: self.config[key] for key in keys}

    def _load_semantic_ids(self, path):
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as file:
                payload = json.load(file)
        except (OSError, ValueError, TypeError) as error:
            self.log(f"[MGSR] Failed to read semantic-ID cache ({error}); rebuilding.", level="warning")
            return None
        if payload.get("settings") != self._cache_settings():
            self.log("[MGSR] Semantic-ID cache settings mismatch; rebuilding.", level="warning")
            return None
        current_categories = {
            self.dataset.id_mapping["id2item"][item_id]: int(
                self.item_category_ids[item_id]
            )
            for item_id in range(1, self.dataset.n_items)
        }
        if payload.get("item_categories") != current_categories:
            self.log("[MGSR] Semantic-ID category mapping mismatch; rebuilding.", level="warning")
            return None
        items = payload.get("items", {})
        expected = self.dataset.id_mapping["id2item"][1:]
        if set(items) != set(expected):
            self.log("[MGSR] Semantic-ID cache item mapping mismatch; rebuilding.", level="warning")
            return None
        semantic_ids = torch.zeros((self.dataset.n_items, 2), dtype=torch.long)
        for item_id, raw_item in enumerate(expected, start=1):
            tokens = items[raw_item]
            if not isinstance(tokens, list) or len(tokens) != 2:
                return None
            semantic_ids[item_id] = torch.tensor(tokens, dtype=torch.long)
        if (
            semantic_ids[1:, 0].min() < 0
            or semantic_ids[1:, 0].max() >= int(self.config["coarse_vocab_size"])
            or semantic_ids[1:, 1].min() < 0
            or semantic_ids[1:, 1].max() >= int(self.config["fine_vocab_size"])
        ):
            self.log("[MGSR] Semantic-ID cache contains out-of-range tokens; rebuilding.", level="warning")
            return None
        real_ids = semantic_ids[1:]
        if real_ids.unique(dim=0).size(0) != real_ids.size(0):
            self.log(
                "[MGSR] Semantic-ID cache contains item collisions; rebuilding.",
                level="warning",
            )
            return None
        self.log(f"[MGSR] Loaded semantic IDs from {path}")
        return semantic_ids

    def _load_or_train_semantic_ids(self):
        os.makedirs(self.cache_dir, exist_ok=True)
        cache_path = os.path.join(self.cache_dir, self._semantic_id_filename())
        cached = self._load_semantic_ids(cache_path)
        if cached is not None:
            return cached

        self.log("[MGSR] Loading/extracting shared text and image features.")
        feature_mapping_path = os.path.join(
            self.cache_dir,
            f"feature_item_mapping_text-{self._filename_value(self.config['text_feature_extractor'])}"
            f"_image-{self._filename_value(self.config['image_feature_extractor'])}.json",
        )
        current_mapping = self.dataset.id_mapping["id2item"]
        if os.path.exists(feature_mapping_path):
            with open(feature_mapping_path, "r", encoding="utf-8") as file:
                feature_mapping = json.load(file)
            if feature_mapping != current_mapping:
                raise ValueError(
                    f"MGSR feature cache mapping mismatch at {feature_mapping_path}. "
                    "Move the old dedicated feature files aside and rerun."
                )
        else:
            with open(feature_mapping_path, "w", encoding="utf-8") as file:
                json.dump(current_mapping, file, ensure_ascii=False)
        text = self._encode_text_embs(self.dataset, self.dataset.processed_dir)
        image = self._encode_img_embs(self.dataset, self.dataset.processed_dir)
        expected_rows = self.dataset.n_items - 1
        if text.shape[0] != expected_rows or image.shape[0] != expected_rows:
            raise ValueError(
                "MGSR feature/item mismatch: expected "
                f"{expected_rows}, got text={text.shape[0]}, image={image.shape[0]}."
            )
        text = torch.as_tensor(text, dtype=torch.float32)
        image = torch.as_tensor(image, dtype=torch.float32)
        categories = self.item_category_ids[1:]
        device = torch.device(self.config["device"])
        model = MultimodalSemanticIDTokenizer(
            self.config,
            text_dim=text.size(1),
            vision_dim=image.size(1),
            n_categories=self.category_count,
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(self.config["semantic_tokenizer_lr"]),
            weight_decay=float(self.config["semantic_tokenizer_weight_decay"]),
        )
        epochs = int(self.config["semantic_tokenizer_epochs"])
        batch_size = int(self.config["semantic_tokenizer_batch_size"])
        generator = torch.Generator().manual_seed(int(self.config["rand_seed"]))
        for epoch in range(epochs):
            model.train()
            permutation = torch.randperm(expected_rows, generator=generator)
            total_loss = 0.0
            total_alignment = 0.0
            total_quantization = 0.0
            n_batches = 0
            for start in range(0, expected_rows, batch_size):
                index = permutation[start : start + batch_size]
                output = model(
                    text[index].to(device),
                    image[index].to(device),
                    categories[index].to(device),
                )
                optimizer.zero_grad()
                output["loss"].backward()
                optimizer.step()
                total_loss += float(output["loss"].detach())
                total_alignment += float(output["alignment_loss"].detach())
                total_quantization += float(output["quantization_loss"].detach())
                n_batches += 1
            if epoch == 0 or (epoch + 1) % max(1, epochs // 10) == 0:
                self.log(
                    f"[MGSR][Tokenizer] epoch {epoch + 1}/{epochs}, "
                    f"loss={total_loss / max(1, n_batches):.6f}, "
                    f"alignment={total_alignment / max(1, n_batches):.6f}, "
                    f"quantization={total_quantization / max(1, n_batches):.6f}"
                )

        model.eval()
        all_coarse_features = []
        all_fine_features = []
        with torch.no_grad():
            for start in range(0, expected_rows, batch_size):
                output = model(
                    text[start : start + batch_size].to(device),
                    image[start : start + batch_size].to(device),
                    categories[start : start + batch_size].to(device),
                )
                all_coarse_features.append(output["coarse_features"].cpu())
                all_fine_features.append(output["fine_features"].cpu())
        assigned_ids = model.quantizer.assign_unique_codes(
            torch.cat(all_coarse_features, dim=0),
            torch.cat(all_fine_features, dim=0),
        )
        semantic_ids = torch.zeros((self.dataset.n_items, 2), dtype=torch.long)
        semantic_ids[1:] = assigned_ids
        coarse_counts = torch.bincount(
            assigned_ids[:, 0], minlength=int(self.config["coarse_vocab_size"])
        )
        self.log(
            "[MGSR] Collision-free semantic IDs assigned: "
            f"items={assigned_ids.size(0)}, "
            f"coarse_codes_used={(coarse_counts > 0).sum().item()}, "
            f"largest_coarse_bucket={coarse_counts.max().item()}."
        )
        payload = {
            "settings": self._cache_settings(),
            "modalities": ["text", "image"],
            "item_categories": {
                self.dataset.id_mapping["id2item"][item_id]: int(
                    self.item_category_ids[item_id]
                )
                for item_id in range(1, self.dataset.n_items)
            },
            "items": {
                self.dataset.id_mapping["id2item"][item_id]: semantic_ids[item_id].tolist()
                for item_id in range(1, self.dataset.n_items)
            },
        }
        with open(cache_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False)
        self.log(
            f"[MGSR] Saved {self.dataset.n_items - 1} two-level semantic IDs to {cache_path}"
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return semantic_ids

    def _format_example(self, history, history_timestamps, target):
        if not history:
            raise ValueError("MGSR cannot predict from an empty history.")
        history = history[-self.max_history_sequence_len :]
        history_timestamps = history_timestamps[-self.max_history_sequence_len :]
        padding = self.max_history_sequence_len - len(history)
        return (
            history + [0] * padding,
            [1] * len(history) + [0] * padding,
            [target],
            len(history),
            history_timestamps + [0] * padding,
        )

    def _tokenize_sequence(self, example, split):
        raw_items = example["item_seq"][0]
        timestamps = [int(value) for value in example["timestamp_seq"][0]]
        item_ids = [self.item2id[item] for item in raw_items]
        rows = []
        if split == "train":
            for target_index in range(1, len(item_ids)):
                start = max(0, target_index - self.max_history_sequence_len)
                rows.append(
                    self._format_example(
                        item_ids[start:target_index],
                        timestamps[start:target_index],
                        item_ids[target_index],
                    )
                )
        else:
            rows.append(
                self._format_example(item_ids[:-1], timestamps[:-1], item_ids[-1])
            )
        input_ids, attention_mask, labels, seq_lens, time_values = zip(*rows)
        return {
            "input_ids": list(input_ids),
            "attention_mask": list(attention_mask),
            "labels": list(labels),
            "seq_lens": list(seq_lens),
            "timestamps": list(time_values),
        }

    def tokenize_datasets(self, datasets):
        from datasets import load_from_disk

        tokenized = {}
        os.makedirs(self.cache_dir, exist_ok=True)
        cache_prefix = (
            f"tokenized_slide_window_len{self.max_history_sequence_len}"
            f"_items{self.dataset.n_items - 1}"
        )
        mapping_path = os.path.join(self.cache_dir, f"{cache_prefix}_mapping.json")
        current_mapping = self.dataset.id_mapping["id2item"]
        if os.path.exists(mapping_path):
            with open(mapping_path, "r", encoding="utf-8") as file:
                cached_mapping = json.load(file)
            if cached_mapping != current_mapping:
                raise ValueError(
                    f"MGSR token cache mapping mismatch at {mapping_path}. "
                    "The readable cache name cannot safely identify this changed "
                    "mapping; move the old MGSR tokenized cache aside and rerun."
                )
        else:
            with open(mapping_path, "w", encoding="utf-8") as file:
                json.dump(current_mapping, file, ensure_ascii=False)
        for split, split_dataset in datasets.items():
            cache_name = f"{cache_prefix}_{split}"
            save_path = os.path.join(self.cache_dir, cache_name)
            if os.path.exists(save_path):
                tokenized[split] = load_from_disk(save_path)
                self.log(f"[MGSR] Loaded tokenized {split} split from {save_path}")
            else:
                tokenized[split] = split_dataset.map(
                    lambda batch: self._tokenize_sequence(batch, split),
                    batched=True,
                    batch_size=1,
                    remove_columns=split_dataset.column_names,
                    num_proc=None,
                    desc=f"Tokenizing MGSR {split} set",
                )
                tokenized[split].save_to_disk(save_path)
                self.log(f"[MGSR] Saved tokenized {split} split to {save_path}")
            required = {"input_ids", "attention_mask", "labels", "seq_lens", "timestamps"}
            missing = required.difference(tokenized[split].column_names)
            if missing:
                raise ValueError(
                    f"Stale MGSR token cache at {save_path}; missing {sorted(missing)}."
                )
            tokenized[split].set_format(type="torch")
        return tokenized
