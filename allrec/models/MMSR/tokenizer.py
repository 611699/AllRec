"""Tokenizer and MSGraph construction for the AllRec MMSR adapter.

The expensive image/text encoders are deliberately not duplicated here.  This
module consumes the dataset-wide embeddings exposed by ``AbstractTokenizer``
and only caches MMSR-specific modality-code assignments and cluster centers.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from logging import getLogger
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import sklearn
import torch
import torch.nn as nn
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data._utils.collate import default_collate

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class LinearAutoencoder(nn.Module):
    """Linear autoencoder used by the released MMSR preprocessing pipeline."""

    def __init__(self, input_dim: int, encoding_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, encoding_dim), nn.Sigmoid())
        self.decoder = nn.Linear(encoding_dim, input_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(inputs))


def _atomic_savez(path: str, **arrays: object) -> None:
    """Publish a complete cache file even if preprocessing is interrupted."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            np.savez_compressed(handle, **arrays)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, destination)


class MMSRGraphCollator:
    """Build the per-user modality-enriched sequence graph for a batch.

    Relation ids follow the released implementation:
      1 self-loop; 2/3/4 sequential out/in/bidirectional;
      5/6 item-image; 7/8 item-text; 9/10 image-text.
    """

    def __init__(
        self,
        n_items: int,
        image_codes: np.ndarray,
        text_codes: np.ndarray,
        image_cluster_num: int,
        link_k: int,
    ) -> None:
        self.n_items = int(n_items)
        self.image_codes = np.asarray(image_codes, dtype=np.int64)
        self.text_codes = np.asarray(text_codes, dtype=np.int64)
        self.image_cluster_num = int(image_cluster_num)
        self.link_k = int(link_k)

        expected = (self.n_items - 1, self.link_k)
        if self.image_codes.shape != expected or self.text_codes.shape != expected:
            raise ValueError(
                "MMSR modality-code arrays must both have shape "
                f"{expected}; got image={self.image_codes.shape}, "
                f"text={self.text_codes.shape}."
            )

    def _global_image_nodes(self, item_id: int) -> List[int]:
        codes = self.image_codes[item_id - 1]
        return [self.n_items + int(code) for code in codes if code >= 0]

    def _global_text_nodes(self, item_id: int) -> List[int]:
        codes = self.text_codes[item_id - 1]
        offset = self.n_items + self.image_cluster_num
        return [offset + int(code) for code in codes if code >= 0]

    @staticmethod
    def _add_sequential_relation(adj: np.ndarray, source: int, target: int) -> None:
        if source == target or adj[source, target] == 4:
            return
        if adj[target, source] == 2:
            adj[source, target] = 4
            adj[target, source] = 4
        else:
            adj[source, target] = 2
            adj[target, source] = 3

    def _build_one(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> Dict[str, np.ndarray]:
        valid_items = [
            int(item)
            for item, valid in zip(input_ids.tolist(), attention_mask.tolist())
            if valid and int(item) > 0
        ]
        if not valid_items:
            raise ValueError("MMSR requires at least one non-padding history item.")

        image_bundles = [self._global_image_nodes(item) for item in valid_items]
        text_bundles = [self._global_text_nodes(item) for item in valid_items]

        item_nodes = sorted(set(valid_items))
        image_nodes = sorted({node for bundle in image_bundles for node in bundle})
        text_nodes = sorted({node for bundle in text_bundles for node in bundle})
        nodes = item_nodes + image_nodes + text_nodes
        node_to_local = {node: index for index, node in enumerate(nodes)}
        node_types = np.asarray(
            [1] * len(item_nodes) + [2] * len(image_nodes) + [3] * len(text_nodes),
            dtype=np.int64,
        )

        node_count = len(nodes)
        sequence_length = len(input_ids)
        adj = np.zeros((node_count, node_count), dtype=np.int64)
        node_positions = np.zeros((node_count, sequence_length), dtype=np.float32)
        item_alias = np.zeros(sequence_length, dtype=np.int64)

        for position, (item, image_bundle, text_bundle) in enumerate(
            zip(valid_items, image_bundles, text_bundles)
        ):
            item_index = node_to_local[item]
            item_alias[position] = item_index
            adj[item_index, item_index] = 1
            node_positions[item_index, position] = 1.0

            for image_node in image_bundle:
                image_index = node_to_local[image_node]
                adj[image_index, image_index] = 1
                adj[item_index, image_index] = 5
                adj[image_index, item_index] = 6
                node_positions[image_index, position] = 1.0

            for text_node in text_bundle:
                text_index = node_to_local[text_node]
                adj[text_index, text_index] = 1
                adj[item_index, text_index] = 7
                adj[text_index, item_index] = 8
                node_positions[text_index, position] = 1.0

            for image_node in image_bundle:
                image_index = node_to_local[image_node]
                for text_node in text_bundle:
                    text_index = node_to_local[text_node]
                    adj[image_index, text_index] = 9
                    adj[text_index, image_index] = 10

        for position in range(len(valid_items) - 1):
            current_groups: Sequence[Sequence[int]] = (
                [valid_items[position]],
                image_bundles[position],
                text_bundles[position],
            )
            next_groups: Sequence[Sequence[int]] = (
                [valid_items[position + 1]],
                image_bundles[position + 1],
                text_bundles[position + 1],
            )
            for current_nodes, next_nodes in zip(current_groups, next_groups):
                for source_node in current_nodes:
                    for target_node in next_nodes:
                        self._add_sequential_relation(
                            adj,
                            node_to_local[source_node],
                            node_to_local[target_node],
                        )

        return {
            "graph_node_ids": np.asarray(nodes, dtype=np.int64),
            "graph_node_types": node_types,
            "graph_adj": adj,
            "graph_node_positions": node_positions,
            "graph_item_alias": item_alias,
        }

    def __call__(self, examples: List[dict]) -> dict:
        batch = default_collate(examples)
        input_ids = batch["input_ids"].detach().cpu().numpy()
        attention_mask = batch["attention_mask"].detach().cpu().numpy()
        graphs = [
            self._build_one(items, mask)
            for items, mask in zip(input_ids, attention_mask)
        ]

        batch_size = len(graphs)
        sequence_length = input_ids.shape[1]
        max_nodes = max(graph["graph_node_ids"].shape[0] for graph in graphs)
        node_ids = torch.zeros((batch_size, max_nodes), dtype=torch.long)
        node_types = torch.zeros((batch_size, max_nodes), dtype=torch.long)
        adj = torch.zeros((batch_size, max_nodes, max_nodes), dtype=torch.long)
        positions = torch.zeros(
            (batch_size, max_nodes, sequence_length), dtype=torch.float32
        )
        aliases = torch.zeros((batch_size, sequence_length), dtype=torch.long)

        for batch_index, graph in enumerate(graphs):
            node_count = graph["graph_node_ids"].shape[0]
            node_ids[batch_index, :node_count] = torch.from_numpy(graph["graph_node_ids"])
            node_types[batch_index, :node_count] = torch.from_numpy(
                graph["graph_node_types"]
            )
            adj[batch_index, :node_count, :node_count] = torch.from_numpy(
                graph["graph_adj"]
            )
            positions[batch_index, :node_count] = torch.from_numpy(
                graph["graph_node_positions"]
            )
            aliases[batch_index] = torch.from_numpy(graph["graph_item_alias"])

        batch.update(
            {
                "graph_node_ids": node_ids,
                "graph_node_types": node_types,
                "graph_adj": adj,
                "graph_node_positions": positions,
                "graph_item_alias": aliases,
            }
        )
        return batch


class MMSR_Tokenizer(AbstractTokenizer):
    """AllRec sequence tokenizer plus shared-feature modality coding."""

    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        self.logger = getLogger()
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]
        self._init_tokenizer(dataset)
        collator = MMSRGraphCollator(
            n_items=dataset.n_items,
            image_codes=self.image_codes,
            text_codes=self.text_codes,
            image_cluster_num=self.image_cluster_centers.shape[0],
            link_k=self.link_k,
        )
        self.collate_fn = {split: collator for split in ("train", "val", "test")}

    @property
    def max_history_sequence_len(self) -> int:
        return int(self.config["max_item_seq_len"])

    @property
    def padding_token(self) -> int:
        return 0

    @staticmethod
    def _fingerprint(array: np.ndarray) -> str:
        contiguous = np.ascontiguousarray(array, dtype=np.float32)
        return hashlib.blake2b(contiguous.view(np.uint8), digest_size=16).hexdigest()

    @staticmethod
    def _has_text_content(value: object) -> bool:
        if value is None:
            return False
        if isinstance(value, dict):
            ignored_keys = {
                "asin",
                "id",
                "item",
                "item_id",
                "image",
                "image_url",
                "imurl",
            }
            return any(
                key.lower() not in ignored_keys
                and MMSR_Tokenizer._has_text_content(content)
                for key, content in value.items()
            )
        if isinstance(value, (list, tuple, set)):
            return any(MMSR_Tokenizer._has_text_content(content) for content in value)
        if not isinstance(value, str):
            return bool(value)
        # Dataset formatters may leave field labels such as "[Title]:" even
        # when the actual metadata is absent.
        without_labels = re.sub(r"\[[^\]]+\]\s*:\s*", " ", value)
        normalized = without_labels.strip().lower()
        return normalized not in {"", "none", "null", "nan", "n/a", "na"}

    def _availability_masks(self, dataset: AbstractDataset) -> Tuple[np.ndarray, np.ndarray]:
        """Infer true missing modalities; fall back to available when metadata is absent."""
        count = dataset.n_items - 1
        text_available = np.zeros(count, dtype=bool)
        image_available = np.zeros(count, dtype=bool)
        images_dir = Path(dataset.cache_dir) / "raw" / "images"
        item2meta = getattr(dataset, "item2meta", None) or {}
        item2image = getattr(dataset, "item2imgUrl", None) or {}
        has_text_metadata = bool(item2meta)
        has_image_metadata = images_dir.is_dir() or bool(item2image)

        for row in range(count):
            item_id = row + 1
            raw_item = self.id2item[item_id]
            text_available[row] = self._has_text_content(item2meta.get(raw_item))
            # AllRec's shared image encoder currently reads exactly {id}.jpg.
            # Other suffixes therefore produce its random missing-image vector
            # and must not create a modality node in MMSR.
            local_image_exists = (images_dir / f"{item_id}.jpg").is_file()
            # If a local image directory exists, use the actual file rather
            # than a URL that may have failed to download.
            image_available[row] = (
                local_image_exists
                if images_dir.is_dir()
                else bool(item2image.get(raw_item))
            )

        # Some datasets expose embeddings but no raw availability metadata.
        if not has_text_metadata:
            text_available[:] = True
            self.log(
                "[MMSR] Text availability metadata is absent; treating all shared text embeddings as present.",
                level="warning",
            )
        if not has_image_metadata:
            image_available[:] = True
            self.log(
                "[MMSR] Image availability metadata is absent; treating all shared image embeddings as present.",
                level="warning",
            )
        return image_available, text_available

    def _reduce_modality(
        self,
        features: np.ndarray,
        available: np.ndarray,
        modality: str,
    ) -> np.ndarray:
        """Train MMSR's linear AE and encode shared features into code space."""
        encoding_dim = int(self.config["mmsr_ae_dim"])
        input_dim = int(features.shape[1])
        if encoding_dim <= 0:
            raise ValueError("mmsr_ae_dim must be positive.")
        if encoding_dim > input_dim:
            raise ValueError(
                f"MMSR {modality} AE cannot condense {input_dim}-D shared "
                f"features to the larger dimension {encoding_dim}."
            )

        available_rows = np.flatnonzero(available)
        if available_rows.size == 0:
            raise ValueError(f"MMSR has no available {modality} features for AE.")

        requested_device = torch.device(self.config.get("device", "cpu"))
        if requested_device.type == "cuda" and not torch.cuda.is_available():
            self.log(
                f"[MMSR] CUDA is unavailable; training the {modality} AE on CPU.",
                level="warning",
            )
            requested_device = torch.device("cpu")

        batch_size = max(1, int(self.config["mmsr_ae_batch_size"]))
        max_epochs = max(1, int(self.config["mmsr_ae_epochs"]))
        check_interval = max(1, int(self.config["mmsr_ae_check_interval"]))
        patience = max(1, int(self.config["mmsr_ae_patience_checks"]))
        learning_rate = float(self.config["mmsr_ae_lr"])
        seed = int(self.config["mmsr_cluster_seed"])
        if modality == "text":
            seed += 1

        cuda_devices: List[int] = []
        if requested_device.type == "cuda":
            cuda_devices = [
                requested_device.index
                if requested_device.index is not None
                else torch.cuda.current_device()
            ]

        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed)
            autoencoder = LinearAutoencoder(input_dim, encoding_dim).to(
                requested_device
            )
            optimizer = torch.optim.Adam(
                autoencoder.parameters(), lr=learning_rate
            )
            criterion = nn.MSELoss()
            best_loss = float("inf")
            best_state = None
            bad_checks = 0

            train_features = np.asarray(
                features[available_rows], dtype=np.float32
            )
            for epoch in range(max_epochs):
                autoencoder.train()
                loss_sum = 0.0
                sample_count = 0
                for start in range(0, train_features.shape[0], batch_size):
                    batch = torch.as_tensor(
                        train_features[start : start + batch_size],
                        dtype=torch.float32,
                        device=requested_device,
                    )
                    reconstructed = autoencoder(batch)
                    loss = criterion(reconstructed, batch)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    current_count = int(batch.shape[0])
                    loss_sum += float(loss.detach()) * current_count
                    sample_count += current_count

                epoch_loss = loss_sum / max(1, sample_count)
                should_check = (
                    epoch % check_interval == 0 or epoch == max_epochs - 1
                )
                if should_check:
                    if epoch_loss < best_loss:
                        best_loss = epoch_loss
                        best_state = {
                            name: value.detach().cpu().clone()
                            for name, value in autoencoder.state_dict().items()
                        }
                        bad_checks = 0
                    else:
                        bad_checks += 1
                        if bad_checks >= patience:
                            break

            if best_state is None:
                raise RuntimeError(f"MMSR {modality} AE did not produce a state.")
            autoencoder.load_state_dict(best_state)
            autoencoder.eval()

            encoded_parts = []
            with torch.no_grad():
                for start in range(0, features.shape[0], batch_size):
                    batch = torch.as_tensor(
                        np.asarray(
                            features[start : start + batch_size], dtype=np.float32
                        ),
                        device=requested_device,
                    )
                    encoded_parts.append(autoencoder.encoder(batch).cpu().numpy())

        encoded = np.concatenate(encoded_parts, axis=0).astype(np.float32)
        self.log(
            f"[MMSR] {modality} AE ready: {input_dim} -> {encoding_dim}, "
            f"best_mse={best_loss:.6f}."
        )
        return encoded

    def _cluster_modality(
        self,
        features: np.ndarray,
        available: np.ndarray,
        requested_clusters: int,
        modality: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        available_rows = np.flatnonzero(available)
        if available_rows.size == 0:
            raise ValueError(f"MMSR has no available {modality} features to cluster.")
        cluster_count = min(int(requested_clusters), int(available_rows.size))
        if cluster_count < self.link_k:
            raise ValueError(
                f"MMSR {modality} has only {cluster_count} available cluster "
                f"centers, fewer than mmsr_link_k={self.link_k}."
            )
        if cluster_count < requested_clusters:
            self.log(
                f"[MMSR] Reducing {modality} clusters from {requested_clusters} "
                f"to {cluster_count}, the number of available items.",
                level="warning",
            )

        batch_size = max(cluster_count, int(self.config["mmsr_cluster_batch_size"]))
        init_size = max(cluster_count, int(self.config["mmsr_cluster_init_size"]))
        estimator = MiniBatchKMeans(
            n_clusters=cluster_count,
            init_size=init_size,
            batch_size=batch_size,
            random_state=int(self.config["mmsr_cluster_seed"]),
            n_init=int(self.config["mmsr_cluster_n_init"]),
        )
        fit_features = np.asarray(features[available_rows], dtype=np.float32)
        estimator.fit(fit_features)
        centers = np.asarray(estimator.cluster_centers_, dtype=np.float32)

        assignments = np.full((features.shape[0], self.link_k), -1, dtype=np.int64)
        for start in range(0, available_rows.size, batch_size):
            rows = available_rows[start : start + batch_size]
            chunk = np.asarray(features[rows], dtype=np.float32)
            # Squared Euclidean distance, computed in chunks to bound memory.
            distances = (
                np.sum(chunk * chunk, axis=1, keepdims=True)
                + np.sum(centers * centers, axis=1)[None, :]
                - 2.0 * np.matmul(chunk, centers.T)
            )
            nearest = np.argsort(distances, axis=1, kind="stable")[:, : self.link_k]
            assignments[rows] = nearest
        return centers, assignments

    def _init_tokenizer(self, dataset: AbstractDataset) -> None:
        processed_dir = os.path.join(dataset.cache_dir, "processed")
        os.makedirs(processed_dir, exist_ok=True)
        image_features = self._encode_img_embs(dataset, processed_dir)
        text_features = self._encode_text_embs(dataset, processed_dir)
        expected = dataset.n_items - 1
        if image_features.shape[0] != expected or text_features.shape[0] != expected:
            raise ValueError(
                "MMSR shared feature/item mismatch: expected "
                f"{expected} rows, got image={image_features.shape[0]} and "
                f"text={text_features.shape[0]}."
            )
        if not np.isfinite(image_features).all() or not np.isfinite(text_features).all():
            raise ValueError("MMSR shared modality embeddings contain NaN or Inf.")

        self.link_k = int(self.config["mmsr_link_k"])
        if self.link_k <= 0:
            raise ValueError("mmsr_link_k must be positive.")
        requested_image_clusters = int(self.config["mmsr_image_cluster_num"])
        requested_text_clusters = int(self.config["mmsr_text_cluster_num"])
        if requested_image_clusters <= 0 or requested_text_clusters <= 0:
            raise ValueError("MMSR modality cluster counts must be positive.")
        if self.link_k > min(requested_image_clusters, requested_text_clusters):
            raise ValueError("mmsr_link_k cannot exceed either modality cluster count.")
        if int(self.config["mmsr_cluster_n_init"]) <= 0:
            raise ValueError("mmsr_cluster_n_init must be positive.")
        if int(self.config["mmsr_ae_dim"]) != int(self.config["n_embd"]):
            raise ValueError(
                "MMSR requires mmsr_ae_dim == n_embd so cluster centers can "
                "initialize the trainable modality-code embeddings."
            )
        if float(self.config["mmsr_ae_lr"]) <= 0:
            raise ValueError("mmsr_ae_lr must be positive.")

        if bool(self.config.get("mmsr_mask_missing_modalities", True)):
            image_available, text_available = self._availability_masks(dataset)
        else:
            image_available = np.ones(expected, dtype=bool)
            text_available = np.ones(expected, dtype=bool)

        artifact_dir = os.path.join(processed_dir, "mmsr")
        os.makedirs(artifact_dir, exist_ok=True)
        image_fingerprint = self._fingerprint(image_features[image_available])
        text_fingerprint = self._fingerprint(text_features[text_available])
        cache_signature = {
            "format_version": 2,
            "image_extractor": self.config["image_feature_extractor"],
            "text_extractor": self.config["text_feature_extractor"],
            "image_clusters": requested_image_clusters,
            "text_clusters": requested_text_clusters,
            "link_k": self.link_k,
            "cluster_seed": int(self.config["mmsr_cluster_seed"]),
            "cluster_batch_size": int(self.config["mmsr_cluster_batch_size"]),
            "cluster_init_size": int(self.config["mmsr_cluster_init_size"]),
            "cluster_n_init": int(self.config["mmsr_cluster_n_init"]),
            "ae_dim": int(self.config["mmsr_ae_dim"]),
            "ae_epochs": int(self.config["mmsr_ae_epochs"]),
            "ae_batch_size": int(self.config["mmsr_ae_batch_size"]),
            "ae_lr": float(self.config["mmsr_ae_lr"]),
            "ae_check_interval": int(self.config["mmsr_ae_check_interval"]),
            "ae_patience_checks": int(self.config["mmsr_ae_patience_checks"]),
            "sklearn_version": sklearn.__version__,
            "torch_version": torch.__version__,
            "image_fingerprint": image_fingerprint,
            "text_fingerprint": text_fingerprint,
            "image_available_fingerprint": self._fingerprint(image_available),
            "text_available_fingerprint": self._fingerprint(text_available),
        }
        signature_json = json.dumps(
            cache_signature, sort_keys=True, separators=(",", ":")
        )
        signature_hash = hashlib.blake2b(
            signature_json.encode("utf-8"), digest_size=12
        ).hexdigest()
        cache_path = os.path.join(artifact_dir, f"mmsr_v2_{signature_hash}.npz")

        loaded = False
        if os.path.isfile(cache_path):
            try:
                with np.load(cache_path, allow_pickle=False) as cached:
                    metadata = json.loads(str(cached["metadata"].item()))
                    if metadata == cache_signature:
                        self.image_cluster_centers = cached["image_centers"].astype(
                            np.float32
                        )
                        self.text_cluster_centers = cached["text_centers"].astype(
                            np.float32
                        )
                        self.image_codes = cached["image_codes"].astype(np.int64)
                        self.text_codes = cached["text_codes"].astype(np.int64)
                    else:
                        raise ValueError("cached MMSR metadata does not match")
                if metadata == cache_signature:
                    expected_codes_shape = (expected, self.link_k)
                    if (
                        self.image_codes.shape != expected_codes_shape
                        or self.text_codes.shape != expected_codes_shape
                        or self.image_cluster_centers.ndim != 2
                        or self.text_cluster_centers.ndim != 2
                        or self.image_cluster_centers.shape[1]
                        != int(self.config["mmsr_ae_dim"])
                        or self.text_cluster_centers.shape[1]
                        != int(self.config["mmsr_ae_dim"])
                    ):
                        raise ValueError("cached MMSR artifact shapes are invalid")
                    loaded = True
                    self.log(f"[MMSR] Loaded modality-code cache from {cache_path}")
            except Exception as error:
                self.log(
                    f"[MMSR] Ignoring invalid modality-code cache {cache_path}: {error}",
                    level="warning",
                )

        if not loaded:
            image_reduced = self._reduce_modality(
                image_features, image_available, "image"
            )
            text_reduced = self._reduce_modality(
                text_features, text_available, "text"
            )
            self.image_cluster_centers, self.image_codes = self._cluster_modality(
                image_reduced,
                image_available,
                requested_image_clusters,
                "image",
            )
            self.text_cluster_centers, self.text_codes = self._cluster_modality(
                text_reduced,
                text_available,
                requested_text_clusters,
                "text",
            )
            _atomic_savez(
                cache_path,
                metadata=signature_json,
                image_centers=self.image_cluster_centers,
                text_centers=self.text_cluster_centers,
                image_codes=self.image_codes,
                text_codes=self.text_codes,
            )
            self.log(f"[MMSR] Saved modality-code cache to {cache_path}")

        self.log(
            "[MMSR] Modality codes ready: "
            f"image_centers={self.image_cluster_centers.shape}, "
            f"text_centers={self.text_cluster_centers.shape}, k={self.link_k}."
        )
