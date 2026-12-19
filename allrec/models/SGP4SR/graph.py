"""Model-private graph and clustering preprocessing for SGP4SR.

The official implementation materializes dense item-item matrices.  This module
keeps the same information in sparse form and computes modality top-k neighbors
in blocks, which makes the preprocessing usable on the larger AllRec datasets.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
import os
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans


_CACHE_VERSION = 1


def _as_real_item_features(
    features: np.ndarray | torch.Tensor,
    n_items: int,
    modality: str,
) -> np.ndarray:
    """Return float32 features for real items only (item ids 1..N-1)."""
    if isinstance(features, torch.Tensor):
        features = features.detach().cpu().numpy()
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError(
            f"{modality} features must be a rank-2 array, got {features.shape}."
        )
    if features.shape[0] == n_items:
        features = features[1:]
    if features.shape[0] != n_items - 1:
        raise ValueError(
            f"{modality} features contain {features.shape[0]} rows, but AllRec "
            f"has {n_items - 1} real items."
        )
    return np.nan_to_num(
        features, copy=False, nan=0.0, posinf=0.0, neginf=0.0
    )


def _dataset_signature(dataset) -> str:
    """Fingerprint the item mapping and train-only interaction sequences."""
    digest = hashlib.sha256()
    for item in dataset.id_mapping["id2item"]:
        digest.update(str(item).encode("utf-8"))
        digest.update(b"\0")
    for user, sequence in dataset.all_item_seqs.items():
        digest.update(str(user).encode("utf-8"))
        digest.update(b"\1")
        # AllRec leave-one-out reserves the last two interactions for val/test.
        for item in sequence[:-2]:
            digest.update(str(dataset.item2id[item]).encode("ascii"))
            digest.update(b",")
        digest.update(b"\2")
    return digest.hexdigest()[:16]


def _feature_signature(features: np.ndarray) -> str:
    """Fingerprint cached modality features so extractor changes rebuild CGC."""
    contiguous = np.ascontiguousarray(features)
    digest = hashlib.sha256()
    digest.update(str(contiguous.shape).encode("ascii"))
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()[:12]


def _resolve_build_device(config: dict) -> torch.device:
    requested = str(config.get("graph_build_device", "auto"))
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "graph_build_device requests CUDA, but CUDA is not available."
        )
    return device


def _build_cooccurrence(
    dataset,
    n_items: int,
) -> tuple[torch.Tensor, torch.Tensor, list[dict[int, float]]]:
    """Build the official inverse-distance, row-L2-normalized co-occurrence."""
    rows: list[defaultdict[int, float]] = [
        defaultdict(float) for _ in range(n_items)
    ]
    for raw_sequence in dataset.all_item_seqs.values():
        sequence = [dataset.item2id[item] for item in raw_sequence[:-2]]
        for left_pos, left_item in enumerate(sequence):
            for right_pos in range(left_pos + 1, len(sequence)):
                right_item = sequence[right_pos]
                weight = 1.0 / float(right_pos - left_pos)
                rows[left_item][right_item] += weight
                rows[right_item][left_item] += weight

    source, target, values = [], [], []
    for item_id in range(1, n_items):
        row = rows[item_id]
        norm = math.sqrt(sum(value * value for value in row.values()))
        if norm == 0.0:
            continue
        for neighbor, value in row.items():
            source.append(item_id)
            target.append(neighbor)
            values.append(value / norm)

    if source:
        indices = torch.tensor([source, target], dtype=torch.long)
        normalized_values = torch.tensor(values, dtype=torch.float32)
    else:
        indices = torch.empty((2, 0), dtype=torch.long)
        normalized_values = torch.empty((0,), dtype=torch.float32)
    return indices, normalized_values, rows


def _modality_topk(
    features: np.ndarray,
    topk: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute cosine top-k indices without constructing a full N x N matrix."""
    n_real_items = features.shape[0]
    topk = min(topk, n_real_items)
    if topk <= 0:
        raise ValueError("The modality-neighbor candidate count must be positive.")
    if block_size <= 0:
        raise ValueError("graph_block_size must be positive.")

    all_features = F.normalize(
        torch.from_numpy(features).to(device=device, dtype=torch.float32),
        p=2,
        dim=-1,
        eps=1e-12,
    )
    neighbor_blocks = []
    with torch.no_grad():
        for start in range(0, n_real_items, block_size):
            stop = min(start + block_size, n_real_items)
            similarity = all_features[start:stop] @ all_features.transpose(0, 1)
            neighbor_blocks.append(
                torch.topk(similarity, k=topk, dim=-1, largest=True).indices.cpu()
                + 1
            )
            del similarity
    del all_features
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(neighbor_blocks, dim=0)


def _cooccurrence_topk(
    rows: list[dict[int, float]],
    topk: int,
) -> list[set[int]]:
    neighbors: list[set[int]] = [set() for _ in rows]
    if topk <= 0:
        return neighbors
    for item_id in range(1, len(rows)):
        ranked = sorted(rows[item_id].items(), key=lambda pair: (-pair[1], pair[0]))
        neighbors[item_id] = {neighbor for neighbor, _ in ranked[:topk]}
    return neighbors


def _guided_graph(
    modality_neighbors: torch.Tensor,
    cooccurrence_neighbors: list[set[int]],
    n_items: int,
    final_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersect co/modal candidates, then fill from modality-ranked neighbors."""
    sources, targets = [], []
    for zero_based_item, candidates_tensor in enumerate(modality_neighbors):
        item_id = zero_based_item + 1
        candidates = candidates_tensor.tolist()
        co_set = cooccurrence_neighbors[item_id]
        selected = [candidate for candidate in candidates if candidate in co_set]
        selected_set = set(selected)
        for candidate in candidates:
            if len(selected) >= final_k:
                break
            if candidate not in selected_set:
                selected.append(candidate)
                selected_set.add(candidate)
        if len(selected) != final_k:
            raise RuntimeError(
                f"Unable to select {final_k} graph neighbors for item {item_id}; "
                f"only found {len(selected)}."
            )
        sources.extend([item_id] * final_k)
        targets.extend(selected)

    indices = torch.tensor([sources, targets], dtype=torch.long)
    degree = torch.zeros(n_items, dtype=torch.float32)
    degree.scatter_add_(0, indices[0], torch.ones(indices.shape[1]))
    inverse_sqrt_degree = degree.clamp_min(1e-7).pow(-0.5)
    values = inverse_sqrt_degree[indices[0]] * inverse_sqrt_degree[indices[1]]
    return indices, values


def _cluster_membership(
    features: np.ndarray,
    n_items: int,
    n_clusters: int,
    random_state: int,
) -> torch.Tensor:
    """Return the paper's cluster-to-item matrix C, with mean aggregation."""
    if n_clusters <= 0 or n_clusters > features.shape[0]:
        raise ValueError(
            f"means_k must be in [1, {features.shape[0]}], got {n_clusters}."
        )
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        init_size=1024,
        batch_size=1024,
        random_state=random_state,
    )
    labels = kmeans.fit_predict(features)
    membership = torch.zeros((n_clusters, n_items), dtype=torch.float32)
    item_ids = torch.arange(1, n_items, dtype=torch.long)
    label_tensor = torch.from_numpy(labels).long()
    membership[label_tensor, item_ids] = 1.0
    membership /= membership.sum(dim=1, keepdim=True).clamp_min(1.0)
    return membership


def _cache_path(config: dict, dataset, signature: str) -> Path | None:
    cache_root = getattr(dataset, "cache_dir", None)
    if not cache_root:
        return None
    graph_dir = Path(cache_root) / "processed" / "SGP4SR"
    graph_dir.mkdir(parents=True, exist_ok=True)
    filename = (
        f"artifacts_v{_CACHE_VERSION}_n{dataset.n_items}_"
        f"h{int(config['knn_k'])}_mc{float(config['miu_c']):g}_"
        f"mm{float(config['miu_m']):g}_k{int(config['means_k'])}_"
        f"kr{int(config.get('kmeans_random_state', 100))}_"
        f"{signature}.pt"
    )
    return graph_dir / filename


def load_or_build_artifacts(
    config: dict,
    dataset,
    image_features: np.ndarray | torch.Tensor,
    text_features: np.ndarray | torch.Tensor,
    log: Callable[[str], None] | None = None,
) -> dict[str, torch.Tensor]:
    """Load or construct all fixed SGP4SR graph/CIP inputs."""
    emit = log or (lambda _message: None)
    n_items = int(dataset.n_items)
    image_features = _as_real_item_features(image_features, n_items, "image")
    text_features = _as_real_item_features(text_features, n_items, "text")

    final_k = int(config["knn_k"])
    modality_k = int(final_k * float(config["miu_m"]))
    cooccurrence_k = int(final_k * float(config["miu_c"]))
    if final_k <= 0:
        raise ValueError("knn_k must be positive.")
    if modality_k < final_k:
        raise ValueError(
            "int(knn_k * miu_m) must be at least knn_k so the CGC graph can "
            "be filled to its requested size."
        )
    if final_k > n_items - 1:
        raise ValueError(
            f"knn_k={final_k} exceeds the number of real items ({n_items - 1})."
        )

    signature = "-".join(
        (
            _dataset_signature(dataset),
            _feature_signature(image_features),
            _feature_signature(text_features),
        )
    )
    cache_path = _cache_path(config, dataset, signature)
    if cache_path is not None and cache_path.is_file():
        emit(f"[SGP4SR] Loading private graph cache from {cache_path}")
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    emit("[SGP4SR] Building train-only co-occurrence graph.")
    co_indices, co_values, co_rows = _build_cooccurrence(dataset, n_items)
    co_topk = _cooccurrence_topk(co_rows, cooccurrence_k)

    build_device = _resolve_build_device(config)
    block_size = int(config.get("graph_block_size", 256))
    emit(
        f"[SGP4SR] Building modality graphs on {build_device} "
        f"with block size {block_size}."
    )
    image_neighbors = _modality_topk(
        image_features, modality_k, block_size, build_device
    )
    text_neighbors = _modality_topk(
        text_features, modality_k, block_size, build_device
    )
    image_indices, image_values = _guided_graph(
        image_neighbors, co_topk, n_items, final_k
    )
    text_indices, text_values = _guided_graph(
        text_neighbors, co_topk, n_items, final_k
    )

    means_k = int(config["means_k"])
    random_state = int(config.get("kmeans_random_state", 100))
    emit(f"[SGP4SR] Fitting {means_k} private CIP centers per modality.")
    image_membership = _cluster_membership(
        image_features, n_items, means_k, random_state
    )
    text_membership = _cluster_membership(
        text_features, n_items, means_k, random_state
    )

    artifacts = {
        "co_indices": co_indices,
        "co_values": co_values,
        "image_indices": image_indices,
        "image_values": image_values,
        "text_indices": text_indices,
        "text_values": text_values,
        "image_membership": image_membership,
        "text_membership": text_membership,
    }
    if cache_path is not None:
        temporary_path = cache_path.with_name(
            f"{cache_path.name}.tmp-{os.getpid()}"
        )
        try:
            torch.save(artifacts, temporary_path)
            os.replace(temporary_path, cache_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        emit(f"[SGP4SR] Saved private graph cache to {cache_path}")
    return artifacts
