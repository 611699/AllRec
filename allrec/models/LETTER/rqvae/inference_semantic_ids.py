from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .embeddings_dataset import EmbDataset
from .rqvae import RQVAE
from .rqvae_utils import KMEANS_CONSTRAINED_INSTALL_HINT


def constrained_km_embedding_weights(data: np.ndarray, n_clusters: int = 10):
    """与官方 ``generate_indices.py`` / ``Trainer.constrained_km`` 一致（约束 K-means）。"""
    try:
        from k_means_constrained import KMeansConstrained
    except ImportError as exc:
        raise ImportError(KMEANS_CONSTRAINED_INSTALL_HINT) from exc

    x = np.asarray(data)
    size_min = min(len(x) // (n_clusters * 2), 10)
    clf = KMeansConstrained(
        n_clusters=n_clusters,
        size_min=size_min,
        size_max=n_clusters * 6,
        init="random",
        max_iter=10,
        n_init=10,
        random_state=2026,
        n_jobs=1,
        verbose=False,
    )
    clf.fit(x)
    return clf.cluster_centers_, clf.labels_.tolist()


def _check_collision(all_indices_str: np.ndarray) -> bool:
    tot_item = len(all_indices_str)
    tot_indice = len(set(all_indices_str.tolist()))
    return tot_item == tot_indice


def _get_collision_item(all_indices_str: Sequence[str]) -> List[List[int]]:
    index2id: Dict[str, List[int]] = {}
    for i, index in enumerate(all_indices_str):
        index2id.setdefault(index, []).append(i)
    return [ids for ids in index2id.values() if len(ids) > 1]


def build_labels_from_model(model: RQVAE, n_clusters: int = 10) -> Dict[str, List[int]]:
    """与官方 ``generate_indices.py`` 一致：对每层 ``embedding.weight`` 做 constrained KMeans 得 pseudo-label。"""
    labels: Dict[str, List[int]] = {}
    embs = [layer.embedding.weight.cpu().detach().numpy() for layer in model.rq.vq_layers]
    for idx, emb in enumerate(embs):
        _, lbl = constrained_km_embedding_weights(emb, n_clusters=n_clusters)
        labels[str(idx)] = lbl
    return labels


def infer_semantic_id_mapping_from_checkpoint(
    embeddings_np: np.ndarray,
    checkpoint_path: str,
    device: str,
    item_keys_ordered: List[str],
    batch_size: int = 64,
    n_clusters: int = 10,
    collision_max_rounds: int = 20,
) -> Dict[str, Tuple[int, ...]]:
    """
    载入 LETTER RQ-VAE checkpoint，产出每层离散码索引。

    碰撞消解与 Sinkhorn 修补流程、pseudo-label 的 constrained KMeans 与官方 ``generate_indices.py`` 对齐。
    """
    if len(item_keys_ordered) != embeddings_np.shape[0]:
        raise ValueError(
            f"item_keys_ordered length {len(item_keys_ordered)} != embeddings rows {embeddings_np.shape[0]}"
        )

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    args = ckpt["args"]

    data_ds = EmbDataset(embeddings_np.astype(np.float32))
    model = RQVAE(
        in_dim=data_ds.dim,
        num_emb_list=args.num_emb_list,
        e_dim=args.e_dim,
        layers=args.layers,
        dropout_prob=args.dropout_prob,
        bn=args.bn,
        loss_type=args.loss_type,
        quant_loss_weight=args.quant_loss_weight,
        kmeans_init=args.kmeans_init,
        kmeans_iters=args.kmeans_iters,
        sk_epsilons=args.sk_epsilons,
        sk_iters=args.sk_iters,
        beta=args.beta,
        alpha=args.alpha,
        n_clusters=args.n_clusters,
        sample_strategy=args.sample_strategy,
        cf_embedding=0,
    )
    model.load_state_dict(ckpt["state_dict"], strict=False)
    device_t = torch.device(device)
    model = model.to(device_t)
    model.eval()

    labels = build_labels_from_model(model, n_clusters=n_clusters)
    loader = DataLoader(data_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    all_indices_list: List[np.ndarray] = []
    all_indices_str_list: List[str] = []

    for d_batch, _emb_idx in tqdm(loader, desc="LETTER RQ-VAE infer", ncols=100):
        d_batch = d_batch.to(device_t)
        indices = model.get_indices(d_batch, labels, use_sk=False)
        indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
        for index in indices:
            code_str = "-".join(str(int(_)) for _ in index)
            all_indices_list.append(index.astype(np.int64))
            all_indices_str_list.append(code_str)

    all_indices_str_arr = np.array(all_indices_str_list)

    for vq in model.rq.vq_layers[:-1]:
        vq.sk_epsilon = 0.0
    if model.rq.vq_layers[-1].sk_epsilon == 0.0:
        model.rq.vq_layers[-1].sk_epsilon = 0.003

    tt = 0
    while tt < collision_max_rounds and not _check_collision(all_indices_str_arr):
        collision_groups = _get_collision_item(all_indices_str_list)
        for collision_items in collision_groups:
            tensors = torch.stack([data_ds[i][0] for i in collision_items]).to(device_t)
            indices = model.get_indices(tensors, labels, use_sk=True)
            indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
            for item_row, index in zip(collision_items, indices):
                code_str = "-".join(str(int(_)) for _ in index)
                all_indices_list[item_row] = index.astype(np.int64)
                all_indices_str_list[item_row] = code_str
        all_indices_str_arr = np.array(all_indices_str_list)
        tt += 1

    out: Dict[str, Tuple[int, ...]] = {}
    for row, item_key in enumerate(item_keys_ordered):
        out[item_key] = tuple(int(x) for x in all_indices_list[row].tolist())

    return out


def load_cf_embedding_matrix(path: str) -> np.ndarray:
    """官方 ``torch.save`` .pt（tensor）或 AllRec ``SASRec_plus_item_collaborative_embs.json``."""
    import json

    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            arr = np.array(json.load(f), dtype=np.float32)
        return arr
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if hasattr(obj, "detach"):
        return obj.squeeze().detach().cpu().numpy()
    return np.asarray(obj, dtype=np.float32)
