# Adapted from https://github.com/DengzhaoFang/PRISM
import logging
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.cluster import KMeans
from tqdm import tqdm

from .hid_losses import PRISMTotalLoss
from .quantizer import PRISM

def training_graph(dataset):
    # Count each interaction once before generating sliding windows.
    edges = []
    for user, history in enumerate(dataset.split_data["train"]["item_seq"]):
        edges.extend((user, dataset.item2id[item] - 1) for item in history)
    if not edges:
        raise ValueError("PRISM requires a nonempty training split.")
    interactions = torch.tensor(edges, dtype=torch.long)
    counts = torch.bincount(interactions[:, 1], minlength=dataset.n_items - 1)
    scores = counts.float().log1p()
    popularity = (scores - scores.min()) / (scores.max() - scores.min()).clamp_min(1e-8)
    return interactions.unique(dim=0).T.contiguous(), popularity


def _flatten(categories):
    if isinstance(categories, (list, tuple)):
        for child in categories:
            yield from _flatten(child)
    elif categories and str(categories).strip():
        yield str(categories).strip()


def category_tags(dataset, max_tags=5):
    metadata = dataset.item2allmeta or {}
    rows = [list(_flatten((metadata.get(item) or {}).get("categories")))[:max_tags]
            for item in dataset.id_mapping["id2item"][1:]]
    vocabulary = sorted({tag for row in rows for tag in row})
    if not vocabulary:
        raise ValueError("PRISM requires Amazon category metadata.")
    index = {tag: i for i, tag in enumerate(vocabulary, 1)}
    ids = torch.zeros(len(rows), max_tags, dtype=torch.long)
    for i, row in enumerate(rows):
        if row:
            ids[i, :len(row)] = torch.tensor([index[tag] for tag in row])
    return vocabulary, ids


def encode_metadata(dataset, config):
    from sentence_transformers import SentenceTransformer

    vocabulary, tags = category_tags(dataset)
    texts = []
    for asin in dataset.id_mapping["id2item"][1:]:
        info = dataset.item2allmeta.get(asin) or {}
        texts.append("\n".join(f"{key}: {info.get(key, '')}"
                               for key in ("title", "price", "salesRank", "brand")))
    encoder = SentenceTransformer(config["text_feature_extractor"], device=str(config["device"]))
    content = torch.as_tensor(encoder.encode(texts, batch_size=64)).float().cpu()
    vectors = torch.as_tensor(encoder.encode(vocabulary, batch_size=256)).float().cpu()
    if content.shape[1] != 768 or vectors.shape[1] != 768:
        raise ValueError("PRISM requires 768-dimensional text and tag embeddings.")
    vectors = torch.cat([vectors.new_zeros(1, 768), vectors])
    # L1 is the root category. Use compact per-level targets, keeping PAD at 0.
    targets, tables = [], []
    for column in tags[:, 1:4].T:
        keys, inverse = torch.unique(torch.cat([column.new_zeros(1), column]), return_inverse=True)
        targets.append(inverse[1:])
        tables.append(vectors[keys])
    return content, torch.stack(targets, dim=1), tables


def fit_graph(dataset, edges, config, log):
    device = config["device"]
    users, items = edges.to(device)
    m, n = int(users.max()) + 1, dataset.n_items - 1
    left, right = users, items + m
    indices = torch.stack([torch.cat([left, right]), torch.cat([right, left])])
    degree = torch.bincount(indices[0], minlength=m+n).float()
    weights = degree[indices[0]].rsqrt() * degree[indices[1]].rsqrt()
    graph = torch.sparse_coo_tensor(indices, weights, (m+n, m+n)).coalesce()
    embedding = nn.Parameter(torch.empty(m+n, 64, device=device).normal_(std=0.1))
    optimizer = torch.optim.Adam([embedding], lr=config["lightgcn_lr"])
    keys = (users * n + items).sort().values
    eligible = (degree[users] < n).nonzero().flatten()
    if not len(eligible):
        raise ValueError("LightGCN has no negative items.")
    train = dataset.split_data["train"]
    val = dataset.split_data["val"]
    user_index = {u: i for i, u in enumerate(train["user"])}
    pairs = [(user_index[u], dataset.item2id[seq[-1]] - 1)
             for u, seq in zip(val["user"], val["item_seq"]) if u in user_index]

    def propagate():
        layers = [embedding]
        for _ in range(3):
            layers.append(torch.sparse.mm(graph, layers[-1]))
        return torch.stack(layers).mean(0).split([m, n])

    def observed(u, i):
        query = u*n + i
        return keys[torch.searchsorted(keys, query).clamp_max(len(keys)-1)] == query

    @torch.no_grad()
    def evaluate():
        user, item = propagate()
        hits = 0
        if pairs:
            for batch in torch.tensor(pairs, device=device).split(512):
                u, target = batch.T
                scores = user[u] @ item.T
                scores.masked_fill_(observed(u[:, None], torch.arange(n, device=device)), -torch.inf)
                hits += (scores.topk(min(20, n)).indices == target[:, None]).any(1).sum().item()
        return hits / max(1, len(pairs)), item.cpu()

    best, stale = -1., 0
    for epoch in range(1, config["lightgcn_epochs"] + 1):
        order = eligible[torch.randperm(len(eligible), device=device)]
        for idx in order.split(config["lightgcn_batch_size"]):
            u, pos = users[idx], items[idx]
            neg = torch.randint(n, pos.shape, device=device)
            invalid = observed(u, neg)
            while invalid.any():
                neg[invalid] = torch.randint(n, neg[invalid].shape, device=device)
                invalid = observed(u, neg)
            user, item = propagate()
            margin = (user[u] * (item[pos] - item[neg])).sum(1)
            reg = embedding[torch.cat([u, pos+m, neg+m])].square().sum() / (2*len(u))
            loss = F.softplus(-margin).mean() + 1e-4 * reg
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 2 == 0 or epoch == config["lightgcn_epochs"]:
            recall, vectors = evaluate()
            log(f"[PRISM] LightGCN epoch {epoch}, validation Recall@20={recall:.5f}")
            stale += 1
            if recall > best:
                best, result, stale = recall, vectors, 0
            if stale >= 20:
                break
    return result


class Curriculum:
    def __init__(self, epochs):
        self.prev_epoch_metrics = {}
        self.config = dict(epochs=epochs, curriculum_strategy='similarity_first',
                           curriculum_warmup_epochs=5, curriculum_phase1_duration=100,
                           curriculum_class_ramp=20, curriculum_anchor_delay=5,
                           curriculum_anchor_ramp=50, curriculum_anchor_decay=0.1,
                           curriculum_balance_ramp=60)
        self.perplexity_collapse_epochs = 0
        self.curriculum_settings = self._build_curriculum_settings()

    def _build_curriculum_settings(self) -> Dict[str, Any]:
        """
        Define curriculum phases and thresholds.

        Supports two curriculum strategies:
        1. 'default': Original order (class -> balance -> anchor)
        2. 'similarity_first': Learn similarity first, then distinctiveness
           - Phase 1: Recon + Class + Anchor (capture similarity)
           - Phase 2: Add Balance (increase distinctiveness)
        """
        enabled = not self.config.get('no_curriculum', False)
        epochs = max(1, self.config.get('epochs', 100))
        strategy = self.config.get('curriculum_strategy', 'default')

        # Get base parameters
        warmup_epochs = self.config.get('curriculum_warmup_epochs', max(3, epochs // 10))

        if strategy == 'similarity_first':
            # Strategy: Learn similarity first, then distinctiveness
            # Phase 1 (Similarity): Recon + Class + Anchor
            # Phase 2 (Distinctiveness): Add Balance, reduce Anchor

            phase1_duration = self.config.get('curriculum_phase1_duration', epochs // 3)
            phase2_start = warmup_epochs + phase1_duration

            class_delay = warmup_epochs
            class_ramp = self.config.get('curriculum_class_ramp', max(10, epochs // 8))

            anchor_delay = warmup_epochs + max(5, phase1_duration // 4)
            anchor_ramp = self.config.get('curriculum_anchor_ramp', max(15, phase1_duration // 2))

            balance_delay = phase2_start  # Start in Phase 2
            balance_ramp = self.config.get('curriculum_balance_ramp', max(20, epochs // 4))

            # In Phase 2, reduce anchor weight
            anchor_decay_start = phase2_start
            anchor_decay_rate = self.config.get('curriculum_anchor_decay', 0.5)

            return {
                'enabled': enabled,
                'strategy': 'similarity_first',
                'warmup_epochs': warmup_epochs,
                'phase1_duration': phase1_duration,
                'phase2_start': phase2_start,
                'class_delay': class_delay,
                'class_ramp_epochs': class_ramp,
                'anchor_delay': anchor_delay,
                'anchor_ramp_epochs': anchor_ramp,
                'balance_delay': balance_delay,
                'balance_ramp_epochs': balance_ramp,
                'anchor_decay_start': anchor_decay_start,
                'anchor_decay_rate': anchor_decay_rate,
                'target_class_weight': self.config.get('curriculum_class_target', 1.0),
                'target_anchor_weight': self.config.get('curriculum_anchor_target', 1.0),
                'target_balance_weight': self.config.get('curriculum_balance_target', 1.0),
                'anchor_over_total_ratio': self.config.get('curriculum_anchor_ratio', 0.55),
                'anchor_penalty_factor': self.config.get('curriculum_anchor_penalty', 0.7),
                'min_perplexity_ratio': self.config.get('curriculum_min_perplexity_ratio', 0.35),
                'perplexity_patience': self.config.get('perplexity_collapse_patience', 3),
                'early_stop_cooldown': self.config.get('early_stop_cooldown', 3)
            }
        else:
            # Default strategy: Original order
            class_ramp = max(1, self.config.get('curriculum_class_ramp', max(5, epochs // 6)))
            anchor_delay = self.config.get('curriculum_anchor_delay', warmup_epochs + max(1, epochs // 12))
            anchor_ramp = max(1, self.config.get('curriculum_anchor_ramp', max(5, epochs // 5)))
            balance_delay = self.config.get('curriculum_balance_delay', warmup_epochs)
            balance_ramp = max(1, self.config.get('curriculum_balance_ramp', max(3, epochs // 8)))

            return {
                'enabled': enabled,
                'strategy': 'default',
                'warmup_epochs': warmup_epochs,
                'class_ramp_epochs': class_ramp,
                'anchor_delay': anchor_delay,
                'anchor_ramp_epochs': anchor_ramp,
                'balance_delay': balance_delay,
                'balance_ramp_epochs': balance_ramp,
                'target_class_weight': self.config.get('curriculum_class_target', 1.0),
                'target_anchor_weight': self.config.get('curriculum_anchor_target', 1.0),
                'target_balance_weight': self.config.get('curriculum_balance_target', 1.0),
                'anchor_over_total_ratio': self.config.get('curriculum_anchor_ratio', 0.55),
                'anchor_penalty_factor': self.config.get('curriculum_anchor_penalty', 0.7),
                'min_perplexity_ratio': self.config.get('curriculum_min_perplexity_ratio', 0.35),
                'perplexity_patience': self.config.get('perplexity_collapse_patience', 3),
                'early_stop_cooldown': self.config.get('early_stop_cooldown', 3)
            }

    def _get_loss_weights(self, epoch: int) -> Dict[str, float]:
        """Compute curriculum-aware loss scales for the given epoch."""
        settings = self.curriculum_settings
        if not settings.get('enabled', True):
            return {
                'recon': 1.0,
                'class': 1.0,
                'anchor': 1.0,
                'balance': 1.0,
                'commitment': 1.0,
                'stage': 'disabled'
            }

        strategy = settings.get('strategy', 'default')

        if strategy == 'similarity_first':
            return self._get_loss_weights_similarity_first(epoch, settings)
        else:
            raise ValueError('Expected similarity_first curriculum')

    def _get_loss_weights_similarity_first(self, epoch: int, settings: Dict) -> Dict[str, float]:
        """
        Similarity-first curriculum strategy.

        Phase 1 (Warmup + Similarity Learning):
          - Epochs 1-warmup: Recon + Commitment only
          - Epochs warmup-phase2: Recon + Class + Anchor (learn similarity)

        Phase 2 (Distinctiveness Learning):
          - Epochs phase2+: Add Balance, reduce Anchor (increase diversity)
        """
        recon_weight = 1.0
        commitment_weight = 1.0
        class_weight = 0.0
        anchor_weight = 0.0
        balance_weight = 0.0
        stage = 'warmup'

        warmup_epochs = settings['warmup_epochs']
        phase2_start = settings['phase2_start']

        # Phase 1: Warmup
        if epoch <= warmup_epochs:
            stage = 'warmup'

        # Phase 1: Similarity Learning (Class + Anchor)
        elif epoch <= phase2_start:
            # Classification
            class_delay = settings.get('class_delay', warmup_epochs)
            if epoch > class_delay:
                class_progress = min(1.0, (epoch - class_delay) / settings['class_ramp_epochs'])
                class_weight = settings['target_class_weight'] * class_progress

            # Anchor (learn tag alignment)
            anchor_delay = settings['anchor_delay']
            if epoch > anchor_delay:
                anchor_progress = min(1.0, (epoch - anchor_delay) / settings['anchor_ramp_epochs'])
                anchor_weight = settings['target_anchor_weight'] * anchor_progress

            stage = 'phase1_similarity'

        # Phase 2: Distinctiveness Learning (Balance + reduced Anchor)
        else:
            # Keep classification
            class_weight = settings['target_class_weight']

            # Reduce anchor weight (decay over time)
            anchor_decay_rate = settings.get('anchor_decay_rate', 0.5)
            anchor_weight = settings['target_anchor_weight'] * anchor_decay_rate

            # Ramp up balance
            balance_progress = min(1.0, (epoch - phase2_start) / settings['balance_ramp_epochs'])
            balance_weight = settings['target_balance_weight'] * balance_progress

            stage = 'phase2_distinctiveness'

        # Adaptive adjustments
        if self.prev_epoch_metrics:
            anchor_prev = self.prev_epoch_metrics.get('anchor_total')
            total_prev = self.prev_epoch_metrics.get('total_loss')
            if anchor_prev is not None and total_prev is not None and total_prev > 0:
                ratio = anchor_prev / total_prev
                if ratio > settings['anchor_over_total_ratio']:
                    anchor_weight *= settings['anchor_penalty_factor']
                    balance_weight = max(balance_weight, settings['target_balance_weight'])
                    stage = 'anchor_regulated'

            # Encourage balance when usage collapsed
            for i in range(self.config.get('n_layers', 3)):
                usage_key = f'usage_layer{i+1}'
                if usage_key in self.prev_epoch_metrics and self.prev_epoch_metrics[usage_key] < 0.15:
                    balance_weight = max(balance_weight, settings['target_balance_weight'])
                    anchor_weight *= settings['anchor_penalty_factor']
                    stage = 'balance_recovery'
                    break

        # Perplexity collapse guard
        if self.perplexity_collapse_epochs > 0:
            decay = 0.7 ** self.perplexity_collapse_epochs
            anchor_weight *= decay
            balance_weight *= (1.0 + 0.4 * self.perplexity_collapse_epochs)
            stage = 'perplexity_recovery'

        return {
            'recon': float(recon_weight),
            'class': float(class_weight),
            'anchor': float(anchor_weight),
            'balance': float(balance_weight),
            'commitment': float(commitment_weight),
            'stage': stage
        }

    def _update_perplexity_guard(self, metrics: Dict[str, float]) -> None:
        """Track consecutive epochs with low perplexity to prevent collapse."""
        perps = []
        for i in range(self.config.get('n_layers', 3)):
            key = f'perplexity_layer{i+1}'
            if key in metrics:
                perps.append(metrics[key])
        if not perps:
            self.perplexity_collapse_epochs = 0
            return

        avg_perp = float(sum(perps)) / len(perps)
        n_embed = max(1.0, float(self.config.get('n_embed', 256)))
        ratio = avg_perp / n_embed

        if ratio < self.curriculum_settings.get('min_perplexity_ratio', 0.35):
            self.perplexity_collapse_epochs += 1
        else:
            self.perplexity_collapse_epochs = 0


class SinkhornIDReassigner:
    def __init__(self, codes, latents, books):
        self.logger = logging.getLogger(__name__)
        self.device = latents.device
        self.semantic_ids = codes.cpu().numpy()
        self.n_items, self.n_layers = codes.shape
        self.item_ids = np.arange(self.n_items)
        self.item_latents = dict(enumerate(latents.cpu().numpy()))
        self.codebooks = [book.cpu().numpy() for book in books]

    @staticmethod
    def _group_ids(codes):
        groups = defaultdict(list)
        for index, code in enumerate(codes):
            groups[tuple(code)].append(index)
        return groups

    def sinkhorn_algorithm(
        self,
        cost_matrix: torch.Tensor,
        n_iters: int = 100,
        reg: float = 0.1
    ) -> torch.Tensor:
        """
        Log-stabilized capacity-constrained Sinkhorn-Knopp algorithm for rectangular OT.

        Enforces exact assignment for every colliding item (row sums = 1) and
        at-most-one capacity for every candidate unused SID (column sums <= 1).

        Args:
            cost_matrix: Cost matrix (n, m) with m >= n
            n_iters: Number of iterations
            reg: Entropic regularization parameter

        Returns:
            transport_plan: Soft assignment matrix (n, m) with row sums = 1, col sums <= 1
        """
        n, m = cost_matrix.shape
        # Shift per row by row min for numerical stability (invariant to row shifts)
        c_shifted = cost_matrix - cost_matrix.min(dim=1, keepdim=True).values
        log_K = -c_shifted / max(float(reg), 1e-6)

        log_u = torch.zeros(n, device=cost_matrix.device, dtype=cost_matrix.dtype)
        log_v = torch.zeros(m, device=cost_matrix.device, dtype=cost_matrix.dtype)

        for _ in range(n_iters):
            # Exact row marginal: sum_j P_{ij} = 1
            log_u = -torch.logsumexp(log_K + log_v[None, :], dim=1)
            # Capacity column constraint: sum_i P_{ij} <= 1 (dual variable log_v <= 0)
            log_v = torch.clamp(-torch.logsumexp(log_K.T + log_u[None, :], dim=1), max=0.0)

        # Final row normalization to ensure exact row sums = 1
        log_u = -torch.logsumexp(log_K + log_v[None, :], dim=1)
        transport_plan = torch.exp(log_u[:, None] + log_K + log_v[None, :])
        return transport_plan

    def compute_residual_cost_matrix(
        self,
        item_indices: List[int],
        candidates: List[Tuple[int, ...]],
        layer_weights: Optional[List[float]] = None
    ) -> Optional[np.ndarray]:
        """
        Compute layer-weighted continuous residual Euclidean cost matrix (n_items, n_candidates).

        For each colliding item v with encoder latent z_v and each candidate SID c = (c_0, ..., c_{L-1}):
            r_v^{(0)} = z_v,  r_v^{(l)} = z_v - sum_{p < l} e_{c_p}^{(p)}
            cost(v, c) = sum_{l=0}^{L-1} w_l * || r_v^{(l)} - e_{c_l}^{(l)} ||_2^2
        with exponentially decreasing weights w_l = 2^{L-1-l} so coarser layers are preserved more strongly.
        """
        if self.item_latents is None or self.codebooks is None:
            return None

        latents = []
        for idx in item_indices:
            iid = int(self.item_ids[idx])
            if iid not in self.item_latents:
                return None
            latents.append(self.item_latents[iid])
        Z = np.stack(latents, axis=0)  # (n_items, D)

        n_items = Z.shape[0]
        n_cands = len(candidates)
        if layer_weights is None:
            layer_weights = [float(2 ** (self.n_layers - 1 - l)) for l in range(self.n_layers)]

        cand_arr = np.array(candidates, dtype=np.int64)  # (n_cands, L)
        cost_matrix = np.zeros((n_items, n_cands), dtype=np.float64)

        # Prefix quantized sum per candidate: (n_cands, D)
        prefix_sum = np.zeros((n_cands, Z.shape[1]), dtype=np.float64)
        for l in range(self.n_layers):
            cand_vecs = self.codebooks[l][cand_arr[:, l]]  # (n_cands, D)
            # Residual at layer l for item i and candidate j is Z[i] - prefix_sum[j]
            # Distance to cand_vecs[j] is || Z[i] - (prefix_sum[j] + cand_vecs[j]) ||_2^2
            target_vecs = prefix_sum + cand_vecs  # (n_cands, D)
            diff = Z[:, None, :] - target_vecs[None, :, :]  # (n_items, n_cands, D)
            sq_dist = np.sum(diff * diff, axis=-1)  # (n_items, n_cands)
            cost_matrix += layer_weights[l] * sq_dist
            prefix_sum = target_vecs

        return cost_matrix

    def compute_id_distance(
        self,
        id1: np.ndarray,
        id2: np.ndarray,
        layer_weights: Optional[List[float]] = None
    ) -> float:
        """
        Compute fallback discrete distance between two semantic IDs.
        Prefer changing later layers (higher weight on coarser/earlier layers).

        Args:
            id1: First semantic ID (n_layers,)
            id2: Second semantic ID (n_layers,)
            layer_weights: Weights for each layer (higher = more important to preserve)

        Returns:
            distance: Weighted Hamming distance
        """
        if layer_weights is None:
            # Exponentially decreasing weights: preserve coarse/early layers (e.g., [4, 2, 1] for L=3)
            layer_weights = [2 ** (self.n_layers - 1 - i) for i in range(self.n_layers)]

        # Hamming distance with weights
        diff = (id1 != id2).astype(float)
        distance = np.dot(diff, layer_weights)

        return distance

    def find_nearby_unused_ids(
        self,
        target_id: Tuple[int, ...],
        used_ids: set,
        n_candidates: int = 50,
        codebook_sizes: Optional[List[int]] = None,
        max_layers_to_modify: int = 2
    ) -> List[Tuple[int, ...]]:
        """
        Find unused IDs near the target ID.

        Args:
            target_id: Target semantic ID
            used_ids: Set of currently used IDs (updated in real-time)
            n_candidates: Number of candidates to return
            codebook_sizes: List of codebook sizes per layer (if None, uses uniform 256)
            max_layers_to_modify: Maximum number of layers to modify

        Returns:
            candidates: List of nearby unused IDs
        """
        if codebook_sizes is None:
            codebook_sizes = [256] * self.n_layers

        candidates = []
        target_array = np.array(target_id)

        # Strategy 1: Modify single layer (prefer later layers)
        for layer in range(self.n_layers - 1, -1, -1):
            codebook_size = codebook_sizes[layer]
            for new_value in range(codebook_size):
                if new_value == target_id[layer]:
                    continue

                candidate = list(target_id)
                candidate[layer] = new_value
                candidate_tuple = tuple(candidate)

                if candidate_tuple not in used_ids:
                    candidates.append(candidate_tuple)
                    if len(candidates) >= n_candidates:
                        return candidates

        # Strategy 2: Modify two layers (if single layer didn't find enough)
        # Limit search to avoid explosion: only try nearby values
        if len(candidates) < n_candidates and max_layers_to_modify >= 2:
            # Try modifying last two layers with nearby values
            for layer1 in range(self.n_layers - 1, max(-1, self.n_layers - 3), -1):
                codebook_size1 = codebook_sizes[layer1]
                search_radius1 = min(10, codebook_size1 // 4)

                for layer2 in range(layer1 - 1, -1, -1):
                    codebook_size2 = codebook_sizes[layer2]
                    search_radius2 = min(10, codebook_size2 // 4)

                    # Try values near the original (faster than full search)
                    base_val1 = target_id[layer1]
                    base_val2 = target_id[layer2]

                    for offset1 in range(-search_radius1, search_radius1 + 1):
                        val1 = (base_val1 + offset1) % codebook_size1
                        if val1 == base_val1:
                            continue

                        for offset2 in range(-search_radius2, search_radius2 + 1):
                            val2 = (base_val2 + offset2) % codebook_size2
                            if val2 == base_val2:
                                continue

                            candidate = list(target_id)
                            candidate[layer1] = val1
                            candidate[layer2] = val2
                            candidate_tuple = tuple(candidate)

                            if candidate_tuple not in used_ids:
                                candidates.append(candidate_tuple)
                                if len(candidates) >= n_candidates:
                                    return candidates

        # Strategy 3: Modify all layers (last resort)
        if len(candidates) < n_candidates:
            # Try random combinations
            attempts = 0
            max_attempts = 1000
            while len(candidates) < n_candidates and attempts < max_attempts:
                candidate = list(target_id)
                # Modify random layer
                layer = random.randint(0, self.n_layers - 1)
                codebook_size = codebook_sizes[layer]
                new_value = random.randint(0, codebook_size - 1)
                if new_value != target_id[layer]:
                    candidate[layer] = new_value
                    candidate_tuple = tuple(candidate)

                    if candidate_tuple not in used_ids:
                        candidates.append(candidate_tuple)
                attempts += 1

        return candidates

    def reassign_collision_group(
        self,
        collision_id: Tuple[int, ...],
        item_indices: List[int],
        used_ids: set,
        codebook_sizes: Optional[List[int]] = None
    ) -> Dict[int, Tuple[int, ...]]:
        """
        Reassign IDs for a collision group using Sinkhorn.

        Args:
            collision_id: The colliding semantic ID
            item_indices: Indices of items with this ID
            used_ids: Set of currently used IDs (updated in real-time)
            codebook_sizes: List of codebook sizes per layer (if None, uses uniform 256)

        Returns:
            reassignment: Dict mapping item_index -> new_semantic_id
        """
        if codebook_sizes is None:
            codebook_sizes = [256] * self.n_layers

        n_items = len(item_indices)

        # Keep the item closest to the original colliding quantized embedding; reassign others
        if self.item_latents is not None and self.codebooks is not None:
            orig_cost = self.compute_residual_cost_matrix(item_indices, [collision_id])
            if orig_cost is not None:
                best_pos = int(np.argmin(orig_cost[:, 0]))
                keep_idx = item_indices[best_pos]
                reassign_indices = [idx for pos, idx in enumerate(item_indices) if pos != best_pos]
            else:
                keep_idx = item_indices[0]
                reassign_indices = item_indices[1:]
        else:
            keep_idx = item_indices[0]
            reassign_indices = item_indices[1:]

        if len(reassign_indices) == 0:
            return {}

        # Find candidate IDs nearby (search full deepest codebook so closest codewords are included)
        n_candidates = max(n_items * 3, codebook_sizes[-1])
        candidates = self.find_nearby_unused_ids(
            collision_id,
            used_ids=used_ids,
            n_candidates=n_candidates,
            codebook_sizes=codebook_sizes,
            max_layers_to_modify=2
        )

        if len(candidates) < len(reassign_indices):
            # Not enough candidates, try more aggressive search
            self.logger.warning(
                f"  Only found {len(candidates)} candidates for {len(reassign_indices)} items, "
                f"expanding search..."
            )
            # Try modifying more layers
            candidates = self.find_nearby_unused_ids(
                collision_id,
                used_ids=used_ids,
                n_candidates=n_candidates * 2,
                codebook_sizes=codebook_sizes,
                max_layers_to_modify=3
            )

        if len(candidates) == 0:
            self.logger.error(f"  No candidates found for {collision_id}, cannot reassign!")
            # Fallback: assign sequential IDs from unused pool
            return self._fallback_reassign(collision_id, reassign_indices, used_ids, codebook_sizes)

        # Ensure we have enough candidates
        if len(candidates) < len(reassign_indices):
            # Use greedy assignment: assign closest candidates first
            reassignment = {}
            remaining_candidates = list(candidates)

            for item_idx in reassign_indices:
                if len(remaining_candidates) == 0:
                    # No more candidates, use fallback
                    fallback_id = self._find_any_unused_id(used_ids, codebook_sizes)
                    if fallback_id:
                        reassignment[item_idx] = fallback_id
                        used_ids.add(fallback_id)
                    continue

                # Find closest candidate
                best_cand = None
                best_dist = float('inf')
                for cand in remaining_candidates:
                    dist = self.compute_id_distance(
                        np.array(collision_id),
                        np.array(cand)
                    )
                    if dist < best_dist:
                        best_dist = dist
                        best_cand = cand

                if best_cand:
                    reassignment[item_idx] = best_cand
                    remaining_candidates.remove(best_cand)
                    used_ids.add(best_cand)

            return reassignment

        # Compute cost matrix using continuous residual Euclidean distance (non-degenerate per item)
        cost_matrix = self.compute_residual_cost_matrix(reassign_indices, candidates)
        if cost_matrix is None:
            # Fallback when model/latents are unavailable (standalone CLI without checkpoint)
            cost_matrix = np.zeros((len(reassign_indices), len(candidates)))
            for i, _ in enumerate(reassign_indices):
                for j, cand_id in enumerate(candidates):
                    cost_matrix[i, j] = self.compute_id_distance(
                        np.array(collision_id),
                        np.array(cand_id)
                    )

        # Convert to torch and run log-stabilized rectangular Sinkhorn-Knopp
        cost_tensor = torch.tensor(cost_matrix, dtype=torch.float32, device=self.device)
        cost_scale = float(np.median(cost_matrix - cost_matrix.min())) if cost_matrix.size > 0 else 1.0
        reg = max(0.05, 0.1 * cost_scale)
        transport_plan = self.sinkhorn_algorithm(cost_tensor, n_iters=100, reg=reg)

        # Conflict-free greedy one-to-one matching from transport plan (descending probability)
        plan_np = transport_plan.detach().cpu().numpy()
        flat_order = np.argsort(-plan_np, axis=None)
        n_rows, n_cols = plan_np.shape
        matched_cand_for_row: Dict[int, int] = {}
        used_cols = set()
        for flat_idx in flat_order:
            r = int(flat_idx // n_cols)
            c = int(flat_idx % n_cols)
            if r in matched_cand_for_row or c in used_cols:
                continue
            cand_id = candidates[c]
            if cand_id in used_ids:
                continue
            matched_cand_for_row[r] = c
            used_cols.add(c)
            if len(matched_cand_for_row) == n_rows:
                break

        # Create reassignment dictionary and update used_ids
        reassignment = {}
        assigned_candidates = set()
        failed_items = []

        for i, item_idx in enumerate(reassign_indices):
            new_id = None

            if i in matched_cand_for_row:
                cand_idx = matched_cand_for_row[i]
                candidate_id = candidates[cand_idx]
                if candidate_id not in assigned_candidates and candidate_id not in used_ids:
                    new_id = candidate_id
                    assigned_candidates.add(candidate_id)

            # If Sinkhorn assignment failed, try to find alternative
            if new_id is None:
                # Try to find nearby alternative
                alt_id = self._find_alternative_id(
                    collision_id, used_ids, assigned_candidates, codebook_sizes
                )
                if alt_id:
                    new_id = alt_id
                    assigned_candidates.add(alt_id)

            # If still no ID found, mark for fallback
            if new_id is None:
                failed_items.append(item_idx)
            else:
                reassignment[item_idx] = new_id
                used_ids.add(new_id)  # Update used_ids immediately

        # Handle failed items with fallback
        if len(failed_items) > 0:
            self.logger.warning(
                f"  {len(failed_items)} items failed Sinkhorn assignment, using fallback"
            )
            for item_idx in failed_items:
                fallback_id = self._find_any_unused_id(used_ids, codebook_sizes)
                if fallback_id:
                    reassignment[item_idx] = fallback_id
                    used_ids.add(fallback_id)
                else:
                    self.logger.error(f"  Cannot find unused ID for item {item_idx}!")

        return reassignment

    def _find_alternative_id(
        self,
        target_id: Tuple[int, ...],
        used_ids: set,
        assigned_candidates: set,
        codebook_sizes: Optional[List[int]] = None
    ) -> Optional[Tuple[int, ...]]:
        """Find an alternative unused ID."""
        if codebook_sizes is None:
            codebook_sizes = [256] * self.n_layers

        # Try modifying each layer
        for layer in range(self.n_layers - 1, -1, -1):
            codebook_size = codebook_sizes[layer]
            for new_value in range(codebook_size):
                if new_value == target_id[layer]:
                    continue

                candidate = list(target_id)
                candidate[layer] = new_value
                candidate_tuple = tuple(candidate)

                if candidate_tuple not in used_ids and candidate_tuple not in assigned_candidates:
                    return candidate_tuple

        return None

    def _find_any_unused_id(
        self,
        used_ids: set,
        codebook_sizes: Optional[List[int]] = None
    ) -> Optional[Tuple[int, ...]]:
        """
        Find any unused ID (fallback).
        Uses systematic search if random search fails.
        """
        if codebook_sizes is None:
            codebook_sizes = [256] * self.n_layers


        # Strategy 1: Random search (fast)
        max_random_attempts = 10000
        for _ in range(max_random_attempts):
            candidate = tuple(random.randint(0, codebook_sizes[i] - 1) for i in range(self.n_layers))
            if candidate not in used_ids:
                return candidate

        # Strategy 2: Systematic search (slower but guaranteed to find if exists)
        self.logger.warning("  Random search failed, trying systematic search...")

        # Calculate total combinations
        total_combinations = 1
        for size in codebook_sizes:
            total_combinations *= size

        # Try all combinations systematically
        # Start from a random offset to avoid always using the same IDs
        offset = random.randint(0, min(codebook_sizes) - 1)
        max_systematic = min(100000, total_combinations)  # Limit systematic search

        for attempt in range(max_systematic):
            # Generate candidate using mixed-radix base conversion
            num = (offset + attempt) % total_combinations
            candidate = []
            temp = num
            for layer_idx in range(self.n_layers):
                candidate.append(temp % codebook_sizes[layer_idx])
                temp //= codebook_sizes[layer_idx]
            candidate_tuple = tuple(candidate)

            if candidate_tuple not in used_ids:
                return candidate_tuple

        # Strategy 3: Last resort - increment from a known ID
        self.logger.warning("  Systematic search limited, trying increment strategy...")

        # Try incrementing from existing IDs
        for base_id in list(used_ids)[:1000]:  # Try first 1000 used IDs
            base_list = list(base_id)
            for layer in range(self.n_layers):
                codebook_size = codebook_sizes[layer]
                for offset in [1, -1, 2, -2, 3, -3]:
                    new_val = (base_list[layer] + offset) % codebook_size
                    if new_val != base_list[layer]:
                        candidate = base_list.copy()
                        candidate[layer] = new_val
                        candidate_tuple = tuple(candidate)
                        if candidate_tuple not in used_ids:
                            return candidate_tuple

        # If all strategies fail, return None (shouldn't happen in practice)
        self.logger.error(f"  Cannot find unused ID! Used IDs: {len(used_ids)}, Total possible: {total_combinations}")
        return None

    def _fallback_reassign(
        self,
        collision_id: Tuple[int, ...],
        item_indices: List[int],
        used_ids: set,
        codebook_sizes: Optional[List[int]] = None
    ) -> Dict[int, Tuple[int, ...]]:
        """Fallback reassignment when no nearby candidates found."""
        if codebook_sizes is None:
            codebook_sizes = [256] * self.n_layers

        reassignment = {}

        for item_idx in item_indices:
            new_id = self._find_any_unused_id(used_ids, codebook_sizes)
            if new_id:
                reassignment[item_idx] = new_id
                used_ids.add(new_id)
            else:
                self.logger.error(f"  Cannot find unused ID for item {item_idx}!")

        return reassignment

    def reassign_all(self, codebook_sizes: Optional[List[int]] = None, max_iterations: int = 10) -> np.ndarray:
        """
        Reassign all colliding IDs iteratively until 100% uniqueness.

        Args:
            codebook_sizes: List of codebook sizes per layer (if None, uses uniform 256)
            max_iterations: Maximum number of iterations

        Returns:
            new_semantic_ids: Reassigned semantic IDs (n_items, n_layers)
        """
        if codebook_sizes is None:
            codebook_sizes = [256] * self.n_layers

        self.logger.info("Starting ID reassignment (iterative until 100% unique)...")
        self.logger.info(f"  Codebook sizes: {codebook_sizes}")

        # Initialize new IDs with original IDs
        new_semantic_ids = self.semantic_ids.copy()

        # Iterate until 100% uniqueness
        iteration = 0
        total_reassigned = 0

        while iteration < max_iterations:
            iteration += 1
            self.logger.info(f"\n  Iteration {iteration}/{max_iterations}:")

            id_to_items = self._group_ids(new_semantic_ids)
            collisions = {sid: rows.copy() for sid, rows in id_to_items.items() if len(rows) > 1}

            if len(collisions) == 0:
                self.logger.info(f"  ✓ No collisions found! 100% unique achieved.")
                break

            n_collision_groups = len(collisions)
            n_items_in_collisions = sum(len(indices) for indices in collisions.values())

            self.logger.info(f"  Found {n_collision_groups} collision groups ({n_items_in_collisions} items)")

            # Build real-time used_ids set (all currently used IDs)
            used_ids = set(id_to_items)

            # Reassign each collision group
            iteration_reassigned = 0

            # Sort by collision size (largest first) to handle big groups first
            sorted_collisions = sorted(
                collisions.items(),
                key=lambda x: len(x[1]),
                reverse=True
            )

            for collision_id, item_indices in tqdm(
                sorted_collisions,
                desc=f"  Reassigning iteration {iteration}",
                leave=False
            ):
                # Reassign (one item keeps collision_id, so collision_id remains in used_ids)
                reassignment = self.reassign_collision_group(
                    collision_id,
                    item_indices,
                    used_ids,  # Pass real-time used_ids
                    codebook_sizes
                )

                # Apply reassignment and update data structures
                for item_idx, new_id in reassignment.items():
                    old_id = tuple(new_semantic_ids[item_idx])
                    if item_idx in id_to_items[old_id]:
                        id_to_items[old_id].remove(item_idx)
                        if len(id_to_items[old_id]) == 0:
                            used_ids.discard(old_id)
                            del id_to_items[old_id]

                    # Update semantic ID
                    new_semantic_ids[item_idx] = np.array(new_id)

                    # Update used_ids
                    used_ids.add(new_id)

                    # Update id_to_items mapping
                    id_to_items[new_id].append(item_idx)

                    iteration_reassigned += 1
                    total_reassigned += 1

            self.logger.info(f"  Reassigned {iteration_reassigned} items in this iteration")

            # Verify current uniqueness
            new_id_tuples = [tuple(sid) for sid in new_semantic_ids]
            n_unique = len(set(new_id_tuples))
            uniqueness_rate = n_unique / len(new_id_tuples)

            self.logger.info(f"  Current uniqueness: {n_unique}/{len(new_id_tuples)} ({uniqueness_rate:.2%})")

            # Check if 100% unique
            if n_unique == len(new_semantic_ids):
                self.logger.info(f"  ✓ 100% uniqueness achieved!")
                break

        # Final verification
        final_id_tuples = [tuple(sid) for sid in new_semantic_ids]
        final_unique = len(set(final_id_tuples))
        final_uniqueness_rate = final_unique / len(final_id_tuples)

        if final_unique < len(new_semantic_ids):
            remaining_collisions = len(final_id_tuples) - final_unique
            self.logger.warning(
                f"  ⚠️  Still {remaining_collisions} collisions after {iteration} iterations!"
            )
            self.logger.warning(f"  Final uniqueness: {final_uniqueness_rate:.2%}")

            # One more aggressive pass
            self.logger.info("  Attempting final aggressive reassignment...")
            new_semantic_ids = self._aggressive_reassign(
                new_semantic_ids, codebook_sizes
            )

            # Final check
            final_id_tuples = [tuple(sid) for sid in new_semantic_ids]
            final_unique = len(set(final_id_tuples))
            final_uniqueness_rate = final_unique / len(final_id_tuples)

            if final_unique == len(new_semantic_ids):
                self.logger.info(f"  ✓ 100% uniqueness achieved after aggressive reassignment!")
            else:
                self.logger.error(
                    f"  ❌ Failed to achieve 100% uniqueness: {final_uniqueness_rate:.2%}"
                )
        else:
            self.logger.info(f"  ✓ Final uniqueness: {final_unique}/{len(new_semantic_ids)} (100%)")

        self.logger.info(f"\n  Total items reassigned: {total_reassigned}")

        return new_semantic_ids

    def _aggressive_reassign(
        self,
        semantic_ids: np.ndarray,
        codebook_sizes: Optional[List[int]] = None
    ) -> np.ndarray:
        """Aggressive reassignment: assign any unused IDs."""
        if codebook_sizes is None:
            codebook_sizes = [256] * self.n_layers

        new_semantic_ids = semantic_ids.copy()
        groups = self._group_ids(new_semantic_ids)
        used_ids = set(groups)
        collisions = {sid: rows for sid, rows in groups.items() if len(rows) > 1}

        self.logger.info(f"  Aggressive reassignment: {len(collisions)} collision groups")

        for collision_id, item_indices in collisions.items():
            # Keep first item, reassign others
            for item_idx in item_indices[1:]:
                # Find any unused ID
                new_id = self._find_any_unused_id(used_ids, codebook_sizes)
                if new_id:
                    new_semantic_ids[item_idx] = np.array(new_id)
                    used_ids.add(new_id)
                else:
                    self.logger.error(f"  Cannot find unused ID for item {item_idx}!")

        return new_semantic_ids


@torch.no_grad()
def encode_items(model, content, collab, batch_size):
    model.eval()
    return torch.cat([model.encode(x, y) for x, y in
                      zip(content.split(batch_size), collab.split(batch_size))])


@torch.no_grad()
def initialize(model, residual, size):
    residual = residual.cpu()
    for layer in model.quantizers:
        km = KMeans(n_clusters=size, n_init=10, random_state=42).fit(residual.numpy())
        centers = torch.from_numpy(km.cluster_centers_)
        layer.embedding.copy_(centers)
        layer.embed_avg.copy_(centers)
        layer.cluster_size.fill_(1)
        if hasattr(layer, "_initialized"):
            layer._initialized.fill_(True)
        residual -= centers[torch.from_numpy(km.labels_).long()]


def layer_weights(category, profile="auto"):
    # Official training scripts share settings within each pair of categories.
    if profile == "auto":
        if category in ("Sports_and_Outdoors", "CDs_and_Vinyl"):
            profile = "sports"
        elif category in ("Beauty", "Toys_and_Games"):
            profile = "beauty"
    if profile == "sports":
        return profile, [.15, .25, .35], [.15, .25, .35]
    if profile == "beauty":
        return profile, [0., .25, .45], [.1, .25, .35]
    raise ValueError(f"{category}: set --prism_weight_profile=beauty or --prism_weight_profile=sports")


def fit_quantizer(content, collab, tags, tables, popularity, cfg, log, beta, delta):
    device, size = cfg["device"], cfg["codebook_size"]
    epochs, batch_size = cfg["prism_epochs"], cfg["prism_batch_size"]
    content, collab, tags, popularity = [x.to(device) for x in (content, collab, tags, popularity)]
    tables = [x.to(device) for x in tables]
    net = PRISM(n_embed_per_layer=[size]*3, num_classes_per_layer=list(map(len, tables))).to(device)
    sample = torch.randperm(len(content), device=device)[:8192]
    initialize(net, encode_items(net, content[sample], collab[sample], 1024), size)
    criterion = PRISMTotalLoss(
        lambda_content=1., lambda_collab=1., use_dual_decoder=True, tag_embed_dim=768,
        codebook_dim=32, beta_weights=beta, gamma_weights=[.5, .5, .3],
        delta_weight=.25, delta_weights=delta, commitment_weight=.25,
        use_gate_supervision=True, gate_supervision_weight=.8, gate_diversity_weight=2.,
        gate_target_std=.2, n_layers=3, ignore_index=0).to(device)
    curriculum = Curriculum(epochs)
    curriculum.config["n_embed"] = size
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["prism_lr"], weight_decay=1e-4)
    batches_per_epoch = math.ceil(len(content) / batch_size) - int(len(content) % batch_size == 1)
    steps = epochs * batches_per_epoch
    warmup = int(steps * .1)

    def lr_factor(step):
        if step < warmup:
            return step / warmup
        return .01 + .495 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    best, best_class, stale = math.inf, math.inf, 0
    for epoch in range(1, epochs+1):
        net.train()
        metrics = Counter()
        weights = curriculum._get_loss_weights(epoch)
        batches = list(torch.randperm(len(content), device=device).split(batch_size))
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2:] = [torch.cat(batches[-2:])]
        for idx in batches:
            x, y, target = content[idx], collab[idx], tags[idx]
            out = net(x, y, temperature=.2, return_codes=True)
            loss, stats = criterion(
                pred_content=out["content_recon"], target_content=x,
                pred_collab=out["collab_recon"], target_collab=y,
                tag_embeddings_per_layer=[t[1:] for t in tables], codebooks=net.get_codebooks(),
                encoding_indices_per_layer=out["encoding_indices"], n_embed_per_layer=[size]*3,
                predictions_per_layer=out["predictions"], targets_per_layer=list(target.T),
                masks_per_layer=list(target.T.ne(0)), commitment_loss=out["codebook_loss"],
                gate_values=out["gate_values"], popularity_scores=popularity[idx],
                weighted_collab_target=out["weighted_collab_emb"], loss_weights=weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("PRISM tokenizer loss is nonfinite")
            optimizer.zero_grad()
            criterion.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            metrics.update(stats)
            metrics.update({f"perplexity_layer{i+1}": float(v) for i, v in enumerate(out["perplexities"])})
        average = {k: v / len(batches) for k, v in metrics.items()}
        curriculum.prev_epoch_metrics = average
        curriculum._update_perplexity_guard(average)
        score = average["total_loss"]
        log(f"[PRISM] tokenizer epoch {epoch} {weights['stage']} loss={score:.5f}")
        if score < best - 1e-5:
            best, stale = score, 0
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        elif average["class_total"] < best_class - 1e-5:
            best_class = average["class_total"]
            stale = max(0, stale - 1)
        elif epoch > 8:
            stale += 1
        if curriculum.perplexity_collapse_epochs >= 3:
            stale = max(0, stale - 1)
        elif stale >= 30:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        z = encode_items(net, content, collab, batch_size)
        # Upstream exports predicted tags before reassignment and code vectors after it.
        indices, predictions = [], []
        for batch in z.split(batch_size):
            _, quantized, raw, _, _ = net.quantize(batch)
            indices.append(torch.stack(raw, dim=1))
            predictions.append(torch.stack([x.argmax(1) for x in net.classify(quantized)], dim=1))
        codes = torch.cat(indices)
        books = torch.stack(net.get_codebooks())
        solver = SinkhornIDReassigner(codes, z, books)
        codes = torch.as_tensor(solver.reassign_all([size]*3), dtype=torch.long)
        if len(codes.unique(dim=0)) != len(content):
            raise RuntimeError("Sinkhorn did not produce unique three-layer IDs.")
        return codes, books.cpu(), torch.cat(predictions).cpu()


def prepare(dataset, cfg, log):
    profile, beta, delta = layer_weights(cfg["category"], cfg["prism_weight_profile"])
    n, size = dataset.n_items - 1, cfg["codebook_size"]
    if not size <= n <= size**3:
        raise ValueError("PRISM requires codebook_size <= item count <= codebook_size**3.")
    if min(cfg[k] for k in ("lightgcn_epochs", "prism_epochs", "lightgcn_batch_size")) < 1 or cfg["prism_batch_size"] < 2:
        raise ValueError("Invalid PRISM training duration or batch size.")
    root = Path(dataset.processed_dir) / "PRISM"
    root.mkdir(parents=True, exist_ok=True)
    ids = list(dataset.id_mapping["id2item"][1:])

    def cached(name, build):
        path = root / (name + ".pt")
        if path.exists():
            data = torch.load(path, map_location="cpu", weights_only=True)
            if data["items"] == ids:
                log(f"[PRISM] Loaded {path.name}")
                return data["value"]
        # Cache hits must not change initialization of the following stage.
        py_state, np_state = random.getstate(), np.random.get_state()
        try:
            device = torch.device(cfg["device"])
            devices = [device] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                seed = int(cfg["rand_seed"])
                torch.random.default_generator.manual_seed(seed)
                if devices:
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed)
                random.seed(seed)
                np.random.seed(seed)
                value = build()
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
        with NamedTemporaryFile(dir=root, delete=False) as f:
            try:
                torch.save({"items": ids, "value": value}, f)
                f.flush()
                os.replace(f.name, path)
            finally:
                Path(f.name).unlink(missing_ok=True)
        return value

    encoder = cfg["text_feature_extractor"].replace("/", "-")
    content, tags, tables = cached(f"text_{encoder}", lambda: encode_metadata(dataset, cfg))
    edges, popularity = training_graph(dataset)
    graph_key = f"{cfg['rand_seed']}_{cfg['lightgcn_epochs']}_{cfg['lightgcn_batch_size']}_{cfg['lightgcn_lr']}"
    collab = cached(f"gcn_{graph_key}", lambda: fit_graph(dataset, edges, cfg, log))
    key = f"{profile}_{size}_{cfg['prism_epochs']}_{cfg['prism_batch_size']}_{cfg['prism_lr']}"
    codes, books, predicted = cached(f"sid_{encoder}_{graph_key}_{key}", lambda: fit_quantizer(
        content, collab, tags, tables, popularity, cfg, log, beta, delta))
    return dict(content=content, collab=collab, tags=predicted, codes=codes, books=books)
