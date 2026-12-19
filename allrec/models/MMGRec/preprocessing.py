"""Graph representation learning and Graph RQ-VAE for MMGRec.

This module deliberately uses only PyTorch.  The original implementation uses
``torch_geometric.nn.SAGEConv``; the mean GraphSAGE update from the paper is
small enough to implement directly and doing so avoids changing AllRec's
environment.
"""

from __future__ import annotations

from contextlib import contextmanager
import random
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


LogFn = Callable[[str], None]


@contextmanager
def isolated_random_state(seed: int):
    """Seed preprocessing without changing subsequent generator randomness.

    Restore Python, NumPy, CPU and CUDA RNGs even if preprocessing fails.
    Explicitly list devices because torch.manual_seed seeds every CUDA device.
    """
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def build_train_graph(dataset) -> Tuple[torch.Tensor, Dict[int, set], np.ndarray]:
    """Build edges from every user's leave-two-out training prefix.

    ``AbstractDataset._leave_one_out`` omits users with at most three events
    from its train Dataset because they cannot form a next-item training row.
    A three-event user still has one legitimate graph-training interaction,
    however, so the graph must be derived from ``all_item_seqs`` directly.
    """
    if not hasattr(dataset, "all_item_seqs"):
        raise ValueError("MMGRec requires dataset.all_item_seqs.")

    edges: List[Tuple[int, int]] = []
    positives: Dict[int, set] = {}
    popularity = np.zeros(dataset.n_items, dtype=np.int64)
    for raw_user, full_sequence in dataset.all_item_seqs.items():
        user_id = dataset.user2id[raw_user]
        user_items = positives.setdefault(user_id, set())
        for raw_item in full_sequence[:-2]:
            item_id = dataset.item2id[raw_item]
            edges.append((user_id, item_id))
            user_items.add(item_id)
            popularity[item_id] += 1

    if not edges:
        raise ValueError("MMGRec found no interactions in the training split.")
    return torch.tensor(edges, dtype=torch.long), positives, popularity


class MeanSAGEConv(nn.Module):
    """Mean-neighbour GraphSAGE affine update."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.self_linear = nn.Linear(in_dim, out_dim, bias=False)
        self.neighbor_linear = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor):
        aggregated = x.new_zeros(x.size(0), x.size(1))
        aggregated.index_add_(0, dst, x[src])
        degree = x.new_zeros(x.size(0))
        degree.index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        aggregated = aggregated / degree.clamp_min(1).unsqueeze(-1)
        return self.self_linear(x) + self.neighbor_linear(aggregated) + self.bias


class GraphFusion(nn.Module):
    """Fuse image/text features and collaborative signals on a bipartite graph."""

    def __init__(
        self,
        multimodal_features: torch.Tensor,
        n_users: int,
        embedding_dim: int,
        first_dropout: float,
        second_dropout: float,
    ):
        super().__init__()
        self.n_users = n_users
        self.n_items = multimodal_features.size(0)
        self.register_buffer("multimodal_features", multimodal_features)
        self.multimodal_projection = nn.Linear(
            multimodal_features.size(1), embedding_dim, bias=False
        )
        self.item_cf_embedding = nn.Embedding(self.n_items, embedding_dim, padding_idx=0)
        self.user_embedding = nn.Embedding(n_users, embedding_dim * 2, padding_idx=0)
        self.layers = nn.ModuleList([
            MeanSAGEConv(embedding_dim * 2, embedding_dim * 2),
            MeanSAGEConv(embedding_dim * 2, embedding_dim),
        ])
        self.first_dropout = float(first_dropout)
        self.second_dropout = float(second_dropout)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.multimodal_projection.weight)
        nn.init.xavier_uniform_(self.item_cf_embedding.weight)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        with torch.no_grad():
            self.item_cf_embedding.weight[0].zero_()
            self.user_embedding.weight[0].zero_()
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.self_linear.weight)
            nn.init.xavier_uniform_(layer.neighbor_linear.weight)

    def forward(self, positive_edges: torch.Tensor):
        modal = self.multimodal_projection(self.multimodal_features)
        item_x = torch.cat([modal, self.item_cf_embedding.weight], dim=-1)
        x = torch.cat([self.user_embedding.weight, item_x], dim=0)

        users = positive_edges[:, 0]
        items = positive_edges[:, 1] + self.n_users
        src = torch.cat([users, items], dim=0)
        dst = torch.cat([items, users], dim=0)
        # ``F.leaky_relu`` is called without an explicit slope in the released
        # implementation, whose PyTorch default is 0.01.
        x = F.leaky_relu(self.layers[0](x, src, dst), negative_slope=0.01)
        x = F.dropout(x, p=self.first_dropout, training=self.training)
        x = self.layers[1](x, src, dst)
        x = F.dropout(x, p=self.second_dropout, training=self.training)
        return x[: self.n_users], x[self.n_users :]


def _sample_negatives(
    edges: torch.Tensor,
    positives: Dict[int, set],
    n_items: int,
    ratio: int,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample distinct unseen items (never padding) for every positive edge."""
    for user_id in torch.unique(edges[:, 0]).tolist():
        n_available = n_items - 1 - len(positives[int(user_id)])
        if n_available < ratio:
            raise ValueError(
                f"User {user_id} has only {n_available} unseen items, but "
                f"graph_negative_ratio={ratio} requires distinct negatives."
            )
    sampled_users = []
    sampled_positives = []
    sampled_negatives = []
    # The released code uses ``np.random.choice(..., replace=False)`` for each
    # positive. Rejection sampling keeps the same semantics without allocating
    # a dense user-item matrix.
    for user_tensor, positive_tensor in edges:
        user_id = int(user_tensor)
        positive_item = int(positive_tensor)
        chosen = set()
        while len(chosen) < ratio:
            candidate = int(
                torch.randint(1, n_items, (), generator=generator).item()
            )
            if candidate not in positives[user_id] and candidate not in chosen:
                chosen.add(candidate)
        for negative_item in chosen:
            sampled_users.append(user_id)
            sampled_positives.append(positive_item)
            sampled_negatives.append(negative_item)
    return (
        torch.tensor(sampled_users, dtype=torch.long),
        torch.tensor(sampled_positives, dtype=torch.long),
        torch.tensor(sampled_negatives, dtype=torch.long),
    )


@torch.no_grad()
def _final_graph_representations(model: GraphFusion, edges: torch.Tensor):
    model.eval()
    outputs = [t.detach().cpu() for t in model(edges)]
    for output in outputs:
        output[0].zero_()
    return tuple(outputs)


def train_graph_fusion(
    multimodal_features: np.ndarray,
    dataset,
    config: dict,
    device: torch.device,
    log: LogFn,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Train GraphSAGE with BPR and return padded user/item representations."""
    edges, positives, popularity = build_train_graph(dataset)
    features = torch.as_tensor(multimodal_features, dtype=torch.float32, device=device)
    model = GraphFusion(
        features,
        n_users=dataset.n_users,
        embedding_dim=int(config["graph_embedding_dim"]),
        first_dropout=float(config["graph_first_dropout"]),
        second_dropout=float(config["graph_second_dropout"]),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["graph_lr"]),
        weight_decay=float(config["graph_weight_decay"]),
    )
    edges_device = edges.to(device)
    generator = torch.Generator().manual_seed(int(config["rand_seed"]))
    negative_ratio = int(config["graph_negative_ratio"])
    graph_epochs = int(config["graph_pretrain_epochs"])

    # The official implementation samples five fixed negatives per positive
    # edge once, then shuffles those triples every epoch in batches of 3,000.
    triple_users, triple_pos_items, triple_neg_items = _sample_negatives(
        edges, positives, dataset.n_items, negative_ratio, generator
    )
    n_triples = triple_users.numel()
    bpr_batch_size = int(config["graph_bpr_batch_size"])
    if bpr_batch_size <= 0:
        raise ValueError("graph_bpr_batch_size must be positive.")
    batches_per_epoch = (n_triples + bpr_batch_size - 1) // bpr_batch_size
    accelerator = config.get("accelerator")
    show_progress = accelerator is None or accelerator.is_main_process
    with tqdm(
        total=graph_epochs * batches_per_epoch,
        desc="[MMGRec] GraphSAGE",
        unit="batch",
        disable=not show_progress,
        dynamic_ncols=True,
    ) as graph_progress:
        for epoch in range(graph_epochs):
            total_loss = 0.0
            processed_pairs = 0
            permutation = torch.randperm(n_triples, generator=generator)
            for start in range(0, n_triples, bpr_batch_size):
                indices = permutation[start : start + bpr_batch_size]
                users = triple_users[indices].to(device)
                pos_items = triple_pos_items[indices].to(device)
                neg_items = triple_neg_items[indices].to(device)
                # Recompute graph representations per optimizer update as in the
                # official mini-batch implementation. This also bounds the BPR
                # gather tensors instead of retaining all training triples at once.
                model.train()
                user_repr, item_repr = model(edges_device)
                positive_scores = (user_repr[users] * item_repr[pos_items]).sum(dim=-1)
                negative_scores = (user_repr[users] * item_repr[neg_items]).sum(dim=-1)
                loss = -F.logsigmoid(positive_scores - negative_scores).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                batch_pairs = users.numel()
                total_loss += loss.detach().item() * batch_pairs
                processed_pairs += batch_pairs
                graph_progress.update(1)
            average_loss = total_loss / max(1, processed_pairs)
            graph_progress.set_postfix(
                epoch=f"{epoch + 1}/{graph_epochs}",
                bpr_loss=f"{average_loss:.6f}",
            )
            if epoch == 0 or (epoch + 1) % max(1, graph_epochs // 10) == 0:
                log(
                    f"[MMGRec][GraphSAGE] epoch {epoch + 1}/{graph_epochs}, "
                    f"BPR loss={average_loss:.6f}"
                )

    user_repr, item_repr = _final_graph_representations(model, edges_device)
    return user_repr, item_repr, popularity


class ResidualVectorQuantizer(nn.Module):
    def __init__(self, n_levels: int, codebook_size: int, latent_dim: int):
        super().__init__()
        self.n_levels = n_levels
        self.codebooks = nn.ModuleList()
        for _ in range(n_levels):
            # Match the official create-then-initialize order for each level,
            # not just its distribution, so equal seeds give equal RQ weights.
            codebook = nn.Embedding(codebook_size, latent_dim)
            nn.init.uniform_(
                codebook.weight,
                -1.0 / max(1, codebook_size),
                1.0 / max(1, codebook_size),
            )
            self.codebooks.append(codebook)

    def forward(self, z: torch.Tensor):
        residual = z
        quantized_sum = torch.zeros_like(z)
        codebook_loss = z.new_zeros(())
        commitment_loss = z.new_zeros(())
        all_codes = []
        for codebook in self.codebooks:
            distances = (
                residual.pow(2).sum(dim=1, keepdim=True)
                - 2 * residual @ codebook.weight.t()
                + codebook.weight.pow(2).sum(dim=1).unsqueeze(0)
            )
            codes = distances.argmin(dim=1)
            selected = codebook(codes)
            codebook_loss = codebook_loss + F.mse_loss(selected, residual.detach())
            commitment_loss = commitment_loss + F.mse_loss(residual, selected.detach())
            quantized_sum = quantized_sum + selected
            # Keep the residual hierarchy differentiable, matching the
            # level-wise commitment terms in paper Eq. (10).
            residual = residual - selected
            all_codes.append(codes)
        straight_through = z + (quantized_sum - z).detach()
        return straight_through, torch.stack(all_codes, dim=1), codebook_loss, commitment_loss


class RQVAE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, n_levels: int, codebook_size: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, latent_dim)
        )
        self.quantizer = ResidualVectorQuantizer(n_levels, codebook_size, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.Sigmoid(), nn.Linear(hidden_dim, input_dim)
        )
        # The official RQ-VAE leaves Linear weights and biases at PyTorch's
        # defaults; only the quantizer codebooks have a custom initialization.

    def forward(self, inputs: torch.Tensor):
        latent = self.encoder(inputs)
        quantized, codes, codebook_loss, commitment_loss = self.quantizer(latent)
        reconstruction = self.decoder(quantized)
        return reconstruction, codes, codebook_loss, commitment_loss


def train_rqvae(
    item_representations: torch.Tensor,
    config: dict,
    device: torch.device,
    log: LogFn,
) -> np.ndarray:
    """Train the three-stage residual quantizer from paper Eq. (6)--(10)."""
    # Exclude padding from RQ-VAE training and add it back only in the caller.
    inputs = item_representations[1:].to(device=device, dtype=torch.float32)
    model = RQVAE(
        input_dim=inputs.size(1),
        hidden_dim=int(config["rqvae_hidden_dim"]),
        latent_dim=int(config["rqvae_latent_dim"]),
        n_levels=int(config["n_semantic_tokens"]),
        codebook_size=int(config["codebook_size"]),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["rqvae_lr"]),
        weight_decay=float(config["rqvae_weight_decay"]),
    )
    beta = float(config["rqvae_commitment_weight"])
    batch_size = int(config["rqvae_batch_size"])
    rqvae_epochs = int(config["rqvae_pretrain_epochs"])
    generator = torch.Generator().manual_seed(int(config["rand_seed"]))

    for epoch in range(rqvae_epochs):
        permutation = torch.randperm(inputs.size(0), generator=generator)
        total_loss = 0.0
        n_batches = 0
        model.train()
        for start in range(0, inputs.size(0), batch_size):
            batch_indices = permutation[start : start + batch_size].to(device)
            batch = inputs[batch_indices]
            reconstruction, _, codebook_loss, commitment_loss = model(batch)
            reconstruction_loss = F.mse_loss(reconstruction, batch)
            loss = reconstruction_loss + codebook_loss + beta * commitment_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().item()
            n_batches += 1
        if epoch == 0 or (epoch + 1) % max(1, rqvae_epochs // 10) == 0:
            log(
                f"[MMGRec][RQ-VAE] epoch {epoch + 1}/{rqvae_epochs}, "
                f"loss={total_loss / max(1, n_batches):.6f}"
            )

    model.eval()
    all_codes = []
    with torch.no_grad():
        for start in range(0, inputs.size(0), batch_size):
            _, codes, _, _ = model(inputs[start : start + batch_size])
            all_codes.append(codes.cpu())
    return torch.cat(all_codes, dim=0).numpy().astype(np.int64)


def append_popularity_tokens(
    semantic_codes: np.ndarray,
    popularity: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Append a 1-based popularity rank within each exact collision group."""
    groups: Dict[Tuple[int, ...], List[int]] = {}
    for item_id, code in enumerate(semantic_codes, start=1):
        groups.setdefault(tuple(int(value) for value in code), []).append(item_id)

    popularity_tokens = np.zeros(len(semantic_codes), dtype=np.int64)
    max_group_size = 0
    for item_ids in groups.values():
        # Descending popularity; item id is the deterministic tie breaker.
        ranked = sorted(item_ids, key=lambda item: (-int(popularity[item]), item))
        max_group_size = max(max_group_size, len(ranked))
        for rank, item_id in enumerate(ranked, start=1):
            popularity_tokens[item_id - 1] = rank
    rec_ids = np.concatenate([semantic_codes + 1, popularity_tokens[:, None]], axis=1)
    return rec_ids, max_group_size
