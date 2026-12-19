"""MGSR multimodal semantic-ID tokenizer.

This is adapted from the authors' ``encoders`` implementation. It keeps the
cross-modal attention, dynamic modality weighting, contrastive alignment and
coarse-to-fine EMA vector quantization, while training on item mini-batches so
the Amazon catalog does not create an all-items squared similarity matrix.
"""

from __future__ import annotations

import math
from itertools import combinations

import torch
import torch.nn as nn
import torch.nn.functional as F


MODALITIES = ("text", "vision")


class CrossModalAttention(nn.Module):
    def __init__(self, text_dim, vision_dim, hidden_dim, num_heads, dropout):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("multimodal_embedding_dim must be divisible by tokenizer_attention_heads")
        self.projections = nn.ModuleDict(
            {
                "text": nn.Linear(text_dim, hidden_dim),
                "vision": nn.Linear(vision_dim, hidden_dim),
            }
        )
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def project(self, text_features, vision_features):
        return {
            "text": self.projections["text"](text_features),
            "vision": self.projections["vision"](vision_features),
        }

    def forward(self, text_features, vision_features, modality_weights):
        projected = self.project(text_features, vision_features)
        sequence = torch.stack([projected[name] for name in MODALITIES], dim=1)
        attended, attention_weights = self.attention(
            sequence,
            sequence,
            sequence,
            need_weights=True,
            average_attn_weights=False,
        )
        attended = self.layer_norm(
            sequence + self.dropout(self.output_projection(attended))
        )
        weights = modality_weights / modality_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)
        return {
            "fused_features": (attended * weights.unsqueeze(-1)).sum(dim=1),
            "attended_features": {
                name: attended[:, index] for index, name in enumerate(MODALITIES)
            },
            "attention_weights": attention_weights,
            "modality_weights": weights,
            "projected_features": projected,
        }


class AdaptiveModalityWeightGenerator(nn.Module):
    def __init__(self, category_dim, hidden_dim=128):
        super().__init__()
        self.weight_generator = nn.Sequential(
            nn.Linear(category_dim + len(MODALITIES) * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, len(MODALITIES)),
        )

    def forward(self, category_features, modality_preferences, modality_qualities):
        values = torch.cat(
            [category_features, modality_preferences, modality_qualities], dim=-1
        )
        return self.weight_generator(values).softmax(dim=-1)


class ContrastiveModalityAlignment(nn.Module):
    def __init__(self, temperature):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, first, second):
        first = F.normalize(first, dim=-1)
        second = F.normalize(second, dim=-1)
        logits = first @ second.transpose(0, 1) / self.temperature
        labels = torch.arange(first.size(0), device=first.device)
        return F.cross_entropy(logits, labels)


class EMAVectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost, decay):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.commitment_cost = float(commitment_cost)
        self.decay = float(decay)
        self.epsilon = 1e-5
        embeddings = torch.empty(self.num_embeddings, self.embedding_dim)
        nn.init.uniform_(embeddings, -1.0 / self.num_embeddings, 1.0 / self.num_embeddings)
        self.register_buffer("embedding", embeddings)
        self.register_buffer("cluster_size", torch.ones(self.num_embeddings))
        self.register_buffer("embed_avg", embeddings.clone())

    def forward(self, inputs):
        flat = inputs.reshape(-1, self.embedding_dim)
        distances = (
            flat.square().sum(dim=1, keepdim=True)
            + self.embedding.square().sum(dim=1).unsqueeze(0)
            - 2 * flat @ self.embedding.transpose(0, 1)
        )
        indices = distances.argmin(dim=1)
        quantized = F.embedding(indices, self.embedding).view_as(inputs)
        if self.training:
            with torch.no_grad():
                counts = torch.bincount(
                    indices, minlength=self.num_embeddings
                ).to(flat.dtype)
                sums = torch.zeros_like(self.embed_avg)
                sums.index_add_(0, indices, flat)
                self.cluster_size.mul_(self.decay).add_(
                    counts, alpha=1.0 - self.decay
                )
                self.embed_avg.mul_(self.decay).add_(
                    sums, alpha=1.0 - self.decay
                )
                total = self.cluster_size.sum()
                normalized = (
                    (self.cluster_size + self.epsilon)
                    / (total + self.num_embeddings * self.epsilon)
                    * total
                )
                self.embedding.copy_(
                    self.embed_avg / normalized.unsqueeze(1).clamp_min(self.epsilon)
                )
        codebook_loss = F.mse_loss(quantized, inputs.detach())
        commitment_loss = F.mse_loss(quantized.detach(), inputs)
        loss = codebook_loss + self.commitment_cost * commitment_loss
        straight_through = inputs + (quantized - inputs).detach()
        return straight_through, loss, indices.view(inputs.shape[:-1])


class HierarchicalQuantizer(nn.Module):
    def __init__(self, input_dim, coarse_size, fine_size, commitment_cost, decay):
        super().__init__()
        self.input_dim = int(input_dim)
        self.coarse_size = int(coarse_size)
        self.fine_size = int(fine_size)
        self.commitment_cost = float(commitment_cost)
        self.decay = float(decay)
        self.epsilon = 1e-5
        self.coarse_projection = nn.Linear(input_dim, input_dim)
        self.fine_projection = nn.Linear(input_dim, input_dim)
        self.coarse_quantizer = EMAVectorQuantizer(
            coarse_size, input_dim, commitment_cost, decay
        )
        fine_codebooks = torch.empty(coarse_size, fine_size, input_dim)
        nn.init.uniform_(fine_codebooks, -1.0 / fine_size, 1.0 / fine_size)
        self.register_buffer("fine_codebooks", fine_codebooks)
        self.register_buffer("fine_cluster_size", torch.ones(coarse_size, fine_size))
        self.register_buffer("fine_embed_avg", fine_codebooks.clone())

    def _quantize_fine(self, fine_features, coarse_indices):
        flat = fine_features.reshape(-1, self.input_dim)
        flat_coarse = coarse_indices.reshape(-1)
        codebooks = self.fine_codebooks[flat_coarse]
        distances = (flat.unsqueeze(1) - codebooks).square().sum(dim=-1)
        fine_indices = distances.argmin(dim=-1)
        row = torch.arange(flat.size(0), device=flat.device)
        quantized = codebooks[row, fine_indices].view_as(fine_features)

        if self.training:
            with torch.no_grad():
                pair_indices = flat_coarse * self.fine_size + fine_indices
                pair_count = self.coarse_size * self.fine_size
                counts = torch.bincount(pair_indices, minlength=pair_count).to(flat.dtype)
                sums = torch.zeros(
                    pair_count,
                    self.input_dim,
                    dtype=flat.dtype,
                    device=flat.device,
                )
                sums.index_add_(0, pair_indices, flat)
                counts = counts.view_as(self.fine_cluster_size)
                sums = sums.view_as(self.fine_embed_avg)
                self.fine_cluster_size.mul_(self.decay).add_(
                    counts, alpha=1.0 - self.decay
                )
                self.fine_embed_avg.mul_(self.decay).add_(
                    sums, alpha=1.0 - self.decay
                )
                self.fine_codebooks.copy_(
                    self.fine_embed_avg
                    / self.fine_cluster_size.unsqueeze(-1).clamp_min(self.epsilon)
                )
        codebook_loss = F.mse_loss(quantized, fine_features.detach())
        commitment_loss = F.mse_loss(quantized.detach(), fine_features)
        loss = codebook_loss + self.commitment_cost * commitment_loss
        straight_through = fine_features + (quantized - fine_features).detach()
        return straight_through, loss, fine_indices.view(fine_features.shape[:-1])

    def forward(self, inputs):
        coarse_features = self.coarse_projection(inputs)
        fine_features = self.fine_projection(inputs)
        _, coarse_loss, coarse_ids = self.coarse_quantizer(coarse_features)
        _, fine_loss, fine_ids = self._quantize_fine(fine_features, coarse_ids)
        return {
            "semantic_ids": torch.stack([coarse_ids, fine_ids], dim=-1),
            "coarse_ids": coarse_ids,
            "fine_ids": fine_ids,
            "coarse_features": coarse_features,
            "fine_features": fine_features,
            "loss": coarse_loss + fine_loss,
        }

    @staticmethod
    def _squared_distances(features, codebook):
        return (
            features.square().sum(dim=1, keepdim=True)
            + codebook.square().sum(dim=1).unsqueeze(0)
            - 2 * features @ codebook.transpose(0, 1)
        ).clamp_min_(0)

    @staticmethod
    def _confidence_order(distances):
        nearest = distances.topk(min(2, distances.size(1)), largest=False).values
        if nearest.size(1) == 1:
            return torch.arange(distances.size(0))
        # Assign the least ambiguous items first when a code has limited capacity.
        margins = nearest[:, 1] - nearest[:, 0]
        return margins.argsort(descending=True)

    @torch.no_grad()
    def assign_unique_codes(self, coarse_features, fine_features):
        """Assign a unique hierarchical code pair to every catalog item.

        Nearest trained codebooks provide the preference order. Coarse buckets
        are capacity-balanced and each fine code is used at most once inside a
        bucket, so the resulting pair is collision-free while remaining close
        to the learned quantizer under a deterministic greedy assignment.
        """
        assignment_device = self.coarse_quantizer.embedding.device
        coarse_features = coarse_features.detach().to(
            device=assignment_device, dtype=torch.float32
        )
        fine_features = fine_features.detach().to(
            device=assignment_device, dtype=torch.float32
        )
        if coarse_features.shape != fine_features.shape:
            raise ValueError(
                "MGSR coarse/fine assignment features must have identical shapes."
            )
        item_count = coarse_features.size(0)
        capacity = self.coarse_size * self.fine_size
        if item_count > capacity:
            raise ValueError(
                "MGSR cannot create collision-free two-level semantic IDs: "
                f"{item_count} items exceed capacity {capacity}."
            )
        if item_count == 0:
            return torch.empty((0, 2), dtype=torch.long)
        if not torch.isfinite(coarse_features).all() or not torch.isfinite(
            fine_features
        ).all():
            raise ValueError("MGSR semantic assignment features contain NaN or Inf.")

        coarse_codebook = self.coarse_quantizer.embedding.detach().float()
        coarse_distances = self._squared_distances(
            coarse_features, coarse_codebook
        )
        coarse_preferences = coarse_distances.argsort(dim=1).cpu()
        coarse_order = self._confidence_order(coarse_distances).cpu()
        coarse_capacity = math.ceil(item_count / self.coarse_size)
        remaining = torch.full(
            (self.coarse_size,), coarse_capacity, dtype=torch.long
        )
        coarse_ids = torch.full((item_count,), -1, dtype=torch.long)
        for item_index in coarse_order.tolist():
            for code in coarse_preferences[item_index].tolist():
                if remaining[code] > 0:
                    coarse_ids[item_index] = code
                    remaining[code] -= 1
                    break
        if (coarse_ids < 0).any():
            raise RuntimeError("MGSR failed to assign a capacity-safe coarse code.")

        fine_codebooks = self.fine_codebooks.detach().float()
        fine_ids = torch.full((item_count,), -1, dtype=torch.long)
        for coarse_id in coarse_ids.unique(sorted=True).tolist():
            item_indices = torch.where(coarse_ids == coarse_id)[0]
            device_indices = item_indices.to(assignment_device)
            distances = self._squared_distances(
                fine_features[device_indices], fine_codebooks[coarse_id]
            )
            preferences = distances.argsort(dim=1).cpu()
            assignment_order = self._confidence_order(distances).cpu()
            used = torch.zeros(self.fine_size, dtype=torch.bool)
            for local_index in assignment_order.tolist():
                for code in preferences[local_index].tolist():
                    if not used[code]:
                        fine_ids[item_indices[local_index]] = code
                        used[code] = True
                        break
        if (fine_ids < 0).any():
            raise RuntimeError("MGSR failed to assign a unique fine code.")

        semantic_ids = torch.stack([coarse_ids, fine_ids], dim=-1)
        if semantic_ids.unique(dim=0).size(0) != item_count:
            raise RuntimeError("MGSR semantic-ID collision resolution failed.")
        return semantic_ids


class MultimodalSemanticIDTokenizer(nn.Module):
    """Text/image fusion and hierarchical semantic-ID generation."""

    def __init__(self, config, text_dim, vision_dim, n_categories):
        super().__init__()
        hidden_dim = int(config["multimodal_embedding_dim"])
        category_dim = int(config["category_feature_dim"])
        self.category_embedding = nn.Embedding(
            max(1, int(n_categories)), category_dim, padding_idx=0
        )
        self.cross_modal_attention = CrossModalAttention(
            text_dim=text_dim,
            vision_dim=vision_dim,
            hidden_dim=hidden_dim,
            num_heads=int(config["tokenizer_attention_heads"]),
            dropout=float(config["tokenizer_dropout"]),
        )
        self.quality_estimators = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())
                for name in MODALITIES
            }
        )
        self.modality_weight_generator = AdaptiveModalityWeightGenerator(category_dim)
        self.alignment = ContrastiveModalityAlignment(
            config["alignment_temperature"]
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=int(config["tokenizer_attention_heads"]),
            dim_feedforward=hidden_dim * 2,
            dropout=float(config["tokenizer_dropout"]),
            batch_first=True,
        )
        self.semantic_transform = nn.TransformerEncoder(layer, num_layers=1)
        self.quantizer = HierarchicalQuantizer(
            input_dim=hidden_dim,
            coarse_size=int(config["coarse_vocab_size"]),
            fine_size=int(config["fine_vocab_size"]),
            commitment_cost=float(config["vq_commitment_cost"]),
            decay=float(config["vq_decay"]),
        )

    def forward(self, text_features, vision_features, category_ids):
        projected = self.cross_modal_attention.project(text_features, vision_features)
        qualities = torch.cat(
            [self.quality_estimators[name](projected[name]) for name in MODALITIES],
            dim=-1,
        )
        preferences = torch.full_like(qualities, 1.0 / len(MODALITIES))
        category_features = self.category_embedding(category_ids)
        weights = self.modality_weight_generator(
            category_features, preferences, qualities
        )
        attention = self.cross_modal_attention(
            text_features, vision_features, weights
        )
        pair_losses = [
            self.alignment(
                attention["attended_features"][first],
                attention["attended_features"][second],
            )
            for first, second in combinations(MODALITIES, 2)
        ]
        alignment_loss = torch.stack(pair_losses).mean()
        transformed = self.semantic_transform(
            attention["fused_features"].unsqueeze(1)
        ).squeeze(1)
        quantized = self.quantizer(transformed)
        return {
            **attention,
            **quantized,
            "alignment_loss": alignment_loss,
            "quantization_loss": quantized["loss"],
            "loss": alignment_loss + quantized["loss"],
        }
