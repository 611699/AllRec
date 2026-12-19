"""HM4SR adapted to AllRec's model interface.

This implementation follows the WWW 2025 paper and the authors' released
RecBole code: Interactive MoE, Temporal MoE, three modality-specific sequence
encoders, and the CP/IDCL/PCL auxiliary objectives.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


@dataclass
class HM4SROutput:
    loss: Optional[torch.Tensor] = None
    main_loss: Optional[torch.Tensor] = None
    category_loss: Optional[torch.Tensor] = None
    id_contrastive_loss: Optional[torch.Tensor] = None
    placeholder_contrastive_loss: Optional[torch.Tensor] = None
    scores: Optional[torch.Tensor] = None


class InteractiveMoE(nn.Module):
    """Paper equations (7)-(10): cross-modal experts with modality gates."""

    def __init__(self, hidden_size: int, expert_count: int, initial_weights):
        super().__init__()
        self.hidden_size = hidden_size
        self.experts = nn.ModuleList(
            [nn.Linear(3 * hidden_size, 3 * hidden_size) for _ in range(expert_count)]
        )
        self.gates = nn.ModuleList(
            [nn.Linear(hidden_size, expert_count) for _ in range(3)]
        )
        initial = torch.as_tensor(initial_weights, dtype=torch.float32)
        if initial.numel() != 3:
            raise ValueError("interactive_initial_weights must contain ID/text/image.")
        self.modality_weights = nn.Parameter(initial.clone())

    def forward(self, modalities: list[torch.Tensor]) -> list[torch.Tensor]:
        combined = torch.cat(modalities, dim=-1)
        expert_outputs = torch.stack(
            [expert(combined) for expert in self.experts], dim=2
        )
        outputs = []
        for modality_index, (modality, gate) in enumerate(zip(modalities, self.gates)):
            start = modality_index * self.hidden_size
            stop = start + self.hidden_size
            routing = F.softmax(gate(modality), dim=-1).unsqueeze(-1)
            fused = (expert_outputs[..., start:stop] * routing).sum(dim=2)
            outputs.append(
                modality + self.modality_weights[modality_index] * fused
            )
        return outputs


class TemporalMoE(nn.Module):
    """Paper equations (11)-(16): interval/absolute-time routed experts."""

    def __init__(
        self,
        hidden_size: int,
        expert_count: int,
        interval_vocab_size: int,
        interval_scale: float,
        absolute_frequency: float,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.interval_scale = float(interval_scale)
        self.absolute_frequency = float(absolute_frequency)
        self.interval_embedding = nn.Embedding(interval_vocab_size, hidden_size)
        self.absolute_linear = nn.Linear(1, hidden_size)
        self.gate = nn.Linear(2 * hidden_size, expert_count)
        self.expert_weights = nn.Parameter(torch.empty(expert_count, 3 * hidden_size))
        nn.init.normal_(self.expert_weights, std=0.1)

    def time_embeddings(
        self, timestamps: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        timestamps = timestamps.float()
        valid = attention_mask.bool()
        intervals = torch.zeros_like(timestamps)
        if timestamps.size(1) > 1:
            valid_pairs = valid[:, 1:] & valid[:, :-1]
            differences = (timestamps[:, 1:] - timestamps[:, :-1]).clamp_min(0)
            intervals[:, 1:] = torch.where(valid_pairs, differences, 0.0)
        interval_indices = torch.floor(
            self.interval_scale * torch.log2(intervals + 1.0)
        ).long()
        interval_indices = interval_indices.clamp_max(
            self.interval_embedding.num_embeddings - 1
        )
        interval_vectors = self.interval_embedding(interval_indices)

        frequency_indices = torch.arange(
            self.hidden_size, dtype=timestamps.dtype, device=timestamps.device
        )
        inverse_frequency = 1.0 / torch.pow(
            timestamps.new_tensor(self.absolute_frequency),
            frequency_indices / self.hidden_size,
        )
        absolute_vectors = torch.cos(
            self.absolute_linear(timestamps.unsqueeze(-1))
            * inverse_frequency.view(1, 1, -1)
        )
        return interval_vectors, absolute_vectors

    def forward(
        self,
        modalities: list[torch.Tensor],
        timestamps: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        interval_vectors, absolute_vectors = self.time_embeddings(
            timestamps, attention_mask
        )
        time_vectors = torch.cat([interval_vectors, absolute_vectors], dim=-1)
        routing = F.softmax(self.gate(time_vectors), dim=-1)
        combined = torch.cat(modalities, dim=-1)
        expert_outputs = (
            combined.unsqueeze(2)
            * self.expert_weights.view(1, 1, *self.expert_weights.shape)
        )
        fused = (expert_outputs * routing.unsqueeze(-1)).sum(dim=2)
        return list(fused.split(self.hidden_size, dim=-1)), time_vectors


class SequenceEncoderLayer(nn.Module):
    """Post-norm Transformer layer matching RecBole's released encoder."""

    def __init__(self, config: dict):
        super().__init__()
        hidden_size = int(config["hidden_size"])
        hidden_dropout = float(config["hidden_dropout_prob"])
        self.attention = nn.MultiheadAttention(
            hidden_size,
            int(config["n_heads"]),
            dropout=float(config["attention_dropout_prob"]),
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(hidden_dropout)
        self.attention_norm = nn.LayerNorm(
            hidden_size, eps=float(config["layer_norm_eps"])
        )
        self.feed_forward_in = nn.Linear(hidden_size, int(config["inner_size"]))
        self.feed_forward_out = nn.Linear(int(config["inner_size"]), hidden_size)
        self.feed_forward_dropout = nn.Dropout(hidden_dropout)
        self.feed_forward_norm = nn.LayerNorm(
            hidden_size, eps=float(config["layer_norm_eps"])
        )
        activations = {
            "gelu": F.gelu,
            "relu": F.relu,
            "silu": F.silu,
            "swish": F.silu,
            "tanh": torch.tanh,
            "sigmoid": torch.sigmoid,
        }
        activation_name = str(config["hidden_act"]).lower()
        if activation_name not in activations:
            raise ValueError(f"Unsupported HM4SR activation: {activation_name}")
        self.activation = activations[activation_name]

    def forward(
        self,
        values: torch.Tensor,
        causal_mask: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        attended, _ = self.attention(
            values,
            values,
            values,
            attn_mask=causal_mask,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        values = self.attention_norm(values + self.attention_dropout(attended))
        feed_forward = self.feed_forward_out(
            self.activation(self.feed_forward_in(values))
        )
        return self.feed_forward_norm(
            values + self.feed_forward_dropout(feed_forward)
        )


class SequenceEncoder(nn.Module):
    """Causal Transformer used independently for each modality."""

    def __init__(self, config: dict):
        super().__init__()
        self.layers = nn.ModuleList(
            [SequenceEncoderLayer(config) for _ in range(int(config["n_layers"]))]
        )

    def forward(self, values: torch.Tensor, attention_mask: torch.Tensor):
        length = values.size(1)
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=values.device),
            diagonal=1,
        )
        padding_mask = ~attention_mask.bool()
        for layer in self.layers:
            values = layer(values, causal_mask, padding_mask)
        return values


class HM4SR(AbstractModel):
    """Hierarchical Time-Aware Mixture of Experts for multimodal SR."""

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        super().__init__(config, dataset, tokenizer)
        self.hidden_size = int(config["hidden_size"])
        self.temperature = float(config["temperature"])
        self.placeholder_temperature = float(config["placeholder_temperature"])
        self.placeholder_ratio = float(config["placeholder_ratio"])
        self.cp_weight = float(config["cp_weight"])
        self.idcl_weight = float(config["idcl_weight"])
        self.pcl_weight = float(config["pcl_weight"])
        if not 0.0 <= self.placeholder_ratio <= 1.0:
            raise ValueError("placeholder_ratio must be in [0, 1].")

        self.item_embedding = nn.Embedding(
            dataset.n_items, self.hidden_size, padding_idx=0
        )
        self.position_embedding = nn.Embedding(
            int(config["max_item_seq_len"]), self.hidden_size
        )
        self.text_embedding = nn.Embedding.from_pretrained(
            tokenizer.text_embeddings, freeze=True, padding_idx=0
        )
        self.image_embedding = nn.Embedding.from_pretrained(
            tokenizer.image_embeddings, freeze=True, padding_idx=0
        )
        self.text_projection = nn.Linear(
            tokenizer.text_embeddings.size(1), self.hidden_size
        )
        self.image_projection = nn.Linear(
            tokenizer.image_embeddings.size(1), self.hidden_size
        )
        self.interactive_moe = InteractiveMoE(
            self.hidden_size,
            int(config["interactive_expert_count"]),
            config["interactive_initial_weights"],
        )
        self.temporal_moe = TemporalMoE(
            self.hidden_size,
            int(config["temporal_expert_count"]),
            int(tokenizer.interval_vocab_size),
            float(config["interval_scale"]),
            float(config["absolute_frequency"]),
        )
        self.sequence_encoders = nn.ModuleList(
            [SequenceEncoder(config) for _ in range(3)]
        )
        self.layer_norms = nn.ModuleList(
            [
                nn.LayerNorm(
                    self.hidden_size, eps=float(config["layer_norm_eps"])
                )
                for _ in range(3)
            ]
        )
        self.dropout = nn.Dropout(float(config["hidden_dropout_prob"]))
        self.category_projection = nn.Linear(
            3 * self.hidden_size, int(tokenizer.category_count)
        )
        self.placeholder_projections = nn.ModuleList(
            [nn.Linear(2 * self.hidden_size, self.hidden_size) for _ in range(2)]
        )
        self.register_buffer(
            "item_category_targets",
            tokenizer.item_category_targets.clone(),
            persistent=True,
        )
        self.apply(self._initialize_weights)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def _initialize_weights(self, module):
        initializer_range = float(self.config["initializer_range"])
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            nn.init.normal_(
                module.in_proj_weight, mean=0.0, std=initializer_range
            )
            if module.in_proj_bias is not None:
                nn.init.zeros_(module.in_proj_bias)
        elif isinstance(module, nn.Embedding) and module.weight.requires_grad:
            nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    @staticmethod
    def _extract_targets(labels: torch.Tensor) -> torch.Tensor:
        if labels.ndim == 1:
            return labels.long()
        valid = labels.ne(-100)
        counts = valid.sum(dim=1)
        if not torch.all(counts == 1):
            raise ValueError("HM4SR expects exactly one target item per row.")
        return labels[valid].long()

    def _initial_modalities(self, input_ids: torch.Tensor) -> list[torch.Tensor]:
        return [
            self.item_embedding(input_ids),
            self.text_projection(self.text_embedding(input_ids)),
            self.image_projection(self.image_embedding(input_ids)),
        ]

    def _sequence_states(
        self, modalities: list[torch.Tensor], attention_mask: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        encoded = []
        for values, layer_norm, encoder in zip(
            modalities, self.layer_norms, self.sequence_encoders
        ):
            normalized = self.dropout(layer_norm(values))
            encoded.append(encoder(normalized, attention_mask))
        lengths = attention_mask.long().sum(dim=1).clamp_min(1)
        batch_indices = torch.arange(attention_mask.size(0), device=attention_mask.device)
        final = [values[batch_indices, lengths - 1] for values in encoded]
        return encoded, final

    def _forward_representations(self, batch: dict):
        input_ids = batch["input_ids"].long()
        attention_mask = batch["attention_mask"].bool()
        timestamps = batch["timestamps"].float()
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        position_vectors = self.position_embedding(positions).unsqueeze(0)
        initial = self._initial_modalities(input_ids)
        positioned = [values + position_vectors for values in initial]
        interactive = self.interactive_moe(positioned)
        temporal, time_vectors = self.temporal_moe(
            interactive, timestamps, attention_mask
        )
        _, sequence_vectors = self._sequence_states(temporal, attention_mask)

        catalog = [
            self.item_embedding.weight,
            self.text_projection(self.text_embedding.weight),
            self.image_projection(self.image_embedding.weight),
        ]
        scores = sum(
            sequence @ item_vectors.transpose(0, 1)
            for sequence, item_vectors in zip(sequence_vectors, catalog)
        )
        return initial, temporal, time_vectors, sequence_vectors, scores

    def _category_loss(
        self, input_ids: torch.Tensor, initial: list[torch.Tensor]
    ) -> torch.Tensor:
        valid = input_ids.ne(0)
        if not torch.any(valid):
            return initial[0].new_zeros(())
        logits = self.category_projection(torch.cat(initial, dim=-1))
        targets = self.item_category_targets[input_ids]
        return F.binary_cross_entropy_with_logits(logits[valid], targets[valid])

    @staticmethod
    def _contrastive_loss(
        anchors: torch.Tensor,
        positives: torch.Tensor,
        temperature: float,
        target_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        anchors = F.normalize(anchors, dim=-1)
        positives = F.normalize(positives, dim=-1)
        logits = anchors @ positives.transpose(0, 1)
        logits = logits / max(float(temperature), 1e-8)
        if target_ids is not None:
            same_target = target_ids.unsqueeze(1).eq(target_ids.unsqueeze(0))
            same_target.fill_diagonal_(False)
            # Match the released HM4SR implementation: repeated targets in a
            # batch contribute a neutral exp(0) term instead of their cosine.
            logits = logits.masked_fill(same_target, 0.0)
        labels = torch.arange(logits.size(0), device=logits.device)
        return F.cross_entropy(logits, labels)

    def _placeholder_mask(
        self, attention_mask: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        mask = torch.zeros_like(attention_mask, dtype=torch.bool)
        for row, length_tensor in enumerate(lengths):
            length = int(length_tensor.item())
            count = int(length * self.placeholder_ratio)
            if count:
                indices = torch.tensor(
                    random.sample(range(length), k=count),
                    device=attention_mask.device,
                    dtype=torch.long,
                )
                mask[row, indices] = True
        return mask

    def _placeholder_loss(
        self,
        temporal: list[torch.Tensor],
        time_vectors: torch.Tensor,
        sequence_vectors: list[torch.Tensor],
        attention_mask: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> torch.Tensor:
        lengths = attention_mask.long().sum(dim=1).clamp_min(1)
        placeholder_mask = self._placeholder_mask(attention_mask, lengths)
        losses = []
        for offset, modality_index in enumerate((1, 2)):
            augmented = temporal[modality_index].clone()
            placeholders = self.placeholder_projections[offset](time_vectors)
            augmented = torch.where(
                placeholder_mask.unsqueeze(-1), placeholders, augmented
            )
            normalized = self.dropout(self.layer_norms[modality_index](augmented))
            encoded = self.sequence_encoders[modality_index](
                normalized, attention_mask
            )
            batch_indices = torch.arange(encoded.size(0), device=encoded.device)
            augmented_sequence = encoded[batch_indices, lengths - 1]
            losses.append(
                self._contrastive_loss(
                    sequence_vectors[modality_index],
                    augmented_sequence,
                    self.placeholder_temperature,
                    target_ids,
                )
            )
        return sum(losses) / len(losses)

    def forward(self, batch: dict, return_loss: bool = True) -> HM4SROutput:
        initial, temporal, time_vectors, sequence_vectors, scores = (
            self._forward_representations(batch)
        )
        if not return_loss:
            return HM4SROutput(scores=scores)

        targets = self._extract_targets(batch["labels"])
        main_loss = F.cross_entropy(scores, targets)
        category_loss = self._category_loss(batch["input_ids"], initial)
        id_contrastive_loss = self._contrastive_loss(
            sequence_vectors[0],
            self.item_embedding(targets),
            self.temperature,
            targets,
        )
        placeholder_loss = self._placeholder_loss(
            temporal,
            time_vectors,
            sequence_vectors,
            batch["attention_mask"].bool(),
            targets,
        )
        loss = (
            main_loss
            + self.cp_weight * category_loss
            + self.idcl_weight * id_contrastive_loss
            + self.pcl_weight * placeholder_loss
        )
        return HM4SROutput(
            loss=loss,
            main_loss=main_loss,
            category_loss=category_loss,
            id_contrastive_loss=id_contrastive_loss,
            placeholder_contrastive_loss=placeholder_loss,
            scores=scores,
        )

    @torch.no_grad()
    def generate(self, batch: dict, n_return_sequences: int = 1):
        if not 1 <= int(n_return_sequences) < self.dataset.n_items:
            raise ValueError(
                "n_return_sequences must be positive and smaller than the catalog."
            )
        scores = self.forward(batch, return_loss=False).scores.clone()
        scores[:, 0] = -torch.inf
        return scores.topk(int(n_return_sequences), dim=-1).indices
