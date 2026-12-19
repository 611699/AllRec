"""AllRec adaptation of the official AAAI 2026 SGP4SR model."""

from __future__ import annotations

from dataclasses import dataclass
from logging import getLogger
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F
from transformers.utils import ModelOutput

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer
from allrec.models.SGP4SR.graph import load_or_build_artifacts


class PointWiseFeedForward(nn.Module):
    """The two 1x1 convolutions used by the released SGP4SR implementation."""

    def __init__(self, hidden_size: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_size, hidden_size, kernel_size=1)
        self.dropout1 = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden_size, hidden_size, kernel_size=1)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = inputs.transpose(-1, -2)
        hidden = self.dropout1(self.conv1(hidden))
        hidden = self.activation(hidden)
        hidden = self.dropout2(self.conv2(hidden)).transpose(-1, -2)
        return hidden + inputs


class SGP4SRLayer(nn.Module):
    """One shared sequence/interest-center attention layer."""

    def __init__(self, hidden_size: int, n_heads: int, dropout: float):
        super().__init__()
        self.attention_layernorm = nn.LayerNorm(hidden_size, eps=1e-8)
        self.attention = nn.MultiheadAttention(
            hidden_size,
            n_heads,
            dropout=dropout,
            batch_first=False,
        )
        self.forward_layernorm = nn.LayerNorm(hidden_size, eps=1e-8)
        self.feed_forward = PointWiseFeedForward(hidden_size, dropout)

    def update_modality(
        self,
        sequence: torch.Tensor,
        centers: torch.Tensor,
        sequence_mask: torch.Tensor,
        center_mask: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sequence_t = sequence.transpose(0, 1)
        centers_t = centers.transpose(0, 1)
        sequence_query = self.attention_layernorm(sequence_t)
        center_query = self.attention_layernorm(centers_t)

        # Keep Q/K/V and residual placement aligned with the official code.
        center_attention, _ = self.attention(
            center_query,
            sequence_t,
            sequence_t,
            attn_mask=center_mask,
            need_weights=False,
        )
        sequence_attention, _ = self.attention(
            sequence_query,
            sequence_t,
            sequence_t,
            attn_mask=sequence_mask,
            need_weights=False,
        )

        sequence = (sequence_query + sequence_attention).transpose(0, 1)
        sequence = self.forward_layernorm(sequence)
        sequence = self.feed_forward(sequence)
        sequence = sequence.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        centers = (center_query + center_attention).transpose(0, 1)
        centers = self.feed_forward(centers)
        return sequence, centers

    def update_id_sequence(
        self,
        sequence: torch.Tensor,
        sequence_mask: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        sequence_t = sequence.transpose(0, 1)
        sequence_query = self.attention_layernorm(sequence_t)
        sequence_attention, _ = self.attention(
            sequence_query,
            sequence_t,
            sequence_t,
            attn_mask=sequence_mask,
            need_weights=False,
        )
        sequence = (sequence_query + sequence_attention).transpose(0, 1)
        sequence = self.forward_layernorm(sequence)
        sequence = self.feed_forward(sequence)
        return sequence.masked_fill(padding_mask.unsqueeze(-1), 0.0)


@dataclass
class SGP4SROutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    multimodal_user: Optional[torch.FloatTensor] = None
    image_user: Optional[torch.FloatTensor] = None
    text_user: Optional[torch.FloatTensor] = None
    id_items: Optional[torch.FloatTensor] = None
    image_items: Optional[torch.FloatTensor] = None
    text_items: Optional[torch.FloatTensor] = None


class SGP4SR(AbstractModel):
    """Separated-modality guided preference learning inside AllRec.

    All interaction splitting, sequence tokenization, optimization, distributed
    execution, and evaluation are provided by AllRec.  CGC, CIP, ICA, and the
    separated-modality scoring branches remain private to this model package.
    """

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        super().__init__(config, dataset, tokenizer)
        self.logger = getLogger()
        self.hidden_size = int(config["hidden_size"])
        self.n_layers = int(config["n_layers"])
        self.n_heads = int(config["n_heads"])
        self.means_k = int(config["means_k"])
        self.modality_balance = float(config["mb"])
        self.id_branch_weight = float(config.get("id_branch_weight", 0.6))
        self.gumbel_tau = float(config.get("gumbel_tau", 1.0))
        self.gumbel_hard = bool(config.get("gumbel_hard", False))
        self.initializer_range = float(config["initializer_range"])

        if self.hidden_size % self.n_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"n_heads ({self.n_heads})."
            )
        if not 0.0 <= self.modality_balance <= 1.0:
            raise ValueError("mb must lie in [0, 1].")

        self.item_embedding = nn.Embedding(
            dataset.n_items,
            self.hidden_size,
            padding_idx=0,
        )
        self.position_embedding = nn.Embedding(
            tokenizer.max_history_sequence_len,
            self.hidden_size,
        )
        dropout = float(config["hidden_dropout_prob"])
        self.embedding_dropout = nn.Dropout(dropout)
        self.output_layernorm = nn.LayerNorm(self.hidden_size, eps=1e-8)
        self.layers = nn.ModuleList(
            [
                SGP4SRLayer(self.hidden_size, self.n_heads, dropout)
                for _ in range(self.n_layers)
            ]
        )
        self.loss_fct = nn.CrossEntropyLoss()

        artifacts = load_or_build_artifacts(
            config=config,
            dataset=dataset,
            image_features=tokenizer.image_embs,
            text_features=tokenizer.text_embs,
            log=self.log,
        )
        # Store derived graph data as non-persistent dense buffers. This lets DDP
        # move/broadcast them safely without bloating model checkpoints.
        for name, tensor in artifacts.items():
            self.register_buffer(name, tensor, persistent=False)
        self._sparse_adjacency_cache: dict[
            tuple[str, torch.device, torch.dtype], torch.Tensor
        ] = {}

        self.apply(self._init_weights)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def _sparse_propagate(
        self,
        cache_name: str,
        indices: torch.Tensor,
        values: torch.Tensor,
        item_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        cache_key = (cache_name, item_embeddings.device, item_embeddings.dtype)
        adjacency = self._sparse_adjacency_cache.get(cache_key)
        if adjacency is None:
            adjacency = torch.sparse_coo_tensor(
                indices,
                values.to(dtype=item_embeddings.dtype),
                size=(self.dataset.n_items, self.dataset.n_items),
                device=item_embeddings.device,
            ).coalesce()
            self._sparse_adjacency_cache[cache_key] = adjacency
        return torch.sparse.mm(adjacency, item_embeddings)

    def _item_representations(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        id_items = self.item_embedding.weight
        co_items = self._sparse_propagate(
            "co", self.co_indices, self.co_values, id_items
        )
        image_items = self._sparse_propagate(
            "image", self.image_indices, self.image_values, id_items
        )
        text_items = self._sparse_propagate(
            "text", self.text_indices, self.text_values, id_items
        )
        return id_items, co_items, image_items, text_items

    def _prepare_sequence(
        self,
        item_table: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        padding_mask: torch.Tensor,
        scale_power: float,
    ) -> torch.Tensor:
        sequence = item_table[input_ids]
        sequence = sequence * (self.hidden_size ** scale_power)
        sequence = sequence + self.position_embedding(positions).unsqueeze(0)
        sequence = self.embedding_dropout(sequence)
        return sequence.masked_fill(padding_mask.unsqueeze(-1), 0.0)

    def _center_assignments(
        self,
        sequence: torch.Tensor,
        centers: torch.Tensor,
    ) -> torch.Tensor:
        similarities = sequence @ centers.transpose(1, 2)
        flattened = similarities.reshape(-1, self.means_k)
        assignments = F.gumbel_softmax(
            flattened,
            tau=self.gumbel_tau,
            hard=self.gumbel_hard,
            dim=-1,
        )
        return assignments.view(sequence.shape[0], sequence.shape[1], self.means_k)

    @staticmethod
    def _last_state(
        sequence: torch.Tensor,
        sequence_lengths: torch.Tensor,
    ) -> torch.Tensor:
        index = (sequence_lengths.long() - 1).clamp_min(0)
        index = index.view(-1, 1, 1).expand(-1, 1, sequence.shape[-1])
        return sequence.gather(1, index).squeeze(1)

    @staticmethod
    def _targets_from_batch(batch: dict) -> torch.Tensor:
        labels = batch["labels"]
        if labels.ndim == 1:
            targets = labels
        elif labels.shape[-1] == 1:
            targets = labels.squeeze(-1)
        else:
            valid = labels.ne(-100)
            counts = valid.sum(dim=-1)
            if not torch.all(counts == 1):
                raise ValueError(
                    "SGP4SR expects one next-item target per training row. "
                    "Use tokenizer_datasets_mode='slide_window'."
                )
            positions = torch.arange(labels.shape[-1], device=labels.device)
            positions = positions.unsqueeze(0).expand_as(labels)
            target_positions = positions.masked_fill(~valid, -1).max(dim=-1).values
            targets = labels.gather(1, target_positions.unsqueeze(-1)).squeeze(-1)
        if torch.any(targets <= 0):
            raise ValueError("SGP4SR targets must be real item ids greater than zero.")
        return targets.long()

    def forward(self, batch: dict, return_loss: bool = True) -> SGP4SROutput:
        input_ids = batch["input_ids"].long()
        attention_mask = batch["attention_mask"].bool()
        sequence_lengths = batch["seq_lens"].long()
        padding_mask = ~attention_mask
        batch_size, sequence_length = input_ids.shape
        positions = torch.arange(sequence_length, device=input_ids.device)

        id_items, co_items, image_items, text_items = self._item_representations()
        image_sequence = self._prepare_sequence(
            image_items, input_ids, positions, padding_mask, 0.5
        )
        text_sequence = self._prepare_sequence(
            text_items, input_ids, positions, padding_mask, 0.5
        )
        id_sequence = self._prepare_sequence(
            co_items, input_ids, positions, padding_mask, 0.9
        )

        image_centers = self.image_membership @ image_items
        text_centers = self.text_membership @ text_items
        image_centers = image_centers.unsqueeze(0).expand(batch_size, -1, -1)
        text_centers = text_centers.unsqueeze(0).expand(batch_size, -1, -1)

        # The released model scales and drops out the per-user copies of the
        # modality centers before both Gumbel assignment and ICA. Applying
        # dropout after the batch expansion preserves an independent mask for
        # every user, matching the official execution order.
        center_scale = self.hidden_size**0.5
        image_centers = self.embedding_dropout(image_centers * center_scale)
        text_centers = self.embedding_dropout(text_centers * center_scale)

        image_assignments = self._center_assignments(
            image_sequence, image_centers
        )
        text_assignments = self._center_assignments(text_sequence, text_centers)

        sequence_mask = torch.triu(
            torch.ones(
                (sequence_length, sequence_length),
                dtype=torch.bool,
                device=input_ids.device,
            ),
            diagonal=1,
        )
        # The release applies this rectangular lower-triangular mask to ICA.
        center_mask = torch.triu(
            torch.ones(
                (self.means_k, sequence_length),
                dtype=torch.bool,
                device=input_ids.device,
            ),
            diagonal=1,
        )

        for layer in self.layers:
            image_sequence, image_centers = layer.update_modality(
                image_sequence,
                image_centers,
                sequence_mask,
                center_mask,
                padding_mask,
            )
            text_sequence, text_centers = layer.update_modality(
                text_sequence,
                text_centers,
                sequence_mask,
                center_mask,
                padding_mask,
            )
            id_sequence = layer.update_id_sequence(
                id_sequence,
                sequence_mask,
                padding_mask,
            )

        image_context = image_assignments @ image_centers
        text_context = text_assignments @ text_centers
        image_sequence_with_center = self.output_layernorm(
            image_sequence + image_context
        )
        text_sequence_with_center = self.output_layernorm(
            text_sequence + text_context
        )
        image_user = self._last_state(
            image_sequence_with_center, sequence_lengths
        )
        text_user = self._last_state(text_sequence_with_center, sequence_lengths)

        multimodal_sequence = (
            self.modality_balance * image_sequence
            + (1.0 - self.modality_balance) * text_sequence
            + self.id_branch_weight * id_sequence
        )
        multimodal_user = self._last_state(
            self.output_layernorm(multimodal_sequence), sequence_lengths
        )

        outputs = SGP4SROutput(
            multimodal_user=multimodal_user,
            image_user=image_user,
            text_user=text_user,
            id_items=id_items,
            image_items=image_items,
            text_items=text_items,
        )
        if return_loss:
            targets = self._targets_from_batch(batch) - 1
            multimodal_logits = multimodal_user @ id_items[1:].transpose(0, 1)
            image_logits = image_user @ image_items[1:].transpose(0, 1)
            text_logits = text_user @ text_items[1:].transpose(0, 1)
            outputs.loss = (
                self.loss_fct(multimodal_logits, targets)
                + self.modality_balance * self.loss_fct(image_logits, targets)
                + (1.0 - self.modality_balance)
                * self.loss_fct(text_logits, targets)
            )
        return outputs

    def calculate_loss(self, batch: dict) -> torch.Tensor:
        return self.forward(batch, return_loss=True).loss

    def generate(self, batch: dict, n_return_sequences: int = 1) -> torch.Tensor:
        outputs = self.forward(batch, return_loss=False)
        scores = outputs.multimodal_user @ outputs.id_items[1:].transpose(0, 1)
        scores = scores + self.modality_balance * (
            outputs.image_user @ outputs.image_items[1:].transpose(0, 1)
        )
        scores = scores + (1.0 - self.modality_balance) * (
            outputs.text_user @ outputs.text_items[1:].transpose(0, 1)
        )
        candidate_count = scores.shape[-1]
        if n_return_sequences > candidate_count:
            raise ValueError(
                f"Requested top-{n_return_sequences}, but only {candidate_count} "
                "real items exist."
            )
        return scores.topk(n_return_sequences, dim=-1).indices + 1
