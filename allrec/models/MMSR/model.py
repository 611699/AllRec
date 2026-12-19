"""MMSR/HAN-GNN adapted to AllRec's model interface.

Reference: Hengchang Hu, Wei Guo, Yong Liu, and Min-Yen Kan,
"Adaptive Multi-Modalities Fusion in Sequential Recommendation Systems",
CIKM 2023.  The implementation follows equations (12)--(17) and the graph
relations in the authors' released VLGraph implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from logging import getLogger
from typing import Optional, Tuple

import torch
import torch.nn as nn

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


@dataclass
class MMSROutput:
    loss: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    user_representation: Optional[torch.Tensor] = None
    node_hidden_states: Optional[torch.Tensor] = None
    update_gate: Optional[torch.Tensor] = None


class HeterogeneityAwareAsynchronousLayer(nn.Module):
    """HAN-GNN dual attention with non-invasive asynchronous updates.

    The released implementation contains two assignments that overwrite K and
    V with Q.  This adapter follows the paper equations instead: Q/K/V remain
    independent, heterogeneous scores use the neighbour query and central-node
    key, and the two asynchronous paths are scored jointly by the update gate.
    """

    HOMOGENEOUS_RELATIONS = (1, 2, 3, 4)
    HETEROGENEOUS_RELATIONS = (1, 5, 6, 7, 8, 9, 10)

    def __init__(
        self,
        hidden_size: int,
        alpha: float,
        attention_dropout: float,
        use_global_attention: bool,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.q_weights = nn.Parameter(torch.empty(4, hidden_size, hidden_size))
        self.k_weights = nn.Parameter(torch.empty(4, hidden_size, hidden_size))
        self.v_weights = nn.Parameter(torch.empty(4, hidden_size, hidden_size))
        self.homogeneous_relation_weights = nn.Parameter(
            torch.empty(4, hidden_size)
        )
        self.update_gate = nn.Sequential(
            nn.Linear(2 * hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 2),
        )
        self.use_global_attention = bool(use_global_attention)
        if self.use_global_attention:
            # The paper mentions global attention for missing-modality cases;
            # this is the local/global gate present (but commented out) in the
            # released asynchronous branch.
            self.global_local_gate = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, 1),
            )
        self.leaky_relu = nn.LeakyReLU(alpha)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for parameter in (self.q_weights, self.k_weights, self.v_weights):
            with torch.no_grad():
                parameter[0].zero_()
            for node_type in range(1, 4):
                nn.init.xavier_uniform_(parameter[node_type])
        for relation in range(len(self.HOMOGENEOUS_RELATIONS)):
            nn.init.xavier_uniform_(
                self.homogeneous_relation_weights[relation].unsqueeze(-1)
            )
        gates = [self.update_gate]
        if self.use_global_attention:
            gates.append(self.global_local_gate)
        for gate in gates:
            for module in gate:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)

    @staticmethod
    def _masked_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masked_scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        probabilities = torch.softmax(masked_scores, dim=-1)
        has_neighbor = mask.any(dim=-1, keepdim=True)
        return torch.where(has_neighbor, probabilities, torch.zeros_like(probabilities))

    @staticmethod
    def _typed_projection(
        hidden: torch.Tensor, node_types: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        selected_weights = weights[node_types]
        projected = torch.einsum("bnd,bndh->bnh", hidden, selected_weights)
        return projected * node_types.ne(0).unsqueeze(-1)

    def _typed_qkv(
        self, hidden: torch.Tensor, node_types: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self._typed_projection(hidden, node_types, self.q_weights),
            self._typed_projection(hidden, node_types, self.k_weights),
            self._typed_projection(hidden, node_types, self.v_weights),
        )

    def _homogeneous_attention(
        self,
        score_hidden: torch.Tensor,
        values: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = torch.zeros(
            adjacency.shape, dtype=score_hidden.dtype, device=score_hidden.device
        )
        mask = torch.zeros_like(adjacency, dtype=torch.bool)
        for relation in self.HOMOGENEOUS_RELATIONS:
            relation_mask = adjacency.eq(relation)
            weighted_source = score_hidden * self.homogeneous_relation_weights[
                relation - 1
            ]
            relation_scores = torch.matmul(
                weighted_source, score_hidden.transpose(-1, -2)
            )
            scores = torch.where(relation_mask, self.leaky_relu(relation_scores), scores)
            mask |= relation_mask
        weights = self.attention_dropout(self._masked_softmax(scores, mask))
        return weights, torch.matmul(weights, values)

    def _heterogeneous_attention(
        self,
        score_hidden: torch.Tensor,
        values: torch.Tensor,
        node_types: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        query, key, _ = self._typed_qkv(score_hidden, node_types)
        # Paper Eq. (13): e_ij = Q(type_j, h_j) K(type_i, h_i)^T.
        # Rows index central nodes i and columns index neighbours j.
        scores = self.leaky_relu(torch.matmul(key, query.transpose(-1, -2)))
        mask = torch.zeros_like(adjacency, dtype=torch.bool)
        for relation in self.HETEROGENEOUS_RELATIONS:
            mask |= adjacency.eq(relation)
        weights = self.attention_dropout(self._masked_softmax(scores, mask))
        return weights, torch.matmul(weights, values)

    def _global_attention(
        self,
        hidden: torch.Tensor,
        values: torch.Tensor,
        node_types: torch.Tensor,
    ) -> torch.Tensor:
        query, key, _ = self._typed_qkv(hidden, node_types)
        scores = torch.tanh(torch.matmul(key, query.transpose(-1, -2)))
        valid = node_types.ne(0)
        scores = scores * valid.unsqueeze(-1) * valid.unsqueeze(-2)
        scores = self.attention_dropout(scores)
        output = torch.matmul(scores, values)
        output = self.attention_dropout(output)
        return output * valid.unsqueeze(-1)

    def forward(
        self,
        hidden: torch.Tensor,
        adjacency: torch.Tensor,
        node_types: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, original_values = self._typed_qkv(hidden, node_types)

        _, homogeneous_first = self._homogeneous_attention(
            original_values, original_values, adjacency
        )
        _, heterogeneous_first = self._heterogeneous_attention(
            hidden, original_values, node_types, adjacency
        )

        # Non-invasive second phases: intermediate states determine attention,
        # while aggregation still uses the original value vectors.
        _, homogeneous_then_heterogeneous = self._heterogeneous_attention(
            homogeneous_first, original_values, node_types, adjacency
        )
        heterogeneous_homogeneous_scores = self._typed_projection(
            heterogeneous_first, node_types, self.v_weights
        )
        _, heterogeneous_then_homogeneous = self._homogeneous_attention(
            heterogeneous_homogeneous_scores, original_values, adjacency
        )

        gate_input = torch.cat(
            [homogeneous_then_heterogeneous, heterogeneous_then_homogeneous],
            dim=-1,
        )
        gate = torch.softmax(self.update_gate(gate_input), dim=-1)
        paths = torch.stack(
            [homogeneous_then_heterogeneous, heterogeneous_then_homogeneous],
            dim=-2,
        )
        output = torch.sum(paths * gate.unsqueeze(-1), dim=-2)

        if self.use_global_attention:
            global_output = self._global_attention(hidden, original_values, node_types)
            local_global = torch.stack([output, global_output], dim=-2)
            local_global_gate = torch.softmax(
                self.global_local_gate(local_global).squeeze(-1), dim=-1
            )
            output = torch.sum(
                local_global * local_global_gate.unsqueeze(-1), dim=-2
            )

        output = output * node_types.ne(0).unsqueeze(-1)
        return output, gate


class MMSR(AbstractModel):
    """Multi-modality enriched Sequential Recommendation with HAN-GNN."""

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ) -> None:
        super().__init__(config, dataset, tokenizer)
        self.logger = getLogger()
        self.hidden_size = int(config["n_embd"])
        if self.hidden_size <= 0:
            raise ValueError("MMSR n_embd must be positive.")
        self.n_items = int(dataset.n_items)
        self.image_cluster_num = int(tokenizer.image_cluster_centers.shape[0])
        self.text_cluster_num = int(tokenizer.text_cluster_centers.shape[0])

        self.item_embeddings = nn.Embedding(
            self.n_items, self.hidden_size, padding_idx=0
        )
        image_centers = torch.as_tensor(
            tokenizer.image_cluster_centers, dtype=torch.float32
        )
        text_centers = torch.as_tensor(
            tokenizer.text_cluster_centers, dtype=torch.float32
        )
        if image_centers.shape[1] != self.hidden_size:
            raise ValueError(
                "MMSR image AE dimension must equal n_embd: "
                f"got {image_centers.shape[1]} and {self.hidden_size}."
            )
        if text_centers.shape[1] != self.hidden_size:
            raise ValueError(
                "MMSR text AE dimension must equal n_embd: "
                f"got {text_centers.shape[1]} and {self.hidden_size}."
            )
        self.image_code_embeddings = nn.Embedding(
            self.image_cluster_num, self.hidden_size
        )
        self.text_code_embeddings = nn.Embedding(
            self.text_cluster_num, self.hidden_size
        )
        self.position_embeddings = nn.Embedding(
            tokenizer.max_history_sequence_len, self.hidden_size
        )
        self.node_type_embeddings = nn.Embedding(4, self.hidden_size, padding_idx=0)

        self.use_position_embedding = bool(
            config.get("mmsr_use_position_embedding", True)
        )
        self.use_node_type_embedding = bool(
            config.get("mmsr_use_node_type_embedding", True)
        )
        auxiliary_count = (
            1
            + int(self.use_position_embedding)
            + int(self.use_node_type_embedding)
        )
        self.node_merge = nn.Linear(
            auxiliary_count * self.hidden_size, self.hidden_size, bias=False
        )
        self.graph_layer = HeterogeneityAwareAsynchronousLayer(
            hidden_size=self.hidden_size,
            alpha=float(config["alpha"]),
            attention_dropout=float(config["dropout_atten"]),
            use_global_attention=bool(
                config.get("mmsr_use_global_attention", True)
            ),
        )
        self.n_layer = int(config["n_layer"])
        if self.n_layer <= 0:
            raise ValueError("MMSR n_layer must be positive.")
        self.local_dropout = nn.Dropout(float(config["dropout_local"]))
        self.loss_function = nn.CrossEntropyLoss()
        self.reset_parameters()
        self._initialize_code_embeddings(image_centers, text_centers)

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.hidden_size)
        nn.init.uniform_(self.item_embeddings.weight, -bound, bound)
        with torch.no_grad():
            self.item_embeddings.weight[0].zero_()
        nn.init.uniform_(self.position_embeddings.weight, -bound, bound)
        nn.init.uniform_(self.node_type_embeddings.weight, -bound, bound)
        with torch.no_grad():
            self.node_type_embeddings.weight[0].zero_()
        nn.init.uniform_(self.image_code_embeddings.weight, -bound, bound)
        nn.init.uniform_(self.text_code_embeddings.weight, -bound, bound)
        nn.init.xavier_uniform_(self.node_merge.weight)

    def _initialize_code_embeddings(
        self, image_centers: torch.Tensor, text_centers: torch.Tensor
    ) -> None:
        bound = 1.0 / math.sqrt(self.hidden_size)

        def normalize(centers: torch.Tensor) -> torch.Tensor:
            minimum = centers.min()
            maximum = centers.max()
            span = maximum - minimum
            if float(span) <= torch.finfo(centers.dtype).eps:
                return torch.zeros_like(centers)
            return (centers - minimum) * (2.0 * bound / span) - bound

        with torch.no_grad():
            self.image_code_embeddings.weight.copy_(normalize(image_centers))
            self.text_code_embeddings.weight.copy_(normalize(text_centers))

    def _initial_node_hidden(
        self,
        node_ids: torch.Tensor,
        node_types: torch.Tensor,
        node_positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden = torch.zeros(
            (*node_ids.shape, self.hidden_size),
            device=node_ids.device,
            dtype=self.item_embeddings.weight.dtype,
        )

        item_mask = node_types.eq(1)
        hidden[item_mask] = self.item_embeddings(node_ids[item_mask])

        image_mask = node_types.eq(2)
        if image_mask.any():
            image_indices = node_ids[image_mask] - self.n_items
            hidden[image_mask] = self.image_code_embeddings(image_indices)

        text_mask = node_types.eq(3)
        if text_mask.any():
            text_offset = self.n_items + self.image_cluster_num
            text_indices = node_ids[text_mask] - text_offset
            hidden[text_mask] = self.text_code_embeddings(text_indices)

        components = [hidden]
        if self.use_node_type_embedding:
            components.append(self.node_type_embeddings(node_types))
        if self.use_position_embedding:
            sequence_length = node_positions.shape[-1]
            position_table = self.position_embeddings.weight[:sequence_length]
            position_hidden = torch.matmul(node_positions, position_table)
            counts = node_positions.sum(dim=-1, keepdim=True).clamp_min(1.0)
            components.append(position_hidden / counts)
        merged = self.node_merge(torch.cat(components, dim=-1))
        return merged * node_types.ne(0).unsqueeze(-1)

    @staticmethod
    def _last_targets(labels: torch.Tensor, ignored_label: int) -> torch.Tensor:
        if labels.ndim == 1:
            return labels
        if labels.ndim != 2:
            raise ValueError(f"Unexpected MMSR labels shape: {tuple(labels.shape)}")
        valid = labels.ne(ignored_label)
        if not torch.all(valid.any(dim=1)):
            raise ValueError("Every MMSR training sample needs one valid target.")
        reverse_index = valid.long().flip(dims=[1]).argmax(dim=1)
        index = labels.shape[1] - 1 - reverse_index
        return labels.gather(1, index.unsqueeze(1)).squeeze(1)

    def encode(self, batch: dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        required = (
            "graph_node_ids",
            "graph_node_types",
            "graph_adj",
            "graph_node_positions",
            "graph_item_alias",
        )
        missing = [name for name in required if name not in batch]
        if missing:
            raise KeyError(f"MMSR batch is missing graph fields: {missing}")

        hidden = self._initial_node_hidden(
            batch["graph_node_ids"],
            batch["graph_node_types"],
            batch["graph_node_positions"],
        )
        gate = None
        for _ in range(self.n_layer):
            hidden, gate = self.graph_layer(
                hidden,
                batch["graph_adj"],
                batch["graph_node_types"],
            )
            hidden = self.local_dropout(hidden)
            hidden = hidden * batch["graph_node_types"].ne(0).unsqueeze(-1)

        last_positions = batch["seq_lens"].long() - 1
        last_item_nodes = batch["graph_item_alias"].gather(
            1, last_positions.unsqueeze(1)
        ).squeeze(1)
        user_representation = hidden.gather(
            1,
            last_item_nodes.view(-1, 1, 1).expand(-1, 1, self.hidden_size),
        ).squeeze(1)
        return user_representation, hidden, gate

    def forward(self, batch: dict, return_loss: bool = True) -> MMSROutput:
        user_representation, node_hidden, gate = self.encode(batch)
        logits = torch.matmul(
            user_representation, self.item_embeddings.weight[1:].transpose(0, 1)
        )
        loss = None
        if return_loss:
            if "labels" not in batch:
                raise KeyError("MMSR training batch must contain labels.")
            targets = self._last_targets(batch["labels"], self.tokenizer.ignored_label)
            loss = self.loss_function(logits, targets - 1)
        return MMSROutput(
            loss=loss,
            logits=logits,
            user_representation=user_representation,
            node_hidden_states=node_hidden,
            update_gate=gate,
        )

    def calculate_loss(self, batch: dict) -> torch.Tensor:
        return self.forward(batch, return_loss=True).loss

    def generate(self, batch: dict, n_return_sequences: int = 1) -> torch.Tensor:
        logits = self.forward(batch, return_loss=False).logits
        candidate_count = logits.shape[-1]
        if n_return_sequences > candidate_count:
            raise ValueError(
                f"Requested top-{n_return_sequences}, but MMSR only has "
                f"{candidate_count} candidate items."
            )
        return logits.topk(n_return_sequences, dim=-1).indices + 1
