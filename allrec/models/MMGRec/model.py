"""Paper-faithful MMGRec generator adapted to AllRec batches."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


@dataclass
class MMGRecOutput:
    loss: torch.Tensor
    logits: torch.Tensor


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.ReLU(),
            nn.Linear(d_ff, d_model, bias=False),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, inputs):
        return self.norm(inputs + self.network(inputs))


class MultiHeadAttention(nn.Module):
    """The decoder attention used by the official MMGRec architecture."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        projection_dim = n_heads * head_dim
        self.q = nn.Linear(d_model, projection_dim, bias=False)
        self.k = nn.Linear(d_model, projection_dim, bias=False)
        self.v = nn.Linear(d_model, projection_dim, bias=False)
        self.output = nn.Linear(projection_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def _split(self, tensor):
        batch, length, _ = tensor.shape
        return tensor.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, query, key, value, attention_mask=None):
        residual = query
        q = self._split(self.q(query))
        k = self._split(self.k(key))
        v = self._split(self.v(value))
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask.unsqueeze(1), -1e9)
        weights = F.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)
        context = context.transpose(1, 2).contiguous().view(
            query.size(0), query.size(1), self.n_heads * self.head_dim
        )
        return self.norm(residual + self.dropout(self.output(context)))


class RelationAwareSelfAttention(nn.Module):
    """MMGRec Eq. (14)--(19), with the user branch shared by all heads."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        projection_dim = n_heads * head_dim
        self.q = nn.Linear(d_model, projection_dim, bias=False)
        self.k = nn.Linear(d_model, projection_dim, bias=False)
        self.v = nn.Linear(d_model, projection_dim, bias=False)
        self.user_q = nn.Linear(d_model, head_dim, bias=False)
        self.user_k = nn.Linear(d_model, head_dim, bias=False)
        self.user_v = nn.Linear(d_model, head_dim, bias=False)
        hidden = max(1, d_model // 2)
        self.q_scale = nn.Sequential(
            nn.Linear(d_model, hidden, bias=False), nn.ReLU(), nn.Linear(hidden, 1, bias=False)
        )
        self.k_scale = nn.Sequential(
            nn.Linear(d_model, hidden, bias=False), nn.ReLU(), nn.Linear(hidden, 1, bias=False)
        )
        self.v_scale = nn.Sequential(
            nn.Linear(d_model, hidden, bias=False), nn.ReLU(), nn.Linear(hidden, 1, bias=False)
        )
        self.output = nn.Linear(projection_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def _split(self, tensor):
        batch, length, _ = tensor.shape
        return tensor.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, inputs, user_representations, padding_mask):
        residual = inputs
        q = self._split(self.q(inputs))
        k = self._split(self.k(inputs))
        v = self._split(self.v(inputs))

        scale_shape = (-1, 1, 1, 1)
        user_q = self.user_q(inputs).unsqueeze(1) * self.q_scale(
            user_representations
        ).view(*scale_shape)
        user_k = self.user_k(inputs).unsqueeze(1) * self.k_scale(
            user_representations
        ).view(*scale_shape)
        user_v = self.user_v(inputs).unsqueeze(1) * self.v_scale(
            user_representations
        ).view(*scale_shape)

        scores = (
            torch.matmul(q, k.transpose(-1, -2))
            + torch.matmul(user_q, user_k.transpose(-1, -2))
        ) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(padding_mask[:, None, None, :], -1e9)
        weights = F.softmax(scores, dim=-1)
        context = torch.matmul(weights, v + user_v)
        context = context.transpose(1, 2).contiguous().view(
            inputs.size(0), inputs.size(1), self.n_heads * self.head_dim
        )
        outputs = self.norm(residual + self.dropout(self.output(context)))
        # Keep padded query rows inert across stacked encoder layers.
        return outputs.masked_fill(padding_mask.unsqueeze(-1), 0.0)


class RelationAwareEncoderLayer(nn.Module):
    def __init__(self, d_model, d_ff, n_heads, head_dim, dropout):
        super().__init__()
        self.attention = RelationAwareSelfAttention(
            d_model, n_heads, head_dim, dropout
        )
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)

    def forward(self, inputs, user_representations, padding_mask):
        outputs = self.attention(inputs, user_representations, padding_mask)
        outputs = self.feed_forward(outputs)
        return outputs.masked_fill(padding_mask.unsqueeze(-1), 0.0)


class DecoderLayer(nn.Module):
    def __init__(self, d_model, d_ff, n_heads, head_dim, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads, head_dim, dropout)
        self.cross_attention = MultiHeadAttention(d_model, n_heads, head_dim, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)

    def forward(self, inputs, encoder_outputs, causal_mask, encoder_padding_mask):
        outputs = self.self_attention(inputs, inputs, inputs, causal_mask)
        cross_mask = encoder_padding_mask[:, None, :].expand(
            -1, outputs.size(1), -1
        )
        outputs = self.cross_attention(outputs, encoder_outputs, encoder_outputs, cross_mask)
        return self.feed_forward(outputs)


class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, d_model: int, max_length: int, dropout: float):
        super().__init__()
        position = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        divisor = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        values = torch.zeros(max_length, d_model)
        values[:, 0::2] = torch.sin(position * divisor)
        values[:, 1::2] = torch.cos(position * divisor[: values[:, 1::2].size(1)])
        self.register_buffer("values", values.unsqueeze(0), persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs):
        return self.dropout(inputs + self.values[:, : inputs.size(1)])


class MMGRec(AbstractModel):
    """Multimodal generative recommendation with unique four-token Rec-IDs."""

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        super().__init__(config, dataset, tokenizer)
        d_model = int(config["d_model"])
        if tokenizer.item_representations.size(1) != d_model:
            raise ValueError(
                "MMGRec requires graph_embedding_dim == d_model, got "
                f"{tokenizer.item_representations.size(1)} and {d_model}."
            )
        self.item_embedding = nn.Embedding.from_pretrained(
            tokenizer.item_representations, freeze=True, padding_idx=0
        )
        self.user_embedding = nn.Embedding.from_pretrained(
            tokenizer.user_representations, freeze=True, padding_idx=0
        )
        self.rec_id_embedding = nn.Embedding(
            tokenizer.vocab_size, d_model, padding_idx=tokenizer.pad_token
        )
        n_layers = int(config["num_layers"])
        n_heads = int(config["num_heads"])
        head_dim = int(config["attention_head_dim"])
        d_ff = int(config["d_ff"])
        dropout = float(config["dropout_rate"])
        self.encoder_dropout = nn.Dropout(dropout)
        self.encoder_layers = nn.ModuleList(
            [
                RelationAwareEncoderLayer(
                    d_model, d_ff, n_heads, head_dim, dropout
                )
                for _ in range(n_layers)
            ]
        )
        self.decoder_position = SinusoidalPositionEncoding(
            d_model, tokenizer.rec_id_length + 1, dropout
        )
        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(d_model, d_ff, n_heads, head_dim, dropout)
                for _ in range(int(config["num_decoder_layers"]))
            ]
        )
        self.output_projection = nn.Linear(d_model, tokenizer.vocab_size, bias=False)
        self.item_rec_ids = tokenizer.item_rec_ids.clone()
        self.register_buffer("item_id2tokens", self.item_rec_ids, persistent=True)
        self.num_beams = int(config["num_beams"])
        self.constrained_generation = bool(
            config.get("constrained_generation", True)
        )
        self._build_rec_id_index()
        # Like the released generator, retain nn.Linear / nn.Embedding defaults.
        # In particular, Rec-ID embeddings use N(0, 1), not Xavier. AllRec's
        # padding row remains zero; frozen graph representations are untouched.

    def _build_rec_id_index(self):
        prefix_to_tokens: Dict[Tuple[int, ...], set] = {}
        tokens_to_item: Dict[Tuple[int, ...], int] = {}
        for item_id in range(1, self.dataset.n_items):
            tokens = tuple(int(value) for value in self.item_rec_ids[item_id].tolist())
            tokens_to_item[tokens] = item_id
            if self.constrained_generation:
                for length, next_token in enumerate(tokens):
                    prefix_to_tokens.setdefault(tokens[:length], set()).add(next_token)
        self.prefix_to_tokens: Dict[Tuple[int, ...], Tuple[int, ...]] = {
            prefix: tuple(sorted(values)) for prefix, values in prefix_to_tokens.items()
        }
        self.tokens_to_item = tokens_to_item

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Load weights and synchronize Python Rec-ID lookup structures.

        ``item_id2tokens`` is checkpointed with the trained generator. PyTorch
        restores the tensor buffer but cannot automatically rebuild the Python
        token-to-item dictionary, so doing that explicitly prevents a silent
        mismatch when a checkpoint and preprocessing cache differ.
        """
        try:
            result = super().load_state_dict(
                state_dict, strict=strict, assign=assign
            )
        except TypeError:
            result = super().load_state_dict(state_dict, strict=strict)
        self.item_rec_ids = self.item_id2tokens.detach().cpu().clone()
        self._build_rec_id_index()
        return result

    def _encode(self, input_ids, attention_mask, user_ids):
        padding_mask = ~attention_mask.bool()
        outputs = self.encoder_dropout(self.item_embedding(input_ids))
        users = self.user_embedding(user_ids.view(-1))
        for layer in self.encoder_layers:
            outputs = layer(outputs, users, padding_mask)
        return outputs, padding_mask

    def _decode(self, decoder_input_ids, encoder_outputs, encoder_padding_mask):
        outputs = self.decoder_position(self.rec_id_embedding(decoder_input_ids))
        length = decoder_input_ids.size(1)
        causal = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=outputs.device),
            diagonal=1,
        )
        causal = causal.unsqueeze(0).expand(outputs.size(0), -1, -1)
        for layer in self.decoder_layers:
            outputs = layer(outputs, encoder_outputs, causal, encoder_padding_mask)
        return self.output_projection(outputs)

    def _extract_targets(self, labels):
        if labels.ndim == 1:
            labels = labels.unsqueeze(1)
        valid = labels.ne(self.tokenizer.ignored_label)
        counts = valid.sum(dim=1)
        if not torch.all(counts == 1):
            raise ValueError(
                "MMGRec expects exactly one target item per row; use "
                "single-target labels or expand compression targets first."
            )
        return labels[valid]

    def _prepare_training_inputs(self, batch):
        """Expand AllRec compression supervision without future-item leakage.

        A compression label at position t predicts the item after that position.
        Unlike a causal SASRec encoder, MMGRec attends bidirectionally, so each
        such target needs a separate encoder input containing only positions
        <= t. Keep the framework's packed records and batch-size semantics;
        expansion happens only inside the generator's forward pass.
        """
        labels = batch["labels"]
        if labels.ndim == 1:
            labels = labels.unsqueeze(1)
        valid = labels.ne(self.tokenizer.ignored_label)
        if torch.all(valid.sum(dim=1) == 1):
            return (
                batch["input_ids"], batch["attention_mask"], batch["user_ids"],
                self._extract_targets(labels),
            )
        if (
            self.config["tokenizer_datasets_mode"] != "compression"
            or labels.shape != batch["input_ids"].shape
            or torch.any(valid.sum(dim=1) == 0)
        ):
            raise ValueError("MMGRec multi-target labels require valid compression records.")
        rows, positions = valid.nonzero(as_tuple=True)
        prefix_mask = torch.arange(
            labels.size(1), device=labels.device
        ).unsqueeze(0) <= positions.unsqueeze(1)
        attention_mask = batch["attention_mask"][rows].bool() & prefix_mask
        input_ids = batch["input_ids"][rows].masked_fill(
            ~attention_mask, self.tokenizer.pad_token
        )
        return input_ids, attention_mask, batch["user_ids"][rows], labels[valid]

    def forward(self, batch: dict, return_loss=True):
        input_ids, attention_mask, user_ids, target_items = self._prepare_training_inputs(batch)
        rec_id_tokens = self.item_id2tokens[target_items]
        bos = torch.full(
            (rec_id_tokens.size(0), 1),
            self.tokenizer.bos_token,
            dtype=torch.long,
            device=rec_id_tokens.device,
        )
        eos = torch.full(
            (rec_id_tokens.size(0), 1),
            self.tokenizer.eos_token,
            dtype=torch.long,
            device=rec_id_tokens.device,
        )
        # Official MMGRec trains BOS + four Rec-ID tokens -> four Rec-ID
        # tokens + EOS, while inference keeps exactly the four identifier
        # positions.
        decoder_inputs = torch.cat([bos, rec_id_tokens], dim=1)
        target_tokens = torch.cat([rec_id_tokens, eos], dim=1)
        encoder_outputs, encoder_padding_mask = self._encode(
            input_ids, attention_mask, user_ids
        )
        logits = self._decode(decoder_inputs, encoder_outputs, encoder_padding_mask)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), target_tokens.reshape(-1)
        )
        return MMGRecOutput(loss=loss, logits=logits)

    @torch.no_grad()
    def generate(self, batch: dict, n_return_sequences=1):
        if not 1 <= int(n_return_sequences) < self.dataset.n_items:
            raise ValueError("n_return_sequences must be between 1 and the number of items.")
        encoder_outputs, encoder_padding_mask = self._encode(
            batch["input_ids"], batch["attention_mask"], batch["user_ids"]
        )
        batch_size = encoder_outputs.size(0)
        beam_width = max(self.num_beams, int(n_return_sequences))
        sequences = torch.empty(
            (batch_size, 1, 0), dtype=torch.long, device=encoder_outputs.device
        )
        beam_scores = torch.zeros(batch_size, 1, device=encoder_outputs.device)

        for _ in range(self.tokenizer.rec_id_length):
            current_beams = sequences.size(1)
            flat_sequences = sequences.reshape(batch_size * current_beams, -1)
            bos = torch.full(
                (flat_sequences.size(0), 1),
                self.tokenizer.bos_token,
                dtype=torch.long,
                device=flat_sequences.device,
            )
            decoder_inputs = torch.cat([bos, flat_sequences], dim=1)
            repeated_encoder = encoder_outputs.repeat_interleave(current_beams, dim=0)
            repeated_mask = encoder_padding_mask.repeat_interleave(current_beams, dim=0)
            next_logits = self._decode(
                decoder_inputs, repeated_encoder, repeated_mask
            )[:, -1]
            next_scores = F.log_softmax(next_logits, dim=-1)
            # The old public scripts use ordinary beam search. The paper's
            # inference section specifies valid-prefix constraints, enabled
            # by default here so invalid identifiers cannot consume top-k slots.
            next_scores[:, self.tokenizer.pad_token] = -torch.inf
            next_scores[:, self.tokenizer.bos_token] = -torch.inf
            next_scores[:, self.tokenizer.eos_token] = -torch.inf
            if self.constrained_generation:
                prefixes = flat_sequences.detach().cpu().tolist()
                allowed_mask_cpu = torch.zeros(
                    next_scores.shape, dtype=torch.bool, device="cpu"
                )
                for row, prefix in enumerate(prefixes):
                    allowed = self.prefix_to_tokens.get(tuple(prefix), ())
                    if not allowed:
                        raise RuntimeError(f"Invalid MMGRec beam prefix: {prefix}")
                    allowed_mask_cpu[row, list(allowed)] = True
                allowed_mask = allowed_mask_cpu.to(next_scores.device)
                next_scores = next_scores.masked_fill(
                    ~allowed_mask, -torch.inf
                )
            candidate_scores = next_scores.view(
                batch_size, current_beams, -1
            ) + beam_scores.unsqueeze(-1)
            flat_candidates = candidate_scores.view(batch_size, -1)
            finite_counts = torch.isfinite(flat_candidates).sum(dim=1)
            keep = min(beam_width, int(finite_counts.min().item()))
            beam_scores, indices = torch.topk(flat_candidates, k=keep, dim=1)
            parent = torch.div(indices, self.tokenizer.vocab_size, rounding_mode="floor")
            tokens = indices.remainder(self.tokenizer.vocab_size)
            gathered = sequences.gather(
                1, parent.unsqueeze(-1).expand(-1, -1, sequences.size(-1))
            )
            sequences = torch.cat([gathered, tokens.unsqueeze(-1)], dim=-1)

        if sequences.size(1) < int(n_return_sequences):
            raise ValueError(
                f"Requested {n_return_sequences} recommendations, but the "
                f"decoder produced only {sequences.size(1)} candidate sequences."
            )
        result = [
            [self.tokens_to_item.get(tuple(tokens), 0) for tokens in rows]
            for rows in sequences[:, :n_return_sequences].cpu().tolist()
        ]
        return torch.tensor(result, dtype=torch.long, device=encoder_outputs.device)
