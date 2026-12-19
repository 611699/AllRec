import math
from dataclasses import dataclass
from logging import getLogger
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer
from .sasrec_block import CustomGPT2Block


@dataclass
class RecJPQOutput:
    loss: Optional[torch.Tensor] = None
    last_hidden_state: Optional[torch.Tensor] = None
    final_states: Optional[torch.Tensor] = None
    attn_probs: Optional[torch.Tensor] = None


class SASRecSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout_rate: float):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(
                f"n_embd ({n_embd}) must be divisible by n_head ({n_head})."
            )
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        self.query = nn.Linear(n_embd, n_embd)
        self.key = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout_rate)
        self._reset_parameters()

    def _reset_parameters(self):
        for module in (self.query, self.key, self.value):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        x = x.view(batch_size, seq_len, self.n_head, self.head_dim)
        return x.permute(0, 2, 1, 3)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_head, seq_len, head_dim = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.view(batch_size, seq_len, n_head * head_dim)

    def forward(
        self,
        query_states: torch.Tensor,
        key_value_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = self._split_heads(self.query(query_states))
        key = self._split_heads(self.key(key_value_states))
        value = self._split_heads(self.value(key_value_states))

        attn_scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.head_dim)
        batch_size, _, seq_len, _ = attn_scores.shape

        key_padding_mask = attention_mask.bool().view(batch_size, 1, 1, seq_len)
        attn_scores = attn_scores.masked_fill(~key_padding_mask, -1e9)

        causal_mask = torch.tril(
            torch.ones(seq_len, seq_len, device=attn_scores.device, dtype=torch.bool)
        ).view(1, 1, seq_len, seq_len)
        attn_scores = attn_scores.masked_fill(~causal_mask, -1e9)

        attn_probs = F.softmax(attn_scores, dim=-1)
        query_mask = attention_mask.bool().view(batch_size, 1, seq_len, 1)
        attn_probs = attn_probs * query_mask.to(attn_probs.dtype)
        attn_probs = self.dropout(attn_probs)

        context = torch.matmul(attn_probs, value)
        context = self._merge_heads(context)
        outputs = query_states + context
        return outputs, attn_probs


class SASRecPointWiseFeedForward(nn.Module):
    def __init__(self, n_embd: int, dropout_rate: float):
        super().__init__()
        self.dense_1 = nn.Linear(n_embd, n_embd)
        self.dense_2 = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout_rate)
        self._reset_parameters()

    def _reset_parameters(self):
        for module in (self.dense_1, self.dense_2):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        outputs = self.dense_1(hidden_states)
        outputs = F.relu(outputs)
        outputs = self.dropout(outputs)
        outputs = self.dense_2(outputs)
        outputs = self.dropout(outputs)
        return outputs + hidden_states


class SASRecBlock(nn.Module):
    def __init__(
        self,
        n_embd: int,
        n_head: int,
        dropout_rate: float,
        layer_norm_epsilon: float,
    ):
        super().__init__()
        self.attention_layer_norm = nn.LayerNorm(n_embd, eps=layer_norm_epsilon)
        self.forward_layer_norm = nn.LayerNorm(n_embd, eps=layer_norm_epsilon)
        self.self_attention = SASRecSelfAttention(n_embd, n_head, dropout_rate)
        self.feed_forward = SASRecPointWiseFeedForward(n_embd, dropout_rate)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attention_inputs = self.attention_layer_norm(hidden_states)
        hidden_states, attn_probs = self.self_attention(
            query_states=attention_inputs,
            key_value_states=attention_inputs,
            attention_mask=attention_mask,
        )
        feed_forward_inputs = self.forward_layer_norm(hidden_states)
        hidden_states = self.feed_forward(feed_forward_inputs)
        hidden_states = hidden_states * attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        return hidden_states, attn_probs


class RecJPQGPT2Block(CustomGPT2Block):
    """
    RecJPQ 使用本目录的 GPT2-style block 结构。

    唯一差异是 padding 适配：RecJPQ tokenizer 使用左 padding，padding query
    在因果注意力下可能没有任何可见 key。这里用有限极小值替代 -inf，并在
    softmax 后清零 padding query，避免 NaN。
    """

    def _attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, n_head, seq_len, _ = q.size()
        attn_scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)

        if (
            not hasattr(self, "causal_mask")
            or self.causal_mask.shape[-1] != seq_len
        ):
            causal_mask = torch.tril(
                torch.ones((seq_len, seq_len), device=q.device, dtype=torch.bool)
            ).view(1, 1, seq_len, seq_len)
            if hasattr(self, "causal_mask"):
                self.causal_mask = causal_mask
            else:
                self.register_buffer("causal_mask", causal_mask, persistent=False)

        key_mask = attention_mask.bool().view(-1, 1, 1, seq_len)
        combined_mask = self.causal_mask & key_mask
        attn_scores = attn_scores.masked_fill(
            ~combined_mask,
            torch.finfo(attn_scores.dtype).min,
        )

        attn_probs = F.softmax(attn_scores, dim=-1)
        query_mask = attention_mask.bool().view(-1, 1, seq_len, 1)
        attn_probs = attn_probs * query_mask.to(attn_probs.dtype)
        attn_probs = self.attn_dropout(attn_probs)

        out = torch.matmul(attn_probs, v)
        return out, attn_probs


class RecJPQItemCodeLayer(nn.Module):
    """
    固定 item code + 可训练 sub-embedding codebooks.

    逻辑对齐官方 RecJPQ:
    - item -> m 个离散 code
    - 每个 codebook 有 `codebook_size` 个 centroid
    - 输入 embedding 与输出打分都通过同一组 centroids 完成
    """

    def __init__(
        self,
        n_embd: int,
        n_codebook: int,
        codebook_size: int,
        item_code_matrix: torch.Tensor,
    ):
        super().__init__()
        if n_embd % n_codebook != 0:
            raise ValueError(
                f"n_embd ({n_embd}) must be divisible by n_codebook ({n_codebook})."
            )
        self.n_embd = n_embd
        self.n_codebook = n_codebook
        self.codebook_size = codebook_size
        self.sub_embd = n_embd // n_codebook

        self.register_buffer("item_codes", item_code_matrix.long(), persistent=True)
        self.register_buffer(
            "codebook_indices",
            torch.arange(n_codebook, dtype=torch.long),
            persistent=False,
        )

        self.centroids = nn.Parameter(
            torch.empty(n_codebook, codebook_size, self.sub_embd)
        )
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.uniform_(self.centroids, a=-0.05, b=0.05)

    def _lookup_sub_embeddings(self, item_codes: torch.Tensor) -> torch.Tensor:
        view_shape = [1] * (item_codes.dim() - 1) + [self.n_codebook]
        codebook_indices = self.codebook_indices.view(*view_shape).expand_as(item_codes)
        return self.centroids[codebook_indices, item_codes]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        input_codes = self.item_codes[input_ids]
        sub_embs = self._lookup_sub_embeddings(input_codes)
        return sub_embs.reshape(*input_ids.shape, self.n_embd)

    def embed_items(self, item_ids: torch.Tensor) -> torch.Tensor:
        item_codes = self.item_codes[item_ids]
        item_sub_embs = self._lookup_sub_embeddings(item_codes)
        return item_sub_embs.reshape(*item_ids.shape, self.n_embd)

    def score_items(
        self,
        seq_states: torch.Tensor,
        item_ids: torch.Tensor,
        normalize: bool = False,
    ) -> torch.Tensor:
        if normalize:
            seq_states = F.normalize(seq_states, dim=-1)
        seq_sub_states = seq_states.reshape(-1, self.n_codebook, self.sub_embd)
        item_codes = self.item_codes[item_ids.reshape(-1)]
        item_sub_embs = self._lookup_sub_embeddings(item_codes)
        if normalize:
            item_sub_embs = F.normalize(
                item_sub_embs.reshape(-1, self.n_embd),
                dim=-1,
            ).reshape(-1, self.n_codebook, self.sub_embd)
        return (seq_sub_states * item_sub_embs).sum(dim=-1).sum(dim=-1)

    def _compute_item_norms(self, item_codes: torch.Tensor) -> torch.Tensor:
        norm_sq = self.centroids.new_zeros(item_codes.shape[0])
        for codebook_idx in range(self.n_codebook):
            centroid_norm_sq = self.centroids[codebook_idx].pow(2).sum(dim=-1)
            norm_sq += centroid_norm_sq.index_select(
                dim=0,
                index=item_codes[:, codebook_idx],
            )
        return norm_sq.clamp_min(0.0).sqrt().clamp_min(1e-12)

    def score_all_items(
        self,
        seq_states: torch.Tensor,
        normalize: bool = False,
    ) -> torch.Tensor:
        if normalize:
            seq_states = F.normalize(seq_states, dim=-1)
        seq_sub_states = seq_states.reshape(seq_states.shape[0], self.n_codebook, self.sub_embd)
        centroid_scores = torch.einsum("bmd,mcd->bmc", seq_sub_states, self.centroids)

        item_codes = self.item_codes[1:]
        all_scores = seq_states.new_zeros((seq_states.shape[0], item_codes.shape[0]))
        for codebook_idx in range(self.n_codebook):
            all_scores += centroid_scores[:, codebook_idx].index_select(
                dim=1,
                index=item_codes[:, codebook_idx],
            )
        if normalize:
            all_scores = all_scores / self._compute_item_norms(item_codes).unsqueeze(0)
        return all_scores


class RecJPQ(AbstractModel):
    """
    按论文方法名命名的 RecJPQ 模型, 内部固定使用 SASRec backbone.

    训练逻辑:
    - 对每个有效位置采 1 个随机负样本, 仅要求 `neg != pos`
    - 使用 sampled BCE: softplus(-pos) + softplus(neg)
    """

    def __init__(self, config: dict, dataset: AbstractDataset, tokenizer: AbstractTokenizer):
        super().__init__(config, dataset, tokenizer)
        self.logger = getLogger()

        self.n_embd = int(config["n_embd"])
        self.n_layer = int(config.get("n_layer", 1))
        self.n_head = int(config["n_head"])
        self.n_inner = int(config.get("n_inner", 4 * self.n_embd))
        self.embd_pdrop = float(config.get("embd_pdrop", config.get("dropout_rate", 0.5)))
        self.attn_pdrop = float(config.get("attn_pdrop", config.get("dropout_rate", 0.5)))
        self.resid_pdrop = float(config.get("resid_pdrop", 0.0))
        self.layer_norm_epsilon = float(config.get("layer_norm_epsilon", 1e-6))
        self.initializer_range = float(config.get("initializer_range", 0.02))
        self.loss_type = str(config.get("loss_type", "sampled_bce")).lower()
        self.neg_sampling_max_attempts = int(config.get("neg_sampling_max_attempts", 100))
        self.temperature = float(config.get("temperature", 0.07))
        self.filter_seen_items = bool(config.get("filter_seen_items", False))

        if self.loss_type not in {"sampled_bce", "batch_infonce"}:
            raise ValueError(
                f"Unsupported loss_type: {self.loss_type}. "
                "Expected one of: sampled_bce, batch_infonce."
            )

        self.item_code_layer = RecJPQItemCodeLayer(
            n_embd=self.n_embd,
            n_codebook=int(config["n_codebook"]),
            codebook_size=int(config["codebook_size"]),
            item_code_matrix=tokenizer.item_code_matrix,
        )
        self.position_embs = nn.Embedding(
            tokenizer.max_history_sequence_len,
            self.n_embd,
        )
        self.embd_dropout = nn.Dropout(self.embd_pdrop)

        gpt2blockconfig = {
            "n_embd": self.n_embd,
            "n_head": self.n_head,
            "n_inner": self.n_inner,
            "activation_function": config.get("activation_function", "gelu_new"),
            "resid_pdrop": self.resid_pdrop,
            "attn_pdrop": self.attn_pdrop,
            "layer_norm_epsilon": self.layer_norm_epsilon,
            "initializer_range": self.initializer_range,
        }
        self.gpt2_blocks = nn.ModuleList(
            [RecJPQGPT2Block(gpt2blockconfig) for _ in range(self.n_layer)]
        )
        self.register_buffer(
            "position_ids",
            torch.arange(tokenizer.max_history_sequence_len, dtype=torch.long).unsqueeze(0),
            persistent=False,
        )

        nn.init.normal_(self.position_embs.weight, mean=0.0, std=self.initializer_range)
        self.log("RecJPQ init")

    def _sample_negative_labels(self, positive_labels: torch.Tensor) -> torch.Tensor:
        negative_labels = torch.zeros_like(positive_labels)
        positive_mask = positive_labels.ne(self.tokenizer.ignored_label)
        if not torch.any(positive_mask):
            return negative_labels

        max_item_id = self.dataset.n_items - 1
        if max_item_id <= 1:
            raise ValueError("RecJPQ requires at least 2 non-padding items for negative sampling.")

        negative_labels[positive_mask] = torch.randint(
            low=1,
            high=max_item_id + 1,
            size=(positive_mask.sum().item(),),
            device=positive_labels.device,
            dtype=positive_labels.dtype,
        )

        for _ in range(self.neg_sampling_max_attempts):
            collision_mask = positive_mask & negative_labels.eq(positive_labels)
            if not torch.any(collision_mask):
                return negative_labels
            negative_labels[collision_mask] = torch.randint(
                low=1,
                high=max_item_id + 1,
                size=(collision_mask.sum().item(),),
                device=positive_labels.device,
                dtype=positive_labels.dtype,
            )

        collision_mask = positive_mask & negative_labels.eq(positive_labels)
        if torch.any(collision_mask):
            fallback_negative_labels = positive_labels[collision_mask] + 1
            fallback_negative_labels = torch.where(
                fallback_negative_labels > max_item_id,
                torch.ones_like(fallback_negative_labels),
                fallback_negative_labels,
            )
            negative_labels[collision_mask] = fallback_negative_labels

        return negative_labels

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = self.item_code_layer.centroids.numel() + sum(
            p.numel() for p in self.position_embs.parameters() if p.requires_grad
        )
        non_emb_params = total_params - emb_params
        max_width = len(str(total_params))
        return (
            f"#Embedding parameters:     {emb_params:>{max_width}}\n"
            f"#Non-embedding parameters: {non_emb_params:>{max_width}}\n"
            f"#Total trainable parameters:{total_params:>{max_width}}\n"
        )

    def forward(self, batch: dict, return_loss: bool = True) -> RecJPQOutput:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        batch_size, seq_len = input_ids.shape
        position_ids = self.position_ids[:, :seq_len].expand(batch_size, -1)

        hidden_states = self.item_code_layer(input_ids)
        hidden_states = hidden_states + self.position_embs(position_ids)
        hidden_states = self.embd_dropout(hidden_states)
        padding_mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        hidden_states = hidden_states * padding_mask

        last_attn_probs = None
        for block in self.gpt2_blocks:
            block_outputs = block(
                q_input=hidden_states,
                k_input=hidden_states,
                v_input=hidden_states,
                attention_mask=attention_mask,
            )
            hidden_states = block_outputs.last_hidden_state * padding_mask
            last_attn_probs = block_outputs.attn_probs

        outputs = RecJPQOutput(
            last_hidden_state=hidden_states,
            final_states=hidden_states,
            attn_probs=last_attn_probs,
        )
        if not return_loss:
            return outputs

        positive_labels = batch["labels"]
        label_mask = positive_labels.ne(self.tokenizer.ignored_label)
        if not torch.any(label_mask):
            outputs.loss = hidden_states.sum() * 0.0
            return outputs

        selected_states = hidden_states.reshape(-1, self.n_embd)[label_mask.reshape(-1)]
        positive_item_ids = positive_labels.reshape(-1)[label_mask.reshape(-1)]

        if self.loss_type == "batch_infonce":
            selected_states = F.normalize(selected_states, dim=-1)
            positive_item_embs = self.item_code_layer.embed_items(positive_item_ids)
            positive_item_embs = F.normalize(positive_item_embs, dim=-1)
            item_logits = torch.matmul(
                selected_states,
                positive_item_embs.T,
            ) / self.temperature
            pos_indices = torch.arange(
                positive_item_ids.shape[0],
                device=positive_item_ids.device,
            )
            outputs.loss = F.cross_entropy(item_logits, pos_indices)
            return outputs

        negative_labels = self._sample_negative_labels(positive_labels)
        negative_item_ids = negative_labels.reshape(-1)[label_mask.reshape(-1)]
        pos_logits = self.item_code_layer.score_items(
            selected_states,
            positive_item_ids,
            normalize=True,
        )
        neg_logits = self.item_code_layer.score_items(
            selected_states,
            negative_item_ids,
            normalize=True,
        )
        # 对归一化后的 [positive + sampled negatives] logits 做项内平均。
        outputs.loss = (
            F.softplus(-pos_logits) + F.softplus(neg_logits)
        ).mean() / 2.0
        return outputs

    def generate(self, batch: dict, n_return_sequences: int = 1):
        outputs = self.forward(batch, return_loss=False)
        final_states = outputs.final_states

        position_ids = torch.arange(
            final_states.shape[1],
            device=final_states.device,
        ).unsqueeze(0)
        last_token_indices = (
            batch["attention_mask"].long() * position_ids
        ).argmax(dim=-1)
        states = final_states.gather(
            dim=1,
            index=last_token_indices.view(-1, 1, 1).expand(-1, 1, self.n_embd),
        ).squeeze(1)

        item_logits = self.item_code_layer.score_all_items(states, normalize=True)
        if self.filter_seen_items:
            seen_item_ids = batch["input_ids"]
            seen_mask = seen_item_ids.ne(0)
            if torch.any(seen_mask):
                batch_indices = torch.arange(
                    seen_item_ids.shape[0],
                    device=seen_item_ids.device,
                ).unsqueeze(1).expand_as(seen_item_ids)
                item_logits = item_logits.clone()
                item_logits[
                    batch_indices[seen_mask],
                    seen_item_ids[seen_mask] - 1,
                ] = float("-inf")
        preds = item_logits.topk(n_return_sequences, dim=-1).indices + 1
        return preds
