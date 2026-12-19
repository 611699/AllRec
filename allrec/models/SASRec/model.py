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


@dataclass
class SASRecOutput:
    loss: Optional[torch.Tensor] = None
    last_hidden_state: Optional[torch.Tensor] = None
    final_states: Optional[torch.Tensor] = None
    attn_probs: Optional[torch.Tensor] = None


class SASRecSelfAttention(nn.Module):
    """
    SASRec 的因果自注意力子层.

    这里对齐作者官方 TensorFlow 仓库的子层细节:
    - Q 来自 layer-normalized query_states
    - K/V 来自未归一化的 key_value_states
    - residual 加回的是归一化后的 query_states
    - 保留官方实现中的 key/query masking 行为
    """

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
    """
    SASRec 的 point-wise FFN 子层.

    对齐官方仓库中的 point-wise 两层前馈网络:
    - 两层线性变换等价于官方的 1x1 Conv
    - residual 加回的是外部 layer-normalized 输入
    """

    def __init__(
        self,
        n_embd: int,
        dropout_rate: float,
    ):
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
        outputs = outputs + hidden_states
        return outputs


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
        self.self_attention = SASRecSelfAttention(
            n_embd=n_embd,
            n_head=n_head,
            dropout_rate=dropout_rate,
        )
        self.feed_forward = SASRecPointWiseFeedForward(
            n_embd=n_embd,
            dropout_rate=dropout_rate,
        )

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attention_queries = self.attention_layer_norm(hidden_states)
        hidden_states, attn_probs = self.self_attention(
            query_states=attention_queries,
            key_value_states=hidden_states,
            attention_mask=attention_mask,
        )
        feed_forward_inputs = self.forward_layer_norm(hidden_states)
        hidden_states = self.feed_forward(feed_forward_inputs)
        hidden_states = hidden_states * attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        return hidden_states, attn_probs


class SASRec(AbstractModel):
    """
    按 SASRec 官方仓库细节对齐的顺序推荐模型.

    与论文保持一致的部分:
    - 共享 item embedding 作为输入和预测层参数
    - learnable positional embedding
    - 因果 self-attention + point-wise FFN
    - BCE 正负采样目标

    与官方仓库不同但按用户要求保留 AllRec 习惯的部分:
    - 数据构造仍沿用 AllRec 的 `tokenizer_datasets_mode`
    - 训练循环, 调度器与评估流程仍走 AllRec 通用 Trainer
    """

    def __init__(self, config: dict, dataset: AbstractDataset, tokenizer: AbstractTokenizer):
        super().__init__(config, dataset, tokenizer)
        self.logger = getLogger()

        self.n_embd = config["n_embd"]
        self.n_layer = config["n_layer"]
        self.n_head = config["n_head"]
        self.dropout_rate = config["dropout_rate"]
        self.layer_norm_epsilon = config["layer_norm_epsilon"]
        self.neg_sampling_max_attempts = config.get("neg_sampling_max_attempts", 100)

        self.item_embs = nn.Embedding(
            dataset.n_items,
            self.n_embd,
            padding_idx=0,
        )
        self.position_embs = nn.Embedding(
            tokenizer.max_history_sequence_len,
            self.n_embd,
        )
        self.embd_dropout = nn.Dropout(self.dropout_rate)

        self.sasrec_blocks = nn.ModuleList(
            [
                SASRecBlock(
                    n_embd=self.n_embd,
                    n_head=self.n_head,
                    dropout_rate=self.dropout_rate,
                    layer_norm_epsilon=self.layer_norm_epsilon,
                )
                for _ in range(self.n_layer)
            ]
        )
        self.last_layer_norm = nn.LayerNorm(self.n_embd, eps=self.layer_norm_epsilon)

        self.register_buffer(
            "position_ids",
            torch.arange(tokenizer.max_history_sequence_len, dtype=torch.long).unsqueeze(0),
            persistent=False,
        )

        self._reset_parameters()
        self.log("SASRec init")

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.item_embs.weight)
        nn.init.xavier_uniform_(self.position_embs.weight)
        with torch.no_grad():
            self.item_embs.weight[0].zero_()

    def _sample_negative_labels(self, positive_labels: torch.Tensor) -> torch.Tensor:
        """
        随机为每个有效监督位置采 1 个负样本, 仅要求 `neg != pos`.

        这里不再依赖 `user_id` 或用户历史集合, 以减少 CPU/Python 侧操作.
        无效监督位置保持为 0.
        """

        negative_labels = torch.zeros_like(positive_labels)
        positive_mask = positive_labels.ne(self.tokenizer.ignored_label)
        if not torch.any(positive_mask):
            return negative_labels

        max_item_id = self.dataset.n_items - 1
        if max_item_id <= 1:
            raise ValueError("SASRec requires at least 2 non-padding items for negative sampling.")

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
        emb_params = sum(
            p.numel() for p in self.item_embs.parameters() if p.requires_grad
        ) + sum(
            p.numel() for p in self.position_embs.parameters() if p.requires_grad
        )
        non_emb_params = total_params - emb_params
        max_width = len(str(total_params))
        return (
            f"#Embedding parameters:     {emb_params:>{max_width}}\n"
            f"#Non-embedding parameters: {non_emb_params:>{max_width}}\n"
            f"#Total trainable parameters:{total_params:>{max_width}}\n"
        )

    def forward(self, batch: dict, return_loss: bool = True) -> SASRecOutput:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        batch_size, seq_len = input_ids.shape
        position_ids = self.position_ids[:, :seq_len].expand(batch_size, -1)

        # 输入端使用共享 item embedding, 并按作者实现乘上 sqrt(d).
        hidden_states = self.item_embs(input_ids) * math.sqrt(self.n_embd)
        hidden_states = hidden_states + self.position_embs(position_ids)
        hidden_states = self.embd_dropout(hidden_states)
        hidden_states = hidden_states * attention_mask.unsqueeze(-1).to(hidden_states.dtype)

        last_attn_probs = None
        for block in self.sasrec_blocks:
            hidden_states, last_attn_probs = block(hidden_states, attention_mask)
        hidden_states = self.last_layer_norm(hidden_states)

        outputs = SASRecOutput(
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

        negative_labels = self._sample_negative_labels(positive_labels=positive_labels)

        selected_states = hidden_states.reshape(-1, self.n_embd)[label_mask.reshape(-1)]
        positive_item_ids = positive_labels.reshape(-1)[label_mask.reshape(-1)]
        negative_item_ids = negative_labels.reshape(-1)[label_mask.reshape(-1)]

        positive_item_embs = self.item_embs(positive_item_ids)
        negative_item_embs = self.item_embs(negative_item_ids)

        pos_logits = torch.sum(selected_states * positive_item_embs, dim=-1)
        neg_logits = torch.sum(selected_states * negative_item_embs, dim=-1)

        # -log(sigmoid(pos)) - log(1 - sigmoid(neg))
        loss = (F.softplus(-pos_logits) + F.softplus(neg_logits)).mean()
        outputs.loss = loss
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

        item_embs = self.item_embs.weight[1:]
        item_logits = torch.matmul(states, item_embs.T)
        preds = item_logits.topk(n_return_sequences, dim=-1).indices + 1
        return preds
