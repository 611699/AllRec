"""REDS adapted from https://github.com/JaneHubb/REDS (ACM TOIS 2026).

Upstream commit: eacbc942eee1b3223cd49ba6bcef1994292bc996
Attention and FFN layers below follow the official implementation.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from transformers.utils import ModelOutput
from allrec.model import AbstractModel


@dataclass
class REDSOutput(ModelOutput):
    loss: torch.Tensor = None
    loss_UI: torch.Tensor = None
    loss_IC: torch.Tensor = None
    loss_UC: torch.Tensor = None
    output_UI: torch.Tensor = None
    output_IC: torch.Tensor = None
    output_UC: torch.Tensor = None
    topk_indices: torch.Tensor = None


class REDS(AbstractModel):
    """双嵌入、共享编码器、标签引导的批内检索及跨用户 CE 监督。"""

    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.n_items = dataset.n_items
        self.max_seq_length = int(config["max_item_seq_len"])
        self.n_layers = int(config["n_layers"])
        self.n_heads = int(config["n_heads"])
        self.hidden_size = int(config["hidden_size"])
        self.topk = int(config["n_retrieval"])
        self.negative_sample_mode = config.get("negative_sample_mode", "in_batch")
        if self.negative_sample_mode not in ("full", "in_batch"):
            raise ValueError("negative_sample_mode must be 'full' or 'in_batch'.")
        if self.topk < 0 or self.n_layers < 1 or self.max_seq_length < 1:
            raise ValueError("n_retrieval must be >= 0; n_layers and max_item_seq_len must be > 0.")
        if config["loss_type"] != "CE":
            raise ValueError("REDS supports the paper's CE objective only.")
        # 训练切分原始交互计数，不累计展开后的重复窗口；映射随 checkpoint 保存。
        self.register_buffer("item_freq", tokenizer.item_freq.clone())
        values, ids = torch.unique(self.item_freq, sorted=True, return_inverse=True)
        self.register_buffer("frequency_values", values)
        self.register_buffer("frequency_ids", ids)
        # 不同频率一一映射为紧凑索引，不分箱、不量化，遵循论文的查找表设计。
        self.item_embedding_I = nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)
        self.position_embedding_I = nn.Embedding(self.max_seq_length, self.hidden_size)
        self.freq_embedding_I = nn.Embedding(len(values), self.hidden_size)
        self.item_embedding_C = nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)
        self.position_embedding_C = nn.Embedding(self.max_seq_length, self.hidden_size)
        self.freq_embedding_C = nn.Embedding(len(values), self.hidden_size)
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(float(config["dropout_prob"]))
        self.trm_layers_IC = nn.ModuleList([
            trm_layer(self.n_heads, self.hidden_size, float(config["dropout_attn"]))
            for _ in range(self.n_layers)])
        self.trm_layers_UC = nn.ModuleList([
            trm_layer(self.n_heads, self.hidden_size, float(config["dropout_attn"]))])
        self.loss_fct = nn.CrossEntropyLoss()
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def _encode(self, batch):
        item_seq = batch["input_ids"]
        mask = batch["attention_mask"].bool()
        lengths = batch["seq_lens"].long()
        if item_seq.ndim != 2 or item_seq.shape != mask.shape:
            raise ValueError("input_ids and attention_mask must have shape [B, L].")
        batch_size, width = item_seq.shape
        if batch_size == 0 or width == 0 or width > self.max_seq_length:
            raise ValueError("REDS needs a nonempty batch with L <= max_item_seq_len.")
        if lengths.shape != (batch_size,) or (lengths < 1).any() or (lengths > width).any():
            raise ValueError("Every REDS sample needs at least one valid history item.")
        columns = torch.arange(width, device=item_seq.device)
        if not torch.equal(mask, columns.unsqueeze(0) < lengths.unsqueeze(1)):
            raise ValueError("REDS expects right-padded histories matching seq_lens.")
        # 右补齐输入保留官方左补齐有效 token 的绝对位置编号。
        positions = (columns.unsqueeze(0) + self.max_seq_length - lengths.unsqueeze(1))
        positions = positions.clamp(max=self.max_seq_length - 1)
        causal = columns.unsqueeze(1) >= columns.unsqueeze(0)
        allowed = causal[None, None] & mask[:, None, None, :]
        frequency_ids = self.frequency_ids[item_seq]
        gather = (lengths - 1).view(-1, 1, 1).expand(-1, 1, self.hidden_size)

        def encode_branch(item_embedding, position_embedding, frequency_embedding):
            hidden = (item_embedding(item_seq) + position_embedding(positions)
                      + frequency_embedding(frequency_ids))
            hidden = self.LayerNorm(self.dropout(hidden))
            attention_mask = (~allowed).to(hidden.dtype) * -10000.0
            for layer in self.trm_layers_IC:
                hidden = layer(hidden, hidden, attention_mask)
            return hidden.gather(1, gather).squeeze(1)

        return (encode_branch(self.item_embedding_I, self.position_embedding_I, self.freq_embedding_I),
                encode_branch(self.item_embedding_C, self.position_embedding_C, self.freq_embedding_C))

    def _retrieve(self, output_IC, labels=None):
        # 候选仅为本卡当前批次，排除自身；单样本时 K=0，仅保留自身信息。
        query = output_IC if labels is None else self.item_embedding_C(labels)
        similarity = F.normalize(query, dim=-1) @ F.normalize(output_IC, dim=-1).T
        similarity.fill_diagonal_(-float("inf"))
        return similarity.topk(min(self.topk, output_IC.size(0) - 1), dim=-1).indices

    def _augment(self, output_IC, indices, training_views):
        batch_size, k = indices.shape
        query = output_IC.unsqueeze(1)
        candidates = torch.cat((output_IC[indices], query), dim=1)
        # 训练时广播出 K+1 行相同注意力，再独立 Dropout；对应 [邻居, 自身] 标签。
        rows = k + 1 if training_views else 1
        mask = output_IC.new_zeros(batch_size, self.n_heads, rows, k + 1)
        return self.trm_layers_UC[0](query, candidates, mask)

    def forward(self, batch, return_loss=True):
        output_UI, output_IC = self._encode(batch)
        labels = None
        if return_loss:
            labels = batch["labels"]
            if labels.shape != (output_IC.size(0), 1):
                raise ValueError("REDS requires one next-item label per sample, shape [B, 1].")
            labels = labels[:, 0].long()
            if (labels <= 0).any() or (labels >= self.n_items).any():
                raise ValueError("REDS labels must be real item IDs.")
        indices = self._retrieve(output_IC, labels)
        augmented = self._augment(output_IC, indices, return_loss)
        result = REDSOutput(output_UI=output_UI, output_IC=output_IC,
                            output_UC=augmented, topk_indices=indices)
        if return_loss:
            if self.negative_sample_mode == "in_batch":
                # 每个样本的目标物品占一列，重复物品也保留，且不屏蔽同物品列。
                # UI/IC 正样本是当前行对应列；UC 各视图对应邻居列及自身列。
                item_embeddings_I = self.item_embedding_I(labels)
                item_embeddings_C = self.item_embedding_C(labels)
                own_targets = torch.arange(labels.size(0), device=labels.device)
                targets = torch.cat((indices, own_targets.unsqueeze(1)), dim=1).reshape(-1)
            else:
                # 全物品模式保留官方 CE 候选集合（含 PAD 列）与原始标签。
                item_embeddings_I = self.item_embedding_I.weight
                item_embeddings_C = self.item_embedding_C.weight
                own_targets = labels
                targets = torch.cat((labels[indices], labels.unsqueeze(1)), dim=1).reshape(-1)
            result.loss_UI = self.loss_fct(output_UI @ item_embeddings_I.T, own_targets)
            result.loss_IC = self.loss_fct(output_IC @ item_embeddings_C.T, own_targets)
            result.loss_UC = self.loss_fct(
                augmented.reshape(-1, self.hidden_size) @ item_embeddings_C.T, targets)
            result.loss = result.loss_UI + result.loss_IC + result.loss_UC
        return result

    def calculate_loss(self, batch):
        return self.forward(batch).loss

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1, generate_heatmap=False):
        if self.training:
            raise RuntimeError("Call model.eval() before REDS.generate().")
        if not 1 <= n_return_sequences < self.n_items:
            raise ValueError("Requested top-k exceeds the number of real items.")
        # 不读取评估标签；保留官方 UI + (IC + UC) 评分与全部真实候选物品。
        outputs = self.forward(batch, return_loss=False)
        collaborative = outputs.output_IC + outputs.output_UC[:, 0]
        scores = (outputs.output_UI @ self.item_embedding_I.weight.T
                  + collaborative @ self.item_embedding_C.weight.T)
        return scores[:, 1:].topk(n_return_sequences, dim=-1).indices + 1


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        n_heads,
        hidden_size,
        hidden_dropout_prob,
        attn_dropout_prob,
        layer_norm_eps,
        ):
        super(MultiHeadAttention, self).__init__()
        if hidden_size % n_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (hidden_size, n_heads)
            )

        self.num_attention_heads = n_heads
        self.attention_head_size = int(hidden_size / n_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.sqrt_attention_head_size = math.sqrt(self.attention_head_size)

        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)

        self.softmax = nn.Softmax(dim=-1)
        self.attn_dropout = nn.Dropout(attn_dropout_prob)

        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.out_dropout = nn.Dropout(hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x

    def forward(self, query, key, attention_mask):
        mixed_query_layer = self.query(query)
        mixed_key_layer = self.key(key)
        mixed_value_layer = self.value(key)
        query_layer = self.transpose_for_scores(mixed_query_layer).permute(0, 2, 1, 3)
        key_layer = self.transpose_for_scores(mixed_key_layer).permute(0, 2, 3, 1)
        value_layer = self.transpose_for_scores(mixed_value_layer).permute(0, 2, 1, 3)

        # Take the dot product between "query" and "key" to get the raw attention scores.
        attention_scores = torch.matmul(query_layer, key_layer)
        attention_scores = attention_scores / self.sqrt_attention_head_size
        attention_scores = attention_scores + attention_mask

        # Normalize the attention scores to probabilities.
        attention_probs = self.softmax(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + query)
        return hidden_states

class TransformerLayer(nn.Module):
    def __init__(self, n_heads, hidden_size, dropout):
        super(TransformerLayer, self).__init__()
        self.multi_head_attention = MultiHeadAttention(
                n_heads, hidden_size, hidden_dropout_prob=dropout, attn_dropout_prob=dropout, layer_norm_eps=1e-12
        )

    def forward(self, hidden_states, k_hidden_states, attention_mask):
        attention_output = self.multi_head_attention(hidden_states, k_hidden_states, attention_mask)
        return attention_output

class trm_layer(nn.Module):
    def __init__(self, n_heads, hidden_size, dropout):
        super().__init__()
        self.layer = TransformerLayer(
            n_heads=n_heads,
            hidden_size=hidden_size,
            dropout=dropout,
        )
        self.ffn = FeedForward(hidden_size=hidden_size, inner_size=hidden_size*4, dropout=dropout)

    def forward(self, input_tensor, key_tensor, attention_mask):
        hidden_states = self.layer(input_tensor, key_tensor,  attention_mask)
        output = self.ffn(hidden_states)

        return output

class FeedForward(nn.Module):
    def __init__(self, hidden_size, inner_size, dropout):
        super().__init__()
        self.w_1 = nn.Linear(hidden_size, inner_size)
        self.w_2 = nn.Linear(inner_size, hidden_size)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)

    def forward(self, input_tensor):
        hidden_states = self.w_1(input_tensor)
        hidden_states = self.activation(hidden_states)

        hidden_states = self.w_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states
