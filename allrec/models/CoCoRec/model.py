"""Paper-based CoCoRec (SIGIR 2021), independent of other model directories.

Paper: https://doi.org/10.1145/3404835.3462832
Official GRU reference: RenqinCai/CoCoRec, be1432e9c7f2eb992b8548a583da11fac062c02b.
The self-attention and collaborative-memory modules are reconstructed from the paper.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers.utils import ModelOutput

from allrec.model import AbstractModel


@dataclass
class CoCoRecOutput(ModelOutput):
    loss: torch.Tensor = None
    item_loss: torch.Tensor = None
    category_loss: torch.Tensor = None
    log_probs: torch.Tensor = None
    category_logits: torch.Tensor = None
    memory_values: torch.Tensor = None
    memory_categories: torch.Tensor = None
    memory_users: torch.Tensor = None


class AttentionBlock(nn.Module):
    """论文的 LN(H + FFN(MHA(H)))，仅对已知前缀做双向注意力。"""
    def __init__(self, size, heads, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(size, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(size, size * 4), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(size * 4, size), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(size)

    def forward(self, hidden, mask):
        values, _ = self.attention(hidden, hidden, hidden, key_padding_mask=~mask,
                                   need_weights=False)
        return self.norm(hidden + self.ffn(values)) * mask.unsqueeze(-1)


class HistoryEncoder(nn.Module):
    def __init__(self, size, length, layers, heads, dropout):
        super().__init__()
        self.position = nn.Embedding(length + 1, size, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([AttentionBlock(size, heads, dropout) for _ in range(layers)])

    def forward(self, embedded, lengths):
        columns = torch.arange(embedded.size(1), device=embedded.device)
        mask = columns.unsqueeze(0) < lengths.unsqueeze(1)
        # 论文按距离下一行为的相对位置编号：[T,...,1]，PAD 为 0。
        positions = (lengths.unsqueeze(1) - columns.unsqueeze(0)).clamp(min=0)
        hidden = self.dropout(embedded + self.position(positions)) * mask.unsqueeze(-1)
        for layer in self.layers:
            hidden = layer(hidden, mask)
        return hidden[torch.arange(hidden.size(0), device=hidden.device), lengths - 1]


class CoCoRec(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.n_items = dataset.n_items
        self.n_categories = tokenizer.n_categories
        self.hidden_size = int(config["hidden_size"])
        category_size = int(config["category_hidden_size"])
        self.category_topk = int(config["category_topk"])
        self.memory_size = int(config["memory_size"])
        self.n_neighbors = int(config["n_neighbors"])
        self.negative_sample_size = int(config["negative_sample_size"])
        self.item_loss_weight = float(config["item_loss_weight"])
        heads, layers = int(config["n_heads"]), int(config["n_layers"])
        dropout = float(config["dropout_prob"])
        if (min(self.hidden_size, category_size, heads, layers, self.category_topk,
                self.memory_size, self.n_neighbors) < 1 or self.n_items < 2):
            raise ValueError("CoCoRec dimensions, head/layer counts, top-k and memory sizes must be positive.")
        if self.hidden_size % heads or category_size % heads:
            raise ValueError("Both hidden sizes must be divisible by n_heads.")
        if not 0 <= self.item_loss_weight <= 1 or self.negative_sample_size < 0 or not 0 <= dropout < 1:
            raise ValueError("Invalid loss weight, negative_sample_size or dropout_prob.")
        self.register_buffer("item_categories", tokenizer.item_categories.clone())
        self.register_buffer("category_active", tokenizer.category_active.clone())
        self.register_buffer("item_popularity", tokenizer.item_freq.float())
        self.register_buffer("training_stage", torch.tensor(1, dtype=torch.long))
        self.item_embedding = nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)
        self.category_embedding = nn.Embedding(self.n_categories, category_size, padding_idx=0)
        args = (layers, heads, dropout)
        self.in_category_encoder = HistoryEncoder(
            self.hidden_size, int(config["category_history_len"]), *args)
        self.recent_encoder = HistoryEncoder(self.hidden_size, int(config["max_item_seq_len"]), *args)
        self.gate_encoder = HistoryEncoder(category_size, int(config["max_item_seq_len"]), *args)
        self.fusion = nn.Sequential(nn.Linear(self.hidden_size * 3, self.hidden_size), nn.ReLU(),
                                    nn.Dropout(dropout), nn.Linear(self.hidden_size, self.hidden_size))
        self.apply(self._init_weights)
        # 论文以随机状态初始化每类 F 个槽位；实际用户写入后逐步替换随机先验。
        memory = torch.empty(self.n_categories, self.memory_size, self.hidden_size).normal_(std=0.02)
        memory[0].zero_()
        self.register_buffer("memory", memory)
        self.register_buffer("memory_users", torch.full((self.n_categories, self.memory_size), -1, dtype=torch.long))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # 外部权重和最佳权重恢复统一校验；必须在任何参数/buffer 被覆盖前完成。
        for name in ("item_categories", "category_active"):
            saved = state_dict.get(name)
            current = getattr(self.tokenizer, name)
            if (not isinstance(saved, torch.Tensor) or saved.shape != current.shape
                    or not torch.equal(saved.detach().cpu(), current.detach().cpu())):
                raise ValueError(
                    f"Checkpoint {name} is incompatible with the current tokenizer mapping; "
                    "use a checkpoint trained with the same category mapping.")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def encode(self, batch):
        ids, lengths = batch["input_ids"], batch["seq_lens"]
        if (ids.ndim != 2 or lengths.shape != (ids.size(0),) or (lengths < 1).any()
                or (lengths > ids.size(1)).any() or ids.size(0) == 0
                or (lengths >= self.recent_encoder.position.num_embeddings).any()):
            raise ValueError("CoCoRec requires nonempty right-padded histories and valid seq_lens.")
        columns = torch.arange(ids.size(1), device=ids.device)
        mask = columns.unsqueeze(0) < lengths.unsqueeze(1)
        if not torch.equal(mask, batch["attention_mask"].bool()) or not torch.equal(mask, ids.ne(0)):
            raise ValueError("CoCoRec attention_mask/input_ids must agree with right padding.")
        recent = self.recent_encoder(self.item_embedding(ids), lengths)
        gate = self.gate_encoder(self.category_embedding(self.item_categories[ids]), lengths)
        # 输入/输出物品嵌入、类别嵌入分别共享；不为输出另建矩阵。
        category_logits = F.linear(gate, self.category_embedding.weight)
        category_logits = category_logits.masked_fill(~self.category_active, -float("inf"))
        category_ids = batch["category_ids"]
        cat_lengths = batch["category_seq_lens"]
        cat_inputs = batch["category_input_ids"]
        if (category_ids.shape != cat_lengths.shape or cat_inputs.shape[:2] != category_ids.shape
                or (cat_lengths < 0).any() or (cat_lengths > cat_inputs.size(-1)).any()
                or not torch.equal(category_ids.ne(0), cat_lengths.gt(0))):
            raise ValueError("Invalid category subsequence shapes or lengths.")
        valid = cat_lengths.gt(0)
        cat_mask = torch.arange(cat_inputs.size(-1), device=ids.device) < cat_lengths.unsqueeze(-1)
        if not torch.equal(cat_mask, cat_inputs.ne(0)):
            raise ValueError("Category subsequences must be right-padded according to their lengths.")
        if not valid.any():
            raise ValueError("Each batch needs at least one nonempty category subsequence.")
        encoded = self.in_category_encoder(self.item_embedding(cat_inputs[valid]), cat_lengths[valid])
        states = encoded.new_zeros(*category_ids.shape, self.hidden_size)
        states[valid] = encoded
        return recent, category_logits, states, valid

    def read_memory(self, queries, categories, users):
        """按类别做内积 Top-f 检索，在选中邻居内归一化；排除目标用户。"""
        shape = queries.shape
        queries = queries.reshape(-1, self.hidden_size)
        categories = categories.reshape(-1)
        users = users[:, None].expand(shape[:2]).reshape(-1)
        result = torch.zeros_like(queries)
        for category in categories.unique():
            rows = categories.eq(category).nonzero(as_tuple=True)[0]
            memory = self.memory[category].detach()
            # 仅 float() 仍会被外层 autocast 降精度；检索及归一化需显式退出 autocast。
            with torch.autocast(device_type=queries.device.type, enabled=False):
                memory = memory.float()
                scores = queries[rows].float() @ memory.T
                allowed = self.memory_users[category][None].ne(users[rows, None])
                scores = scores.masked_fill(~allowed, -float("inf"))
                values, indices = scores.topk(min(self.n_neighbors, self.memory_size), dim=-1)
                valid = torch.isfinite(values)
                weights = values.masked_fill(~valid, torch.finfo(values.dtype).min).softmax(-1) * valid
                weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
                neighbors = (weights.unsqueeze(-1) * memory[indices]).sum(1)
            result = result.index_copy(0, rows, neighbors.to(result.dtype))
        return result.reshape(shape)

    @torch.no_grad()
    def update_memory(self, categories, users, values):
        """只由训练器在优化步骤后调用；多卡输入需先按 rank 顺序汇总。"""
        if not self.training:
            raise RuntimeError("Validation/test must never write CoCoRec memory.")
        keep = categories.gt(0) & users.gt(0)
        categories, users, values = categories[keep], users[keep], values[keep].to(self.memory.dtype)
        for category in categories.unique():
            rows = categories.eq(category).nonzero(as_tuple=True)[0]
            # 同一用户同一类别保留本次最后一次状态，刷新其 FIFO 位置。
            latest = {}
            for row in rows.tolist():
                latest[int(users[row])] = row
            rows = torch.tensor(sorted(latest.values())[-self.memory_size:], device=values.device)
            new_users, new_values = users[rows], values[rows]
            old_keep = ~torch.isin(self.memory_users[category], new_users)
            remaining = self.memory_size - len(rows)
            old_users = self.memory_users[category][old_keep][-remaining:] if remaining else new_users[:0]
            old_values = self.memory[category][old_keep][-remaining:] if remaining else new_values[:0]
            self.memory_users[category].copy_(torch.cat((old_users, new_users)))
            self.memory[category].copy_(torch.cat((old_values, new_values)))

    def sample_candidates(self, labels):
        """候选首列为正物品；负例按训练流行度无放回采样，排除 PAD 和正例。"""
        weights = self.item_popularity.unsqueeze(0).expand(len(labels), -1).clone()
        weights.scatter_(1, labels[:, None], 0)
        count = min(self.negative_sample_size, int(weights.gt(0).sum(-1).min()))
        if count == 0:
            return labels[:, None]
        negatives = torch.multinomial(weights, count, replacement=False)
        return torch.cat((labels[:, None], negatives), dim=-1)

    def forward(self, batch, return_loss=True):
        recent, category_logits, states, valid = self.encode(batch)
        labels = None
        if return_loss:
            if batch["labels"].shape != (recent.size(0), 1):
                raise ValueError("CoCoRec requires one target per prefix, labels shape [B, 1].")
            labels = batch["labels"][:, 0]
            if (labels <= 0).any() or (labels >= self.n_items).any():
                raise ValueError("Targets must be real item IDs.")
        gate_log_probs = category_logits.log_softmax(-1)
        if return_loss and self.training and int(self.training_stage) == 1:
            selected = self.item_categories[labels, None]
            selected_log_probs = recent.new_zeros(len(labels), 1)
        else:
            selected_log_probs, selected = gate_log_probs.topk(
                min(self.category_topk, int(self.category_active.sum())), dim=-1)
        matches = selected[:, :, None].eq(batch["category_ids"][:, None, :])
        # 对不存在的预测类别得到零向量；仍保留编码器在计算图中的连接，兼容 DDP。
        own = torch.bmm(matches.to(states.dtype), states)
        neighbors = self.read_memory(own, selected, batch["user_ids"])
        context = recent[:, None, :].expand_as(own)
        fused = self.fusion(torch.cat((context, own, neighbors), dim=-1))
        candidates = None
        if return_loss and self.training and self.negative_sample_size > 0:
            candidates = self.sample_candidates(labels)
            logits = torch.einsum("bkh,bnh->bkn", fused, self.item_embedding(candidates))
        else:
            logits = F.linear(fused, self.item_embedding.weight[1:])
        # Eq.(3)：每个分支先对物品做 softmax，再乘类别概率求和。
        # Top-k 概率保留原质量，不重新归一化；用 logsumexp 稳定计算。
        log_probs = torch.logsumexp(logits.float().log_softmax(-1) + selected_log_probs.float()[:, :, None], dim=1)
        if candidates is None:
            # PAD 作为常数补回，避免对全为 -inf 的 PAD 分支做 logsumexp 后产生 NaN 梯度。
            log_probs = F.pad(log_probs, (1, 0), value=-float("inf"))
        if return_loss:
            targets = torch.zeros_like(labels) if candidates is not None else labels
            item_loss = F.nll_loss(log_probs, targets)
            category_loss = F.cross_entropy(category_logits.float(), self.item_categories[labels])
            return CoCoRecOutput(
                loss=self.item_loss_weight * item_loss + (1 - self.item_loss_weight) * category_loss,
                item_loss=item_loss, category_loss=category_loss,
                log_probs=log_probs, category_logits=category_logits,
                memory_values=states[valid].detach(),
                memory_categories=batch["category_ids"][valid].detach(),
                memory_users=batch["user_ids"][:, None].expand(valid.shape)[valid].detach())
        return CoCoRecOutput(log_probs=log_probs, category_logits=category_logits)

    def calculate_loss(self, batch):
        return self.forward(batch).loss

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        if self.training:
            raise RuntimeError("Call model.eval() before CoCoRec.generate().")
        if not 1 <= n_return_sequences < self.n_items:
            raise ValueError("Requested top-k exceeds the number of real items.")
        scores = self.forward(batch, return_loss=False).log_probs
        return scores[:, 1:].topk(n_return_sequences, dim=-1).indices + 1
