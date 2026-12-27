"""FLAME (SIGIR 2026), implemented from the modular ensemble formulation."""
from itertools import combinations
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from allrec.model import AbstractModel
from .tokenizer import left_pad, targets


class Encoder(nn.Module):
    def __init__(self, cfg, count):
        super().__init__()
        d, p = cfg["n_embd"], cfg["dropout_rate"]
        self.items = nn.Embedding(count, d, padding_idx=0)
        self.positions = nn.Embedding(cfg["max_item_seq_len"], d)
        self.norm = nn.LayerNorm(d, eps=1e-12)
        self.dropout = nn.Dropout(p)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(d, cfg["n_head"], 4 * d, p, "gelu",
                                       layer_norm_eps=1e-12, batch_first=True)
            for _ in range(cfg["n_layer"])
        )
        for block in self.layers:
            block.dropout.p = 0.0  # FFN 只在第二个线性层后应用 dropout。
        for layer in self.modules():
            if isinstance(layer, (nn.Embedding, nn.Linear)):
                nn.init.normal_(layer.weight, std=cfg["initializer_range"])
                if isinstance(layer, nn.Linear):
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.MultiheadAttention):
                nn.init.normal_(layer.in_proj_weight, std=cfg["initializer_range"])

    def embed(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device)
        return self.dropout(self.norm(self.items(ids) + self.positions(pos)))

    def encode(self, x, mask):
        mask = mask.repeat_interleave(self.layers[0].self_attn.num_heads, dim=0)
        for layer in self.layers:
            x = layer(x, src_mask=mask)
        return x


class FLAME(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.student = Encoder(config, dataset.n_items)
        self.anchor = None

    def _scores(self, ids):
        valid = ids.ne(0)
        allowed = (valid[:, :, None] & valid[:, None, :]).tril()
        if not self.training:
            # 推理快路径不能对整行屏蔽的位置做 softmax。PAD 仅允许关注自身。
            allowed.diagonal(dim1=-2, dim2=-1).fill_(True)
        mask = (~allowed).float() * -10000
        last = self.student.encode(self.student.embed(ids), mask)[:, -1]
        return last @ self.student.items.weight[1:].T, mask

    def _alignment(self, ids, mask):
        # 两套嵌入与两套编码器产生四种表示。冻结编码器仍须对学生输入传梯度。
        pair = torch.cat((self.student.embed(ids), self.anchor.embed(ids)), dim=1)
        mask = mask.repeat(1, 2, 2)
        views = []
        for net in (self.student, self.anchor):
            h = net.encode(pair, mask)
            views.extend((h[:, ids.size(1) - 1], h[:, -1]))
        weights, losses = [], []
        n = len(ids)
        labels = (torch.arange(2 * n, device=ids.device) + n) % (2 * n)
        for a, b in combinations(views, 2):
            weights.append(-(a * b).sum(-1).mean())
            z = torch.cat((a, b))
            logits = (z @ z.T) / self.config["tau"]
            losses.append(F.cross_entropy(logits.fill_diagonal_(-10000), labels))
        return torch.stack(weights).softmax(0) @ torch.stack(losses)

    def forward(self, batch):
        ids = left_pad(batch)
        scores, mask = self._scores(ids)
        loss = F.cross_entropy(scores, targets(batch) - 1)
        if self.anchor is not None:
            loss = loss + self.coefficient * self._alignment(ids, mask)
        return SimpleNamespace(loss=loss)

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        scores, _ = self._scores(left_pad(batch))
        return scores.topk(n_return_sequences, dim=1).indices + 1
