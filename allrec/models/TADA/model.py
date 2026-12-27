"""Tail-aware augmentation and preference-based mixup for SASRec."""
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from allrec.model import AbstractModel
from .tokenizer import left_pad


class TADA(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        d, p = config["n_embd"], config["dropout_rate"]
        self.items = nn.Embedding(dataset.n_items, d, padding_idx=0)
        self.positions = nn.Embedding(config["max_item_seq_len"], d)
        self.norm = nn.LayerNorm(d, eps=1e-12)
        self.dropout = nn.Dropout(p)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(d, config["n_head"], 4 * d, p, "gelu",
                                       layer_norm_eps=1e-12, batch_first=True)
            for _ in range(config["n_layer"])
        )
        for block in self.layers:
            block.dropout.p = 0.0
        for layer in self.modules():
            if isinstance(layer, (nn.Embedding, nn.Linear)):
                nn.init.normal_(layer.weight, std=config["initializer_range"])
                if isinstance(layer, nn.Linear):
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.MultiheadAttention):
                nn.init.normal_(layer.in_proj_weight, std=config["initializer_range"])

    def encode(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device)
        x = self.dropout(self.norm(self.items(ids) + self.positions(pos)))
        valid = ids[:, None, :].ne(0) & (pos[:, None] >= pos)
        if not self.training:
            # 仅在推理时消除全屏蔽行，保留训练时 Mixup 使用的原始表示。
            valid.diagonal(dim1=-2, dim2=-1).fill_(True)
        mask = (~valid).float().repeat_interleave(self.config["n_head"], 0) * -10000
        for layer in self.layers:
            x = layer(x, src_mask=mask)
        return x

    def _alpha(self, x):
        beta = x.new_tensor(self.config["beta"], dtype=torch.float32)
        return torch.distributions.Beta(beta, beta).sample((len(x), 1, 1))

    @staticmethod
    def _loss(x, positive, negative, mask):
        pos = (x * positive).sum(-1)
        neg = (x * negative).sum(-1)
        return (F.softplus(-pos) + F.softplus(neg))[mask].mean()

    def _group_loss(self, x, pos, neg):
        if not len(x):
            return x.new_zeros(())
        alpha = self._alpha(x)
        order = torch.randperm(len(x), device=x.device)

        def mix(t):
            return alpha * t + (1 - alpha) * t[order]

        return self._loss(mix(x), mix(self.items(pos)), mix(self.items(neg)), pos.ne(0))

    def forward(self, batch):
        x = self.encode(batch["input_ids"])
        pos, neg = batch["labels"], batch["negative"]
        loss = self._loss(x, self.items(pos), self.items(neg), pos.ne(0))
        first, second = self.encode(batch["first"]), self.encode(batch["second"])
        alpha = self._alpha(x)
        ap, an = batch["aug_pos"], batch["aug_neg"]
        loss = loss + self._loss(alpha * first + (1 - alpha) * second,
                                 self.items(ap), self.items(an), ap.ne(0))
        for mask in (batch["tail"], ~batch["tail"]):
            loss = loss + self._group_loss(torch.cat((x[mask], second[mask])),
                                           torch.cat((pos[mask], ap[mask])),
                                           torch.cat((neg[mask], an[mask])))
        return SimpleNamespace(loss=loss)

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        scores = self.encode(left_pad(batch))[:, -1] @ self.items.weight[1:].T
        return scores.topk(n_return_sequences, dim=1).indices + 1
