"""RKRec for AllRec, adapted from https://github.com/TBI805/RKRec (MIT)."""
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from allrec.model import AbstractModel
from .layers import RationalKernelLayer


class RKRec(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        dim = config["n_embd"]
        dropout = config["dropout_rate"]
        self.cl_weight = config["cl_weight"]
        self.temperature = config["cl_temperature"]
        self.fir_order = config["fir_order"]
        if config["kernel_size"] <= self.fir_order:
            raise ValueError("RKRec requires kernel_size >= fir_order + 1.")
        self.item_embedding = nn.Embedding(dataset.n_items, dim, padding_idx=0)
        self.input_layer_norm = nn.LayerNorm(dim, eps=1e-12)
        self.input_dropout = nn.Dropout(dropout)
        self.mixer_layers = nn.ModuleList([
            RationalKernelLayer(dim, config["n_groups"], config["n_poles"],
                                self.fir_order, config["kernel_size"], config["pole_max"], dropout)
            for _ in range(config["n_layer"])
        ])
        # Only the final layer produces the two auxiliary representations.
        for i, layer in enumerate(self.mixer_layers):
            if i < len(self.mixer_layers) - 1 or self.cl_weight <= 0:
                layer.aux_layer_norm.requires_grad_(False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Embedding):
                nn.init.zeros_(module.weight[0])
            elif module.bias is not None:
                nn.init.zeros_(module.bias)

    def encode(self, batch, auxiliary=False):
        ids = batch["input_ids"]
        mask = ids.ne(0).unsqueeze(-1)
        x = self.input_layer_norm(self.input_dropout(self.item_embedding(ids))) * mask
        rows = torch.arange(ids.size(0), device=ids.device)
        last = batch["seq_lens"].reshape(-1) - 1
        for i, layer in enumerate(self.mixer_layers):
            if auxiliary and i == len(self.mixer_layers) - 1:
                return tuple(view[rows, last] for view in layer(x, return_aux=True))
            x = layer(x) * mask
        return x[rows, last]

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        scores = self.encode(batch) @ self.item_embedding.weight[1:].T
        return scores.topk(n_return_sequences, dim=1).indices + 1

    def _contrastive_loss(self, view, targets, valid=None):
        # Match the reference's detached full vocabulary and PAD mask.
        items = F.normalize(self.item_embedding.weight.detach(), dim=-1)
        logits = F.normalize(view, dim=-1) @ items.T
        logits = logits.float() / self.temperature
        logits[:, 0] = -1e9
        losses = F.cross_entropy(logits, targets, label_smoothing=0.1, reduction="none")
        if valid is None:
            return losses.mean()
        return (losses * valid).sum() / valid.sum().clamp_min(1)

    def forward(self, batch):
        labels = batch["labels"]
        targets = labels[labels.ne(self.tokenizer.ignored_label)]
        if self.cl_weight > 0:
            state, short, long = self.encode(batch, auxiliary=True)
        else:
            state = self.encode(batch)
        logits = state @ self.item_embedding.weight.T
        loss = F.cross_entropy(logits, targets, label_smoothing=0.1)
        if self.cl_weight > 0:
            valid = batch["seq_lens"].reshape(-1) > self.fir_order + 1
            short_loss = self._contrastive_loss(short, targets)
            long_loss = self._contrastive_loss(long, targets, valid)
            loss = loss + self.cl_weight * (short_loss + long_loss) / 2
        return SimpleNamespace(loss=loss, logits=logits)
