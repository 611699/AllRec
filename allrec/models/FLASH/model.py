"""FLASH: https://arxiv.org/abs/2610.07402. Reference: https://github.com/KevinC2015/Flash."""
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GPT2Config, GPT2Model

from allrec.model import AbstractModel


class FLASH(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.slots = config["n_codebook"]
        self.size = config["codebook_size"]
        self.register_buffer("codes", torch.from_numpy(tokenizer.codes), persistent=False)
        offsets = torch.arange(self.slots) * self.size + 1
        self.register_buffer("tokens", F.pad(self.codes + offsets, (0, 0, 1, 0)), persistent=False)

        keys = ("n_embd", "n_layer", "n_head", "n_inner", "activation_function",
                "resid_pdrop", "embd_pdrop", "attn_pdrop", "layer_norm_epsilon", "initializer_range")
        self.gpt2 = GPT2Model(GPT2Config(
            vocab_size=tokenizer.vocab_size, n_positions=config["max_item_seq_len"],
            eos_token_id=tokenizer.eos_token, **{key: config[key] for key in keys}
        ))
        width = config["n_embd"]
        self.heads = nn.ModuleList()
        for _ in range(self.slots):
            linear = nn.Linear(width, width)
            nn.init.zeros_(linear.weight)
            self.heads.append(linear)
        self.aggregate = nn.Linear(width * self.slots, width)
        self.log_temperature = nn.Parameter(torch.full((self.slots,), math.log(config["temperature"])))
        self.align_weight = config["align_weight"]
        if self.align_weight > 0:
            text = torch.as_tensor(tokenizer.text_embs, dtype=torch.float32)
            self.register_buffer("text", F.pad(text, (0, 0, 1, 0)), persistent=False)
            self.project = nn.Linear(text.shape[1], width)

    def _encode(self, batch):
        ids = self.tokens[batch["input_ids"]]
        vectors = self.gpt2.wte(ids)
        if self.training and self.config["codebook_dropout"] > 0:
            keep = torch.rand(ids.shape, device=ids.device) > self.config["codebook_dropout"]
            minimum = max(self.slots // 2, 1)
            # 对保留不足一半码位的物品重新均匀抽取，按实际保留数量缩放。
            sparse = keep.sum(-1) < minimum
            if sparse.any():
                sample = torch.rand(keep[sparse].shape, device=ids.device)
                keep[sparse] = sample.argsort(-1).argsort(-1) < minimum
            weights = keep * (self.slots / keep.sum(-1, keepdim=True))
            vectors = vectors * weights.unsqueeze(-1)
        inputs = self.aggregate(vectors.flatten(2))
        hidden = self.gpt2(inputs_embeds=inputs, attention_mask=batch["attention_mask"],
                           use_cache=False).last_hidden_state
        return inputs, hidden

    def _logits(self, hidden):
        # 只对受监督的位置或最后一个有效位置计算并行预测头。
        states = torch.stack([hidden + F.silu(head(hidden)) for head in self.heads], dim=1)
        table = self.gpt2.wte.weight[1:-1].reshape(self.slots, self.size, -1)
        scores = torch.einsum("bmd,mkd->bmk", F.normalize(states, dim=-1), F.normalize(table, dim=-1))
        return scores / self.log_temperature.exp()[:, None]

    def forward(self, batch):
        inputs, hidden = self._encode(batch)
        labels = batch["labels"]
        valid = labels != self.tokenizer.ignored_label
        logits = self._logits(hidden[valid])
        targets = self.codes[labels[valid] - 1]
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        if self.align_weight > 0:
            mask = batch["attention_mask"].bool()
            projected = self.project(self.text[batch["input_ids"][mask]])
            similarity = (F.normalize(inputs[mask], dim=-1) * F.normalize(projected, dim=-1)).sum(-1)
            loss = loss - self.align_weight * similarity.mean()
        table = self.gpt2.wte.weight[1:-1]
        loss = loss + self.config["codebook_l2_weight"] * table.square().sum(-1).mean()
        return SimpleNamespace(loss=loss)

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        _, hidden = self._encode(batch)
        rows = torch.arange(len(hidden), device=hidden.device)
        log_probs = self._logits(hidden[rows, batch["seq_lens"].reshape(-1) - 1]).log_softmax(-1)
        # 按真实物品累加码位分数，避免构造 [batch, 全库物品数, 码位数] 的大张量。
        scores = log_probs.new_zeros((len(hidden), len(self.codes)))
        for slot in range(self.slots):
            scores.add_(log_probs[:, slot].index_select(1, self.codes[:, slot]))
        return scores.topk(n_return_sequences, dim=1).indices + 1
