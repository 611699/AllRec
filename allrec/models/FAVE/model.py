"""Two-stage FAVE with the released model's one-step inference rule."""
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from allrec.model import AbstractModel
from .flow import Flow
from .tokenizer import left_pad, targets


class FAVE(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.stage = "finetune"
        self.items = nn.Embedding(dataset.n_items, config["n_embd"])
        self.embed = nn.Sequential(nn.Dropout(config["emb_dropout"]),
                                   nn.LayerNorm(config["n_embd"], eps=1e-12))
        self.flow = Flow(config, dataset.n_items)
        self.scale = 1 / config["eps"] - 1

    def get_extra_state(self):
        # 单独加载预训练权重时也要恢复多步采样和该阶段的 dropout。
        return self.stage

    def set_extra_state(self, stage):
        self.set_stage(stage)

    def set_stage(self, stage):
        self.stage = stage
        pre = stage == "pretrain"
        self.items.requires_grad_(pre)
        for layer in self.flow.modules():
            if isinstance(layer, nn.Dropout):
                layer.p = self.config["pretrain_dropout" if pre else "dropout_rate"]

    def _anchor(self, history, valid, ratio):
        # 左填充时有效区间是末尾的 length 个位置。按作者实现，ratio 表示保留概率。
        length = valid.sum(1)
        pos = history.size(1) - length + (torch.rand(len(history), device=history.device) * length).long()
        base = history[torch.arange(len(history), device=history.device), pos]
        return base * (torch.rand_like(base) > 1 - ratio)

    def _reconstruction(self, ids, representation, ratio):
        prediction = self.flow.decoder(representation)
        target = torch.zeros_like(prediction).scatter_(1, ids, 1)
        target[:, 0] = 0
        # 全批次按有放回方式抽取零位置，重复位置只计一次，分母保留完整矩阵大小。
        mask = target.bool()
        zero = (~mask).flatten().nonzero().flatten()
        amount = min(len(zero), int(mask.sum().item() * ratio))
        sampled = torch.randint(len(zero), (amount,), device=ids.device)
        mask.view(-1)[zero[sampled]] = True
        return F.mse_loss(prediction * mask, target)

    def _pretrain(self, ids, history, target):
        cfg = self.config
        u = torch.rand(len(ids), device=ids.device)
        t = 1 - u - cfg["s_modsamp"] * ((torch.pi * u / 2).cos().square() - 1 + u)
        t = t * (1 - cfg["eps"]) + cfg["eps"]
        z = torch.lerp(torch.randn_like(target), target, t[:, None])
        pred, tap = self.flow(history, ids.ne(0), z, t * self.scale, torch.ones_like(t))
        aux = self._reconstruction(ids, tap, cfg["pretrain_mask_ratio"])
        return pred, F.mse_loss(pred, target) + cfg["loss_pretrain_weight"] * aux

    def _finetune(self, ids, history, target):
        cfg = self.config
        valid = ids.ne(0)
        t = torch.rand(len(ids), device=ids.device)
        r = t + (1 - t) * torch.rand_like(t)
        r = r.masked_fill(torch.rand_like(t) < cfg["mask_end"], 1)
        start = self._anchor(history, valid, cfg["train_mask_ratio"])
        z = torch.lerp(start, target, t[:, None])
        velocity = target - start

        def field(point, time, end):
            return self.flow(history, valid, point, time * self.scale, end * self.scale)[0]

        with torch.autocast(device_type=ids.device.type, enabled=False):
            pred, derivative = torch.func.jvp(
                field, (z, t, r), (velocity, torch.ones_like(t), torch.zeros_like(r))
            )
        final = z + (1 - t[:, None]) * pred
        aux = self._reconstruction(ids, final, cfg["mask_ratio"])
        loss = (F.mse_loss(pred, velocity) + cfg["loss_aux_weight"] * aux
                + cfg["loss_straight_weight"] * derivative.square().mean())
        return final, loss

    def forward(self, batch):
        ids, label = left_pad(batch), targets(batch)
        history, target = self.embed(self.items(ids)), self.items(label)
        if self.stage == "pretrain":
            pred, loss = self._pretrain(ids, history, target)
        else:
            pred, loss = self._finetune(ids, history, target)
        ce = F.cross_entropy(pred @ self.items.weight.T, label)
        return SimpleNamespace(loss=loss + self.config[self.stage + "_ce"] * ce)

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        ids = left_pad(batch)
        history = self.embed(self.items(ids))
        valid = ids.ne(0)
        pre = self.stage == "pretrain"
        steps = self.config["sample_N"] if pre else 1
        start = (torch.randn_like(history[:, -1]) if pre else
                 self._anchor(history, valid, self.config["infer_mask_ratio"]))
        x = start
        eps = self.config["eps"]
        for step in range(steps):
            t = x.new_full((len(x),), eps + step * (1 - eps) / steps)
            pred, _ = self.flow(history, valid, x, t * self.scale, torch.ones_like(t) * self.scale)
            # 官方 Euler 采样器使用相对初始向量的增量，微调时一步即为网络输出。
            x = x + (pred - start) / steps
        scores = x @ self.items.weight[1:].T
        return scores.topk(n_return_sequences, dim=1).indices + 1
