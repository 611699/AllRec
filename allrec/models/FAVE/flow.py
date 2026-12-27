import math

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    """Explicit attention operations support forward-mode differentiation."""
    def __init__(self, d, heads, p):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.out = (nn.Linear(d, d) for _ in range(4))
        nn.init.xavier_normal_(self.out.weight)
        self.drop = nn.Dropout(p)
        width = d // heads
        if d % heads or width % 2:
            raise ValueError("FAVE requires an even RoPE width per head.")
        self.register_buffer("freq", 10000 ** (-torch.arange(0, width, 2).float() / width))

    def forward(self, x, context, valid=None):
        n, length, d = x.shape
        phase = torch.outer(torch.arange(length, device=x.device).float(), self.freq).repeat(1, 2)

        def split(y):
            return y.view(n, length, self.heads, -1).transpose(1, 2)

        def rotate(y):
            a, b = y.chunk(2, -1)
            return y * phase.cos() + torch.cat((-b, a), -1) * phase.sin()

        q, k = rotate(split(self.q(x))), rotate(split(self.k(context)))
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
        if valid is not None:
            scores = scores.masked_fill(~valid[:, None, :, None], torch.finfo(scores.dtype).min)
        result = self.drop(scores.softmax(-1)) @ split(self.v(context))
        return self.out(result.transpose(1, 2).reshape(n, length, d))


class Block(nn.Module):
    def __init__(self, cfg, rate):
        super().__init__()
        d, p = cfg["n_embd"], cfg["dropout_rate"]
        self.rate = rate
        self.drop = nn.Dropout(p)
        self.norm = nn.RMSNorm(d, eps=1e-8)
        self.attn = Attention(d, cfg["n_head"], p)
        self.ff_norm = nn.RMSNorm(d, eps=1e-8)
        self.ff = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(approximate="tanh"),
                                nn.Dropout(p), nn.Linear(4*d, d))
        for layer in self.ff:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def residual(self, y):
        if not self.training or self.rate == 0:
            return y
        keep = 1 - self.rate
        return y * (torch.rand(len(y), 1, 1, device=y.device) < keep) / keep

    def forward(self, x, valid):
        z = self.norm(x)
        x = x + self.residual(self.drop(self.attn(z, z, valid)))
        return x + self.residual(self.drop(self.ff(self.ff_norm(x))))


class Flow(nn.Module):
    def __init__(self, cfg, count):
        super().__init__()
        d = cfg["n_embd"]
        self.register_buffer("freq", 10000 ** (-torch.arange(0, d, 2).float() / d))
        self.noise = cfg["lambda_uncertainty"]
        self.times = nn.ModuleList(
            nn.Sequential(nn.Linear(d, 4*d), nn.SiLU(), nn.Linear(4*d, d)) for _ in range(2)
        )
        self.blocks = nn.ModuleList(Block(cfg, rate) for rate in
                                    torch.linspace(0, cfg["drop_path_rate"], cfg["n_layer"]).tolist())
        self.tap = cfg["n_layer"] - cfg["last"]
        self.output = nn.Sequential(nn.Dropout(cfg["dropout_rate"]), nn.LayerNorm(d, eps=1e-12))
        dims = [d, *cfg["decoder_layers"], count]
        layers = []
        for a, b in zip(dims, dims[1:]):
            layers.extend((nn.Linear(a, b), nn.Tanh()))
        self.decoder = nn.Sequential(*layers[:-1])

    def forward(self, history, valid, z, t, r):
        condition = z
        for net, time in zip(self.times, (t, r - t)):
            phase = time[:, None] * self.freq
            condition = condition + net(torch.cat((phase.cos(), phase.sin()), dim=-1))
        scale = self.noise * (1 + torch.randn_like(history))
        x = history + scale * condition[:, None]
        tap = x[:, -1]
        for index, block in enumerate(self.blocks, 1):
            x = block(x, valid)
            if index == self.tap:
                tap = x[:, -1]
        return self.output(x)[:, -1], tap
