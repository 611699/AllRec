from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .transport import balanced_centers, fused_loss, unbalanced


def _mlp(widths):
    layers = []
    for a, b in zip(widths, widths[1:]):
        linear = nn.Linear(a, b)
        nn.init.xavier_normal_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.extend([linear, nn.ReLU()])
    return nn.Sequential(*layers[:-1])


class RQVAE(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.cfg = cfg
        dims = [width, *cfg["rqvae_layers"], cfg["rqvae_latent_dim"]]
        self.encoder = _mlp(dims)
        self.decoder = _mlp(dims[::-1])
        self.books = nn.ModuleList(
            nn.Embedding(cfg["codebook_size"], dims[-1]) for _ in range(cfg["n_codebook"])
        )

    def forward(self, x, initialize=False):
        residual = self.encoder(x)
        total = 0
        losses, diversity = [], []
        for layer, book in enumerate(self.books):
            if initialize:
                centers = balanced_centers(residual, book.num_embeddings, self.cfg["rqvae_kmeans_iters"])
                with torch.no_grad():
                    book.weight.copy_(centers)
            cost = torch.cdist(residual.detach(), book.weight.detach()).square()
            if layer == len(self.books) - 1:
                plan = unbalanced(cost, self.cfg)
                hard = book(plan.argmax(1))
                value = plan @ book.weight.detach()
            else:
                hard = value = book(cost.argmin(1))
            losses.append(F.mse_loss(hard, residual.detach()) + 0.25 * F.mse_loss(residual, hard.detach()))
            diversity.append(torch.cdist(book.weight, book.weight).mean())
            straight = residual + (value - residual).detach()
            total = total + straight
            residual = residual - straight
        out = self.decoder(total)
        return (F.mse_loss(out, x) + torch.stack(losses).mean()
                + self.cfg["ot_loss_weight"] * fused_loss(x, out, self.cfg)
                - self.cfg["diversity_loss_weight"] * torch.stack(diversity).mean())

    @torch.no_grad()
    def distances(self, x, revive=False):
        residual = self.encoder(x)
        costs = []
        for book in self.books:
            cost = torch.cdist(residual, book.weight).square()
            costs.append(cost)
            ids = cost.argmin(1)
            if revive:
                dead = (ids.bincount(minlength=book.num_embeddings) == 0).nonzero().flatten()[:len(x)]
                if len(dead):
                    rows = torch.randperm(len(x), device=x.device)[:len(dead)]
                    book.weight[dead] = residual[rows]
            residual = residual - book(ids)
        return torch.stack(costs, 1)


def unique_codes(costs):
    """优先保留末层误差最小的物品，按距离尝试末位和倒数第二位。"""
    codes = costs.argmin(-1)
    groups = defaultdict(list)
    for row, code in enumerate(codes):
        groups[tuple(code)].append(row)
    used = set(groups)
    for code, rows in groups.items():
        if len(rows) == 1:
            continue
        rows.sort(key=lambda i: costs[i, -1, code[-1]])
        for rank, row in enumerate(rows[1:], 1):
            previous, last = costs[row, -2:].argsort(axis=-1, kind="stable")
            # 前面的物品可能有不同的距离排序，最后再检查被跳过的候选。
            order = np.concatenate((last[rank:], last[1:rank]))
            choices = (code[:-2] + (a, b) for j, a in enumerate(previous)
                       for b in (order if j == 0 else last))
            candidate = next((key for key in choices if key not in used), None)
            if candidate is None:
                raise ValueError("ReSOT 末两层码本无法消除冲突，请增大 codebook_size。")
            codes[row] = candidate
            used.add(candidate)
    return codes


def quantize(features, cfg, base, log):
    x = torch.as_tensor(features, dtype=torch.float32)
    device, batch = cfg["device"], cfg["rqvae_batch_size"]
    model = RQVAE(x.shape[1], cfg).to(device)
    weights = base.parent / (base.name + ".pth")
    if not weights.exists():
        if min(len(x), batch) < cfg["codebook_size"]:
            raise ValueError("ReSOT 初始化码本需要物品数和 rqvae_batch_size 均不小于 codebook_size。")
        pending = weights.with_suffix(".tmp")
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["rqvae_lr"], weight_decay=1e-4)
        best, stale = float("inf"), 0
        with weights.with_suffix(".log").open("w", encoding="utf8") as stream:
            for epoch in range(cfg["rqvae_epochs"]):
                model.train()
                total = 0
                for step, ids in enumerate(torch.randperm(len(x)).split(batch)):
                    data = x[ids].to(device)
                    optimizer.zero_grad()
                    loss = model(data, initialize=(epoch == step == 0))
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"ReSOT 量化损失异常，epoch={epoch + 1}")
                    loss.backward()
                    optimizer.step()
                    if cfg["diversity_loss_weight"] > 0:
                        model.distances(data, revive=True)
                    total += loss.item() * len(ids)
                model.eval()
                ids = torch.cat([model.distances(p.to(device)).argmin(-1).cpu() for p in x.split(batch)])
                collisions = len(x) - len(torch.unique(ids, dim=0))
                message = (f"[ReSOT] {base.name} epoch={epoch + 1} loss={total / len(x):.6f} "
                           f"collision_rate={collisions / len(x):.6f}")
                print(message, file=stream, flush=True)
                log(message)
                if collisions < best:
                    best, stale = collisions, 0
                    torch.save(model.state_dict(), pending)
                else:
                    stale += 1
                    if stale >= cfg["rqvae_patience"]:
                        break
        pending.replace(weights)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    model.eval()
    costs = torch.cat([model.distances(p.to(device)).cpu() for p in x.split(batch)]).numpy()
    codes = unique_codes(costs)
    rate = 1 - len(np.unique(costs.argmin(-1), axis=0)) / len(x)
    log(f"[ReSOT] {base.name} collision_rate={rate:.6f} -> 0")
    return codes
