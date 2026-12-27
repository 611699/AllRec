import math

import torch
from torch import nn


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
        dims = [width, *cfg["rqvae_layers"], cfg["rqvae_latent_dim"]]
        self.encoder = _mlp(dims)
        self.decoder = _mlp(dims[::-1])
        self.books = nn.ModuleList(
            nn.Embedding(cfg["codebook_size"], dims[-1]) for _ in range(cfg["n_codebook"])
        )

    @staticmethod
    def distances(x, weight):
        return x.square().sum(-1, keepdim=True) + weight.square().sum(-1) - 2 * (x @ weight.T)

    @torch.no_grad()
    def initialize(self, features, cfg):
        from k_means_constrained import KMeansConstrained

        residual = self.encoder(features)
        for book in self.books:
            k = book.num_embeddings
            minimum = min(len(residual) // (2 * k), 50)
            # 保证所有簇的容量之和足以覆盖物品全集。
            maximum = max(4 * minimum, math.ceil(len(residual) / k))
            km = KMeansConstrained(n_clusters=k, size_min=minimum, size_max=maximum,
                                   max_iter=cfg["rqvae_kmeans_iters"], n_init=10, n_jobs=1)
            km.fit(residual.cpu().numpy())
            book.weight.copy_(torch.from_numpy(km.cluster_centers_))
            residual -= book(self.distances(residual, book.weight).argmin(-1))

    def forward(self, features, mask=None, codes_only=False):
        residual = self.encoder(features)
        quantized = 0
        codes, probs, losses = [], [], []
        for book in self.books:
            distance = self.distances(residual, book.weight)
            index = distance.argmin(-1)
            codes.append(index)
            hard = book(index)
            if codes_only:
                residual = residual - hard
                continue
            probs.append((-distance).softmax(-1))
            commitment = (hard.detach() - residual).square().mean(-1)
            code_loss = (hard - residual.detach()).square().mean(-1)
            losses.append(code_loss + 0.25 * commitment)
            straight = residual + (hard - residual).detach()
            residual = residual - straight
            quantized = quantized + straight

        codes = torch.stack(codes, -1)
        if codes_only:
            return codes
        recon = (self.decoder(quantized) - features).square().mean(-1)
        loss = recon + torch.stack(losses).mean(0)
        if mask is not None:
            loss = loss[mask]
        return codes, torch.stack(probs, -2), loss.mean()


def pretrain(model, features, cfg, path, log):
    device = cfg["device"]
    model.to(device)
    x = features[1:].to(device)
    model.initialize(x, cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["rqvae_lr"],
                                  weight_decay=cfg["rqvae_weight_decay"])
    batch = cfg["rqvae_batch_size"]
    with path.with_suffix(".log").open("w", encoding="utf8") as stream:
        for epoch in range(1, cfg["rqvae_epochs"] + 1):
            total = x.new_zeros(())
            for rows in torch.randperm(len(x), device=device).split(batch):
                optimizer.zero_grad()
                loss = model(x[rows])[2]
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(rows)
            message = f"[BLOGER] RQ-VAE epoch={epoch} loss={total.item() / len(x):.6f}"
            if epoch % cfg["rqvae_eval_interval"] == 0 or epoch == cfg["rqvae_epochs"]:
                with torch.no_grad():
                    ids = torch.cat([model(chunk, codes_only=True) for chunk in x.split(batch)])
                    rate = 1 - len(ids.unique(dim=0)) / len(ids)
                message += f" collision_rate={rate:.6f}"
                log(message)
            print(message, file=stream, flush=True)
    model.cpu()
    pending = path.with_suffix(".tmp")
    torch.save(model.state_dict(), pending)
    pending.replace(path)
