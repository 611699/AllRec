"""TIGER 文本向量的残差量化自编码器。"""
import os

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn


def _mlp(widths, dropout):
    layers = []
    for i, (src, dst) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(src, dst))
        if i < len(widths) - 2:
            layers.extend([nn.RMSNorm(dst, eps=1e-6), nn.ReLU(), nn.Dropout(dropout)])
    return nn.Sequential(*layers)


class RQVAE(nn.Module):
    def __init__(self, config, input_dim, levels):
        super().__init__()
        widths = [input_dim, *config["rqvae_layers"], config["rqvae_latent_dim"]]
        self.encoder = _mlp(widths, config["rqvae_dropout"])
        self.decoder = _mlp(widths[::-1], config["rqvae_dropout"])
        self.books = nn.ModuleList(
            nn.Embedding(config["codebook_size"], widths[-1]) for _ in range(levels)
        )
        self.beta = config["rqvae_beta"]

    @torch.no_grad()
    def initialize(self, batch, seed):
        residual = self.encoder(batch).cpu().numpy()
        for book in self.books:
            km = KMeans(n_clusters=book.num_embeddings, n_init=1, random_state=seed)
            km.fit(residual)
            book.weight.copy_(torch.from_numpy(km.cluster_centers_))
            residual -= km.cluster_centers_[km.labels_]

    def quantize(self, latent):
        residual = latent
        codes, vectors = [], []
        loss = 0
        for book in self.books:
            with torch.no_grad():
                weights = book.weight
                distances = weights.square().sum(1) - 2 * (residual @ weights.T)
                indices = distances.argmin(dim=1)
            vector = book(indices)
            codes.append(indices)
            vectors.append(vector)
            loss = loss + (residual.detach() - vector).square().sum(1)
            loss = loss + self.beta * (residual - vector.detach()).square().sum(1)
            residual = residual - vector.detach()
        return torch.stack(codes, dim=1), torch.stack(vectors).sum(0), loss

    def forward(self, batch):
        latent = self.encoder(batch)
        codes, quantized, loss = self.quantize(latent)
        # 直通估计让重构梯度直接传回编码器，码本由量化损失更新。
        reconstruction = self.decoder(latent + (quantized - latent).detach())
        return codes, (batch - reconstruction).square().sum(1) + loss


@torch.no_grad()
def evaluate(model, features, batch_size, device):
    """按商品原顺序评估全库，碰撞率不含末尾消歧位。"""
    model.eval()
    codes = []
    total = 0
    for batch in features.split(batch_size):
        indices, losses = model(batch.to(device))
        codes.append(indices)
        total = total + losses.sum()
    indices = torch.cat(codes).cpu().numpy()
    collision_rate = 1 - len(np.unique(indices, axis=0)) / len(indices)
    return indices, collision_rate, total.item() / len(indices)


def generate_codes(config, embeddings, train_mask, levels, sem_ids_path, log):
    weights_path = sem_ids_path.removesuffix("_sem_ids.json") + ".pth"
    device = config["device"]
    features = torch.as_tensor(embeddings, dtype=torch.float32)
    batch_size = config["rqvae_batch_size"]
    model = RQVAE(config, features.shape[1], levels).to(device)
    cached = os.path.isfile(weights_path)
    log_path = weights_path.removesuffix(".pth") + ".log"
    log(f"[RQ-VAE] 训练日志 {log_path}")
    with open(log_path, "a" if cached else "w", encoding="utf-8") as stream:
        def report(message):
            print(message, file=stream, flush=True)
            log(message)

        if cached:
            model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
            report(f"[RQ-VAE] Loaded {weights_path}")
            codes = evaluate(model, features, batch_size, device)[0]
        else:
            codes = _fit(config, model, features, train_mask, weights_path, report, stream)
        if config["rqvae_collision_strategy"] == "sinkhorn":
            from .sinkhorn import redistribute

            redistribute(model, features, codes, config, report)
    return codes


def _fit(config, model, features, train_mask, weights_path, log, stream):
    device = config["device"]
    batch_size = config["rqvae_batch_size"]

    training = features[train_mask].to(device)
    if min(len(training), batch_size) < config["codebook_size"]:
        raise ValueError("RQ-VAE 初始化要求训练物品数和 rqvae_batch_size 均不小于 codebook_size。")
    if config["rqvae_optimizer"].lower() != "adagrad":
        raise ValueError("TIGER RQ-VAE 仅支持 Adagrad。")
    optimizer = torch.optim.Adagrad(model.parameters(), lr=config["rqvae_lr"])
    epochs = config["rqvae_epochs"]
    if epochs < 1:
        raise ValueError("rqvae_epochs 必须为正数。")
    metric = config["rqvae_best_metric"]
    patience = config["rqvae_patience"]
    if not 1 <= patience <= 200:
        raise ValueError("rqvae_patience 必须在 1 到 200 之间。")
    log(f"[RQ-VAE] train_items={len(training)}, eval_items={len(features)}, "
        f"epochs={epochs}, patience={patience}, metric={metric}, lr={config['rqvae_lr']}, "
        f"batch_size={batch_size}, norm=RMSNorm, dropout={config['rqvae_dropout']}, "
        f"strategy={config['rqvae_collision_strategy']}")
    # 训练期间覆盖同一份最佳权重，完成后仅重命名为可复用的缓存。
    pending_path = weights_path.removesuffix(".pth") + ".inprogress.pth"
    best_score = None
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(training), device=device)
        for step, indices in enumerate(order.split(batch_size)):
            batch = training[indices]
            if epoch == step == 0:
                # 初始码本使用未被 Dropout 遮蔽的表示。
                model.eval()
                model.initialize(batch, config["rand_seed"])
                model.train()
            optimizer.zero_grad()
            _, losses = model(batch)
            losses.mean().backward()
            optimizer.step()
        indices, collision, loss = evaluate(model, features, batch_size, device)
        if not np.isfinite(loss):
            raise ValueError("RQ-VAE 全库损失非有限值，请检查训练配置。")
        score = (collision, loss) if metric == "collision_rate" else (loss, collision)
        if best_score is None or score < best_score:
            best_score = score
            best_epoch = epoch + 1
            torch.save(model.state_dict(), pending_path)
            best_codes = indices
        stale = epoch + 1 - best_epoch
        print(f"[RQ-VAE] Epoch {epoch + 1}/{epochs}, collision_rate={collision:.6%}, "
              f"loss={loss:.6g}, best_epoch={best_epoch}, patience={stale}/{patience}",
              file=stream, flush=True)
        if stale >= patience:
            log(f"[RQ-VAE] Early stopping at epoch {epoch + 1}, best_epoch={best_epoch}")
            break

    model.load_state_dict(torch.load(pending_path, map_location=device, weights_only=True))
    os.replace(pending_path, weights_path)
    log(f"[RQ-VAE] Saved epoch {best_epoch} by {metric} to {weights_path}")
    return best_codes
