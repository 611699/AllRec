"""Residual quantization for DIGER (junchen-fu/DIGER, gradient-fix)."""
import torch
from torch import nn
from torch.nn import functional as F


def mlp(dims):
    modules = []
    for i, (src, dst) in enumerate(zip(dims, dims[1:])):
        if i:
            modules.append(nn.ReLU())
        layer = nn.Linear(src, dst)
        nn.init.xavier_normal_(layer.weight)
        nn.init.zeros_(layer.bias)
        modules.append(layer)
    return nn.Sequential(*modules)


class RQVAE(nn.Module):
    def __init__(self, config, dim):
        super().__init__()
        dims = [dim, *config['rq_layers'], config['e_dim']]
        self.encoder = mlp(dims)
        self.decoder = mlp(dims[::-1])
        self.books = nn.ModuleList(nn.Embedding(config['codebook_size'], dims[-1])
                                   for _ in range(config['n_quantizers']))
        self.beta = config['beta']
        self.epsilon = config['sk_epsilon']
        self.iters = config['sk_iters']
        self.temperature = config['assignment_temperature']
        self.momentum = config['usage_momentum']
        self.threshold = config['hot_threshold_ratio'] / config['codebook_size']
        if min(self.epsilon, self.iters, self.temperature) <= 0 or not 0 <= self.momentum < 1:
            raise ValueError('Invalid DIGER Sinkhorn, temperature or EMA settings')
        self.register_buffer('usage', torch.full((len(self.books), config['codebook_size']),
                                                1. / config['codebook_size']))

    @torch.no_grad()
    def initialize(self, features, config):
        from sklearn.cluster import KMeans
        residual = self.encoder(features).cpu().numpy()
        for book in self.books:
            if len(residual) < book.num_embeddings:
                raise ValueError('DIGER KMeans requires at least codebook_size real items')
            km = KMeans(n_clusters=book.num_embeddings, n_init=1,
                        random_state=config['rand_seed'], max_iter=config['kmeans_iters'])
            km.fit(residual)
            book.weight.copy_(torch.from_numpy(km.cluster_centers_))
            x = torch.as_tensor(residual, device=book.weight.device)
            indices = self.sinkhorn(self.distance(x, book.weight))
            residual = residual - km.cluster_centers_[indices.cpu().numpy()]

    def quantize(self, residual):
        vectors, losses, distances = [], [], []
        for book in self.books:
            weight = book.weight
            d = (residual.square().sum(-1, keepdim=True) + weight.square().sum(-1)
                 - 2 * residual @ weight.T)
            vector = book(self.sinkhorn(d) if self.training else d.argmin(-1))
            losses.append(F.mse_loss(vector, residual.detach())
                          + self.beta * F.mse_loss(vector.detach(), residual))
            straight = residual + (vector - residual).detach()
            residual = residual - straight
            vectors.append(straight)
            distances.append(d)
        return (torch.stack(vectors).sum(0), torch.stack(losses).mean(),
                torch.stack(distances, dim=1))

    def forward(self, features):
        quantized, loss, distances = self.quantize(self.encoder(features))
        return self.decoder(quantized), loss, distances

    @staticmethod
    def distance(x, weight):
        return x.square().sum(1, keepdim=True) + weight.square().sum(1) - 2 * (x @ weight.T)

    @torch.no_grad()
    def sinkhorn(self, distances):
        middle = (distances.max() + distances.min()) / 2
        scaled = (distances - middle) / (distances.max() - middle + 1e-5)
        q = (-scaled.double() / self.epsilon).exp_()
        q.div_(q.sum())
        for _ in range(self.iters):
            q.div_(q.sum(1, keepdim=True)).div_(q.size(0))
            q.div_(q.sum(0, keepdim=True)).div_(q.size(1))
        if not q.isfinite().all():
            raise ValueError('Non-finite DIGER Sinkhorn assignments')
        return q.argmax(1)

    @torch.no_grad()
    def catalog_ids(self, features):
        # The column normalization must see the entire catalog, not separate chunks.
        residual = torch.cat([self.encoder(x) for x in features.split(4096)])
        digits = []
        for book in self.books:
            ids = self.sinkhorn(self.distance(residual, book.weight))
            residual = residual - book(ids)
            digits.append(ids)
        return torch.stack(digits, 1)

    @torch.no_grad()
    def hot_items(self, level, nearest):
        usage = self.usage[level]
        if self.training:
            counts = torch.bincount(nearest, minlength=len(usage)).to(usage)
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(counts)
            usage.lerp_(counts / counts.sum().clamp_min(1), 1 - self.momentum)
        return usage[nearest] > self.threshold

    def assignments(self, features):
        latent = self.encoder(features)
        residual = latent
        probs, losses, vectors = [], [], []
        for level, book in enumerate(self.books):
            logits = -self.distance(residual, book.weight).float()
            if self.training:
                hot = self.hot_items(level, logits.argmax(1))
                eps = torch.finfo(logits.dtype).eps
                uniform = torch.rand_like(logits).clamp(eps, 1 - eps)
                noise = -torch.log(-torch.log(uniform))
                logits = logits + hot[:, None] * noise
            soft = (logits / self.temperature).softmax(-1)
            hard = F.one_hot(soft.argmax(-1), book.num_embeddings).to(soft)
            vector = (hard + (soft - soft.detach())) @ book.weight
            losses.append((vector - residual.detach()).square().mean(-1)
                          + self.beta * (vector.detach() - residual).square().mean(-1))
            residual = residual - vector
            vectors.append(vector)
            probs.append(soft)
        recon = (torch.stack(vectors).sum(0) - latent).square().mean(-1)
        return torch.stack(probs, 1), recon, torch.stack(losses).mean(0)
