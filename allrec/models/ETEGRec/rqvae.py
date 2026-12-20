"""Residual quantization for ETEGRec (RUCAIBox/ETEGRec, vq.py)."""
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

    @torch.no_grad()
    def initialize(self, features, config):
        from sklearn.cluster import KMeans
        residual = self.encoder(features).cpu().numpy()
        for book in self.books:
            if len(residual) < book.num_embeddings:
                raise ValueError('ETEGRec KMeans requires at least codebook_size real items')
            km = KMeans(n_clusters=book.num_embeddings, n_init=1,
                        random_state=config['rand_seed'], max_iter=config['kmeans_iters'])
            indices = km.fit_predict(residual)
            book.weight.copy_(torch.from_numpy(km.cluster_centers_))
            residual = residual - km.cluster_centers_[indices]

    def quantize(self, residual):
        vectors, losses, distances = [], [], []
        for book in self.books:
            weight = book.weight
            d = (residual.square().sum(-1, keepdim=True) + weight.square().sum(-1)
                 - 2 * residual @ weight.T)
            vector = book(d.argmin(-1))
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
