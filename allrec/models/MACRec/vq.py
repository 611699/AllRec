import torch
import torch.nn as nn
import torch.nn.functional as F

from allrec.models.MACRec.layers import kmeans, sinkhorn_algorithm


class VectorQuantizer(nn.Module):
    def __init__(
        self,
        n_e,
        e_dim,
        beta=0.25,
        kmeans_init=False,
        kmeans_iters=10,
        sk_epsilon=0.01,
        sk_iters=100,
        use_linear=0,
    ):
        super().__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.beta = beta
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilon = sk_epsilon
        self.sk_iters = sk_iters
        self.use_linear = use_linear
        self.embedding = nn.Embedding(n_e, e_dim)
        if kmeans_init:
            self.initted = False
            self.embedding.weight.data.zero_()
        else:
            self.initted = True
            self.embedding.weight.data.uniform_(-1.0 / n_e, 1.0 / n_e)
        if use_linear == 1:
            self.codebook_projection = nn.Linear(e_dim, e_dim)
            nn.init.normal_(self.codebook_projection.weight, std=e_dim ** -0.5)

    def get_codebook(self):
        return self.embedding.weight

    def init_emb(self, data):
        centers = kmeans(data, self.n_e, self.kmeans_iters)
        self.embedding.weight.data.copy_(centers)
        self.initted = True

    @staticmethod
    def center_distance_for_constraint(distances):
        max_distance = distances.max()
        min_distance = distances.min()
        middle = (max_distance + min_distance) / 2
        amplitude = max_distance - middle + 1e-5
        return (distances - middle) / amplitude

    def forward(self, x, use_sk=True):
        latent = x.view(-1, self.e_dim)
        if not self.initted and self.training:
            self.init_emb(latent)

        emb_weight = self.codebook_projection(self.embedding.weight) if self.use_linear == 1 else self.embedding.weight
        distances = (
            torch.sum(latent ** 2, dim=1, keepdim=True)
            + torch.sum(emb_weight ** 2, dim=1, keepdim=True).t()
            - 2 * torch.matmul(latent, emb_weight.t())
        )
        if not use_sk or self.sk_epsilon <= 0:
            indices = torch.argmin(distances, dim=-1)
        else:
            centered = self.center_distance_for_constraint(distances).double()
            q = sinkhorn_algorithm(centered, self.sk_epsilon, self.sk_iters)
            indices = torch.argmax(q, dim=-1)

        x_q = F.embedding(indices, emb_weight).view(x.shape)
        commitment_loss = F.mse_loss(x_q.detach(), x)
        codebook_loss = F.mse_loss(x_q, x.detach())
        loss = codebook_loss + self.beta * commitment_loss
        x_q = x + (x_q - x).detach()
        return x_q, loss, indices.view(x.shape[:-1]), distances
