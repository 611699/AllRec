# 本文件实现 MiniOneRec RQVAE 的单层 VectorQuantizer。
import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import kmeans, sinkhorn_algorithm


class VectorQuantizer(nn.Module):
    # 方法说明：单层向量量化器，把连续隐向量分配到最近/均衡的 codebook 向量。

    def __init__(self, n_e, e_dim,
                 beta = 0.25, kmeans_init = False, kmeans_iters = 10,
                 sk_epsilon=0.003, sk_iters=100,):
        super().__init__()
        # 超参数说明：n_e 是 codebook size；e_dim 是每个 code 向量维度；
        # kmeans_init/kmeans_iters 控制是否用 batch KMeans 初始化；sk_epsilon/sk_iters 控制 Sinkhorn 分配。
        self.n_e = n_e
        self.e_dim = e_dim
        self.beta = beta
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilon = sk_epsilon
        self.sk_iters = sk_iters

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        if not kmeans_init:
            self.initted = True
            self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)
        else:
            self.initted = False
            self.embedding.weight.data.zero_()

    def get_codebook(self):
        return self.embedding.weight

    def get_codebook_entry(self, indices, shape=None):
        # indices 形状任意，返回对应 codebook embedding；shape 非空时 reshape 成指定形状。
        # get quantized latent vectors
        z_q = self.embedding(indices)
        if shape is not None:
            z_q = z_q.view(shape)

        return z_q

    def init_emb(self, data):
        # 方法说明：用当前 batch latent 做 KMeans 初始化 codebook；data 形状 [B, e_dim]。

        centers = kmeans(
            data,
            self.n_e,
            self.kmeans_iters,
        )

        self.embedding.weight.data.copy_(centers)
        self.initted = True

    @staticmethod
    def center_distance_for_constraint(distances):
        # distances 形状 [B, K]，归一化到更适合 Sinkhorn 的数值范围。
        max_distance = distances.max()
        min_distance = distances.min()

        middle = (max_distance + min_distance) / 2
        amplitude = max_distance - middle + 1e-5
        assert amplitude > 0
        centered_distances = (distances - middle) / amplitude
        return centered_distances

    def forward(self, x, use_sk=True):
        # x 形状 [batch_size, e_dim] 或可展平为 [-1, e_dim]；latent 形状 [B, e_dim]。
        latent = x.view(-1, self.e_dim)

        if not self.initted and self.training:
            # kmeans_init=True 时第一次训练 forward 才能拿到真实 batch latent，因此在这里延迟初始化 codebook。
            self.init_emb(latent)

        # d 是 latent 到所有 codebook 向量的平方 L2 距离矩阵，形状 [B, n_e]。
        d = torch.sum(latent**2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight**2, dim=1, keepdim=True).t()- \
            2 * torch.matmul(latent, self.embedding.weight.t())
        if not use_sk or self.sk_epsilon <= 0:
            indices = torch.argmin(d, dim=-1)
        else:
            # Sinkhorn 分支不是简单最近邻，而是希望 batch 内样本更均衡地分配到不同 code；
            # 这可以缓解热门 code 被过度使用、SID 碰撞率变高的问题。
            d = self.center_distance_for_constraint(d)
            d = d.double()
            Q = sinkhorn_algorithm(d, self.sk_epsilon, self.sk_iters)

            if torch.isnan(Q).any() or torch.isinf(Q).any():
                print(f"Sinkhorn Algorithm returns nan/inf values.")
            indices = torch.argmax(Q, dim=-1)
        # indices: LongTensor[B]，每个 latent 向量被分配到的 codebook 行号。

        # indices = torch.argmin(d, dim=-1)

        x_q = self.embedding(indices).view(x.shape)
        # x_q: 与 x 同形状的量化向量，前向表示选中的 codebook embedding。

        # codebook_loss 更新码本向量，commitment_loss 约束 encoder 输出靠近选中码本。
        commitment_loss = F.mse_loss(x_q.detach(), x)
        codebook_loss = F.mse_loss(x_q, x.detach())
        loss = codebook_loss + self.beta * commitment_loss

        # Straight-through estimator：前向用量化向量，反向让梯度直接传回 encoder 输出 x。
        x_q = x + (x_q - x).detach()

        indices = indices.view(x.shape[:-1])
        # x.shape[:-1] 通常是 [batch_size]；若上游传入更高维 latent，也保持除 e_dim 外的原始结构。

        return x_q, loss, indices
