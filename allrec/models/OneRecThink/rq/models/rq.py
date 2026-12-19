# 本文件实现 MiniOneRec RQVAE 的多层 Residual Quantization。
import torch
import torch.nn as nn

from .vq import VectorQuantizer


class ResidualVectorQuantizer(nn.Module):
    """ References:
        SoundStream: An End-to-End Neural Audio Codec
        https://arxiv.org/pdf/2107.03312.pdf
    """

    def __init__(self, n_e_list, e_dim, sk_epsilons, beta = 0.25,
                 kmeans_init = False, kmeans_iters = 100, sk_iters=100,):
        super().__init__()
        # 超参数说明：n_e_list 是每层 codebook 大小列表；e_dim 是量化隐向量维度；
        # beta 是 commitment loss 权重；sk_epsilons/sk_iters 控制 Sinkhorn 约束分配。
        self.n_e_list = n_e_list
        self.e_dim = e_dim
        self.num_quantizers = len(n_e_list)
        self.beta = beta
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilons = sk_epsilons
        self.sk_iters = sk_iters
        self.vq_layers = nn.ModuleList([VectorQuantizer(n_e, e_dim,
                                                        beta=self.beta,
                                                        kmeans_init = self.kmeans_init,
                                                        kmeans_iters = self.kmeans_iters,
                                                        sk_epsilon=sk_epsilon,
                                                        sk_iters=sk_iters)
                                        for n_e, sk_epsilon in zip(n_e_list,sk_epsilons) ])

    def get_codebook(self):
        # 返回形状 [num_quantizers, codebook_size, e_dim] 的 codebook 张量。
        all_codebook = []
        for quantizer in self.vq_layers:
            codebook = quantizer.get_codebook()
            all_codebook.append(codebook)
        return torch.stack(all_codebook)

    def forward(self, x, use_sk=True):
        # 方法说明：逐层量化 residual，并把各层量化向量相加重构隐向量。
        # x 形状 [batch_size, e_dim]；返回 x_q [batch_size, e_dim]、量化损失标量、indices [batch_size, num_quantizers]。
        all_losses = []
        all_indices = []

        x_q = 0
        residual = x
        for quantizer in self.vq_layers:
            x_res, loss, indices = quantizer(residual, use_sk=use_sk)
            # residual/x_res: [batch_size, e_dim]；indices: [batch_size]，表示当前 RQ 层的 code id。
            residual = residual - x_res
            # residual 逐层减去当前层量化向量；下一层只编码上一层剩余误差。
            x_q = x_q + x_res

            all_losses.append(loss)
            all_indices.append(indices)

        mean_losses = torch.stack(all_losses).mean()
        all_indices = torch.stack(all_indices, dim=-1)
        # all_indices: [batch_size, num_quantizers]，每列对应一个 codebook level。

        return x_q, mean_losses, all_indices
