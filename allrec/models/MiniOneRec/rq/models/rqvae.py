import numpy as np
# 本文件实现 MiniOneRec 的 RQVAE encoder/decoder 与量化损失。
import torch
from torch import nn
from torch.nn import functional as F

from .layers import MLPLayers
from .rq import ResidualVectorQuantizer


class RQVAE(nn.Module):
    def __init__(self,
                 in_dim=768,
                 # num_emb_list=[256,256,256,256],
                 num_emb_list=None,
                 e_dim=64,
                 # layers=[512,256,128],
                 layers=None,
                 dropout_prob=0.0,
                 bn=False,
                 loss_type="mse",
                 quant_loss_weight=1.0,
                 beta=0.25,
                 kmeans_init=False,
                 kmeans_iters=100,
                 # sk_epsilons=[0,0,0.003,0.01]],
                 sk_epsilons=None,
                 sk_iters=100,
        ):
        super(RQVAE, self).__init__()

        # 超参数说明：in_dim 是输入 item embedding 维度；e_dim 是量化隐空间维度；
        # layers 是 encoder MLP 隐层维度；num_emb_list 是每个 RQ 层的 codebook 大小。
        self.in_dim = in_dim
        self.num_emb_list = num_emb_list
        self.e_dim = e_dim

        self.layers = layers
        self.dropout_prob = dropout_prob
        self.bn = bn
        self.loss_type = loss_type
        self.quant_loss_weight=quant_loss_weight
        self.beta = beta
        # 超参数说明：loss_type 选择重构损失 mse/l1；quant_loss_weight 是量化损失权重；
        # beta 是 VQ commitment loss 权重。
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilons = sk_epsilons
        self.sk_iters = sk_iters

        self.encode_layer_dims = [self.in_dim] + self.layers + [self.e_dim]
        self.encoder = MLPLayers(layers=self.encode_layer_dims,
                                 dropout=self.dropout_prob,bn=self.bn)

        self.rq = ResidualVectorQuantizer(num_emb_list, e_dim,
                                          beta=self.beta,
                                          kmeans_init = self.kmeans_init,
                                          kmeans_iters = self.kmeans_iters,
                                          sk_epsilons=self.sk_epsilons,
                                          sk_iters=self.sk_iters,)

        self.decode_layer_dims = self.encode_layer_dims[::-1]
        self.decoder = MLPLayers(layers=self.decode_layer_dims,
                                       dropout=self.dropout_prob,bn=self.bn)

    def forward(self, x, use_sk=True):
        # 方法说明：item embedding -> encoder -> residual quantizer -> decoder。
        # x/out 形状 [batch_size, in_dim]；indices 形状 [batch_size, n_codebook]。
        x = self.encoder(x)
        # encoder 输出 x 形状 [batch_size, e_dim]，是后续 RQ 量化的连续隐向量。
        x_q, rq_loss, indices = self.rq(x,use_sk=use_sk)
        # x_q: [batch_size, e_dim]；rq_loss: 标量；indices: [batch_size, n_codebook]。
        out = self.decoder(x_q)

        return out, rq_loss, indices

    @torch.no_grad()
    def get_indices(self, xs, use_sk=False):
        # 方法说明：仅推理离散 code，不计算重构输出；xs 形状 [batch_size, in_dim]。
        x_e = self.encoder(xs)
        _, _, indices = self.rq(x_e, use_sk=use_sk)
        return indices

    def compute_loss(self, out, quant_loss, xs=None):
        # 方法说明：总损失 = 重构损失 + quant_loss_weight * 量化损失。

        if self.loss_type == 'mse':
            loss_recon = F.mse_loss(out, xs, reduction='mean')
        elif self.loss_type == 'l1':
            loss_recon = F.l1_loss(out, xs, reduction='mean')
        else:
            raise ValueError('incompatible loss type')

        loss_total = loss_recon + self.quant_loss_weight * quant_loss

        return loss_total, loss_recon
