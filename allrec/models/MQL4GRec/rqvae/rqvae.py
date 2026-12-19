from typing import Optional, Union

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .layers import MLPLayers
from .rq import ResidualVectorQuantizer


class RQVAE(nn.Module):
    """Single-modality residual RQ-VAE from official MQL4GRec ``index`` stage."""

    def __init__(
        self,
        in_dim=768,
        num_emb_list=None,
        e_dim=64,
        layers=None,
        dropout_prob=0.0,
        bn=False,
        loss_type="mse",
        quant_loss_weight=1.0,
        kmeans_init=False,
        kmeans_iters=100,
        sk_epsilons=None,
        sk_iters=100,
        use_linear=0,
    ):
        super(RQVAE, self).__init__()

        self.in_dim = in_dim
        self.num_emb_list = num_emb_list
        self.e_dim = e_dim

        self.layers = layers
        self.dropout_prob = dropout_prob
        self.bn = bn
        self.loss_type = loss_type
        self.quant_loss_weight = quant_loss_weight
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilons = sk_epsilons
        self.sk_iters = sk_iters

        self.encode_layer_dims = [self.in_dim] + self.layers + [self.e_dim]
        self.encoder = MLPLayers(
            layers=self.encode_layer_dims,
            dropout=self.dropout_prob,
            bn=self.bn,
        )

        self.rq = ResidualVectorQuantizer(
            num_emb_list,
            e_dim,
            kmeans_init=self.kmeans_init,
            kmeans_iters=self.kmeans_iters,
            sk_epsilons=self.sk_epsilons,
            sk_iters=self.sk_iters,
            use_linear=use_linear,
        )

        self.decode_layer_dims = self.encode_layer_dims[::-1]
        self.decoder = MLPLayers(
            layers=self.decode_layer_dims,
            dropout=self.dropout_prob,
            bn=self.bn,
        )

    def forward(self, x, use_sk=True):
        x = self.encoder(x)
        x_q, rq_loss, indices, distances = self.rq(x, use_sk=use_sk)
        out = self.decoder(x_q)

        return out, rq_loss, indices

    @torch.no_grad()
    def get_indices(self, xs, use_sk=False):
        x_e = self.encoder(xs)
        _, _, indices, distances = self.rq(x_e, use_sk=use_sk)
        return indices, distances

    @torch.no_grad()
    def warmup_kmeans_codebooks_from_embs(
        self,
        embs_numpy: np.ndarray,
        *,
        device: Union[str, torch.device],
        encoder_batch_size: int,
        max_fit_samples: Optional[int],
    ) -> None:
        """
        官方 ``VectorQuantizer`` 原版逻辑：仅在 ``forward(training=True)`` 时对 **单个 minibatch** 调 ``init_emb``。
        KMeans 只见到首批样本，语义码易塌缩，消解前 tuple collision 会长期极高。

        这里在正式开始训练 **之前**，对 encoder 输出的全表 latent 做逐层 residual 流式 warmup，
        每层用（可选子采样后的）向量跑 sklearn KMeans，与训练中 ``rq.forward`` 的减法顺序一致。
        ``mql4grec_rq_kmeans_init=false`` 时无需调用。
        """

        if not self.kmeans_init:
            return

        self.eval()
        bs = max(1, int(encoder_batch_size))
        tens = torch.from_numpy(np.asarray(embs_numpy, dtype=np.float32))
        zs: list[torch.Tensor] = []
        for start in range(0, tens.shape[0], bs):
            chunk = tens[start : start + bs].to(device)
            zs.append(self.encoder(chunk).detach())

        latent = torch.cat(zs, dim=0)
        residual = latent

        # Mirror ``ResidualVectorQuantizer.forward`` residual updates.
        for quantizer in self.rq.vq_layers:
            if quantizer.kmeans_init:
                n_r = residual.shape[0]
                n_e = int(quantizer.n_e)

                desired = (
                    max_fit_samples
                    if max_fit_samples is not None and max_fit_samples > 0
                    else n_r
                )

                fit_cap = min(n_r, int(desired))
                if fit_cap < n_e:
                    raise ValueError(
                        f"[MQL4GRec] kmeans warmup: need samples >= num_embeddings ({n_e}), "
                        f"got fit_cap={fit_cap}. Increase corpus or lower codebook size."
                    )

                idx = torch.randperm(n_r, device=residual.device)[:fit_cap]

                quantizer.init_emb(residual[idx].contiguous())

            x_commit, *_ = quantizer(residual, use_sk=True)

            residual = residual - x_commit

    def compute_loss(self, out, quant_loss, xs=None):

        if self.loss_type == 'mse':
            loss_recon = F.mse_loss(out, xs, reduction='mean')
        elif self.loss_type == 'l1':
            loss_recon = F.l1_loss(out, xs, reduction='mean')
        else:
            raise ValueError('incompatible loss type')

        loss_total = loss_recon + self.quant_loss_weight * quant_loss

        return loss_total, loss_recon
