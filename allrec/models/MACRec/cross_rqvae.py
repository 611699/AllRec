import random
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from allrec.models.MACRec.layers import MLPLayers
from allrec.models.MACRec.rq import ResidualVectorQuantizer


class CrossRQVAE(nn.Module):
    def __init__(
        self,
        text_in_dim,
        image_in_dim,
        num_emb_list,
        align_dim=768,
        e_dim=32,
        layers=None,
        dropout_prob=0.0,
        bn=False,
        loss_type="mse",
        quant_loss_weight=1.0,
        kmeans_init=True,
        kmeans_iters=100,
        sk_epsilons=None,
        sk_iters=50,
        use_linear=0,
        begin_cross_layer=2,
        text_class_info=None,
        image_class_info=None,
        text_contrast_weight=1.0,
        image_contrast_weight=1.0,
        recon_contrast_weight=0.001,
        temperature=0.1,
    ):
        super().__init__()
        layers = layers or [2048, 1024, 512, 256, 128, 64]
        sk_epsilons = sk_epsilons or [0.0] * len(num_emb_list)
        self.num_emb_list = num_emb_list
        self.num_rq_layers = len(num_emb_list)
        self.loss_type = loss_type
        self.quant_loss_weight = quant_loss_weight
        self.begin_cross_layer = begin_cross_layer
        self.text_class_info = text_class_info
        self.image_class_info = image_class_info
        self.text_contrast_weight = text_contrast_weight
        self.image_contrast_weight = image_contrast_weight
        self.recon_contrast_weight = recon_contrast_weight
        self.temperature = temperature
        self.align_dim = int(align_dim)
        self.rq_kmeans_init = bool(kmeans_init)

        self.text_align_encoder = MLPLayers([text_in_dim, self.align_dim], dropout=dropout_prob, bn=bn)
        self.image_align_encoder = MLPLayers([image_in_dim, self.align_dim], dropout=dropout_prob, bn=bn)
        self.text_align_decoder = MLPLayers([self.align_dim, text_in_dim], dropout=dropout_prob, bn=bn)
        self.image_align_decoder = MLPLayers([self.align_dim, image_in_dim], dropout=dropout_prob, bn=bn)

        encode_dims = [self.align_dim] + list(layers) + [e_dim]
        self.text_encoder = MLPLayers(encode_dims, dropout=dropout_prob, bn=bn)
        self.image_encoder = MLPLayers(encode_dims, dropout=dropout_prob, bn=bn)
        self.text_decoder = MLPLayers(encode_dims[::-1], dropout=dropout_prob, bn=bn)
        self.image_decoder = MLPLayers(encode_dims[::-1], dropout=dropout_prob, bn=bn)
        rq_kwargs = dict(
            kmeans_init=kmeans_init,
            kmeans_iters=kmeans_iters,
            sk_epsilons=sk_epsilons,
            sk_iters=sk_iters,
            use_linear=use_linear,
        )
        self.text_rq = ResidualVectorQuantizer(num_emb_list, e_dim, **rq_kwargs)
        self.image_rq = ResidualVectorQuantizer(num_emb_list, e_dim, **rq_kwargs)

    def _class_contrastive_loss(self, feats, item_index, class_info):
        if class_info is None or item_index is None or feats.size(0) <= 1:
            return feats.new_tensor(0.0)
        batch_size = feats.size(0)
        feats = F.normalize(feats, p=2, dim=1)
        global_to_batch = {int(idx): i for i, idx in enumerate(item_index)}
        pos_idx = []
        for i in range(batch_size):
            anchor = int(item_index[i])
            positives = set(class_info.get(anchor, []))
            batch_pos = [global_to_batch[p] for p in positives if p in global_to_batch and global_to_batch[p] != i]
            pos_idx.append(random.choice(batch_pos) if batch_pos else i)
        pos_idx = torch.tensor(pos_idx, device=feats.device)
        sim = torch.matmul(feats, feats.T) / self.temperature
        labels = pos_idx
        return F.cross_entropy(sim, labels)

    def _cross_layer_quantize(self, residual_text, residual_image, text_vq, image_vq, item_index, use_sk):
        text_x_res, text_loss, text_indices, text_distances = text_vq(residual_text, use_sk=use_sk)
        image_x_res, image_loss, image_indices, image_distances = image_vq(residual_image, use_sk=use_sk)
        text_loss = text_loss + self.text_contrast_weight * self._class_contrastive_loss(
            residual_text, item_index, self.image_class_info
        )
        image_loss = image_loss + self.image_contrast_weight * self._class_contrastive_loss(
            residual_image, item_index, self.text_class_info
        )
        return text_x_res, text_loss, text_indices, text_distances, image_x_res, image_loss, image_indices, image_distances

    def forward(self, text_x, image_x, item_index=None, use_sk=True):
        text_align_in = self.text_align_encoder(text_x)
        image_align_in = self.image_align_encoder(image_x)
        text_latent = self.text_encoder(text_align_in)
        image_latent = self.image_encoder(image_align_in)
        text_q = 0
        image_q = 0
        residual_text = text_latent
        residual_image = image_latent
        text_losses, image_losses = [], []
        text_indices_list, image_indices_list = [], []
        text_distances_list, image_distances_list = [], []

        for i in range(self.num_rq_layers):
            text_vq = self.text_rq.vq_layers[i]
            image_vq = self.image_rq.vq_layers[i]
            if i >= self.begin_cross_layer:
                out = self._cross_layer_quantize(residual_text, residual_image, text_vq, image_vq, item_index, use_sk)
                text_x_res, text_loss, text_indices, text_distances, image_x_res, image_loss, image_indices, image_distances = out
            else:
                text_x_res, text_loss, text_indices, text_distances = text_vq(residual_text, use_sk=use_sk)
                image_x_res, image_loss, image_indices, image_distances = image_vq(residual_image, use_sk=use_sk)
            residual_text = residual_text - text_x_res
            residual_image = residual_image - image_x_res
            text_q = text_q + text_x_res
            image_q = image_q + image_x_res
            text_losses.append(text_loss)
            image_losses.append(image_loss)
            text_indices_list.append(text_indices)
            image_indices_list.append(image_indices)
            text_distances_list.append(text_distances)
            image_distances_list.append(image_distances)
        text_rq_loss = torch.stack(text_losses).mean()
        image_rq_loss = torch.stack(image_losses).mean()
        text_indices = torch.stack(text_indices_list, dim=-1)
        image_indices = torch.stack(image_indices_list, dim=-1)
        text_distances = torch.stack(text_distances_list, dim=1)
        image_distances = torch.stack(image_distances_list, dim=1)

        text_out = self.text_align_decoder(self.text_decoder(text_q))
        image_out = self.image_align_decoder(self.image_decoder(image_q))
        return (
            text_out,
            image_out,
            text_rq_loss,
            image_rq_loss,
            text_indices,
            image_indices,
            text_distances,
            image_distances,
            (text_q, image_q),
        )

    @torch.no_grad()
    def warmup_kmeans_codebooks_from_embs(
        self,
        text_embs_numpy: np.ndarray,
        image_embs_numpy: np.ndarray,
        *,
        device: Union[str, torch.device],
        encoder_batch_size: int,
        max_fit_samples: Optional[int],
    ) -> None:
        """
        正式进入 CrossRQ-VAE 训练迭代前：对全集 batch 编码到 latent，再按 ``get_indices`` 的双流残差顺序
        逐层做 KMeans（与仅首个 train minibatch 触发 ``init_emb`` 的原版行为相比，见全表分布）。
        """
        if not self.rq_kmeans_init:
            return

        self.eval()
        bs = max(1, int(encoder_batch_size))
        tx = torch.from_numpy(np.asarray(text_embs_numpy, dtype=np.float32))
        ix = torch.from_numpy(np.asarray(image_embs_numpy, dtype=np.float32))
        if tx.shape[0] != ix.shape[0]:
            raise ValueError("[MACRec] text/image rows mismatch in kmeans warmup")

        text_chunks: list[torch.Tensor] = []
        image_chunks: list[torch.Tensor] = []
        for start in range(0, tx.shape[0], bs):
            tb = tx[start : start + bs].to(device)
            ib = ix[start : start + bs].to(device)
            ta = self.text_align_encoder(tb)
            ia = self.image_align_encoder(ib)
            text_chunks.append(self.text_encoder(ta).detach())
            image_chunks.append(self.image_encoder(ia).detach())

        residual_text = torch.cat(text_chunks, dim=0)
        residual_image = torch.cat(image_chunks, dim=0)

        for layer_i in range(self.num_rq_layers):
            text_vq = self.text_rq.vq_layers[layer_i]
            image_vq = self.image_rq.vq_layers[layer_i]

            def _fit_subset(residual: torch.Tensor, vq: nn.Module) -> None:
                if not vq.kmeans_init:
                    return
                n_r = residual.shape[0]
                n_e = int(vq.n_e)
                desired = (
                    max_fit_samples
                    if max_fit_samples is not None and max_fit_samples > 0
                    else n_r
                )
                fit_cap = min(n_r, int(desired))
                if fit_cap < n_e:
                    raise ValueError(
                        "[MACRec] kmeans warmup: samples < num_embeddings; increase data or shrink codebook"
                    )
                perm = torch.randperm(n_r, device=residual.device)[:fit_cap]
                vq.init_emb(residual[perm].contiguous())

            _fit_subset(residual_text, text_vq)
            _fit_subset(residual_image, image_vq)

            text_commit, *_ = text_vq(residual_text, use_sk=True)
            img_commit, *_ = image_vq(residual_image, use_sk=True)
            residual_text = residual_text - text_commit
            residual_image = residual_image - img_commit

    def text_image_recon_align(self, text_out, image_out):
        if text_out.size(0) <= 1:
            return text_out.new_tensor(0.0)
        text_norm = F.normalize(text_out, p=2, dim=1)
        image_norm = F.normalize(image_out, p=2, dim=1)
        sim = torch.matmul(text_norm, image_norm.T) / self.temperature
        labels = torch.arange(text_out.size(0), device=text_out.device)
        return F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels)

    def compute_loss(
        self,
        text_out,
        image_out,
        text_rq_loss,
        image_rq_loss,
        text_xs,
        image_xs,
        share_out,
    ):
        if self.loss_type == "mse":
            loss_recon = F.mse_loss(text_out, text_xs, reduction="mean") + F.mse_loss(image_out, image_xs, reduction="mean")
        elif self.loss_type == "l1":
            loss_recon = F.l1_loss(text_out, text_xs, reduction="mean") + F.l1_loss(image_out, image_xs, reduction="mean")
        else:
            raise ValueError(f"incompatible loss type: {self.loss_type}")
        align_loss = self.text_image_recon_align(share_out[0], share_out[1])
        loss_total = loss_recon + self.quant_loss_weight * (text_rq_loss + image_rq_loss) + self.recon_contrast_weight * align_loss
        return loss_total, loss_recon

    @torch.no_grad()
    def get_indices(self, text_xs, image_xs, use_sk=False):
        text_latent = self.text_encoder(self.text_align_encoder(text_xs))
        image_latent = self.image_encoder(self.image_align_encoder(image_xs))
        residual_text = text_latent
        residual_image = image_latent
        text_indices_list, image_indices_list = [], []
        text_distances_list, image_distances_list = [], []
        for i in range(self.num_rq_layers):
            text_vq = self.text_rq.vq_layers[i]
            image_vq = self.image_rq.vq_layers[i]
            text_x_res, _, text_indices, text_distances = text_vq(residual_text, use_sk=use_sk)
            image_x_res, _, image_indices, image_distances = image_vq(residual_image, use_sk=use_sk)
            residual_text = residual_text - text_x_res
            residual_image = residual_image - image_x_res
            text_indices_list.append(text_indices)
            image_indices_list.append(image_indices)
            text_distances_list.append(text_distances)
            image_distances_list.append(image_distances)
        return (
            torch.stack(text_indices_list, dim=-1),
            torch.stack(image_indices_list, dim=-1),
            torch.stack(text_distances_list, dim=1),
            torch.stack(image_distances_list, dim=1),
        )
