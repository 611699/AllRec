import torch
import torch.nn as nn

from allrec.models.MACRec.vq import VectorQuantizer


class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        n_e_list,
        e_dim,
        sk_epsilons,
        kmeans_init=False,
        kmeans_iters=100,
        sk_iters=100,
        use_linear=0,
    ):
        super().__init__()
        self.vq_layers = nn.ModuleList(
            [
                VectorQuantizer(
                    n_e,
                    e_dim,
                    kmeans_init=kmeans_init,
                    kmeans_iters=kmeans_iters,
                    sk_epsilon=sk_epsilon,
                    sk_iters=sk_iters,
                    use_linear=use_linear,
                )
                for n_e, sk_epsilon in zip(n_e_list, sk_epsilons)
            ]
        )

    def forward(self, x, use_sk=True):
        losses = []
        indices = []
        distances = []
        x_q = 0
        residual = x
        for quantizer in self.vq_layers:
            x_res, loss, layer_indices, layer_distances = quantizer(residual, use_sk=use_sk)
            residual = residual - x_res
            x_q = x_q + x_res
            losses.append(loss)
            indices.append(layer_indices)
            distances.append(layer_distances)
        return (
            x_q,
            torch.stack(losses).mean(),
            torch.stack(indices, dim=-1),
            torch.stack(distances, dim=1),
        )
