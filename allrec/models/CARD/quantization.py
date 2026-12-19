"""CARD non-uniform residual VQ adapted from HAI-UESTC/CARD.

The official nonlinear transforms and residual/loss equations are retained.
The release omits the imported vq.py; a standard Euclidean straight-through
quantizer supplies that missing component. Sinkhorn uses equivalent log-space
updates for numerical stability. The official logistic inverse recomputes
bounds from its input and is intentionally preserved, although it is not an
exact inverse. Kumaraswamy is the default. nvq_hidden_dim is unused upstream.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class MLPLayers(nn.Module):
    def __init__(self, layers, dropout=0.0, activation="relu", bn=False):
        super().__init__()
        self.layers = list(layers)
        self.dropout, self.activation, self.use_bn = dropout, activation, bn
        activations = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid,
                       "tanh": nn.Tanh, "leakyrelu": nn.LeakyReLU}
        modules = []
        for index, (input_dim, output_dim) in enumerate(zip(layers[:-1], layers[1:])):
            modules.extend([nn.Dropout(dropout), nn.Linear(input_dim, output_dim)])
            if index != len(layers) - 2:
                if bn:
                    modules.append(nn.BatchNorm1d(output_dim))
                if activation is not None and str(activation).lower() != "none":
                    if isinstance(activation, str):
                        if activation.lower() not in activations:
                            raise ValueError(f"Unsupported activation: {activation}")
                        modules.append(activations[activation.lower()]())
                    else:
                        modules.append(activation())
        self.mlp_layers = nn.Sequential(*modules)
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_feature):
        return self.mlp_layers(input_feature)


@torch.no_grad()
def sinkhorn_algorithm(distances, epsilon, sinkhorn_iterations):
    """Published row-then-column balancing in numerically stable log space."""
    if distances.ndim != 2 or min(distances.shape) <= 0:
        raise ValueError("Sinkhorn requires a nonempty [samples, codewords] matrix")
    if not math.isfinite(epsilon) or epsilon <= 0 or sinkhorn_iterations <= 0:
        raise ValueError("Sinkhorn epsilon and iterations must be positive")
    if not torch.isfinite(distances).all():
        raise ValueError("Sinkhorn distances must be finite")
    batch_size, codebook_size = distances.shape
    dtype = torch.float64 if distances.dtype == torch.float64 else torch.float32
    log_q = -distances.to(dtype=dtype) / epsilon
    log_q = log_q - torch.logsumexp(log_q.reshape(-1), dim=0)
    for _ in range(sinkhorn_iterations):
        log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True) - math.log(batch_size)
        log_q = log_q - torch.logsumexp(log_q, dim=0, keepdim=True) - math.log(codebook_size)
    return torch.exp(log_q + math.log(batch_size))


class VectorQuantizer(nn.Module):
    """Standard VQ supplying the missing official vq.py API."""

    def __init__(self, n_e, e_dim, beta=0.25, kmeans_init=False,
                 kmeans_iters=100, sk_epsilon=0.0, sk_iters=100):
        super().__init__()
        if n_e <= 0 or e_dim <= 0 or kmeans_iters <= 0 or sk_iters <= 0:
            raise ValueError("Codebook sizes, dimensions and iteration counts must be positive")
        if sk_epsilon < 0 or beta < 0:
            raise ValueError("Sinkhorn epsilon and commitment weight cannot be negative")
        self.n_e, self.e_dim = int(n_e), int(e_dim)
        self.beta, self.kmeans_init = beta, kmeans_init
        self.kmeans_iters, self.sk_epsilon, self.sk_iters = kmeans_iters, sk_epsilon, sk_iters
        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        nn.init.uniform_(self.embedding.weight, -1.0 / self.n_e, 1.0 / self.n_e)
        self.register_buffer("initialized", torch.tensor(not kmeans_init, dtype=torch.bool))

    @torch.no_grad()
    def init_emb(self, samples):
        from sklearn.cluster import KMeans

        if samples.shape[0] < self.n_e:
            raise ValueError(
                f"K-means initialization needs at least {self.n_e} samples, "
                f"received {samples.shape[0]}; increase quantizer batch size "
                "or reduce codebook size")
        centers = KMeans(n_clusters=self.n_e, max_iter=self.kmeans_iters,
                         n_init=1, verbose=0).fit(
                             samples.detach().float().cpu().numpy()).cluster_centers_
        self.embedding.weight.copy_(torch.as_tensor(
            centers, device=self.embedding.weight.device,
            dtype=self.embedding.weight.dtype))
        self.initialized.fill_(True)

    def get_codebook(self):
        return self.embedding.weight

    def forward(self, x, use_sk=True):
        if x.shape[-1] != self.e_dim or x.numel() == 0:
            raise ValueError(f"VQ requires nonempty features with dimension {self.e_dim}")
        flattened = x.reshape(-1, self.e_dim)
        if not bool(self.initialized):
            if not self.training:
                raise RuntimeError("Cannot encode with an uninitialized K-means codebook")
            self.init_emb(flattened)
        distances = (flattened.square().sum(dim=1, keepdim=True)
                     + self.embedding.weight.square().sum(dim=1).unsqueeze(0)
                     - 2 * flattened @ self.embedding.weight.T).clamp_min(0)
        if use_sk and self.sk_epsilon > 0:
            indices = sinkhorn_algorithm(distances, self.sk_epsilon, self.sk_iters).argmax(dim=1)
        else:
            indices = distances.argmin(dim=1)
        quantized = self.embedding(indices).view_as(x)
        loss = F.mse_loss(quantized, x.detach()) + self.beta * F.mse_loss(quantized.detach(), x)
        quantized = x + (quantized - x).detach()
        return quantized, loss, indices.reshape(x.shape[:-1])


class ResidualVectorQuantizer(nn.Module):
    def __init__(self, n_e_list, e_dim, sk_epsilons, beta=0.25,
                 kmeans_init=False, kmeans_iters=100, sk_iters=100):
        super().__init__()
        if not n_e_list or len(n_e_list) != len(sk_epsilons):
            raise ValueError("num_emb_list and sk_epsilons must have equal nonzero length")
        self.n_e_list, self.e_dim = list(n_e_list), e_dim
        self.num_quantizers = len(n_e_list)
        self.beta, self.kmeans_init, self.kmeans_iters = beta, kmeans_init, kmeans_iters
        self.sk_epsilons, self.sk_iters = list(sk_epsilons), sk_iters
        self.vq_layers = nn.ModuleList([
            VectorQuantizer(n_e, e_dim, beta=beta, kmeans_init=kmeans_init,
                            kmeans_iters=kmeans_iters, sk_epsilon=epsilon, sk_iters=sk_iters)
            for n_e, epsilon in zip(n_e_list, sk_epsilons)])

    def get_codebook(self):
        return torch.stack([quantizer.get_codebook() for quantizer in self.vq_layers])

    def forward(self, x, use_sk=True):
        losses, indices = [], []
        quantized, residual = 0, x
        for quantizer in self.vq_layers:
            x_residual, loss, layer_indices = quantizer(residual, use_sk=use_sk)
            residual = residual - x_residual
            quantized = quantized + x_residual
            losses.append(loss)
            indices.append(layer_indices)
        return quantized, torch.stack(losses).mean(), torch.stack(indices, dim=-1)


class NURQVAE(nn.Module):
    """Official public API and nonlinear maps, with self-contained imports."""

    def __init__(self, in_dim=768, num_emb_list=None, e_dim=64, layers=None,
                 dropout_prob=0.0, bn=False, loss_type="mse", quant_loss_weight=1.0,
                 beta=0.25, kmeans_init=False, kmeans_iters=100, sk_epsilons=None,
                 sk_iters=100, nvq_hidden_dim=None, nvq_loss_weight=1.0,
                 nvq_nonlinearity="kumaraswamy"):
        super().__init__()
        if nvq_nonlinearity not in {"kumaraswamy", "logistic"}:
            raise ValueError(f"Unknown nvq_nonlinearity: {nvq_nonlinearity}")
        if loss_type not in {"mse", "l1"}:
            raise ValueError(f"Incompatible loss type: {loss_type}")
        self.in_dim, self.e_dim = in_dim, e_dim
        self.num_emb_list = list(num_emb_list if num_emb_list is not None else [256] * 4)
        self.layers = list(layers if layers is not None else [512, 256, 128])
        self.dropout_prob, self.bn = dropout_prob, bn
        self.loss_type, self.quant_loss_weight = loss_type, quant_loss_weight
        self.beta, self.kmeans_init, self.kmeans_iters = beta, kmeans_init, kmeans_iters
        self.sk_epsilons = list(sk_epsilons if sk_epsilons is not None
                                else [0.0] * (len(self.num_emb_list) - 1) + [0.003])
        self.sk_iters = sk_iters
        self.nvq_hidden_dim = nvq_hidden_dim or e_dim
        self.nvq_loss_weight, self.nvq_nonlinearity = nvq_loss_weight, nvq_nonlinearity
        self.encode_layer_dims = [self.in_dim] + self.layers + [self.e_dim]
        self.encoder = MLPLayers(self.encode_layer_dims, dropout=dropout_prob, bn=bn)
        self.a_raw = nn.Parameter(torch.zeros(self.e_dim))
        self.b_raw = nn.Parameter(torch.zeros(self.e_dim))
        self.alpha_raw = nn.Parameter(torch.zeros(self.e_dim))
        self.x0_raw = nn.Parameter(torch.zeros(self.e_dim))
        self.rq = ResidualVectorQuantizer(
            self.num_emb_list, e_dim, sk_epsilons=self.sk_epsilons, beta=beta,
            kmeans_init=kmeans_init, kmeans_iters=kmeans_iters, sk_iters=sk_iters)
        self.decode_layer_dims = self.encode_layer_dims[::-1]
        self.decoder = MLPLayers(self.decode_layer_dims, dropout=dropout_prob, bn=bn)

    def _get_kuma_params(self):
        return F.softplus(self.a_raw) + 1e-6, F.softplus(self.b_raw) + 1e-6

    def _get_logistic_params(self, z):
        eps = 1e-6
        reduce_dims = tuple(range(z.dim() - 1))
        x_min = z.amin(dim=reduce_dims)
        x_max = z.amax(dim=reduce_dims)
        delta = (x_max - x_min).clamp_min(eps)
        alpha_base = F.softplus(self.alpha_raw) + eps
        alpha = alpha_base / delta
        x0 = torch.sigmoid(self.x0_raw) * delta + x_min
        return alpha, x0, x_min, x_max

    def _logistic_h(self, z):
        eps = 1e-6
        alpha, x0, x_min, x_max = self._get_logistic_params(z)
        bias = torch.sigmoid(alpha * (x_min - x0))
        top = torch.sigmoid(alpha * (x_max - x0))
        scale = (top - bias).clamp_min(eps)
        y = torch.sigmoid(alpha * (z - x0))
        return ((y - bias) / scale).clamp(eps, 1.0 - eps)

    def _logistic_h_inv(self, y):
        eps = 1e-6
        y = y.clamp(eps, 1.0 - eps)
        # Official behavior: these bounds come from y, not the original z.
        alpha, x0, x_min, x_max = self._get_logistic_params(y)
        bias = torch.sigmoid(alpha * (x_min - x0))
        top = torch.sigmoid(alpha * (x_max - x0))
        scale = (top - bias).clamp_min(eps)
        y_scaled = (scale * y + bias).clamp(eps, 1.0 - eps)
        return torch.log(y_scaled / (1.0 - y_scaled)) / alpha + x0

    def _kuma_h(self, z):
        eps = 1e-6
        x = torch.sigmoid(z).clamp(eps, 1.0 - eps)
        a, b = self._get_kuma_params()
        x_pow_a = x.pow(a)
        inner = (1.0 - x_pow_a).clamp(eps, 1.0)
        y = 1.0 - inner.pow(b)
        return y.clamp(eps, 1.0 - eps)

    def _kuma_h_inv(self, y):
        eps = 1e-6
        y = y.clamp(eps, 1.0 - eps)
        a, b = self._get_kuma_params()
        one_minus_y = (1.0 - y).clamp(eps, 1.0)
        inner = 1.0 - one_minus_y.pow(1.0 / b)
        inner = inner.clamp(eps, 1.0 - eps)
        x = inner.pow(1.0 / a).clamp(eps, 1.0 - eps)
        return torch.log(x / (1.0 - x))

    def _nvq_h(self, z):
        if self.nvq_nonlinearity == "kumaraswamy":
            return self._kuma_h(z)
        return self._logistic_h(z)

    def _nvq_h_inv(self, y):
        if self.nvq_nonlinearity == "kumaraswamy":
            return self._kuma_h_inv(y)
        return self._logistic_h_inv(y)

    def forward(self, x, use_sk=True, return_latent=False):
        z = self.encoder(x)
        z_prime = self._nvq_h(z)
        zq_prime, rq_loss, indices = self.rq(z_prime, use_sk=use_sk)
        z_q = self._nvq_h_inv(zq_prime)
        z_recon_via_nvq = self._nvq_h_inv(z_prime)
        nvq_loss = F.mse_loss(z_recon_via_nvq, z, reduction="mean")
        total_quant_loss = rq_loss + self.nvq_loss_weight * nvq_loss
        out = self.decoder(z_q)
        if return_latent:
            return out, total_quant_loss, indices, {
                "z": z.detach(), "z_prime": z_prime.detach(), "z_q": z_q.detach()}
        return out, total_quant_loss, indices

    @torch.no_grad()
    def get_indices(self, xs, use_sk=False):
        z_prime = self._nvq_h(self.encoder(xs))
        return self.rq(z_prime, use_sk=use_sk)[2]

    def compute_loss(self, out, quant_loss, xs=None):
        if self.loss_type == "mse":
            loss_recon = F.mse_loss(out, xs, reduction="mean")
        else:
            loss_recon = F.l1_loss(out, xs, reduction="mean")
        return loss_recon + self.quant_loss_weight * quant_loss, loss_recon
