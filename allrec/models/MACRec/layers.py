import torch
import torch.nn as nn
from torch.nn.init import xavier_normal_
from sklearn.cluster import KMeans


class MLPLayers(nn.Module):
    def __init__(self, layers, dropout=0.0, activation="relu", bn=False):
        super().__init__()
        self.layers = layers
        modules = []
        for idx, (input_size, output_size) in enumerate(zip(layers[:-1], layers[1:])):
            modules.append(nn.Dropout(p=dropout))
            modules.append(nn.Linear(input_size, output_size))
            if bn:
                modules.append(nn.BatchNorm1d(num_features=output_size))
            act = activation_layer(activation, output_size)
            if act is not None and idx != len(layers) - 2:
                modules.append(act)
        self.mlp_layers = nn.Sequential(*modules)
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(module):
        if isinstance(module, nn.Linear):
            xavier_normal_(module.weight.data)
            if module.bias is not None:
                module.bias.data.fill_(0.0)

    def forward(self, input_feature):
        return self.mlp_layers(input_feature)


def activation_layer(activation_name="relu", emb_dim=None):
    del emb_dim
    if activation_name is None:
        return None
    name = activation_name.lower()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "leakyrelu":
        return nn.LeakyReLU()
    if name == "none":
        return None
    raise NotImplementedError(f"activation function {activation_name} is not implemented")


def kmeans(samples, num_clusters, num_iters=10):
    device = samples.device
    x = samples.detach().cpu().numpy()
    if x.shape[0] < num_clusters:
        repeat_idx = torch.arange(num_clusters) % max(1, x.shape[0])
        x = x[repeat_idx.numpy()]
    cluster = KMeans(n_clusters=num_clusters, max_iter=num_iters, n_init=10).fit(x)
    return torch.from_numpy(cluster.cluster_centers_).to(device=device, dtype=samples.dtype)


@torch.no_grad()
def sinkhorn_algorithm(distances, epsilon, sinkhorn_iterations):
    q = torch.exp(-distances / epsilon)
    bsz, n_centers = q.shape
    q /= q.sum(dim=(-1, -2), keepdim=True)
    for _ in range(sinkhorn_iterations):
        q /= torch.sum(q, dim=1, keepdim=True)
        q /= bsz
        q /= torch.sum(q, dim=0, keepdim=True)
        q /= n_centers
    q *= bsz
    return q
