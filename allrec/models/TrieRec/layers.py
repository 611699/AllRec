"""TrieRec Eq. (4)-(8), applied to complete historical SID paths only."""

import torch
from torch import nn


class TrieAbsoluteEncoding(nn.Module):
    """Concatenate -> two-layer MLP -> depth-specific projection -> residual."""

    def __init__(self, n_digit, d_model, layer_norm_epsilon):
        super().__init__()
        self.n_digit = n_digit
        self.d_model = d_model
        path_dim = n_digit * d_model
        # The paper leaves the hidden width unspecified; keep it at L*d.
        self.aggregate = nn.Sequential(
            nn.Linear(path_dim, path_dim),
            nn.GELU(),
            nn.Linear(path_dim, path_dim),
            nn.LayerNorm(path_dim, eps=layer_norm_epsilon),
        )
        # Each output block of d rows is an independent (W_l, b_l).
        self.project = nn.Linear(path_dim, path_dim)

    def forward(self, item_embeddings, item_mask):
        path = item_embeddings.flatten(start_dim=-2)
        position = self.project(self.aggregate(path)).reshape_as(item_embeddings)
        position = position * item_mask[..., None, None].to(position.dtype)
        return item_embeddings + position


class TrieRelativeEncoding(nn.Module):
    """A scalar table indexed by (LCA depth, distance_u, distance_v).

    Token nodes are identified by their entire prefixes, not their token values.
    The same table/bias is shared by all encoder layers (and attention heads).
    """

    def __init__(self, n_digit):
        super().__init__()
        self.n_digit = n_digit
        self.radix = n_digit + 1
        self.bias = nn.Embedding(self.radix ** 3, 1)
        nn.init.zeros_(self.bias.weight)

    def relation_indices(self, item_tokens):
        # Work at item-pair level first: [B,T,T,L], rather than [B,TL,TL,L].
        equal = item_tokens[:, :, None, :] == item_tokens[:, None, :, :]
        common_prefix = equal.long().cumprod(dim=-1).sum(dim=-1)
        depth = torch.arange(1, self.n_digit + 1, device=item_tokens.device)
        depth_u = depth[None, None, :, None, None]
        depth_v = depth[None, None, None, None, :]
        lca = torch.minimum(common_prefix[:, :, None, :, None], depth_u)
        lca = torch.minimum(lca, depth_v)
        distance_u = depth_u - lca
        distance_v = depth_v - lca
        indices = (lca * self.radix + distance_u) * self.radix + distance_v
        batch_size, n_items, _ = item_tokens.shape
        return indices.reshape(batch_size, n_items * self.n_digit, -1)

    def forward(self, item_tokens, item_mask):
        indices = self.relation_indices(item_tokens)
        bias = self.bias(indices).squeeze(-1)
        valid = item_mask.bool().repeat_interleave(self.n_digit, dim=1)
        bias = bias * (valid[:, :, None] & valid[:, None, :]).to(bias.dtype)
        return bias.unsqueeze(1)  # [B,1,TL,TL], broadcast over heads.
