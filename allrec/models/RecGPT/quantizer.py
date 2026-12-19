"""FSQ and reconstruction decoder from HKUDS/RecGPT@cd19656e455f514a94fd1e41f43aa38381d0a90c.

Use the upstream tanh bounds, centered normalized codes, and STE rounding.
"""

import math

import torch
from torch import nn


class FiniteScalarQuantizer(nn.Module):
    def __init__(self, dimension, levels):
        super().__init__()
        if not levels or any(int(level) != level or level < 2 for level in levels):
            raise ValueError('FSQ levels must be integers >= 2.')
        self.register_buffer('levels', torch.tensor(levels, dtype=torch.long))
        self.register_buffer('basis', torch.tensor(
            [math.prod(levels[:i]) for i in range(len(levels))], dtype=torch.long
        ))
        self.codebook_size = math.prod(levels)
        self.project_in = nn.Linear(dimension, len(levels))
        self.project_out = nn.Linear(len(levels), dimension)

    def bound(self, inputs, eps=1e-3):
        half_levels = (self.levels - 1) * (1 - eps) / 2
        offset = torch.where(self.levels % 2 == 0, 0.5, 0.0)
        # Upstream uses tan here; retain that exact implementation.
        shift = (offset / half_levels).tan()
        return (inputs + shift).tanh() * half_levels - offset

    def quantize(self, inputs):
        bounded = self.bound(inputs)
        discrete = bounded.round()
        straight_through = bounded + (discrete - bounded).detach()
        return straight_through / (self.levels // 2)

    def codes_to_indices(self, codes):
        half_width = self.levels // 2
        coordinates = codes * half_width + half_width
        return (coordinates * self.basis).sum(dim=-1).long()

    def forward(self, inputs):
        codes = self.quantize(self.project_in(inputs))
        return self.project_out(codes), self.codes_to_indices(codes)

    def indices_to_codes(self, indices):
        coordinates = (indices[..., None] // self.basis) % self.levels
        half_width = self.levels // 2
        codes = (coordinates - half_width) / half_width
        return self.project_out(codes.to(self.project_out.weight.dtype))


class ReconstructionBlock(nn.Module):
    """Upstream pre-norm attention/FFN, including its output dropout."""

    def __init__(self, dimension, heads, dropout):
        super().__init__()
        self.norm_attention = nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(dimension, heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dimension)
        self.ffn = nn.Sequential(
            nn.Linear(dimension, 4 * dimension), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * dimension, dimension),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs):
        normalized = self.norm_attention(inputs)
        attended = self.attention(normalized, normalized, normalized, need_weights=False)[0]
        hidden = inputs + self.dropout(attended)
        hidden = hidden + self.dropout(self.ffn(self.norm_ffn(hidden)))
        return self.dropout(hidden)


class FSQAutoEncoder(nn.Module):
    def __init__(self, feature_dimension, n_tokens, levels, layers=2, heads=8, dropout=0.2):
        super().__init__()
        if feature_dimension % n_tokens:
            raise ValueError('The text feature dimension must be divisible by fsq_n_tokens.')
        self.n_tokens = n_tokens
        self.chunk_dimension = feature_dimension // n_tokens
        if self.chunk_dimension % heads:
            raise ValueError('The text feature chunk dimension must be divisible by fsq_decoder_heads.')
        self.position = nn.Embedding(n_tokens, self.chunk_dimension)
        self.blocks = nn.ModuleList([
            ReconstructionBlock(self.chunk_dimension, heads, dropout) for _ in range(layers)
        ])
        self.input_dropout = nn.Dropout(0.1)
        self.output = nn.Sequential(
            nn.Linear(self.chunk_dimension, feature_dimension), nn.ReLU(),
            nn.Linear(feature_dimension, feature_dimension),
        )
        self.apply(self._initialize)
        # Match upstream: construct FSQ after decoder initialization.
        self.quantizer = FiniteScalarQuantizer(self.chunk_dimension, levels)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            nn.init.normal_(module.in_proj_weight, std=0.02)
            nn.init.zeros_(module.in_proj_bias)

    def encode(self, features):
        chunks = features.reshape(-1, self.n_tokens, self.chunk_dimension)
        return self.quantizer(chunks)

    def forward(self, features):
        quantized, _ = self.encode(features)
        hidden = self.input_dropout(quantized + self.position.weight[None])
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(hidden[:, -1])
