"""ReAd 官方 RecBole SASRec 编码器的独立适配，右补齐并提取最后有效位置。"""
import torch
from torch import nn

from .layers import TransformerEncoder


class SASRecBackbone(nn.Module):
    def __init__(self, config, n_items):
        super().__init__()
        self.hidden_size = int(config['hidden_size'])
        self.max_length = int(config['max_item_seq_len'])
        self.item_embedding = nn.Embedding(n_items, self.hidden_size, padding_idx=0)
        self.position_embedding = nn.Embedding(self.max_length, self.hidden_size)
        self.trm_encoder = TransformerEncoder(
            n_layers=int(config['n_layers']), n_heads=int(config['n_heads']),
            hidden_size=self.hidden_size, inner_size=int(config['inner_size']),
            hidden_dropout_prob=float(config['hidden_dropout_prob']),
            attn_dropout_prob=float(config['attn_dropout_prob']),
            hidden_act=config['hidden_act'], layer_norm_eps=float(config['layer_norm_eps']),
        )
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=float(config['layer_norm_eps']))
        self.dropout = nn.Dropout(float(config['hidden_dropout_prob']))
        std = float(config['initializer_range'])
        for module in self.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                nn.init.normal_(module.weight, std=std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
            if isinstance(module, nn.LayerNorm):
                nn.init.zeros_(module.bias)
                nn.init.ones_(module.weight)

    def forward(self, input_ids, seq_lens):
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.max_length:
            raise ValueError('Expected input_ids [B, L], with 1 <= L <= max_item_seq_len.')
        if seq_lens.shape != (input_ids.shape[0],):
            raise ValueError('seq_lens must have shape [B].')
        if (seq_lens < 1).any() or (seq_lens > input_ids.shape[1]).any():
            raise ValueError('ReAd requires nonempty right-padded histories.')
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        hidden = self.dropout(self.LayerNorm(self.item_embedding(input_ids) + self.position_embedding(positions)))
        length = input_ids.shape[1]
        causal = torch.ones(length, length, device=input_ids.device, dtype=torch.bool).tril()
        allowed = input_ids.ne(0)[:, None, None, :] & causal[None, None]
        mask = (~allowed).to(hidden.dtype) * -10000.0
        hidden = self.trm_encoder(hidden, mask, output_all_encoded_layers=False)[-1]
        return hidden[torch.arange(len(input_ids), device=input_ids.device), seq_lens.long() - 1]
