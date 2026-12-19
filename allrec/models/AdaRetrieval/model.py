"""Official SASRec + Ada-Retrieval, adapted to AllRec's right-padded batches.

Upstream: ll0ruc/Ada-Retrieval @ 3b6b5a99f4c1f586511538bccfd4b02bbb6c0360.
"""
from dataclasses import dataclass
import math
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from transformers.utils import ModelOutput

from allrec.model import AbstractModel
from .modules import LowFilterLayer, TransformerEncoder


@dataclass
class AdaRetrievalOutput(ModelOutput):
    loss: Optional[torch.Tensor] = None
    user_states: Optional[Tuple[torch.Tensor, ...]] = None
    round_item_ids: Optional[Tuple[torch.Tensor, ...]] = None
    round_losses: Optional[Tuple[torch.Tensor, ...]] = None


class AdaRetrieval(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.hidden_size = int(config['n_embd'])
        self.reco_batch_cnt = int(config['reco_batch_cnt'])
        self.reco_total_size = int(config['reco_total_size'])
        self.reco_batch_size = math.ceil(self.reco_total_size / self.reco_batch_cnt) if self.reco_batch_cnt > 0 else 0
        self.loss_decay = float(config['ada_lambda'])
        self.n_sample_neg_train = int(config['n_sample_neg_train'])
        if self.reco_batch_cnt < 2 or self.reco_total_size < 1:
            raise ValueError('AdaRetrieval requires reco_batch_cnt >= 2 and reco_total_size >= 1.')
        if not 0 < self.loss_decay <= 1 or self.n_sample_neg_train < 1:
            raise ValueError('Require 0 < ada_lambda <= 1 and n_sample_neg_train >= 1.')
        if int(config['n_layers']) < 1:
            raise ValueError('n_layers must be positive.')
        if self.reco_batch_size * self.reco_batch_cnt > dataset.n_items - 1:
            raise ValueError('The real-item catalog must cover all retrieval rounds without duplicates.')
        if max(config['topk']) > self.reco_total_size:
            raise ValueError('max(topk) must not exceed reco_total_size.')
        self.item_embs = nn.Embedding(dataset.n_items, self.hidden_size, padding_idx=0)
        self.position_embs = nn.Embedding(tokenizer.max_history_sequence_len + 1, self.hidden_size)
        self.trm_encoder = TransformerEncoder(
            n_layers=int(config['n_layers']), n_heads=int(config['n_head']),
            hidden_size=self.hidden_size, inner_size=int(config['n_inner']),
            hidden_dropout_prob=float(config['embd_pdrop']),
            attn_dropout_prob=float(config['attn_pdrop']),
            hidden_act=config['activation_function'],
            layer_norm_eps=float(config['layer_norm_epsilon']),
        )
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=float(config['layer_norm_epsilon']))
        self.dropout = nn.Dropout(float(config['embd_pdrop']))
        self.item_bias = nn.Parameter(torch.empty(dataset.n_items)) if config['has_item_bias'] else None
        if self.item_bias is not None:
            nn.init.normal_(self.item_bias, std=0.1)
        self.low_filter = LowFilterLayer(self.reco_batch_size, self.hidden_size, float(config['embd_pdrop']))
        self.att_dropout = nn.Dropout(float(config['embd_pdrop']))
        self.att_LayerNorm = nn.LayerNorm(self.hidden_size, eps=1e-12)
        self.post_trans_gru_layer = nn.GRU(self.hidden_size, self.hidden_size, batch_first=True)
        self.ffn_dense_1 = nn.Linear(2 * self.hidden_size, 2 * self.hidden_size)
        self.ffn_dense_2 = nn.Linear(2 * self.hidden_size, self.hidden_size)
        self.ffn_dropout = nn.Dropout(float(config['embd_pdrop']))
        self.ffn_LayerNorm = nn.LayerNorm(self.hidden_size, eps=1e-12)
        self.apply(self._init_weights)
        # 持久保存训练阶段，恢复单轮/多轮 checkpoint 时同步恢复推理方式。
        self.register_buffer('ada_stage', torch.tensor(1, dtype=torch.long))

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=float(self.config['initializer_range']))
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def set_stage(self, adaptive):
        self.ada_stage.fill_(int(bool(adaptive)))

    def load_pretrained_backbone(self, path):
        """只接受本适配版本的单轮 checkpoint；不复用不同形状的适配器。"""
        state = torch.load(path, map_location='cpu', weights_only=True)
        if 'ada_stage' not in state or int(state['ada_stage']) != 0:
            raise ValueError('ada_pretrained_checkpoint must be an AdaRetrieval stage-1 checkpoint.')
        prefixes = ('item_embs.', 'position_embs.', 'trm_encoder.', 'LayerNorm.')
        expected = {key for key in self.state_dict() if key.startswith(prefixes) or key == 'item_bias'}
        backbone = {key: value for key, value in state.items() if key.startswith(prefixes) or key == 'item_bias'}
        if set(backbone) != expected:
            raise ValueError('Pretrained SASRec backbone keys do not match the current configuration.')
        self.load_state_dict(backbone, strict=False)
        self.set_stage(True)

    def item_representation_adapter(self, input_emb, selected_item_ids):
        if not selected_item_ids:
            return input_emb
        # 官方实现对每轮的固定长度物品块分别 FFT，再拼接全部已有轮次。
        context = torch.cat([self.low_filter(self.item_embs(ids)) for ids in selected_item_ids], dim=1)
        weights = F.softmax(torch.bmm(input_emb, context.transpose(1, 2)) / math.sqrt(self.hidden_size), dim=-1)
        return self.att_LayerNorm(input_emb + self.att_dropout(torch.bmm(weights, context)))

    def user_representation_adapter(self, user_emb, existing_user_emb):
        if not existing_user_emb:
            return user_emb
        context, _ = self.post_trans_gru_layer(torch.stack(existing_user_emb, dim=1))
        hidden = self.ffn_dense_1(torch.cat([user_emb, context[:, -1]], dim=-1))
        hidden = self.ffn_dense_2(F.relu(hidden))
        return self.ffn_LayerNorm(user_emb + self.ffn_dropout(hidden))

    def _validate_history(self, batch):
        ids, mask, lengths = batch['input_ids'], batch['attention_mask'].bool(), batch['seq_lens'].long()
        if ids.ndim != 2 or ids.shape != mask.shape or lengths.shape != (ids.size(0),):
            raise ValueError('Expected input_ids/mask [B,L] and seq_lens [B].')
        if ids.size(1) > self.tokenizer.max_history_sequence_len or torch.any(lengths < 1) or torch.any(lengths > ids.size(1)):
            raise ValueError('History must be nonempty and within max_item_seq_len.')
        expected_mask = torch.arange(ids.size(1), device=ids.device)[None, :] < lengths[:, None]
        if not torch.equal(mask, expected_mask) or not torch.equal(ids.ne(0), mask):
            raise ValueError('AdaRetrieval expects contiguous right-padded histories, PAD=0.')
        return ids, mask, lengths

    def _encode_round(self, ids, mask, lengths, users, selected):
        item_emb = self.item_representation_adapter(self.item_embs(ids), selected)
        positions = torch.arange(ids.size(1), device=ids.device)
        hidden = self.dropout(self.LayerNorm(item_emb + self.position_embs(positions)[None]))
        causal = torch.ones(ids.size(1), ids.size(1), dtype=torch.bool, device=ids.device).tril()
        visible = mask[:, None, None, :] & causal[None, None]
        attention_mask = (~visible).to(hidden.dtype) * -10000.0
        hidden = self.trm_encoder(hidden, attention_mask, output_all_encoded_layers=False)[-1]
        user_emb = hidden[torch.arange(ids.size(0), device=ids.device), lengths - 1]
        return self.user_representation_adapter(user_emb, users)

    def _scores(self, users, item_ids=None):
        if item_ids is None:
            scores = users @ self.item_embs.weight.T
            if self.item_bias is not None:
                scores = scores + self.item_bias
        else:
            scores = (users[:, None, :] * self.item_embs(item_ids)).sum(-1)
            if self.item_bias is not None:
                scores = scores + self.item_bias[item_ids]
        return scores

    @torch.no_grad()
    def _retrieve(self, users, selected, k):
        scores = self._scores(users)
        scores[:, 0] = -torch.inf
        if selected:
            scores.scatter_(1, torch.cat(selected, dim=-1), -torch.inf)
        return scores.topk(k, dim=-1).indices

    def forward(self, batch, return_loss=True):
        ids, mask, lengths = self._validate_history(batch)
        users, selected = [], []
        adaptive = bool(self.ada_stage.item())
        for _ in range(self.reco_batch_cnt if adaptive else 1):
            user = self._encode_round(ids, mask, lengths, users, selected)
            users.append(user)
            if adaptive:
                selected.append(self._retrieve(user, selected, self.reco_batch_size))
        output = AdaRetrievalOutput(user_states=tuple(users), round_item_ids=tuple(selected))
        if return_loss:
            # 负采样在训练 collate 中完成；每轮共享同一组正负样本，与官方一致。
            candidates = batch['sampled_item_ids']
            if candidates.shape != (ids.size(0), self.n_sample_neg_train + 1):
                raise ValueError('sampled_item_ids must contain one positive and n_sample_neg_train negatives.')
            labels = batch['labels']
            valid = labels.ne(self.tokenizer.ignored_label)
            if labels.ndim != 2 or not torch.all(valid.sum(-1) == 1):
                raise ValueError('Each training window must have exactly one positive label.')
            positives = labels.masked_fill(~valid, 0).sum(-1)
            if not torch.equal(positives, candidates[:, 0]) or torch.any(candidates <= 0) or torch.any(candidates >= self.item_embs.num_embeddings):
                raise ValueError('Sampled candidates must align with labels and exclude PAD.')
            if torch.any(candidates[:, 1:] == positives[:, None]):
                raise ValueError('A positive target cannot also be a negative.')
            targets = torch.zeros_like(candidates, dtype=users[0].dtype)
            targets[:, 0] = 1
            losses = tuple(F.binary_cross_entropy_with_logits(self._scores(user, candidates).float(), targets.float()) for user in users)
            output.round_losses = losses
            # 官方权重从 lambda**0 开始；不做轮次数量归一化。
            output.loss = sum(self.loss_decay ** t * loss for t, loss in enumerate(losses))
        return output

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1, generate_heatmap=False):
        k = int(n_return_sequences)
        if k < 1 or k > self.reco_total_size or k > self.item_embs.num_embeddings - 1:
            raise ValueError('Requested top-k must be positive and <= reco_total_size and catalog size.')
        if not bool(self.ada_stage.item()):
            user = self.forward(batch, return_loss=False).user_states[0]
            return self._retrieve(user, [], k)
        # 固定每轮检索预算，按轮次拼接后截取；不同 top-k 始终来自同一排序前缀。
        output = self.forward(batch, return_loss=False)
        return torch.cat(output.round_item_ids, dim=-1)[:, :k]
