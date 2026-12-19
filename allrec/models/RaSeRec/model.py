"""RaSeRec：官方 SASRec / DuoRec us_x 预训练与双通道检索增强的独立适配。"""
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from allrec.model import AbstractModel
from .layers import TransformerEncoder, CrossMultiHeadAttention, FeedForward


class RaSeRec(AbstractModel):
    backbone_names = ('item_embedding', 'position_embedding', 'trm_encoder', 'LayerNorm', 'dropout')

    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        if config['loss_type'] != 'CE':
            raise ValueError('RaSeRec implements the CE training objective used by the authors.')
        self.negative_sample_mode = config.get('negative_sample_mode', 'full')
        if self.negative_sample_mode not in ('full', 'in_batch'):
            raise ValueError("negative_sample_mode must be 'full' or 'in_batch'.")
        self.hidden_size = int(config['hidden_size'])
        self.max_seq_length = int(config['max_item_seq_len'])
        self.topk = int(config['top_k'])
        self.alpha, self.beta = float(config['alpha']), float(config['beta'])
        self.tau = float(config['tau'])
        self.low_popular = int(config['low_popular'])
        self.lmd_sem = float(config['lmd_sem'])
        if self.topk < 1 or self.tau <= 0 or float(config['attn_tau']) <= 0:
            raise ValueError('top_k, tau and attn_tau must be positive.')
        if not (0 <= self.alpha <= 1 and 0 <= self.beta <= 1):
            raise ValueError('alpha and beta must be in [0, 1].')
        if int(config['n_layers']) < 1 or self.max_seq_length < 1:
            raise ValueError('n_layers and max_item_seq_len must be positive.')
        self.item_embedding = nn.Embedding(dataset.n_items, self.hidden_size, padding_idx=0)
        self.position_embedding = nn.Embedding(self.max_seq_length, self.hidden_size)
        self.trm_encoder = TransformerEncoder(
            n_layers=int(config['n_layers']), n_heads=int(config['n_heads']),
            hidden_size=self.hidden_size, inner_size=int(config['inner_size']),
            hidden_dropout_prob=float(config['hidden_dropout_prob']),
            attn_dropout_prob=float(config['attn_dropout_prob']),
            hidden_act=config['hidden_act'], layer_norm_eps=float(config['layer_norm_eps']),
        )
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=float(config['layer_norm_eps']))
        self.dropout = nn.Dropout(float(config['hidden_dropout_prob']))
        # 保留官方每个通道的 CrossAttention -> FFN -> CrossAttention。
        for name in ('seq_tar_ram', 'seq_tar_ram_1', 'tar_seq_ram', 'tar_seq_ram_1'):
            setattr(self, name, CrossMultiHeadAttention(
                n_heads=int(config['n_heads']), hidden_size=self.hidden_size,
                hidden_dropout_prob=float(config['dropout_rate']),
                attn_dropout_prob=float(config['dropout_rate']),
                layer_norm_eps=float(config['layer_norm_eps']), attn_tau=float(config['attn_tau']),
            ))
        for name in ('seq_tar_ram_fnn', 'tar_seq_ram_fnn'):
            setattr(self, name, FeedForward(
                self.hidden_size, int(config['inner_size']), float(config['dropout_rate']),
                config['hidden_act'], float(config['layer_norm_eps']),
            ))
        self.register_buffer('_phase', torch.tensor(0, dtype=torch.long))
        # 记忆与索引不写入 state_dict；每次恢复骨干后从训练集重建，杜绝旧权重缓存。
        self.memory = None
        for name in self.backbone_names:
            getattr(self, name).apply(self._init_weights)
        self.set_stage('pretrain')

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=float(self.config['initializer_range']))
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
        if isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    @property
    def stage(self):
        return 'raft' if self._phase.item() else 'pretrain'

    def set_stage(self, stage):
        if stage not in ('pretrain', 'raft'):
            raise ValueError(f'Unknown RaSeRec stage: {stage}')
        self._phase.fill_(int(stage == 'raft'))
        for name, parameter in self.named_parameters():
            is_backbone = name.split('.')[0] in self.backbone_names
            parameter.requires_grad_(is_backbone if stage == 'pretrain' else not is_backbone)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, '_phase') and self.stage == 'raft':
            # 官方 RAFT 禁用冻结骨干的全部 Dropout，RAM 仍保持训练模式。
            for name in self.backbone_names:
                getattr(self, name).eval()
        return self

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        result = super().load_state_dict(state_dict, strict=strict, **kwargs)
        self.memory = None
        self.set_stage(self.stage)
        return result

    def load_pretrained_backbone(self, checkpoint):
        state = checkpoint.get('state_dict', checkpoint)
        expected = {key for key in self.state_dict() if key.split('.')[0] in self.backbone_names}
        selected = {key: value for key, value in state.items() if key in expected}
        if set(selected) != expected:
            raise ValueError('Pretraining checkpoint does not contain the complete compatible SASRec backbone.')
        self.load_state_dict(selected, strict=False)
        self.set_stage('pretrain')

    def encode(self, input_ids, seq_lens):
        if input_ids.ndim != 2 or input_ids.shape[1] > self.max_seq_length:
            raise ValueError('input_ids must be [B, L] with L <= max_item_seq_len.')
        if (seq_lens < 1).any() or (seq_lens > input_ids.shape[1]).any():
            raise ValueError('RaSeRec expects nonempty, right-padded histories.')
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        hidden = self.dropout(self.LayerNorm(self.item_embedding(input_ids) + self.position_embedding(positions)))
        length = input_ids.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=input_ids.device).tril()
        allowed = input_ids.ne(0)[:, None, None, :] & causal[None, None, :, :]
        mask = (~allowed).to(hidden.dtype) * -10000.0
        hidden = self.trm_encoder(hidden, mask, output_all_encoded_layers=False)[-1]
        return hidden[torch.arange(len(input_ids), device=input_ids.device), seq_lens.long() - 1]

    def retrieval_loss(self, first, second):
        # 与官方 DuoRec InfoNCE 完全等价：2B 个锚点，正例为对侧视图，除自身外其余列参与分母。
        batch_size = first.shape[0]
        z = torch.cat((first, second), dim=0)
        logits = (z @ z.T) / self.tau
        logits = logits.masked_fill(torch.eye(2 * batch_size, device=z.device, dtype=torch.bool), float('-inf'))
        targets = (torch.arange(2 * batch_size, device=z.device) + batch_size) % (2 * batch_size)
        return F.cross_entropy(logits, targets)

    def augment(self, hidden, batch):
        if self.memory is None:
            raise RuntimeError('RAFT memory must be built from the training set after restoring the backbone.')
        seq, target, mask = self.memory.retrieve(hidden, batch['user_ids'], batch['seq_lens'])
        first = self.seq_tar_ram(hidden[:, None], seq, target, mask)
        first = self.seq_tar_ram_fnn(first)
        first = self.seq_tar_ram_1(first[:, None], seq, target, mask)
        second = self.tar_seq_ram(hidden[:, None], target, seq, mask)
        second = self.tar_seq_ram_fnn(second)
        second = self.tar_seq_ram_1(second[:, None], target, seq, mask)
        augmented = self.alpha * hidden + (1 - self.alpha) * (self.beta * first + (1 - self.beta) * second)
        use_memory = mask.any(-1) & (batch['seq_lens'] <= self.low_popular)
        return torch.where(use_memory[:, None], augmented, hidden)

    def forward(self, batch, return_loss=True):
        hidden = self.encode(batch['input_ids'], batch['seq_lens'])
        if self.stage == 'raft':
            hidden = self.augment(hidden, batch)
        output = SimpleNamespace(last_hidden_state=hidden, loss=None, loss_rec=None, loss_ret=None)
        if return_loss:
            labels = batch['labels'].reshape(-1)
            if self.negative_sample_mode == 'in_batch':
                # 与 REDS 一致：每个样本目标占一列；重复物品保留，不屏蔽同物品列。
                candidates = self.item_embedding(labels)
                targets = torch.arange(labels.size(0), device=labels.device)
            else:
                # 保留原始全物品 CE（含 PAD 列）；预测阶段仍屏蔽 PAD。
                candidates = self.item_embedding.weight
                targets = labels
            output.loss_rec = F.cross_entropy(hidden @ candidates.T, targets)
            output.loss = output.loss_rec
            if self.stage == 'pretrain':
                aug = self.encode(batch['input_ids'], batch['seq_lens'])
                sem = self.encode(batch['sem_aug'], batch['sem_aug_lengths'])
                output.loss_ret = self.retrieval_loss(aug, sem)
                output.loss = output.loss + self.lmd_sem * output.loss_ret
        return output

    def calculate_loss(self, batch):
        return self(batch).loss

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        hidden = self(batch, return_loss=False).last_hidden_state
        scores = hidden @ self.item_embedding.weight.T
        scores[:, 0] = float('-inf')
        k = min(int(n_return_sequences), scores.shape[1] - 1)
        return scores.topk(k, dim=-1).indices
