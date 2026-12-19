"""ReAd 论文公式 (5)-(18)；SASRec 预训练及冻结后的三矩阵检索学习。"""
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from allrec.model import AbstractModel
from .backbone import SASRecBackbone


class ReAd(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.hidden_size = int(config['hidden_size'])
        self.topk = int(config['top_k'])
        self.kl_weight = float(config['kl_loss_weight'])
        self.entropy_ratio = float(config['entropy_topn'])
        self.negative_sample_mode = config.get('negative_sample_mode', 'in_batch')
        if self.negative_sample_mode not in ('full', 'in_batch'):
            raise ValueError("negative_sample_mode must be 'full' or 'in_batch'.")
        if config['loss_type'] != 'CE':
            raise ValueError('ReAd requires CE.')
        if self.topk < 1 or self.kl_weight < 0 or dataset.n_items < 2:
            raise ValueError('Require top_k >= 1, kl_loss_weight >= 0 and at least one real item.')
        if self.entropy_ratio != -1 and not 0 < self.entropy_ratio <= 1:
            raise ValueError('entropy_topn must be -1 or in (0, 1].')
        if int(config['n_layers']) < 1 or int(config['n_heads']) < 1 or self.hidden_size < 1:
            raise ValueError('SASRec dimensions, layer and head counts must be positive.')
        self.backbone = SASRecBackbone(config, dataset.n_items)
        # 公式 (7) 只有三个投影矩阵，无额外 bias、输出投影、FFN 或位置嵌入。
        self.Wq = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.Wk = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.Wv = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        for layer in (self.Wq, self.Wk, self.Wv):
            nn.init.normal_(layer.weight, std=float(config['initializer_range']))
        self.register_buffer('_phase', torch.tensor(0, dtype=torch.long))
        self.memory = None
        self.set_stage('pretrain')

    @property
    def stage(self):
        return 'adapt' if self._phase.item() else 'pretrain'

    def set_stage(self, stage):
        if stage not in ('pretrain', 'adapt'):
            raise ValueError(f'Unknown ReAd stage: {stage}')
        self._phase.fill_(int(stage == 'adapt'))
        for name, parameter in self.named_parameters():
            is_backbone = name.startswith('backbone.')
            parameter.requires_grad_(is_backbone if stage == 'pretrain' else not is_backbone)
            parameter.grad = None
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, '_phase') and self.stage == 'adapt':
            self.backbone.eval()
        return self

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        result = super().load_state_dict(state_dict, strict=strict, **kwargs)
        # 权重恢复之后，必须重新建立记忆及 full 模式的效用分母，避免陈旧向量。
        self.memory = None
        self.set_stage(self.stage)
        return result

    def load_pretrained_backbone(self, checkpoint):
        state = checkpoint.get('state_dict', checkpoint)
        if any(key.startswith('backbone.') for key in state):
            state = {key[len('backbone.'):]: value for key, value in state.items()
                     if key.startswith('backbone.')}
        self.backbone.load_state_dict(state, strict=True)
        self.memory = None
        self.set_stage('pretrain')

    def encode(self, input_ids, seq_lens):
        if self.stage == 'adapt':
            with torch.no_grad():
                return self.backbone(input_ids, seq_lens)
        return self.backbone(input_ids, seq_lens)

    def loss_candidates(self, labels):
        if self.negative_sample_mode == 'in_batch':
            # 本卡批次的全部目标列，不去重，也不屏蔽相同物品。
            # 第 i 行以第 i 列为正例，其余 B-1 列均进入分类分母。
            return self.backbone.item_embedding(labels).float(), torch.arange(len(labels), device=labels.device)
        return self.backbone.item_embedding.weight[1:].float(), labels - 1

    def augment(self, hidden, batch):
        if self.memory is None:
            raise RuntimeError('Build the training memory after restoring and freezing the backbone.')
        ids, valid, log_z = self.memory.retrieve(hidden, batch['user_ids'], batch['prefix_positions'])
        target_embeddings = self.backbone.item_embedding(ids).detach()
        query = self.Wq(hidden)
        keys, values = self.Wk(target_embeddings), self.Wv(target_embeddings)
        # 在 float32 中计算分布，保证小概率 KL 与熵稳定；sqrt(d) 对齐论文。
        scores = (query[:, None].float() * keys.float()).sum(-1) / math.sqrt(self.hidden_size)
        log_attention = F.log_softmax(scores.masked_fill(~valid, torch.finfo(scores.dtype).min), dim=-1)
        attention = log_attention.exp() * valid
        enhanced = (attention[:, :, None] * values.float()).sum(1)
        return enhanced, attention, log_attention, target_embeddings, valid, log_z

    def forward(self, batch, return_loss=True):
        hidden = self.encode(batch['input_ids'], batch['seq_lens'])
        output = SimpleNamespace(last_hidden_state=hidden, loss=None, loss_rec=None, loss_align=None)
        if self.stage == 'pretrain':
            if return_loss:
                labels = batch['labels'].reshape(-1)
                candidates, targets = self.loss_candidates(labels)
                output.loss_rec = F.cross_entropy(hidden.float() @ candidates.T, targets)
                output.loss = output.loss_rec
            return output
        enhanced, attention, log_attention, retrieved, valid, log_z = self.augment(hidden, batch)
        output.augmented_state = enhanced
        output.attention_probs = attention
        output.has_memory = valid.any(-1)
        if return_loss:
            labels = batch['labels'].reshape(-1)
            embeddings = self.backbone.item_embedding.weight.detach().float()
            candidates, targets = self.loss_candidates(labels)
            # 公式 (9)：训练固定均值融合；没有合法邻居时使用骨干表示。
            combined = torch.where(output.has_memory[:, None], (hidden.float() + enhanced) / 2, hidden.float())
            output.loss_rec = F.cross_entropy(combined @ candidates.T, targets)
            with torch.no_grad():
                # 公式 (10)-(11)：-CE(e_k, target)，无源码的 0.01 温度。
                # 批内分母随当前批次变化，不能复用 full 模式的全物品 log Z。
                if self.negative_sample_mode == 'in_batch':
                    log_z = (retrieved.float() @ candidates.T).logsumexp(-1)
                utility = (retrieved.float() * embeddings[labels, None]).sum(-1) - log_z
                log_reference = F.log_softmax(
                    utility.masked_fill(~valid, torch.finfo(utility.dtype).min), dim=-1)
            # 公式 (12)：KL(attention || reference)，与源码反向 KL 区分。
            output.loss_align = (attention * (log_attention - log_reference)).sum(-1).mean()
            output.loss = output.loss_rec + self.kl_weight * output.loss_align
        return output

    def calculate_loss(self, batch):
        return self(batch).loss

    def truncated_entropy(self, probabilities):
        if self.entropy_ratio == -1:
            selected = probabilities
        else:
            count = max(1, int(probabilities.shape[-1] * self.entropy_ratio))
            selected = probabilities.topk(count, dim=-1).values
        # 公式 (17)：直接使用全域 Softmax 的 Top-rho 概率，不对子集重新归一化。
        return -(selected * torch.log(selected + 1e-8)).sum(-1)

    @torch.no_grad()
    def predict_probabilities(self, batch):
        output = self(batch, return_loss=False)
        items = self.backbone.item_embedding.weight[1:].float()
        initial = F.softmax(output.last_hidden_state.float() @ items.T, dim=-1)
        if self.stage == 'pretrain':
            return initial
        augmented = F.softmax(output.augmented_state.float() @ items.T, dim=-1)
        h_initial, h_augmented = self.truncated_entropy(initial), self.truncated_entropy(augmented)
        alpha = F.softmax(torch.stack((1 / (1 + h_initial), 1 / (1 + h_augmented)), dim=-1), dim=-1)[:, :1]
        probabilities = alpha * initial + (1 - alpha) * augmented
        return torch.where(output.has_memory[:, None], probabilities, initial)

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        if int(n_return_sequences) < 1:
            raise ValueError('n_return_sequences must be positive.')
        scores = self.predict_probabilities(batch)
        k = min(int(n_return_sequences), scores.shape[-1])
        return scores.topk(k, dim=-1).indices + 1
