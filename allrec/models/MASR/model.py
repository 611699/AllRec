from dataclasses import dataclass
from logging import getLogger
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate.utils import broadcast

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer
from .memory import BalancedMemory, training_head_mask


@dataclass
class MASROutput:
    loss: Optional[torch.Tensor] = None
    last_hidden_state: Optional[torch.Tensor] = None
    final_states: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    ce_loss: Optional[torch.Tensor] = None
    memory_loss: Optional[torch.Tensor] = None


class MASR(AbstractModel):
    """
    MASR:
    - 双向 Transformer encoder
    - masked item prediction
    - 双记忆库、逐条概率复制、两级门控和 RanMCL（公式 1--13）

    约定:
    - item id 0 是 [PAD]
    - tokenizer.mask_token = dataset.n_items
    - 预测词表只覆盖真实 item id [1, dataset.n_items - 1]
    """

    def __init__(self, config: dict, dataset: AbstractDataset, tokenizer: AbstractTokenizer):
        super().__init__(config, dataset, tokenizer)
        self.logger = getLogger()

        self.n_embd = config["n_embd"]
        self.n_layer = config["n_layer"]
        self.n_head = config["n_head"]
        self.intermediate_size = config["intermediate_size"]
        self.hidden_dropout_prob = config["hidden_dropout_prob"]
        self.attention_probs_dropout_prob = config["attention_probs_dropout_prob"]
        self.layer_norm_epsilon = config["layer_norm_epsilon"]
        self.initializer_range = config["initializer_range"]
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})."
            )

        self.token_embeddings = nn.Embedding(
            tokenizer.vocab_size,
            self.n_embd,
            padding_idx=tokenizer.padding_token,
        )
        self.position_embeddings = nn.Embedding(
            tokenizer.max_history_sequence_len,
            self.n_embd,
        )
        self.emb_layer_norm = nn.LayerNorm(self.n_embd, eps=self.layer_norm_epsilon)
        self.emb_dropout = nn.Dropout(self.hidden_dropout_prob)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.n_embd,
            nhead=self.n_head,
            dim_feedforward=self.intermediate_size,
            dropout=self.hidden_dropout_prob,
            activation=config["hidden_act"],
            batch_first=True,
            norm_first=False,
            layer_norm_eps=self.layer_norm_epsilon,
        )
        encoder_layer.self_attn.dropout = self.attention_probs_dropout_prob
        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=self.n_layer,
        )

        self.fixed_projection = nn.Linear(self.n_embd, dataset.n_items - 1)
        self.head_projection = nn.Linear(self.n_embd, dataset.n_items - 1)
        self.tail_projection = nn.Linear(self.n_embd, dataset.n_items - 1)
        self.alpha_gate = nn.Linear(2 * self.n_embd, 1)
        self.beta_gate = nn.Linear(2 * (dataset.n_items - 1), 1)
        self.head_copy = config["head_copy"]
        self.tail_copy = config["tail_copy"]
        if self.head_copy not in {"feature", "label"} or self.tail_copy not in {"feature", "label"}:
            raise ValueError("MASR copy modes must be feature or label.")
        self.topk_head = int(config["retrieval_topk_head"])
        self.topk_tail = int(config["retrieval_topk_tail"])
        self.copy_query_chunk_size = int(config["copy_query_chunk_size"])
        self.memory_warmup_epochs = int(config["memory_warmup_epochs"])
        self.negative_samples = int(config["memory_negative_samples"])
        self.memory_margin = float(config["memory_margin"])
        if min(self.topk_head, self.topk_tail, self.copy_query_chunk_size, self.negative_samples) < 1:
            raise ValueError("MASR retrieval/sample/chunk sizes must be positive.")
        if self.memory_warmup_epochs < 0:
            raise ValueError("memory_warmup_epochs must be nonnegative.")
        self.memory = BalancedMemory(
            training_head_mask(dataset, float(config["head_interaction_mass"])),
            self.n_embd, int(config["head_memory_size"]), int(config["tail_memory_per_item"]),
        )
        self.register_buffer("current_epoch", torch.zeros((), dtype=torch.long))

        self.register_buffer(
            "position_ids",
            torch.arange(tokenizer.max_history_sequence_len, dtype=torch.long).unsqueeze(0),
            persistent=False,
        )

        self._reset_parameters()
        self.log("MASR init")

    def _get_activation(self, name: str) -> nn.Module:
        if name == "gelu":
            return nn.GELU()
        if name == "relu":
            return nn.ReLU()
        raise ValueError(f"Unsupported hidden_act for MASR: {name}")

    def _reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                self._init_truncated_normal(module.weight)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        with torch.no_grad():
            self.token_embeddings.weight[self.tokenizer.padding_token].zero_()

    def _init_truncated_normal(self, tensor: torch.Tensor) -> None:
        std = self.initializer_range
        if hasattr(nn.init, "trunc_normal_"):
            nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-2 * std, b=2 * std)
            return

        with torch.no_grad():
            tmp = tensor.new_empty(tensor.shape + (4,)).normal_()
            valid = (tmp > -2.0) & (tmp < 2.0)
            ind = valid.max(-1, keepdim=True).indices
            tensor.copy_(tmp.gather(-1, ind).squeeze(-1))
            tensor.mul_(std)

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = sum(
            p.numel() for p in self.token_embeddings.parameters() if p.requires_grad
        ) + sum(
            p.numel() for p in self.position_embeddings.parameters() if p.requires_grad
        )
        non_emb_params = total_params - emb_params
        max_width = len(str(total_params))
        return (
            f"#Embedding parameters:     {emb_params:>{max_width}}\n"
            f"#Non-embedding parameters: {non_emb_params:>{max_width}}\n"
            f"#Total trainable parameters:{total_params:>{max_width}}\n"
        )

    def _encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        position_ids = self.position_ids[:, :seq_len].expand(batch_size, -1)

        hidden_states = self.token_embeddings(input_ids)
        hidden_states = hidden_states + self.position_embeddings(position_ids)
        hidden_states = self.emb_layer_norm(hidden_states)
        hidden_states = self.emb_dropout(hidden_states)

        key_padding_mask = ~attention_mask.bool()
        hidden_states = self.encoder(
            hidden_states,
            src_key_padding_mask=key_padding_mask,
        )
        hidden_states = hidden_states * attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        return hidden_states

    def set_epoch(self, epoch: int):
        self.current_epoch.fill_(epoch)

    @property
    def memory_active(self):
        return int(self.current_epoch.item()) >= self.memory_warmup_epochs

    def _retrieve(self, queries, features, labels, k):
        if not len(labels):
            return None
        # 公式 (2)：对中心再归一化，不能将均值向量直接当作单位向量。
        similarities = F.normalize(queries.float(), dim=-1) @ F.normalize(features.float(), dim=-1).T
        values, indices = similarities.topk(min(k, len(labels)), dim=-1)
        # 用户确认：将原始余弦转换为有效概率权重，避免式 (4) 负概率。
        weights = values.softmax(dim=-1)
        return weights, features[indices].detach(), labels[indices]

    def _copy_distribution(self, retrieved, projection, mode):
        weights, features, labels = retrieved
        if mode == "feature":
            source = features
        else:
            source = self.token_embeddings(labels)
        # 公式 (3)--(5)：softmax 必须在每个邻居上单独执行，而非先平均特征。
        item_probs = projection(source).float().softmax(dim=-1)
        probabilities = (weights.unsqueeze(-1) * item_probs).sum(dim=1)
        context = (weights.unsqueeze(-1) * features).sum(dim=1)
        return probabilities, context

    def _predict_chunk(self, queries, head_entries, tail_entries):
        fixed = self.fixed_projection(queries).float().softmax(dim=-1)
        if not self.memory_active:
            return fixed
        head = self._retrieve(queries, *head_entries, self.topk_head)
        if head is None:
            intermediate = fixed
        else:
            head_probs, context = self._copy_distribution(head, self.head_projection, self.head_copy)
            # 公式 (7)--(9)；标量门控用用户确认的 sigmoid（等价于 softmax([z, 0])）。
            alpha = self.alpha_gate(torch.cat((queries, context.to(queries.dtype)), dim=-1)).float().sigmoid()
            intermediate = alpha * fixed + (1.0 - alpha) * head_probs
        tail = self._retrieve(queries, *tail_entries, self.topk_tail)
        if tail is None:
            return intermediate
        tail_probs, _ = self._copy_distribution(tail, self.tail_projection, self.tail_copy)
        # 公式 (10)--(11)：先完成头部融合，再融合长尾通道。
        beta = self.beta_gate(torch.cat((intermediate, tail_probs), dim=-1)).float().sigmoid()
        return beta * intermediate + (1.0 - beta) * tail_probs

    def _predict_probabilities(self, queries):
        head_entries = self.memory.head_entries()
        tail_entries = self.memory.tail_entries()
        return torch.cat([
            self._predict_chunk(chunk, head_entries, tail_entries)
            for chunk in queries.split(self.copy_query_chunk_size)
        ], dim=0)

    def _global_loss(self, local_sum, local_count=None):
        """全局求和/均值；补偿 DDP 对梯度的 rank 平均，同时报告真实全局 loss。"""
        local_sum = local_sum.float()
        accelerator = self.config["accelerator"]
        if self.training and accelerator.num_processes > 1:
            statistics = torch.stack((
                local_sum.detach(),
                local_sum.new_tensor(0 if local_count is None else local_count),
            ))
            global_statistics = accelerator.reduce(statistics, reduction="sum")
            # reduce 的统计量不反传；乘 world size 后，DDP 平均才是全局梯度。
            numerator = (local_sum - local_sum.detach()) * accelerator.num_processes + global_statistics[0]
            denominator = global_statistics[1].clamp_min(1) if local_count is not None else 1
        else:
            numerator = local_sum
            denominator = max(local_count, 1) if local_count is not None else 1
        return numerator / denominator

    def _ranmcl(self, queries, labels):
        # 公式 (12) 仅作用于长尾查询；正记忆和负记忆均停止梯度。
        is_tail = ~self.memory.head_mask[labels]
        queries, labels = queries[is_tail], labels[is_tail]
        accelerator = self.config["accelerator"]
        distributed = self.training and accelerator.num_processes > 1
        batch_labels = labels
        if distributed:
            # 使用整个全局 batch 的标签排除假负例；空 rank 也必须参加 collective。
            batch_labels = F.pad(labels, (0, max(1 - len(labels), 0)), value=0)
            batch_labels = accelerator.pad_across_processes(batch_labels, dim=0, pad_index=0)
            batch_labels = accelerator.gather(batch_labels)
            batch_labels = batch_labels[batch_labels > 0]
        queries = F.normalize(queries.float(), dim=-1)
        positives, valid = self.memory.positive_entries(labels)
        positive_cos = (queries[:, None] * F.normalize(positives, dim=-1)).sum(dim=-1)
        positive_term = -(positive_cos * valid).sum()
        negatives, negative_labels = self.memory.tail_entries()
        # 全局 tail batch 共享一组负记忆，排除其中所有查询标签。
        allowed = ~torch.isin(negative_labels, batch_labels.unique())
        negatives = negatives[allowed]
        if len(negatives):
            if not distributed or accelerator.is_main_process:
                selection = torch.randperm(len(negatives), device=queries.device)[:self.negative_samples]
            else:
                selection = torch.empty(min(len(negatives), self.negative_samples),
                                        dtype=torch.long, device=queries.device)
            if distributed:
                selection = broadcast(selection, from_process=0)
            negative_cos = queries @ F.normalize(negatives[selection], dim=-1).T
            negative_term = (negative_cos - self.memory_margin).clamp_min(0).sum()
        else:
            negative_term = queries.sum() * 0.0
        return self._global_loss(positive_term + negative_term, local_count=len(labels))

    @torch.no_grad()
    def _update_memory(self, features, labels):
        # 变长 masked-position 数先补齐再 all-gather；所有 rank 按同一顺序入库。
        # 预测和 RanMCL 已用旧记忆完成，当前 batch 不会检索自身标签。
        accelerator = self.config["accelerator"]
        features = features.detach().float()
        if accelerator.num_processes > 1:
            features = accelerator.pad_across_processes(features, dim=0, pad_index=0)
            labels = accelerator.pad_across_processes(labels, dim=0, pad_index=0)
            features, labels = accelerator.gather((features, labels))
            valid = labels > 0
            features, labels = features[valid], labels[valid]
        self.memory.enqueue(features, labels)

    def forward(self, batch: dict, return_loss: bool = True) -> MASROutput:
        hidden = self._encode(batch["input_ids"], batch["attention_mask"])
        outputs = MASROutput(last_hidden_state=hidden, final_states=hidden)
        if not return_loss:
            return outputs
        labels = batch["labels"]
        if labels.shape != batch["input_ids"].shape:
            raise ValueError("MASR training requires position-aligned Cloze labels [B, L].")
        valid = labels.ne(self.tokenizer.ignored_label) & batch["attention_mask"].bool()
        features, targets = hidden[valid], labels[valid]
        if len(targets):
            if not bool(((targets > 0) & (targets < self.dataset.n_items)).all()):
                raise ValueError("MASR training targets must be real item ids.")
            probabilities = self._predict_probabilities(features)
            # 公式 (13)：对最终概率取 log 后 NLL，不再对概率套一次 softmax。
            log_probs = probabilities.clamp_min(torch.finfo(torch.float32).tiny).log()
            local_ce_sum = F.nll_loss(log_probs, targets - 1, reduction="sum")
            outputs.logits = log_probs
        else:
            local_ce_sum = hidden.sum() * 0.0
        # 即使本 rank 没有有效标签，也参加同一组全局统计，防止 collective 死锁。
        ce_loss = self._global_loss(local_ce_sum)
        memory_loss = self._ranmcl(features, targets) if self.memory_active else features.sum() * 0.0
        outputs.loss = ce_loss + memory_loss
        outputs.ce_loss, outputs.memory_loss = ce_loss, memory_loss
        if self.training:
            self._update_memory(features, targets)
        return outputs

    @torch.no_grad()
    def generate(self, batch: dict, n_return_sequences: int = 1):
        if not 1 <= n_return_sequences < self.dataset.n_items:
            raise ValueError("n_return_sequences must not exceed the real item count.")
        # 无需读取评估 labels，右侧 padding 下只取最后有效 MASK 位置。
        hidden = self.forward(batch, return_loss=False).final_states
        positions = batch["seq_lens"] - 1
        features = hidden[torch.arange(len(hidden), device=hidden.device), positions]
        return self._predict_probabilities(features).topk(n_return_sequences, dim=-1).indices + 1

