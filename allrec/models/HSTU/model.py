import math
from dataclasses import dataclass
from logging import getLogger
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils import ModelOutput

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


def truncated_normal(x: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    # Match the official public HSTU init: sample from N(mean, std^2) truncated to [-2, 2] std.
    with torch.no_grad():
        size = x.shape
        tmp = x.new_empty(size + (4,)).normal_()
        valid = (tmp < 2) & (tmp > -2)
        ind = valid.max(-1, keepdim=True)[1]
        x.data.copy_(tmp.gather(-1, ind).squeeze(-1))
        x.data.mul_(std).add_(mean)
        return x


class RelativeTimeAndPositionBias(nn.Module):
    def __init__(
        self,
        max_seq_len: int,
        num_buckets: int,
        use_time_bucket_bias: bool = True,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.num_buckets = num_buckets
        self.use_time_bucket_bias = use_time_bucket_bias
        self.ts_w = nn.Parameter(
            torch.empty(num_buckets + 1).normal_(mean=0.0, std=0.02)
        )
        self.pos_w = nn.Parameter(
            torch.empty(2 * max_seq_len - 1).normal_(mean=0.0, std=0.02)
        )

    def forward(
        self,
        timestamps: torch.Tensor,
        seq_lens: torch.Tensor,
        target_timestamps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        复现官方公开实现里的相对位置 + 时间 bucket bias。

        行方向表示“当前 query 对应的下一时刻”, 列方向表示历史 key 时刻。
        """
        bsz, seq_len = timestamps.size()
        if seq_len != self.max_seq_len:
            raise ValueError(
                f"RelativeTimeAndPositionBias expects seq_len={self.max_seq_len}, got {seq_len}."
            )

        pos = F.pad(self.pos_w[: 2 * seq_len - 1], [0, seq_len]).repeat(seq_len)
        pos = pos[..., :-seq_len].reshape(1, seq_len, 3 * seq_len - 2)
        radius = (2 * seq_len - 1) // 2
        rel_pos_bias = pos[..., radius:-radius]
        if not self.use_time_bucket_bias:
            return rel_pos_bias.expand(bsz, -1, -1)

        last_valid_idx = torch.clamp(seq_lens - 1, min=0)
        fallback_tail = timestamps.gather(1, last_valid_idx.view(-1, 1)).squeeze(1)
        if target_timestamps is None:
            tail_timestamps = fallback_tail
        else:
            tail_timestamps = target_timestamps.to(timestamps.dtype)
            tail_timestamps = torch.where(seq_lens > 0, tail_timestamps, fallback_tail)

        # 右侧补零时，目标时间应放在最后一个有效 query，而非固定窗口末尾。
        shifted_timestamps = F.pad(timestamps[:, 1:], (0, 1))
        shifted_timestamps.scatter_(1, last_valid_idx.view(-1, 1), tail_timestamps.view(-1, 1))
        delta = shifted_timestamps.unsqueeze(2) - timestamps.unsqueeze(1)
        bucketed = torch.clamp(
            (torch.log(torch.abs(delta).clamp(min=1)) / 0.301).long(),
            min=0,
            max=self.num_buckets,
        ).detach()
        rel_ts_bias = self.ts_w[bucketed]
        return rel_pos_bias + rel_ts_bias


class HSTUBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dqk: int,
        dv: int,
        linear_dropout: float,
        layer_norm_epsilon: float,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.dqk = dqk
        self.dv = dv
        self.linear_dropout = linear_dropout
        self.layer_norm_epsilon = layer_norm_epsilon
        self.uvqk = nn.Linear(
            hidden_size,
            num_heads * (2 * dv + 2 * dqk),
            bias=False,
        )
        self.out_proj = nn.Linear(num_heads * dv, hidden_size)

        nn.init.normal_(self.uvqk.weight, mean=0.0, std=0.02)
        nn.init.xavier_uniform_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        pair_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        rel_bias: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.size()
        normed = F.layer_norm(
            hidden_states,
            normalized_shape=(self.hidden_size,),
            eps=self.layer_norm_epsilon,
        )
        uvqk = F.silu(self.uvqk(normed))
        u, v, q, k = torch.split(
            uvqk,
            [
                self.num_heads * self.dv,
                self.num_heads * self.dv,
                self.num_heads * self.dqk,
                self.num_heads * self.dqk,
            ],
            dim=-1,
        )

        u = u.view(bsz, seq_len, self.num_heads * self.dv)
        v = v.view(bsz, seq_len, self.num_heads, self.dv)
        q = q.view(bsz, seq_len, self.num_heads, self.dqk)
        k = k.view(bsz, seq_len, self.num_heads, self.dqk)

        attn = torch.einsum("bnhd,bmhd->bhnm", q, k)
        attn = F.silu(attn + rel_bias.unsqueeze(1)) / seq_len
        attn = attn * pair_mask
        attn_output = torch.einsum("bhnm,bmhd->bnhd", attn, v).reshape(
            bsz,
            seq_len,
            self.num_heads * self.dv,
        )

        attn_output = F.layer_norm(
            attn_output,
            normalized_shape=(self.num_heads * self.dv,),
            eps=self.layer_norm_epsilon,
        )
        output_input = u * attn_output
        output = self.out_proj(
            F.dropout(
                output_input,
                p=self.linear_dropout,
                training=self.training,
            )
        )
        output = (output + hidden_states) * valid_mask
        return output


@dataclass
class HSTUOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    last_hidden_state: Optional[torch.FloatTensor] = None
    final_states: Optional[torch.FloatTensor] = None


class HSTU(AbstractModel):
    """
    面向 AllRec 的 HSTU 适配实现.

    这版优先对齐论文公开 sequential 设定:
    item id + timestamps, pointwise aggregated attention, sampled softmax.
    """

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        super(HSTU, self).__init__(config, dataset, tokenizer)
        self.logger = getLogger()
        self.config = config

        self.hidden_size = config["n_embd"]
        self.num_heads = config["n_head"]
        self.num_blocks = config["hstu_num_blocks"]
        self.dqk = config["hstu_dqk"]
        self.dv = config["hstu_dv"]
        self.temperature = config["temperature"]
        self.num_negatives = config["num_negatives"]
        self.item_l2_norm = bool(config["item_l2_norm"])
        self.sampling_strategy = self._normalize_sampling_strategy(
            str(config.get("sampling_strategy", "in_batch"))
        )

        self.item_embs = nn.Embedding(
            dataset.n_items,
            self.hidden_size,
            padding_idx=0,
        ).to(self.config["device"])
        self.position_embs = nn.Embedding(
            tokenizer.max_history_sequence_len,
            self.hidden_size,
        ).to(self.config["device"])
        truncated_normal(
            self.item_embs.weight,
            mean=0.0,
            std=config["initializer_range"],
        )
        truncated_normal(
            self.position_embs.weight,
            mean=0.0,
            std=math.sqrt(1.0 / self.hidden_size),
        )

        self.embd_dropout = nn.Dropout(config["embd_pdrop"], inplace=False)
        self.rel_bias = RelativeTimeAndPositionBias(
            max_seq_len=tokenizer.max_history_sequence_len,
            num_buckets=config["hstu_num_buckets"],
            use_time_bucket_bias=bool(config.get("use_time_bucket_bias", True)),
        )
        self.blocks = nn.ModuleList(
            [
                HSTUBlock(
                    hidden_size=self.hidden_size,
                    num_heads=self.num_heads,
                    dqk=self.dqk,
                    dv=self.dv,
                    linear_dropout=config["linear_pdrop"],
                    layer_norm_epsilon=config["layer_norm_epsilon"],
                )
                for _ in range(self.num_blocks)
            ]
        )

        causal = torch.tril(
            torch.ones(
                tokenizer.max_history_sequence_len,
                tokenizer.max_history_sequence_len,
                dtype=torch.bool,
            )
        )
        self.register_buffer("causal_mask", causal, persistent=False)

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = sum(
            p.numel() for p in self.item_embs.parameters() if p.requires_grad
        ) + sum(p.numel() for p in self.position_embs.parameters() if p.requires_grad)
        non_emb_params = total_params - emb_params

        max_width = len(str(total_params))
        return (
            f"#Embedding parameters:     {emb_params:>{max_width}}\n"
            f"#Non-embedding parameters: {non_emb_params:>{max_width}}\n"
            f"#Total trainable parameters:{total_params:>{max_width}}\n"
        )

    def log(self, message, level="info"):
        from allrec.utils import log

        return log(message, self.config["accelerator"], self.logger, level=level)

    def _normalize_item_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        if not self.item_l2_norm:
            return embeddings
        return F.normalize(embeddings, dim=-1, eps=1e-6)

    def _normalize_sampling_strategy(self, sampling_strategy: str) -> str:
        normalized = sampling_strategy.strip().lower().replace("-", "_")
        if normalized not in {"local", "in_batch"}:
            raise ValueError(
                "HSTU sampling_strategy must be one of {'local', 'in_batch', 'in-batch'}."
            )
        return normalized

    def _build_masks(
        self,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid_mask = attention_mask.unsqueeze(-1).float()
        key_mask = attention_mask.bool().unsqueeze(1).unsqueeze(2)
        query_mask = attention_mask.bool().unsqueeze(1).unsqueeze(3)
        pair_mask = (self.causal_mask.unsqueeze(0).unsqueeze(0) & key_mask & query_mask)
        return pair_mask.float(), valid_mask

    def _encode_sequence(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        seq_lens: torch.Tensor,
        timestamps: torch.Tensor,
        target_timestamps: Optional[torch.Tensor],
    ) -> torch.Tensor:
        input_embs = self.item_embs(input_ids)
        position_ids = torch.arange(
            input_ids.size(1),
            device=input_ids.device,
        )
        position_embs = self.position_embs(position_ids).unsqueeze(0)
        hidden_states = input_embs * math.sqrt(self.hidden_size) + position_embs
        hidden_states = self.embd_dropout(hidden_states)

        pair_mask, valid_mask = self._build_masks(attention_mask)
        rel_bias = self.rel_bias(
            timestamps=timestamps,
            seq_lens=seq_lens,
            target_timestamps=target_timestamps,
        )
        hidden_states = hidden_states * valid_mask
        for block in self.blocks:
            hidden_states = block(
                hidden_states=hidden_states,
                pair_mask=pair_mask,
                valid_mask=valid_mask,
                rel_bias=rel_bias,
            )

        hidden_states = F.normalize(hidden_states, dim=-1, eps=1e-6)
        hidden_states = hidden_states * valid_mask
        return hidden_states

    def _get_last_valid_state(
        self,
        hidden_states: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        gather_index = torch.clamp(seq_lens - 1, min=0).view(-1, 1, 1).expand(
            -1,
            1,
            hidden_states.size(-1),
        )
        return hidden_states.gather(dim=1, index=gather_index).squeeze(1)

    def _compute_sampled_softmax_loss(
        self,
        hidden_states: torch.Tensor,
        final_states: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        if labels.dim() == 1:
            label_mask = labels != self.tokenizer.ignored_label
            if not bool(label_mask.any().item()):
                raise ValueError("HSTU batch has no valid supervision positions.")
            query_embs = F.normalize(final_states[label_mask], dim=-1, eps=1e-6)
            positive_ids = labels[label_mask].long()
        elif labels.dim() == 2 and labels.size(1) == 1:
            flat_labels = labels[:, 0]
            label_mask = flat_labels != self.tokenizer.ignored_label
            if not bool(label_mask.any().item()):
                raise ValueError("HSTU batch has no valid supervision positions.")
            query_embs = F.normalize(final_states[label_mask], dim=-1, eps=1e-6)
            positive_ids = flat_labels[label_mask].long()
        else:
            label_mask = labels != self.tokenizer.ignored_label
            if not bool(label_mask.any().item()):
                raise ValueError("HSTU batch has no valid supervision positions.")
            query_embs = F.normalize(hidden_states[label_mask], dim=-1, eps=1e-6)
            positive_ids = labels[label_mask].long()

        positive_embs = self._normalize_item_embeddings(self.item_embs(positive_ids))
        if self.sampling_strategy == "local":
            sampled_ids = torch.randint(
                low=1,
                high=self.dataset.n_items,
                size=(positive_ids.size(0), self.num_negatives),
                device=positive_ids.device,
            )
            sampled_embs = self._normalize_item_embeddings(self.item_embs(sampled_ids))
        else:
            candidate_ids = positive_ids
            candidate_embs = positive_embs
            sampled_offsets = torch.randint(
                low=0,
                high=candidate_ids.size(0),
                size=(positive_ids.size(0), self.num_negatives),
                device=positive_ids.device,
            )
            sampled_ids = candidate_ids[sampled_offsets]
            sampled_embs = candidate_embs[sampled_offsets]

        positive_logits = (
            (query_embs * positive_embs).sum(dim=-1, keepdim=True) / self.temperature
        )
        negative_logits = (
            torch.einsum("bd,bnd->bn", query_embs, sampled_embs) / self.temperature
        )
        negative_logits = torch.where(
            sampled_ids == positive_ids.unsqueeze(1),
            torch.full_like(negative_logits, -5e4),
            negative_logits,
        )

        logits = torch.cat([positive_logits, negative_logits], dim=1)
        return -F.log_softmax(logits, dim=1)[:, 0].mean()

    def forward(self, batch: dict) -> HSTUOutput:
        hidden_states = self._encode_sequence(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            seq_lens=batch["seq_lens"],
            timestamps=batch["timestamps"],
            target_timestamps=batch.get("target_timestamps"),
        )
        final_states = self._get_last_valid_state(hidden_states, batch["seq_lens"])
        outputs = HSTUOutput(
            last_hidden_state=hidden_states,
            final_states=final_states,
        )

        if "labels" not in batch:
            return outputs

        outputs.loss = self._compute_sampled_softmax_loss(
            hidden_states=hidden_states,
            final_states=final_states,
            labels=batch["labels"],
        )
        return outputs

    def generate(
        self,
        batch: dict,
        n_return_sequences: int = 1,
        generate_heatmap: bool = False,
    ) -> torch.Tensor:
        del generate_heatmap
        hidden_states = self._encode_sequence(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            seq_lens=batch["seq_lens"],
            timestamps=batch["timestamps"],
            target_timestamps=batch.get("target_timestamps"),
        )
        states = self._get_last_valid_state(hidden_states, batch["seq_lens"])
        states = F.normalize(states, dim=-1, eps=1e-6)

        item_embs = self._normalize_item_embeddings(self.item_embs.weight[1:])
        logits = torch.matmul(states, item_embs.t())
        topk = min(int(n_return_sequences), item_embs.size(0))
        return logits.topk(topk, dim=-1).indices + 1
