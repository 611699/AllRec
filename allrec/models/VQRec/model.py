from dataclasses import dataclass
from logging import getLogger
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from .transformer import TransformerEncoder
from allrec.tokenizer import AbstractTokenizer


@dataclass
class VQRecOutput:
    loss: Optional[torch.Tensor] = None


class VQRec(AbstractModel):
    """
    单数据集版 VQRec:
    text -> PQ code -> code embedding mean pooling -> SASRec-style encoder
    """

    def __init__(self, config: dict, dataset: AbstractDataset, tokenizer: AbstractTokenizer):
        super().__init__(config, dataset, tokenizer)
        self.logger = getLogger()

        self.n_codebook = config["n_codebook"]
        self.codebook_size = config["codebook_size"]
        self.n_layers = config["n_layers"]
        self.n_heads = config["n_heads"]
        self.hidden_size = config["hidden_size"]
        self.inner_size = config["inner_size"]
        self.hidden_dropout_prob = config["hidden_dropout_prob"]
        self.attn_dropout_prob = config["attn_dropout_prob"]
        self.hidden_act = config["hidden_act"]
        self.layer_norm_eps = config["layer_norm_eps"]
        self.initializer_range = config["initializer_range"]
        self.temperature = config["temperature"]

        self.pq_code_embedding = nn.Embedding(
            self.n_codebook * self.codebook_size + 1,
            self.hidden_size,
            padding_idx=0,
        )
        self.position_embedding = nn.Embedding(tokenizer.max_history_sequence_len, self.hidden_size)
        self.trm_encoder = TransformerEncoder(
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            hidden_size=self.hidden_size,
            inner_size=self.inner_size,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attn_dropout_prob=self.attn_dropout_prob,
            hidden_act=self.hidden_act,
            layer_norm_eps=self.layer_norm_eps,
        )
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=tokenizer.ignored_label)

        self.register_buffer("item_pq_codes", tokenizer.item_pq_codes.clone().long())

        self.apply(self._init_weights)
        self.pq_code_embedding.weight.data[0].zero_()

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = sum(
            p.numel() for p in self.pq_code_embedding.parameters() if p.requires_grad
        ) + sum(
            p.numel() for p in self.position_embedding.parameters() if p.requires_grad
        )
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

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def get_attention_mask(self, item_seq: torch.Tensor) -> torch.Tensor:
        attention_mask = (item_seq > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)

        max_len = attention_mask.size(-1)
        subsequent_mask = torch.triu(torch.ones((1, max_len, max_len)), diagonal=1)
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1).long().to(item_seq.device)

        extended_attention_mask = extended_attention_mask * subsequent_mask
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        return extended_attention_mask

    def calculate_item_emb(self) -> torch.Tensor:
        pq_code_emb = self.pq_code_embedding(self.item_pq_codes).mean(dim=-2)
        return pq_code_emb

    def forward_seq(self, item_seq: torch.Tensor) -> torch.Tensor:
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)

        pq_code_seq = self.item_pq_codes[item_seq]
        pq_code_emb = self.pq_code_embedding(pq_code_seq).mean(dim=-2)

        input_emb = pq_code_emb + position_embedding
        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)

        extended_attention_mask = self.get_attention_mask(item_seq)
        trm_output = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)
        return trm_output[-1]

    def _gather_last_hidden(
        self,
        sequence_output: torch.Tensor,
        item_seq_len: torch.Tensor,
    ) -> torch.Tensor:
        gather_index = (item_seq_len - 1).view(-1, 1, 1).expand(-1, 1, sequence_output.size(-1))
        return sequence_output.gather(dim=1, index=gather_index).squeeze(1)

    def _select_supervised_states(
        self,
        sequence_output: torch.Tensor,
        batch: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        labels = batch["labels"]

        if labels.ndim == 1:
            states = self._gather_last_hidden(sequence_output, batch["seq_lens"])
            return states, labels.to(dtype=torch.long)
        if labels.ndim == 2 and labels.size(1) == 1:
            states = self._gather_last_hidden(sequence_output, batch["seq_lens"])
            return states, labels[:, 0].to(dtype=torch.long)
        if labels.ndim == 2:
            label_mask = labels != self.tokenizer.ignored_label
            selected_states = sequence_output[label_mask]
            selected_labels = labels[label_mask].to(dtype=torch.long)
            if selected_labels.numel() == 0:
                raise ValueError("No valid supervision labels found in the batch.")
            return selected_states, selected_labels

        raise ValueError(f"Unexpected labels shape: {tuple(labels.shape)}")

    def forward(self, batch: dict, return_loss: bool = True) -> VQRecOutput:
        item_seq = batch["input_ids"]
        sequence_output = self.forward_seq(item_seq)

        outputs = VQRecOutput(loss=None)
        if not return_loss:
            return outputs

        supervised_states, pos_items = self._select_supervised_states(sequence_output, batch)
        batch_item_emb = self.calculate_item_emb()[pos_items]

        if self.temperature > 0:
            supervised_states = F.normalize(supervised_states, dim=-1)
            batch_item_emb = F.normalize(batch_item_emb, dim=-1)

        logits = torch.matmul(supervised_states, batch_item_emb.transpose(0, 1))
        if self.temperature > 0:
            logits = logits / self.temperature

        pos_indices = torch.arange(pos_items.size(0), device=pos_items.device)
        loss = self.loss_fct(logits, pos_indices)
        outputs.loss = loss
        return outputs

    def generate(self, batch: dict, n_return_sequences: int = 10, **kwargs) -> torch.Tensor:
        del kwargs
        item_seq = batch["input_ids"]
        item_seq_len = batch["seq_lens"]
        sequence_output = self.forward_seq(item_seq)
        seq_output = self._gather_last_hidden(sequence_output, item_seq_len)
        item_embs = self.calculate_item_emb()[1:]

        if self.temperature > 0:
            seq_output = F.normalize(seq_output, dim=-1)
            item_embs = F.normalize(item_embs, dim=-1)

        scores = torch.matmul(seq_output, item_embs.transpose(0, 1))
        return scores.topk(n_return_sequences, dim=-1).indices + 1
