from dataclasses import dataclass
from logging import getLogger
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


@dataclass
class BERT4RecOutput:
    loss: Optional[torch.Tensor] = None
    last_hidden_state: Optional[torch.Tensor] = None
    final_states: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None


class BERT4Rec(AbstractModel):
    """
    BERT4Rec:
    - 双向 Transformer encoder
    - masked item prediction
    - 共享输入 item embedding 作为输出 softmax 权重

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
        self.loss_type = config.get("loss_type", "masked_lm_ce")
        self.temperature = float(config.get("temperature", 0.03))

        self._supported_loss_types = {
            "masked_lm_ce",
            "allitem_infonce",
            "inbatch_infonce",
            "sampled_bce",
        }
        if self.loss_type not in self._supported_loss_types:
            raise ValueError(
                f"Unsupported BERT4Rec loss_type: {self.loss_type}. "
                f"Supported: {sorted(self._supported_loss_types)}"
            )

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

        self.prediction_dense = nn.Linear(self.n_embd, self.n_embd)
        self.prediction_act = self._get_activation(config["hidden_act"])
        self.prediction_layer_norm = nn.LayerNorm(self.n_embd, eps=self.layer_norm_epsilon)
        self.output_bias = nn.Parameter(torch.zeros(dataset.n_items - 1))

        self.register_buffer(
            "position_ids",
            torch.arange(tokenizer.max_history_sequence_len, dtype=torch.long).unsqueeze(0),
            persistent=False,
        )

        self._reset_parameters()
        self.log("BERT4Rec init")

    def _get_activation(self, name: str) -> nn.Module:
        if name == "gelu":
            return nn.GELU()
        if name == "relu":
            return nn.ReLU()
        raise ValueError(f"Unsupported hidden_act for BERT4Rec: {name}")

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

    def _prediction_features(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.prediction_dense(hidden_states)
        hidden_states = self.prediction_act(hidden_states)
        hidden_states = self.prediction_layer_norm(hidden_states)
        return hidden_states

    def _project_to_item_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self._prediction_features(hidden_states)
        return self._project_prediction_features_to_item_logits(hidden_states)

    def _project_prediction_features_to_item_logits(self, prediction_features: torch.Tensor) -> torch.Tensor:
        item_embs = self.token_embeddings.weight[1:self.dataset.n_items]
        logits = torch.matmul(prediction_features, item_embs.T)
        logits = logits + self.output_bias
        return logits

    def _compute_masked_lm_ce_loss(
        self,
        prediction_features: torch.Tensor,
        target_item_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self._project_prediction_features_to_item_logits(prediction_features)
        loss = F.cross_entropy(logits, target_item_ids - 1)
        return loss, logits

    def _compute_allitem_infonce_loss(
        self,
        prediction_features: torch.Tensor,
        target_item_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self._score_all_items_infonce(prediction_features)
        loss = F.cross_entropy(logits, target_item_ids - 1)
        return loss, logits

    def _compute_inbatch_infonce_loss(
        self,
        prediction_features: torch.Tensor,
        target_item_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = F.normalize(prediction_features, dim=-1)
        candidate_embs = self.token_embeddings(target_item_ids)
        candidate_embs = F.normalize(candidate_embs, dim=-1)
        logits = torch.matmul(query, candidate_embs.T) / self.temperature
        targets = torch.arange(target_item_ids.shape[0], device=target_item_ids.device)
        loss = F.cross_entropy(logits, targets)
        return loss, logits

    def _sample_uniform_negative_item_ids(self, target_item_ids: torch.Tensor) -> torch.Tensor:
        num_real_items = self.dataset.n_items - 1
        if num_real_items <= 1:
            raise ValueError("sampled_bce requires at least 2 real items.")

        target_offsets = target_item_ids - 1
        neg_offsets = torch.randint(
            low=0,
            high=num_real_items - 1,
            size=target_item_ids.shape,
            device=target_item_ids.device,
        )
        neg_offsets = neg_offsets + (neg_offsets >= target_offsets).long()
        return neg_offsets + 1

    def _compute_sampled_bce_loss(
        self,
        prediction_features: torch.Tensor,
        target_item_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos_item_embs = self.token_embeddings(target_item_ids)
        neg_item_ids = self._sample_uniform_negative_item_ids(target_item_ids)
        neg_item_embs = self.token_embeddings(neg_item_ids)

        pos_logits = (prediction_features * pos_item_embs).sum(dim=-1)
        neg_logits = (prediction_features * neg_item_embs).sum(dim=-1)

        pos_loss = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
        neg_loss = F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
        loss = pos_loss + neg_loss
        logits = torch.stack([pos_logits, neg_logits], dim=-1)
        return loss, logits

    def _compute_loss(
        self,
        prediction_features: torch.Tensor,
        target_item_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.loss_type == "masked_lm_ce":
            return self._compute_masked_lm_ce_loss(prediction_features, target_item_ids)
        if self.loss_type == "allitem_infonce":
            return self._compute_allitem_infonce_loss(prediction_features, target_item_ids)
        if self.loss_type == "inbatch_infonce":
            return self._compute_inbatch_infonce_loss(prediction_features, target_item_ids)
        if self.loss_type == "sampled_bce":
            return self._compute_sampled_bce_loss(prediction_features, target_item_ids)
        raise RuntimeError(f"Unexpected BERT4Rec loss_type: {self.loss_type}")

    def _score_all_items_infonce(self, prediction_features: torch.Tensor) -> torch.Tensor:
        query = F.normalize(prediction_features, dim=-1)
        item_embs = self.token_embeddings.weight[1:self.dataset.n_items]
        item_embs = F.normalize(item_embs, dim=-1)
        return torch.matmul(query, item_embs.T) / self.temperature

    def _score_all_items_sampled_bce(self, prediction_features: torch.Tensor) -> torch.Tensor:
        item_embs = self.token_embeddings.weight[1:self.dataset.n_items]
        return torch.matmul(prediction_features, item_embs.T)

    def _score_all_items_for_generate(self, prediction_features: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "masked_lm_ce":
            return self._project_prediction_features_to_item_logits(prediction_features)
        if self.loss_type in {"allitem_infonce", "inbatch_infonce"}:
            return self._score_all_items_infonce(prediction_features)
        if self.loss_type == "sampled_bce":
            return self._score_all_items_sampled_bce(prediction_features)
        raise RuntimeError(f"Unexpected BERT4Rec loss_type: {self.loss_type}")

    def forward(self, batch: dict, return_loss: bool = True) -> BERT4RecOutput:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        hidden_states = self._encode(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        outputs = BERT4RecOutput(
            last_hidden_state=hidden_states,
            final_states=hidden_states,
        )

        if not return_loss:
            return outputs

        labels = batch["labels"]
        label_mask = labels.ne(self.tokenizer.ignored_label)
        if not torch.any(label_mask):
            outputs.loss = hidden_states.sum() * 0.0
            return outputs

        selected_hidden_states = hidden_states[label_mask]
        prediction_features = self._prediction_features(selected_hidden_states)
        target_item_ids = labels[label_mask]
        loss, logits = self._compute_loss(prediction_features, target_item_ids)
        outputs.loss = loss
        outputs.logits = logits
        return outputs

    def generate(self, batch: dict, n_return_sequences: int = 1):
        outputs = self.forward(batch, return_loss=False)
        hidden_states = outputs.final_states

        batch_indices = torch.arange(
            hidden_states.shape[0],
            device=hidden_states.device,
        )
        last_positions = batch["seq_lens"] - 1
        masked_states = hidden_states[batch_indices, last_positions]
        prediction_features = self._prediction_features(masked_states)
        logits = self._score_all_items_for_generate(prediction_features)
        preds = logits.topk(n_return_sequences, dim=-1).indices + 1
        return preds
