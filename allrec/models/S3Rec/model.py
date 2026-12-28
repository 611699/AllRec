import copy
import math
import random
from dataclasses import dataclass
from logging import getLogger
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def swish(x):
    return x * torch.sigmoid(x)


ACT2FN = {"gelu": gelu, "relu": F.relu, "swish": swish}


class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class SelfAttention(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, attention_probs_dropout_prob, hidden_dropout_prob):
        super(SelfAttention, self).__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                f"The hidden size ({hidden_size}) is not a multiple of the number of attention heads ({num_attention_heads})"
            )
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = int(hidden_size / num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)

        self.attn_dropout = nn.Dropout(attention_probs_dropout_prob)
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = LayerNorm(hidden_size, eps=1e-12)
        self.out_dropout = nn.Dropout(hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, input_tensor, attention_mask):
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_scores = attention_scores + attention_mask

        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class Intermediate(nn.Module):
    def __init__(self, hidden_size, hidden_act, hidden_dropout_prob):
        super(Intermediate, self).__init__()
        self.dense_1 = nn.Linear(hidden_size, hidden_size * 4)
        self.intermediate_act_fn = ACT2FN[hidden_act] if isinstance(hidden_act, str) else hidden_act
        self.dense_2 = nn.Linear(hidden_size * 4, hidden_size)
        self.LayerNorm = LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(hidden_dropout_prob)

    def forward(self, input_tensor):
        hidden_states = self.dense_1(input_tensor)
        hidden_states = self.intermediate_act_fn(hidden_states)
        hidden_states = self.dense_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class Layer(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, attention_probs_dropout_prob, hidden_dropout_prob, hidden_act):
        super(Layer, self).__init__()
        self.attention = SelfAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            hidden_dropout_prob=hidden_dropout_prob,
        )
        self.intermediate = Intermediate(
            hidden_size=hidden_size,
            hidden_act=hidden_act,
            hidden_dropout_prob=hidden_dropout_prob,
        )

    def forward(self, hidden_states, attention_mask):
        attention_output = self.attention(hidden_states, attention_mask)
        return self.intermediate(attention_output)


class Encoder(nn.Module):
    def __init__(self, hidden_size, num_hidden_layers, num_attention_heads, attention_probs_dropout_prob, hidden_dropout_prob, hidden_act):
        super(Encoder, self).__init__()
        layer = Layer(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            hidden_dropout_prob=hidden_dropout_prob,
            hidden_act=hidden_act,
        )
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_hidden_layers)])

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True):
        all_encoder_layers = []
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers


@dataclass
class S3RecOutput:
    loss: Optional[torch.Tensor] = None
    last_hidden_state: Optional[torch.Tensor] = None
    final_states: Optional[torch.Tensor] = None


class S3Rec(AbstractModel):
    def __init__(self, config: dict, dataset: AbstractDataset, tokenizer: AbstractTokenizer):
        super(S3Rec, self).__init__(config, dataset, tokenizer)
        self.logger = getLogger()

        self.hidden_size = config["hidden_size"]
        self.mask_token_id = dataset.n_items
        self.item_size = dataset.n_items + 1
        self.real_item_upper_bound = dataset.n_items
        self.attribute_size = tokenizer.attribute_size
        self.user_id2item_set: dict[int, set[int]] = {}
        for user, item_seq in dataset.all_item_seqs.items():
            user_id = dataset.user2id[user]
            self.user_id2item_set[user_id] = {dataset.item2id[item] for item in item_seq[:-2]}

        self.item_embeddings = nn.Embedding(self.item_size, self.hidden_size, padding_idx=0)
        self.attribute_embeddings = nn.Embedding(self.attribute_size, self.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(tokenizer.max_history_sequence_len, self.hidden_size)
        self.item_encoder = Encoder(
            hidden_size=self.hidden_size,
            num_hidden_layers=config["num_hidden_layers"],
            num_attention_heads=config["num_attention_heads"],
            attention_probs_dropout_prob=config["attention_probs_dropout_prob"],
            hidden_dropout_prob=config["hidden_dropout_prob"],
            hidden_act=config["hidden_act"],
        )
        self.LayerNorm = LayerNorm(self.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])

        self.aap_norm = nn.Linear(self.hidden_size, self.hidden_size)
        self.mip_norm = nn.Linear(self.hidden_size, self.hidden_size)
        self.map_norm = nn.Linear(self.hidden_size, self.hidden_size)
        self.sp_norm = nn.Linear(self.hidden_size, self.hidden_size)
        self.criterion = nn.BCELoss(reduction="none")

        self.apply(self.init_weights)

    def associated_attribute_prediction(self, sequence_output, attribute_embedding):
        sequence_output = self.aap_norm(sequence_output)
        sequence_output = sequence_output.reshape(-1, self.hidden_size, 1)
        score = torch.matmul(attribute_embedding, sequence_output)
        return torch.sigmoid(score.squeeze(-1))

    def masked_item_prediction(self, sequence_output, target_item):
        sequence_output = self.mip_norm(sequence_output.reshape(-1, self.hidden_size))
        target_item = target_item.reshape(-1, self.hidden_size)
        score = torch.mul(sequence_output, target_item)
        return torch.sigmoid(torch.sum(score, -1))

    def masked_attribute_prediction(self, sequence_output, attribute_embedding):
        sequence_output = self.map_norm(sequence_output)
        sequence_output = sequence_output.reshape(-1, self.hidden_size, 1)
        score = torch.matmul(attribute_embedding, sequence_output)
        return torch.sigmoid(score.squeeze(-1))

    def segment_prediction(self, context, segment):
        context = self.sp_norm(context)
        score = torch.mul(context, segment)
        return torch.sigmoid(torch.sum(score, dim=-1))

    def add_position_embedding(self, sequence):
        seq_length = sequence.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)
        item_embeddings = self.item_embeddings(sequence)
        position_embeddings = self.position_embeddings(position_ids)
        sequence_emb = item_embeddings + position_embeddings
        sequence_emb = self.LayerNorm(sequence_emb)
        sequence_emb = self.dropout(sequence_emb)
        return sequence_emb

    def _build_bidirectional_mask(self, input_ids):
        sequence_mask = (input_ids == 0).float() * -1e8
        return sequence_mask.unsqueeze(1).unsqueeze(1)

    def _build_causal_mask(self, input_ids):
        attention_mask = (input_ids > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        max_len = attention_mask.size(-1)
        attn_shape = (1, max_len, max_len)
        subsequent_mask = torch.triu(torch.ones(attn_shape, device=input_ids.device), diagonal=1)
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1).long()
        extended_attention_mask = extended_attention_mask * subsequent_mask
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
        return (1.0 - extended_attention_mask) * -10000.0

    def encode_bidirectional(self, input_ids):
        sequence_emb = self.add_position_embedding(input_ids)
        sequence_mask = self._build_bidirectional_mask(input_ids)
        encoded_layers = self.item_encoder(
            sequence_emb,
            sequence_mask,
            output_all_encoded_layers=True,
        )
        return encoded_layers[-1]

    def finetune(self, input_ids):
        sequence_emb = self.add_position_embedding(input_ids)
        attention_mask = self._build_causal_mask(input_ids)
        encoded_layers = self.item_encoder(
            sequence_emb,
            attention_mask,
            output_all_encoded_layers=True,
        )
        return encoded_layers[-1]

    # 保持原预训练精度，避免 DDP 经 forward 进入 CUDA autocast 后 BCELoss 报错。
    @torch.autocast(device_type="cuda", enabled=False)
    def pretrain_step(self, batch: dict):
        attributes = batch["attributes"]
        masked_item_sequence = batch["masked_item_sequence"]
        pos_items = batch["pos_items"]
        neg_items = batch["neg_items"]
        masked_segment_sequence = batch["masked_segment_sequence"]
        pos_segment = batch["pos_segment"]
        neg_segment = batch["neg_segment"]

        sequence_output = self.encode_bidirectional(masked_item_sequence)
        attribute_embeddings = self.attribute_embeddings.weight

        aap_score = self.associated_attribute_prediction(sequence_output, attribute_embeddings)
        aap_loss = self.criterion(aap_score, attributes.reshape(-1, self.attribute_size).float())
        aap_mask = (masked_item_sequence != self.mask_token_id).float() * (masked_item_sequence != 0).float()
        aap_loss = torch.sum(aap_loss * aap_mask.reshape(-1).unsqueeze(-1))

        pos_item_embs = self.item_embeddings(pos_items)
        neg_item_embs = self.item_embeddings(neg_items)
        pos_score = self.masked_item_prediction(sequence_output, pos_item_embs)
        neg_score = self.masked_item_prediction(sequence_output, neg_item_embs)
        mip_distance = torch.sigmoid(pos_score - neg_score)
        mip_loss = self.criterion(mip_distance, torch.ones_like(mip_distance, dtype=torch.float32))
        mip_mask = (masked_item_sequence == self.mask_token_id).float()
        mip_loss = torch.sum(mip_loss * mip_mask.reshape(-1))

        map_score = self.masked_attribute_prediction(sequence_output, attribute_embeddings)
        map_loss = self.criterion(map_score, attributes.reshape(-1, self.attribute_size).float())
        map_mask = (masked_item_sequence == self.mask_token_id).float()
        map_loss = torch.sum(map_loss * map_mask.reshape(-1).unsqueeze(-1))

        segment_context = self.encode_bidirectional(masked_segment_sequence)[:, -1, :]
        pos_segment_emb = self.encode_bidirectional(pos_segment)[:, -1, :]
        neg_segment_emb = self.encode_bidirectional(neg_segment)[:, -1, :]

        pos_segment_score = self.segment_prediction(segment_context, pos_segment_emb)
        neg_segment_score = self.segment_prediction(segment_context, neg_segment_emb)
        sp_distance = torch.sigmoid(pos_segment_score - neg_segment_score)
        sp_loss = torch.sum(
            self.criterion(sp_distance, torch.ones_like(sp_distance, dtype=torch.float32))
        )

        return aap_loss, mip_loss, map_loss, sp_loss

    def _sample_negative_item(self, blacklist: set[int]) -> int:
        candidates = range(1, self.real_item_upper_bound)
        if len(blacklist) >= len(candidates) and blacklist.issuperset(candidates):
            raise ValueError("S3Rec 微调负采样失败：没有可用的真实物品。")
        item_id = random.randrange(1, self.real_item_upper_bound)
        while item_id in blacklist:
            item_id = random.randrange(1, self.real_item_upper_bound)
        return item_id

    def _sample_negative_items(self, batch: dict, label_mask: torch.Tensor) -> torch.Tensor:
        neg_ids: list[int] = []
        labels = batch["labels"].detach().cpu()
        label_mask_cpu = label_mask.detach().cpu()
        user_ids = batch.get("user_id")
        if user_ids is not None:
            user_ids = user_ids.detach().cpu().tolist()
        input_ids = batch["input_ids"].detach().cpu()

        for row_idx in range(input_ids.size(0)):
            if user_ids is not None:
                blacklist = set(self.user_id2item_set.get(int(user_ids[row_idx]), set()))
            else:
                blacklist = set(input_ids[row_idx][input_ids[row_idx] > 0].tolist())
            valid_positions = torch.nonzero(label_mask_cpu[row_idx], as_tuple=False).reshape(-1).tolist()
            for pos_idx in valid_positions:
                blacklist.add(int(labels[row_idx, pos_idx]))
                neg_ids.append(self._sample_negative_item(blacklist))

        return torch.tensor(neg_ids, dtype=torch.long, device=batch["input_ids"].device)

    def forward(self, batch: dict, return_loss=True, *, pretrain=False):
        if pretrain:
            return self.pretrain_step(batch)
        sequence_output = self.finetune(batch["input_ids"])
        outputs = S3RecOutput(
            last_hidden_state=sequence_output,
            final_states=sequence_output,
        )

        if return_loss and "labels" in batch:
            label_mask = batch["labels"] != self.tokenizer.ignored_label
            selected_states = sequence_output[label_mask]
            pos_ids = batch["labels"][label_mask]
            neg_ids = self._sample_negative_items(batch, label_mask)

            pos_emb = self.item_embeddings(pos_ids)
            neg_emb = self.item_embeddings(neg_ids)
            pos_logits = torch.sum(pos_emb * selected_states, dim=-1)
            neg_logits = torch.sum(neg_emb * selected_states, dim=-1)
            loss = (
                -torch.log(torch.sigmoid(pos_logits) + 1e-24)
                - torch.log(1 - torch.sigmoid(neg_logits) + 1e-24)
            ).mean()
            outputs.loss = loss

        return outputs

    def generate(self, batch, n_return_sequences=1):
        outputs = self.forward(batch, return_loss=False)
        final_states = outputs.final_states
        states = final_states.gather(
            dim=1,
            index=(batch["seq_lens"] - 1).view(-1, 1, 1).expand(-1, 1, self.hidden_size),
        ).squeeze(1)

        item_embs = self.item_embeddings.weight[1 : self.real_item_upper_bound]
        item_logits = torch.matmul(states, item_embs.transpose(0, 1))
        preds = item_logits.topk(n_return_sequences, dim=-1).indices + 1
        return preds

    def init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.config["initializer_range"])
        elif isinstance(module, LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()
