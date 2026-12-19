import copy
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


@dataclass
class SEATEROutput:
    loss: torch.Tensor
    decode_loss: torch.Tensor
    ranking_loss: torch.Tensor
    info_nce_loss: torch.Tensor


class PositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, dim: int):
        super().__init__()
        self.pe = nn.Embedding(max_len, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = x.size(0), x.size(1)
        pos_emb = self.pe.weight[:seq_len, :].unsqueeze(0).repeat(batch_size, 1, 1)
        return x + pos_emb


class SEATERItemEmbedding(nn.Module):
    def __init__(self, item_num: int, tree_node_num: int, dim: int, branch_num: int):
        super().__init__()
        self.item_num = item_num
        self.tree_node_num = tree_node_num
        self.non_leaf_node_num = tree_node_num - item_num
        self.size = dim
        self.emb_look_up = nn.Embedding(num_embeddings=tree_node_num, embedding_dim=dim)
        self.start_token = item_num
        self.end_token = item_num + 1
        self.pad_token = item_num + 2
        self.vocab_size = branch_num

    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.emb_look_up(item_ids)


class Encoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, nhead: int, inner_dim: int, dropout: float):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            batch_first=True,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=inner_dim,
            dropout=dropout,
            activation="gelu",
        )
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=mask)
        return x


class CausalTransformerDecoderLayer(nn.TransformerDecoderLayer):
    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation=F.relu,
        layer_norm_eps=0.00001,
        batch_first=False,
        norm_first=False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            layer_norm_eps=layer_norm_eps,
            batch_first=batch_first,
            norm_first=norm_first,
            bias=True,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        tgt: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.training:
            return super().forward(
                tgt,
                memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )

        tgt_last_tok = tgt[:, -1:, :]
        tmp_tgt = self.self_attn(
            tgt_last_tok,
            tgt,
            tgt,
            attn_mask=None,
            key_padding_mask=tgt_key_padding_mask,
        )[0]
        tgt_last_tok = self.norm1(tgt_last_tok + self.dropout1(tmp_tgt))
        tgt_last_tok = self.norm2(
            tgt_last_tok
            + self._mha_block(tgt_last_tok, memory, memory_mask, memory_key_padding_mask)
        )
        tgt_last_tok = self.norm3(tgt_last_tok + self._ff_block(tgt_last_tok))
        return tgt_last_tok


class CausalTransformerDecoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, nhead: int, inner_dim: int, dropout: float):
        super().__init__()
        layer = CausalTransformerDecoderLayer(
            batch_first=True,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=inner_dim,
            dropout=dropout,
            activation="gelu",
        )
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])

    def forward(
        self,
        tgt: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        cache: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        output = tgt
        if self.training:
            if cache is not None:
                raise ValueError("cache parameter should be None in training mode")
            for mod in self.layers:
                output = mod(
                    output,
                    memory,
                    tgt_mask=tgt_mask,
                    memory_key_padding_mask=memory_key_padding_mask,
                )
            return output

        new_token_cache = []
        for i, mod in enumerate(self.layers):
            output = mod(output, memory, memory_key_padding_mask=memory_key_padding_mask)
            new_token_cache.append(output)
            if cache is not None:
                output = torch.cat([cache[i], output], dim=1)

        if cache is not None:
            new_cache = torch.cat([cache, torch.stack(new_token_cache, dim=0)], dim=2)
        else:
            new_cache = torch.stack(new_token_cache, dim=0)
        return output, new_cache


def subsequent_mask(size: int) -> torch.Tensor:
    attn_shape = (size, size)
    mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(torch.uint8)
    return mask != 0


class SEATER(AbstractModel):
    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        super().__init__(config, dataset, tokenizer)
        self.config = config
        self.dataset = dataset
        self.tokenizer = tokenizer

        self.tgt_embed = SEATERItemEmbedding(
            item_num=tokenizer.item_num,
            tree_node_num=tokenizer.tree_nodes_num,
            dim=int(config["embedding_dim"]),
            branch_num=int(config["tree_branch_num"]),
        )
        self.src_embed = self.tgt_embed
        self.src_pos_embed = PositionalEmbedding(
            int(config["max_item_seq_len"]), int(config["d_model"])
        )
        self.tgt_pos_embed = PositionalEmbedding(tokenizer.max_tree_len, int(config["d_model"]))

        self.encoder = Encoder(
            n_layers=int(config["encoder_num_layers"]),
            d_model=int(config["d_model"]),
            nhead=int(config["encoder_num_heads"]),
            inner_dim=int(config["encoder_inner_dim"]),
            dropout=float(config["encoder_dropout"]),
        )
        self.decoder = CausalTransformerDecoder(
            n_layers=int(config["decoder_num_layers"]),
            d_model=int(config["d_model"]),
            nhead=int(config["decoder_num_heads"]),
            inner_dim=int(config["decoder_inner_dim"]),
            dropout=float(config["decoder_dropout"]),
        )

        self.max_len = tokenizer.max_tree_len
        self.decode_loss = nn.CrossEntropyLoss(ignore_index=self.tgt_embed.end_token)
        self.rk_num_neg = int(getattr(tokenizer, "rk_num_neg", config["rk_num_neg"]))
        self.rk_margin = float(config["rk_margin"])

        self.decode_linear = nn.Linear(int(config["d_model"]), int(config["d_model"]))
        self.encode_linear = nn.Linear(int(config["d_model"]), int(config["d_model"]))
        self.sim_W = nn.Parameter(torch.randn(int(config["d_model"]), int(config["d_model"])))
        nn.init.xavier_normal_(self.sim_W)
        if config["rk_act"] == "sigmoid":
            self.sim_act = nn.Sigmoid()
        elif config["rk_act"] == "tanh":
            self.sim_act = nn.Tanh()
        else:
            raise ValueError(f"Unsupported rk_act: {config['rk_act']}")

        self.register_buffer(
            "constrained_prefix_tree",
            torch.tensor(tokenizer.prefix_allowed_token, dtype=torch.long),
        )
        parent_node_map = torch.zeros((self.tgt_embed.tree_node_num, 1), dtype=torch.long)
        branch_num = self.tgt_embed.vocab_size
        for idx, line in enumerate(tokenizer.prefix_allowed_token):
            for i in range(branch_num):
                parent_node_map[int(line[i])] = idx
        self.register_buffer("parent_node_map", parent_node_map)
        self.temp = float(config["sm_temp"])

    @property
    def n_parameters(self) -> str:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return f"[SEATER] Total trainable parameters: {total:,}"

    def encode(self, src: torch.Tensor, src_pad_mask: torch.Tensor) -> torch.Tensor:
        src = self.src_pos_embed(self.src_embed(src))
        return self.encoder(src, src_pad_mask)

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        src_pad_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
        cache: Optional[torch.Tensor] = None,
    ):
        tgt = self.tgt_pos_embed(self.tgt_embed(tgt))
        return self.decoder(
            tgt,
            memory,
            memory_key_padding_mask=src_pad_mask,
            tgt_mask=tgt_mask,
            cache=cache,
        )

    def add_n_pair_margin_loss(self, pos_scores, neg_scores, pos_tgt, neg_tgt):
        all_scores = torch.cat([neg_scores, pos_scores[:, None]], dim=1)
        all_tgt = torch.cat([neg_tgt, pos_tgt[:, None]], dim=1)
        all_num_same_prefix = torch.sum(all_tgt == pos_tgt[:, None], dim=2)

        total_loss = pos_scores.sum() * 0.0
        n = all_scores.size(1)
        for i in range(1, n):
            neg = all_scores[:, :-i]
            pos = all_scores[:, i:]
            same_mask = ((all_num_same_prefix[:, i:] - all_num_same_prefix[:, :-i]) > 0).bool()
            ones = torch.ones_like(pos)
            loss = F.margin_ranking_loss(
                pos, neg, ones, margin=self.rk_margin * i, reduction="none"
            )
            if same_mask.sum() > 0:
                total_loss = total_loss + (loss * same_mask).sum() / same_mask.sum()
        return total_loss

    def affine_transformation(self, hid_stat, mask, is_decode_hid=True):
        new_hid = self.decode_linear(hid_stat) if is_decode_hid else self.encode_linear(hid_stat)
        denom = torch.sum(mask, dim=1, keepdim=True).clamp_min(1)
        return torch.sum(new_hid * mask[..., None], dim=1) / denom

    def cal_similarity(self, x, y):
        return self.sim_act(torch.sum((x @ self.sim_W) * y, dim=-1))

    def add_node_contrast_loss(self, node_ids):
        unique_node_ids = torch.unique(input=node_ids)
        unique_mask = (
            (unique_node_ids == self.tgt_embed.pad_token)
            | (unique_node_ids == self.tgt_embed.end_token)
            | (unique_node_ids == self.tgt_embed.start_token)
        )

        parent_node_ids = F.embedding(unique_node_ids, self.parent_node_map).squeeze(dim=1)
        child_of_child_node_ids = F.embedding(unique_node_ids, self.constrained_prefix_tree)
        aug_node_ids = unique_node_ids.view(1, -1).repeat(unique_node_ids.size(0), 1)
        child_mask = child_of_child_node_ids.unsqueeze(2) == aug_node_ids.unsqueeze(1)
        child_mask = torch.any(child_mask, dim=1)
        unique_mask = unique_mask | child_mask

        child_node_emb = F.normalize(self.tgt_embed(unique_node_ids), p=2, dim=-1)
        parent_node_emb = F.normalize(self.tgt_embed(parent_node_ids), p=2, dim=-1)

        pos_logits = torch.sum(child_node_emb * parent_node_emb, dim=-1)
        all_logits = torch.matmul(child_node_emb, child_node_emb.T)
        all_logit_mask = torch.eye(n=all_logits.size(1), device=all_logits.device).bool()

        pos_scores = torch.exp(pos_logits / self.temp)
        all_scores = (~all_logit_mask) * torch.exp(all_logits / self.temp)
        denom = all_scores.sum(dim=-1).clamp_min(1e-12)
        softmax_value = pos_scores / denom
        valid = ~unique_mask
        if valid.sum() == 0:
            return pos_scores.sum() * 0.0
        return -torch.sum(valid * torch.log(softmax_value.clamp_min(1e-12))) / valid.sum()

    def _get_next_level_tokens_for_training(self, tgt: torch.Tensor, tgt_y: torch.Tensor):
        candidate_idx = F.embedding(tgt, self.constrained_prefix_tree)
        candidate_emb = self.tgt_embed(candidate_idx)
        candidate_mask = candidate_idx == self.tgt_embed.pad_token
        y_labels = candidate_idx == tgt_y.unsqueeze(-1)
        y_labels = torch.argmax(y_labels.float(), dim=-1)
        y_labels[tgt_y == self.tgt_embed.end_token] = self.tgt_embed.end_token
        return candidate_emb, candidate_mask, y_labels

    def forward(self, batch: dict, return_loss=True) -> SEATEROutput:
        del return_loss
        src = batch["input_ids"]
        tgt = batch["target_tree_ids"]
        neg_tgt = batch["negative_tree_ids"]
        src_pad_mask = ~batch["attention_mask"].bool()

        info_nce_loss = self.add_node_contrast_loss(tgt)

        tgt, tgt_y = tgt[:, :-1], tgt[:, 1:]
        tgt_mask = subsequent_mask(tgt.size(1)).to(tgt.device)
        encode_hidden = self.encode(src, src_pad_mask)
        decode_hidden = self.decode(tgt, encode_hidden, src_pad_mask, tgt_mask)

        candidate_emb, candidate_mask, y_labels = self._get_next_level_tokens_for_training(tgt, tgt_y)
        logits = torch.einsum("btd,btvd->btv", decode_hidden, candidate_emb)
        logits = logits.masked_fill(candidate_mask, float("-inf"))
        decode_loss = self.decode_loss(logits.reshape(-1, logits.size(-1)), y_labels.reshape(-1))

        if self.rk_num_neg == 0:
            ranking_loss = decode_loss.sum() * 0.0
            loss = decode_loss + float(self.config["sm_weight"]) * info_nce_loss
            return SEATEROutput(loss, decode_loss, ranking_loss, info_nce_loss)

        neg_tgt, neg_tgt_y = neg_tgt[:, :, :-1], neg_tgt[:, :, 1:]
        src_len, hid_dim = encode_hidden.size(1), encode_hidden.size(-1)
        encode_hidden_expand = (
            encode_hidden[:, None]
            .expand(-1, self.rk_num_neg, -1, -1)
            .reshape(-1, src_len, hid_dim)
        )
        src_pad_mask_expand = (
            src_pad_mask[:, None].expand(-1, self.rk_num_neg, -1).reshape(-1, src_len)
        )

        tgt_len = neg_tgt.size(2)
        neg_tgt_mask = neg_tgt != self.tgt_embed.end_token
        neg_tgt = neg_tgt.reshape(-1, tgt_len)
        neg_tgt_y = neg_tgt_y.reshape(-1, tgt_len)
        del neg_tgt_y
        neg_tgt_mask = neg_tgt_mask.reshape(-1, tgt_len)

        neg_decode_hidden = self.decode(neg_tgt, encode_hidden_expand, src_pad_mask_expand, tgt_mask)
        neg_decode_hidden_pooling = self.affine_transformation(neg_decode_hidden, neg_tgt_mask)
        pos_decode_hidden_pooling = self.affine_transformation(
            decode_hidden, tgt != self.tgt_embed.end_token
        )
        encode_hidden_pooling = self.affine_transformation(
            encode_hidden, ~src_pad_mask, is_decode_hid=False
        )

        pos_prob = self.cal_similarity(encode_hidden_pooling, pos_decode_hidden_pooling)
        neg_prob = self.cal_similarity(
            encode_hidden_pooling[:, None].expand(-1, self.rk_num_neg, -1).reshape(-1, hid_dim),
            neg_decode_hidden_pooling,
        ).reshape(-1, self.rk_num_neg)

        ranking_loss = self.add_n_pair_margin_loss(
            pos_scores=pos_prob,
            neg_scores=neg_prob,
            pos_tgt=tgt,
            neg_tgt=neg_tgt.reshape(-1, self.rk_num_neg, tgt_len),
        )
        loss = (
            decode_loss
            + float(self.config["rk_weight"]) * ranking_loss
            + float(self.config["sm_weight"]) * info_nce_loss
        )
        return SEATEROutput(loss, decode_loss, ranking_loss, info_nce_loss)

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        was_training = self.training
        if was_training:
            self.eval()
        try:
            src = batch["input_ids"]
            src_pad_mask = ~batch["attention_mask"].bool()
            candidate, _scores = self.generate_topk(src, src_pad_mask, int(n_return_sequences))
            pred_items_id = torch.sum(candidate != self.tgt_embed.end_token, dim=-1, keepdim=True)
            pred_items_id = torch.gather(candidate, dim=-1, index=pred_items_id - 1).squeeze(-1)
            pred_items_id = pred_items_id.clamp(min=0, max=self.dataset.n_items - 1)
            return pred_items_id
        finally:
            if was_training:
                self.train()

    def generate_topk(self, src: torch.Tensor, src_pad_mask: torch.Tensor, topk: int):
        memory = self.encode(src, src_pad_mask)
        candidate_results, scores = self.generate_start_token(
            beam_size=topk, batch_size=src.size(0), device=src.device
        )
        memory = memory.unsqueeze(1).repeat(1, topk, 1, 1).reshape(
            -1, memory.size(1), memory.size(-1)
        )
        src_pad_mask = src_pad_mask.unsqueeze(1).repeat(1, topk, 1).reshape(-1, memory.size(1))

        cache = None
        for level in range(1, self.max_len):
            tgt = candidate_results[:, :, :level].reshape(-1, level)
            decoder_hidden, cache = self.decode(
                tgt,
                memory,
                src_pad_mask,
                subsequent_mask(tgt.size(1)).to(src.device),
                cache=cache,
            )
            candidate_results, scores, cache = self.generate_per_level(
                decoder_hidden[:, -1], candidate_results, scores, level, topk, cache
            )
        return candidate_results, scores

    def generate_start_token(self, beam_size: int, batch_size: int, device: torch.device):
        candidate_results = torch.ones(
            (batch_size, beam_size, self.max_len), dtype=torch.long, device=device
        ) * (-100)
        candidate_results[:, :, 0] = self.tgt_embed.start_token
        beam_scores = torch.zeros((batch_size, beam_size), device=device)
        return candidate_results, beam_scores

    def generate_per_level(
        self,
        decoder_hidden: torch.Tensor,
        candidate_results: torch.Tensor,
        beam_scores: torch.Tensor,
        level: int,
        beam_size: int,
        cache: torch.Tensor,
    ):
        batch_size = candidate_results.size(0)
        next_candidates_emb, next_candidates_idx = self.select_next_level_candidate(
            candidate_results[:, :, level - 1]
        )
        allowed_next_candidates_mask = next_candidates_idx == self.tgt_embed.pad_token
        prob_for_all_candidates = torch.einsum(
            "bsvd,bsd->bsv",
            next_candidates_emb,
            decoder_hidden.reshape(batch_size, beam_size, -1),
        )
        prob_for_all_candidates = F.log_softmax(
            prob_for_all_candidates.masked_fill(allowed_next_candidates_mask, float("-inf")),
            dim=-1,
        )

        vocab_size = self.tgt_embed.vocab_size
        scores = beam_scores.unsqueeze(-1) + prob_for_all_candidates
        if level != 1:
            scores, best_k_idx = scores.view(batch_size, -1).topk(k=beam_size, dim=-1)
        else:
            tmp_scores, tmp_best_k_idx = scores[:, 0, :].topk(
                k=min(beam_size, vocab_size), dim=-1
            )
            scores = torch.ones(batch_size, beam_size, device=scores.device) * float("-inf")
            best_k_idx = torch.zeros(batch_size, beam_size, device=scores.device, dtype=torch.long)
            if beam_size > vocab_size:
                best_k_idx[:, :vocab_size] = tmp_best_k_idx
                scores[:, :vocab_size] = tmp_scores
                best_k_idx[:, vocab_size:] = tmp_best_k_idx[:, :1].expand(
                    -1, beam_size - vocab_size
                )
            else:
                scores = tmp_scores
                best_k_idx = tmp_best_k_idx

        best_k_r_idxs = torch.div(best_k_idx, vocab_size, rounding_mode="floor")
        best_k_idx = torch.gather(next_candidates_idx.reshape(batch_size, -1), dim=-1, index=best_k_idx)

        candidate_results[:, :, :level] = torch.gather(
            candidate_results,
            dim=1,
            index=best_k_r_idxs.unsqueeze(-1).repeat(1, 1, level),
        )
        candidate_results[:, :, level] = best_k_idx

        for i in range(cache.shape[0]):
            tmp_cache = torch.gather(
                cache[i].reshape(batch_size, beam_size, level, -1),
                dim=1,
                index=best_k_r_idxs.reshape(batch_size, beam_size, 1, 1).repeat(
                    1, 1, level, cache[i].size(-1)
                ),
            )
            cache[i] = tmp_cache.reshape(batch_size * beam_size, level, -1)
        return candidate_results, scores, cache

    def select_next_level_candidate(self, cur_nodes: torch.Tensor):
        candidate_idx = F.embedding(cur_nodes, self.constrained_prefix_tree)
        candidate_emb = self.tgt_embed(candidate_idx)
        return candidate_emb, candidate_idx
