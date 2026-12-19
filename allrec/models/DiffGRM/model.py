import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


def make_norm(norm_type: str, hidden_size: int, eps: float) -> nn.Module:
    norm_type = (norm_type or "layernorm").lower().strip()
    if norm_type == "layernorm":
        return nn.LayerNorm(hidden_size, eps)
    if norm_type == "rmsnorm":
        return nn.RMSNorm(hidden_size, eps)
    raise ValueError(f"Unsupported norm type: {norm_type}")


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        n_head: int,
        attn_drop: float = 0.1,
        resid_drop: float = 0.1,
    ):
        super().__init__()
        if hidden_size % n_head != 0:
            raise ValueError(
                f"hidden_size={hidden_size} must be divisible by n_head={n_head}."
            )

        self.hidden_size = hidden_size
        self.n_head = n_head
        self.head_dim = hidden_size // n_head

        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.attn_dropout = nn.Dropout(attn_drop)
        self.resid_dropout = nn.Dropout(resid_drop)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        key_value: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden_size = x.shape

        if key_value is None:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            kv_len = seq_len
        else:
            q = self.qkv(x)[..., :hidden_size]
            k, v = key_value.chunk(2, dim=-1)
            kv_len = k.size(1)

        q = q.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, kv_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, kv_len, self.n_head, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            if attention_mask.dim() == 3:
                attention_mask = attention_mask.unsqueeze(1)
            attn_scores = attn_scores.masked_fill(attention_mask == 0, float("-inf"))

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        context = torch.matmul(attn_probs, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, hidden_size)
        output = self.proj(context)
        output = self.resid_dropout(output)
        return output


class FeedForward(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dropout_prob: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        self.fc_in = nn.Linear(hidden_size, intermediate_size)
        self.fc_out = nn.Linear(intermediate_size, hidden_size)
        self.dropout = nn.Dropout(dropout_prob)
        if activation == "gelu":
            self.activation = F.gelu
        elif activation == "relu":
            self.activation = F.relu
        else:
            raise ValueError(f"Unsupported activation: {activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc_out(self.activation(self.fc_in(x))))


class EncoderBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        n_head: int,
        intermediate_size: int,
        attn_drop: float = 0.1,
        resid_drop: float = 0.1,
        activation: str = "gelu",
        norm_type: str = "layernorm",
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.norm_attn = make_norm(norm_type, hidden_size, norm_eps)
        self.self_attn = MultiHeadAttention(hidden_size, n_head, attn_drop, resid_drop)
        self.norm_ffn = make_norm(norm_type, hidden_size, norm_eps)
        self.ffn = FeedForward(hidden_size, intermediate_size, resid_drop, activation)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.norm_attn(x), attention_mask=attention_mask)
        x = x + self.ffn(self.norm_ffn(x))
        return x


class DecoderBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        n_head: int,
        intermediate_size: int,
        attn_drop: float = 0.1,
        resid_drop: float = 0.1,
        activation: str = "gelu",
        norm_type: str = "layernorm",
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.norm_self = make_norm(norm_type, hidden_size, norm_eps)
        self.self_attn = MultiHeadAttention(hidden_size, n_head, attn_drop, resid_drop)
        self.norm_cross = make_norm(norm_type, hidden_size, norm_eps)
        self.cross_attn = MultiHeadAttention(hidden_size, n_head, attn_drop, resid_drop)
        self.norm_ffn = make_norm(norm_type, hidden_size, norm_eps)
        self.ffn = FeedForward(hidden_size, intermediate_size, resid_drop, activation)

    def forward(
        self,
        x: torch.Tensor,
        encoder_hidden: torch.Tensor,
        cross_key_value: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.norm_self(x), attention_mask=None)
        x = x + self.cross_attn(
            self.norm_cross(x),
            key_value=cross_key_value if cross_key_value is not None else torch.cat([encoder_hidden, encoder_hidden], dim=-1),
        )
        x = x + self.ffn(self.norm_ffn(x))
        return x


class ModelOutput:
    def __init__(self):
        self.loss = None
        self.logits = None
        self.hidden_states = None


class DiffGRM(AbstractModel):
    """
    DiffGRM in AllRec.

    训练逻辑按论文走:
    - PSE: tokenizer 负责 OPQ/PQ 离散化.
    - OCN: fully-masked probe 后按置信度构造嵌套 mask views.
    - CPD: 生成阶段走并行 beam, 最终直接规整成 item-id topK 给 AllRec 原生 evaluator.
    """

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        super().__init__(config, dataset, tokenizer)

        self.n_digit = int(config["n_digit"])
        self.codebook_size = int(config["codebook_size"])
        self.vocab_size = int(tokenizer.vocab_size)

        self.hidden_size = int(config["n_embd"])
        self.n_head = int(config["n_head"])
        self.intermediate_size = int(config["n_inner"])
        self.dropout_rate = float(config["dropout"])
        self.encoder_n_layer = int(config["encoder_n_layer"])
        self.decoder_n_layer = int(config["decoder_n_layer"])

        self.norm_type = str(config["norm_type"]).lower()
        self.norm_eps = float(config["norm_eps"])

        self.masking_strategy = str(config["masking_strategy"]).lower()
        self.guided_steps = (
            self.n_digit
            if config["guided_steps"] in (None, "auto")
            else int(config["guided_steps"])
        )
        self.guided_steps = min(self.guided_steps, self.n_digit)
        self.guided_conf_metric = str(config["guided_conf_metric"]).lower()
        self.guided_select = str(config["guided_select"]).lower()

        if bool(config["guided_refresh_each_step"]):
            self.log(
                "[Model] guided_refresh_each_step=True is ignored. "
                "Paper OCN uses a single fully-masked probe without per-step refresh.",
                level="warning",
            )

        self.embedding = nn.Embedding(self.vocab_size, self.hidden_size)
        self.item_mlp = nn.Sequential(
            nn.Linear(self.n_digit * self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.mask_emb_table = nn.Embedding(self.n_digit, self.hidden_size)

        max_history_len = int(tokenizer.max_history_sequence_len)
        self.pos_emb_enc = nn.Embedding(max_history_len, self.hidden_size)

        self.encoder_blocks = nn.ModuleList(
            [
                EncoderBlock(
                    self.hidden_size,
                    self.n_head,
                    self.intermediate_size,
                    attn_drop=float(config["attn_pdrop"]),
                    resid_drop=float(config["resid_pdrop"]),
                    activation="gelu",
                    norm_type=self.norm_type,
                    norm_eps=self.norm_eps,
                )
                for _ in range(self.encoder_n_layer)
            ]
        )
        self.decoder_blocks = nn.ModuleList(
            [
                DecoderBlock(
                    self.hidden_size,
                    self.n_head,
                    self.intermediate_size,
                    attn_drop=float(config["attn_pdrop"]),
                    resid_drop=float(config["resid_pdrop"]),
                    activation="gelu",
                    norm_type=self.norm_type,
                    norm_eps=self.norm_eps,
                )
                for _ in range(self.decoder_n_layer)
            ]
        )

        self.final_norm = make_norm(self.norm_type, self.hidden_size, self.norm_eps)
        if bool(config["share_decoder_output_embedding"]):
            self.output_adapter = nn.Identity()
        else:
            self.output_adapter = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        self.dropout = nn.Dropout(self.dropout_rate)

        item_id_to_codebooks = self._build_item_id_to_codebooks()
        sid_key_powers = self._build_sid_key_powers()
        sid_lookup_keys, sid_lookup_item_ids_padded, sid_lookup_item_counts = self._build_sid_lookup(
            item_id_to_codebooks, sid_key_powers,
        )

        self.register_buffer("item_id_to_codebooks", item_id_to_codebooks, persistent=False)
        self.register_buffer("sid_key_powers", sid_key_powers, persistent=False)
        self.register_buffer("sid_lookup_keys", sid_lookup_keys, persistent=False)
        self.register_buffer("sid_lookup_item_ids_padded", sid_lookup_item_ids_padded, persistent=False)
        self.register_buffer("sid_lookup_item_counts", sid_lookup_item_counts, persistent=False)

        self.apply(self._init_weights)

    def _build_item_id_to_codebooks(self) -> torch.Tensor:
        codebooks = torch.zeros((self.dataset.n_items, self.n_digit), dtype=torch.long)
        for item, sid_digits in self.tokenizer.item2codebooks.items():
            item_id = self.dataset.item2id[item]
            codebooks[item_id] = torch.tensor(sid_digits, dtype=torch.long)
        return codebooks

    def _build_sid_key_powers(self) -> torch.Tensor:
        max_supported = torch.iinfo(torch.int64).max
        current = 1
        powers = []
        for _ in range(self.n_digit):
            powers.append(current)
            current *= self.codebook_size
            if current - 1 > max_supported:
                raise ValueError(
                    "DiffGRM GPU SID packing overflowed int64. "
                    f"Current setup n_digit={self.n_digit}, codebook_size={self.codebook_size} is not supported."
                )
        return torch.tensor(powers, dtype=torch.long)

    def _build_sid_lookup(
        self,
        item_id_to_codebooks: torch.Tensor,
        sid_key_powers: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        把 (codebook tuple) → item_id 反向映射成 padded 张量, 保留所有冲突 item.
        返回:
            lookup_keys:           [n_unique_sid], 升序 packed SID key, 用于 searchsorted.
            lookup_item_ids_padded:[n_unique_sid, max_conflict], 每行存该 SID 对应的所有 item_id, pad 0.
            lookup_item_counts:    [n_unique_sid], 每个 SID 实际冲突 item 数.
        """
        from collections import defaultdict

        key_to_item_ids: dict[int, list[int]] = defaultdict(list)
        for item_id in range(1, self.dataset.n_items):
            sid_key = int((item_id_to_codebooks[item_id] * sid_key_powers).sum().item())
            key_to_item_ids[sid_key].append(item_id)

        sorted_keys = sorted(key_to_item_ids.keys())
        lookup_keys = torch.tensor(sorted_keys, dtype=torch.long)

        max_conflict = max(len(ids) for ids in key_to_item_ids.values())
        lookup_item_ids_padded = torch.zeros(
            (len(sorted_keys), max_conflict),
            dtype=torch.long,
        )
        lookup_item_counts = torch.zeros(len(sorted_keys), dtype=torch.long)
        for row, key in enumerate(sorted_keys):
            ids = key_to_item_ids[key]
            lookup_item_ids_padded[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            lookup_item_counts[row] = len(ids)
        return lookup_keys, lookup_item_ids_padded, lookup_item_counts

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return f"Total number of trainable parameters: {total_params:,}"

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
            if hasattr(module, "weight") and module.weight is not None:
                nn.init.ones_(module.weight)
            if hasattr(module, "bias") and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _compute_digit_logits(self, hidden_last: torch.Tensor, digit: int) -> torch.Tensor:
        start = self.tokenizer.sid_offset + digit * self.codebook_size
        end = start + self.codebook_size
        digit_embeddings = self.embedding.weight[start:end]
        projected_hidden = self.output_adapter(hidden_last)
        logits = torch.matmul(projected_hidden, digit_embeddings.t())
        return logits

    def _pack_codebooks(self, codebooks: torch.Tensor) -> torch.Tensor:
        return (codebooks.long() * self.sid_key_powers).sum(dim=-1)

    def map_codebooks_to_item_ids(
        self,
        codebooks: torch.Tensor,
        random_pick: bool = False,
    ) -> torch.Tensor:
        """
        将 codebook 序列映射成 item_id.
        - random_pick=False: 取冲突集合中第一个 item_id (确定性, 用于合法过滤等内部判定).
        - random_pick=True:  在冲突集合中均匀随机选一个 (用于评估输出, 保证每个冲突 item 概率相等).
        """
        codebook_keys = self._pack_codebooks(codebooks)
        lookup_indices = torch.searchsorted(self.sid_lookup_keys, codebook_keys)
        upper = self.sid_lookup_keys.numel() - 1
        safe_indices = lookup_indices.clamp(max=upper)
        valid = (lookup_indices < self.sid_lookup_keys.numel()) & (
            self.sid_lookup_keys[safe_indices] == codebook_keys
        )

        item_ids = torch.zeros_like(codebook_keys, dtype=torch.long)
        if valid.any():
            valid_rows = safe_indices[valid]
            if random_pick:
                counts = self.sid_lookup_item_counts[valid_rows].to(torch.float32)
                offsets = (torch.rand_like(counts) * counts).to(torch.long)
                offsets = torch.minimum(offsets, counts.to(torch.long) - 1)
            else:
                offsets = torch.zeros_like(valid_rows)
            item_ids[valid] = self.sid_lookup_item_ids_padded[valid_rows, offsets]
        return item_ids

    def select_topk_unique_items(
        self,
        item_ids: torch.Tensor,
        item_scores: torch.Tensor,
        topk: int,
    ) -> torch.Tensor:
        sorted_scores, order = torch.sort(item_scores, dim=1, descending=True)
        del sorted_scores
        sorted_item_ids = item_ids.gather(1, order)
        valid = sorted_item_ids > 0

        equality = sorted_item_ids.unsqueeze(2) == sorted_item_ids.unsqueeze(1)
        duplicate_from_previous = torch.tril(equality, diagonal=-1).any(dim=2)
        keep = valid & ~duplicate_from_previous
        keep_rank = keep.cumsum(dim=1)

        topk_item_ids = torch.zeros(
            sorted_item_ids.size(0),
            topk,
            dtype=torch.long,
            device=sorted_item_ids.device,
        )
        selected = keep & (keep_rank <= topk)
        if selected.any():
            batch_idx, _ = selected.nonzero(as_tuple=True)
            topk_item_ids[batch_idx, keep_rank[selected] - 1] = sorted_item_ids[selected]
        return topk_item_ids

    def select_topk_official_items(
        self,
        beam_codebooks: torch.Tensor,
        beam_scores: torch.Tensor,
        topk: int,
    ) -> torch.Tensor:
        _, order = torch.sort(beam_scores, dim=1, descending=True)
        sorted_codebooks = beam_codebooks.gather(
            1,
            order.unsqueeze(-1).expand(-1, -1, self.n_digit),
        )

        sorted_item_ids = self.map_codebooks_to_item_ids(
            sorted_codebooks.reshape(-1, self.n_digit)
        ).view(sorted_codebooks.size(0), sorted_codebooks.size(1))
        legal = sorted_item_ids > 0

        equality = (sorted_codebooks.unsqueeze(2) == sorted_codebooks.unsqueeze(1)).all(dim=-1)
        duplicate_from_previous = torch.tril(equality, diagonal=-1).any(dim=2)
        keep = legal & ~duplicate_from_previous
        keep_rank = keep.cumsum(dim=1)

        topk_codebooks = torch.zeros(
            sorted_codebooks.size(0),
            topk,
            self.n_digit,
            dtype=torch.long,
            device=sorted_codebooks.device,
        )
        selected = keep & (keep_rank <= topk)
        if selected.any():
            batch_idx, beam_idx = selected.nonzero(as_tuple=True)
            topk_codebooks[batch_idx, keep_rank[selected] - 1] = sorted_codebooks[batch_idx, beam_idx]

        selected_count = selected.sum(dim=1)
        any_legal = legal.any(dim=1)
        first_legal_idx = legal.to(torch.int64).argmax(dim=1)
        batch_index = torch.arange(sorted_codebooks.size(0), device=sorted_codebooks.device)

        first_legal_codebooks = sorted_codebooks[batch_index, first_legal_idx]
        first_beam_codebooks = sorted_codebooks[:, 0, :]
        fallback_codebooks = torch.where(
            any_legal.unsqueeze(-1),
            first_legal_codebooks,
            first_beam_codebooks,
        )

        last_selected_idx = selected_count.clamp_min(1) - 1
        last_selected_codebooks = topk_codebooks[batch_index, last_selected_idx]
        fill_codebooks = torch.where(
            (selected_count > 0).unsqueeze(-1),
            last_selected_codebooks,
            fallback_codebooks,
        )

        fill_mask = torch.arange(topk, device=sorted_codebooks.device).unsqueeze(0) >= selected_count.unsqueeze(1)
        topk_codebooks = torch.where(
            fill_mask.unsqueeze(-1),
            fill_codebooks.unsqueeze(1),
            topk_codebooks,
        )

        random_pick = bool(self.config.get("eval_conflict_random", True))
        return self.map_codebooks_to_item_ids(
            topk_codebooks.view(-1, self.n_digit),
            random_pick=random_pick,
        ).view(
            sorted_codebooks.size(0),
            topk,
        )

    def summarize_raw_candidate_stats(
        self,
        item_ids: torch.Tensor,
        item_scores: torch.Tensor,
        topk: int,
    ) -> dict[str, torch.Tensor]:
        _, order = torch.sort(item_scores, dim=1, descending=True)
        sorted_item_ids = item_ids.gather(1, order)
        raw_topk_item_ids = sorted_item_ids[:, :topk]

        invalid_mask = raw_topk_item_ids == 0
        valid_mask = raw_topk_item_ids > 0
        equality = raw_topk_item_ids.unsqueeze(2) == raw_topk_item_ids.unsqueeze(1)
        duplicate_from_previous = torch.tril(equality, diagonal=-1).any(dim=2)
        duplicate_mask = valid_mask & duplicate_from_previous

        # 保留逐样本计数，分布式评估去掉尾批补齐行后再求和。
        counts = torch.stack((
            duplicate_mask.sum(dim=1),
            invalid_mask.sum(dim=1),
            item_ids.new_full((item_ids.size(0),), raw_topk_item_ids.size(1)),
        ), dim=1)
        return {
            "per_sample_counts": counts,
            "duplicate_count": counts[:, 0].sum().float(),
            "invalid_count": counts[:, 1].sum().float(),
            "candidate_count": counts[:, 2].sum().float(),
        }

    def expand_cross_key_values(
        self,
        cross_key_values: list[torch.Tensor],
        repeat_count: int,
    ) -> list[torch.Tensor]:
        return [layer_kv.repeat_interleave(repeat_count, dim=0) for layer_kv in cross_key_values]

    def _item_ids_to_history_sid(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        history_mask = attention_mask.bool()
        history_sid = self.item_id_to_codebooks[input_ids.clamp_min(0)]
        mask_sid = torch.full_like(history_sid, self.tokenizer.mask_token)
        history_sid = torch.where(history_mask.unsqueeze(-1), history_sid, mask_sid)
        return history_sid, history_mask

    def _extract_target_item_ids(
        self,
        labels: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        if labels.dim() == 1:
            return labels.long()
        if labels.dim() == 2 and labels.size(1) == 1:
            return labels[:, 0].long()

        target_positions = seq_lens.long().clamp_min(1) - 1
        return labels.gather(1, target_positions.unsqueeze(1)).squeeze(1).long()

    def _encode_history(
        self,
        history_sid: torch.Tensor,
        history_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, n_digit = history_sid.shape
        history_tokens = torch.zeros_like(history_sid)
        for digit in range(n_digit):
            codebooks = history_sid[:, :, digit]
            token_ids = torch.where(
                codebooks == self.tokenizer.mask_token,
                torch.zeros_like(codebooks),
                codebooks + self.tokenizer.sid_offset + digit * self.codebook_size,
            )
            history_tokens[:, :, digit] = token_ids

        token_embeddings = self.embedding(history_tokens)
        item_embeddings = token_embeddings.reshape(
            batch_size,
            seq_len,
            self.n_digit * self.hidden_size,
        )
        item_embeddings = self.item_mlp(item_embeddings)

        position_ids = torch.arange(seq_len, device=item_embeddings.device)
        position_embeddings = self.pos_emb_enc(position_ids).unsqueeze(0)
        encoder_hidden = self.dropout(item_embeddings + position_embeddings)

        attention_mask = None
        if history_mask is not None:
            attention_mask = history_mask.unsqueeze(1).unsqueeze(2).expand(-1, -1, seq_len, -1)

        for block in self.encoder_blocks:
            encoder_hidden = block(encoder_hidden, attention_mask=attention_mask)

        encoder_hidden = self.final_norm(encoder_hidden)
        if history_mask is not None:
            encoder_hidden = encoder_hidden * history_mask.unsqueeze(-1).float()
        return encoder_hidden

    def _build_cross_key_values(self, encoder_hidden: torch.Tensor) -> list[torch.Tensor]:
        cross_key_values = []
        for block in self.decoder_blocks:
            qkv_proj = block.cross_attn.qkv(encoder_hidden)
            key = qkv_proj[..., self.hidden_size : 2 * self.hidden_size]
            value = qkv_proj[..., 2 * self.hidden_size :]
            cross_key_values.append(torch.cat([key, value], dim=-1))
        return cross_key_values

    def _decode_hidden(
        self,
        decoder_input_ids: torch.Tensor,
        mask_positions: torch.Tensor,
        encoder_hidden: torch.Tensor,
        cross_key_values: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        batch_size, n_digit = decoder_input_ids.shape
        if cross_key_values is None:
            cross_key_values = self._build_cross_key_values(encoder_hidden)

        decoder_embeddings = torch.zeros(
            batch_size,
            n_digit,
            self.hidden_size,
            device=decoder_input_ids.device,
        )
        for digit in range(n_digit):
            token_ids = decoder_input_ids[:, digit] + self.tokenizer.sid_offset + digit * self.codebook_size
            token_ids = token_ids.clamp(min=0, max=self.vocab_size - 1)
            token_emb = self.embedding(token_ids)
            mask_emb = self.mask_emb_table.weight[digit].unsqueeze(0).expand(batch_size, -1)
            is_masked = mask_positions[:, digit].unsqueeze(-1).bool()
            decoder_embeddings[:, digit] = torch.where(is_masked, mask_emb, token_emb)

        decoder_hidden = self.dropout(decoder_embeddings)
        for block_idx, block in enumerate(self.decoder_blocks):
            decoder_hidden = block(
                decoder_hidden,
                encoder_hidden=encoder_hidden,
                cross_key_value=cross_key_values[block_idx],
            )
        decoder_hidden = self.final_norm(decoder_hidden)
        return decoder_hidden

    def _score_mask_confidence(
        self,
        encoder_hidden: torch.Tensor,
        cross_key_values: list[torch.Tensor],
        target_codebooks: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = target_codebooks.size(0)
        fully_masked_inputs = target_codebooks.new_zeros(batch_size, self.n_digit)
        fully_masked_positions = torch.ones(
            batch_size,
            self.n_digit,
            device=target_codebooks.device,
        )

        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                decoder_hidden = self._decode_hidden(
                    fully_masked_inputs,
                    fully_masked_positions,
                    encoder_hidden,
                    cross_key_values,
                )
                logits = torch.stack(
                    [
                        self._compute_digit_logits(decoder_hidden[:, digit, :], digit)
                        for digit in range(self.n_digit)
                    ],
                    dim=1,
                )
        finally:
            if was_training:
                self.train()

        if self.guided_conf_metric != "msp":
            raise NotImplementedError(
                f"guided_conf_metric={self.guided_conf_metric} is not implemented. "
                "Paper-aligned DiffGRM uses MSP for OCN difficulty estimation."
            )
        return F.softmax(logits, dim=-1).max(dim=-1).values

    def _build_ocn_masks(
        self,
        encoder_hidden: torch.Tensor,
        cross_key_values: list[torch.Tensor],
        target_codebooks: torch.Tensor,
    ) -> torch.Tensor:
        if self.masking_strategy != "guided":
            raise NotImplementedError(
                "Current AllRec DiffGRM implementation only enables the paper-aligned guided OCN path."
            )

        confidence = self._score_mask_confidence(encoder_hidden, cross_key_values, target_codebooks)
        if self.guided_select == "most":
            order = torch.argsort(confidence, dim=1, descending=True)
        else:
            order = torch.argsort(confidence, dim=1, descending=False)

        batch_size = target_codebooks.size(0)
        n_views = self.guided_steps
        mask_views = torch.zeros(
            batch_size,
            n_views,
            self.n_digit,
            dtype=torch.bool,
            device=target_codebooks.device,
        )
        for view_idx in range(n_views):
            masked_cols = order[:, : view_idx + 1]
            mask_views[:, view_idx].scatter_(1, masked_cols, True)
        return mask_views

    def forward(self, batch: dict, return_loss: bool = True) -> ModelOutput:
        device = next(self.parameters()).device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is None:
            attention_mask = input_ids.ne(0)
        else:
            attention_mask = attention_mask.to(device)

        history_sid, history_mask = self._item_ids_to_history_sid(input_ids, attention_mask)

        encoder_hidden = self._encode_history(history_sid, history_mask)
        output = ModelOutput()
        output.hidden_states = encoder_hidden

        if not return_loss:
            return output

        labels = batch["labels"].to(device)
        seq_lens = batch.get("seq_lens")
        if seq_lens is None:
            seq_lens = attention_mask.long().sum(dim=1)
        else:
            seq_lens = seq_lens.to(device)

        target_item_ids = self._extract_target_item_ids(labels, seq_lens)
        decoder_labels = self.item_id_to_codebooks[target_item_ids.clamp_min(0)]
        cross_key_values = self._build_cross_key_values(encoder_hidden)
        mask_views = self._build_ocn_masks(encoder_hidden, cross_key_values, decoder_labels)

        batch_size, n_views, _ = mask_views.shape
        expanded_encoder_hidden = encoder_hidden.unsqueeze(1).expand(-1, n_views, -1, -1).reshape(
            batch_size * n_views,
            encoder_hidden.size(1),
            encoder_hidden.size(2),
        )
        expanded_cross_key_values = self.expand_cross_key_values(cross_key_values, n_views)

        expanded_labels = decoder_labels.unsqueeze(1).expand(-1, n_views, -1).reshape(batch_size * n_views, self.n_digit)
        expanded_mask_positions = mask_views.reshape(batch_size * n_views, self.n_digit).float()
        expanded_decoder_inputs = torch.zeros_like(expanded_labels)
        expanded_decoder_inputs[expanded_mask_positions == 0] = expanded_labels[expanded_mask_positions == 0]

        decoder_hidden = self._decode_hidden(
            expanded_decoder_inputs,
            expanded_mask_positions,
            expanded_encoder_hidden,
            expanded_cross_key_values,
        )
        logits = torch.stack(
            [
                self._compute_digit_logits(decoder_hidden[:, digit, :], digit)
                for digit in range(self.n_digit)
            ],
            dim=1,
        )

        per_digit_loss = []
        for digit in range(self.n_digit):
            per_digit_loss.append(
                F.cross_entropy(
                    logits[:, digit],
                    expanded_labels[:, digit],
                    reduction="none",
                    label_smoothing=float(self.config["label_smoothing"]),
                )
            )
        per_digit_loss = torch.stack(per_digit_loss, dim=1)

        total_loss = (per_digit_loss * expanded_mask_positions).sum()
        total_weight = expanded_mask_positions.sum()
        if total_weight > 0:
            output.loss = total_loss / total_weight
        else:
            output.loss = torch.tensor(0.0, device=device, requires_grad=True)
        output.logits = None
        return output

    def forward_decoder_only(
        self,
        batch: dict,
        digit: int | None = None,
        cross_key_values: list[torch.Tensor] | None = None,
    ) -> ModelOutput:
        device = next(self.parameters()).device
        decoder_input_ids = batch["decoder_input_ids"].to(device)
        encoder_hidden = batch["encoder_hidden"].to(device)
        mask_positions = batch.get("mask_positions")
        if mask_positions is None:
            mask_positions = torch.zeros_like(decoder_input_ids, dtype=torch.float, device=decoder_input_ids.device)
        else:
            mask_positions = mask_positions.to(device)

        decoder_hidden = self._decode_hidden(
            decoder_input_ids,
            mask_positions,
            encoder_hidden,
            cross_key_values,
        )

        if digit is None:
            logits = torch.stack(
                [
                    self._compute_digit_logits(decoder_hidden[:, digit_idx, :], digit_idx)
                    for digit_idx in range(self.n_digit)
                ],
                dim=1,
            )
        else:
            logits = self._compute_digit_logits(decoder_hidden[:, digit, :], digit)

        output = ModelOutput()
        output.hidden_states = decoder_hidden
        output.logits = logits
        return output

    def generate(
        self,
        batch: dict,
        n_return_sequences: int = 1,
        mode: str = "confidence",
        return_diagnostics: bool = False,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if mode != "confidence":
            raise NotImplementedError(
                f"DiffGRM generate mode={mode} is not implemented. "
                "Current AllRec adaptation keeps the paper-aligned confidence-guided CPD path."
            )

        from .beam import confidence_guided_parallel_decode

        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                encoder_hidden = self.forward(batch, return_loss=False).hidden_states
                return confidence_guided_parallel_decode(
                    model=self,
                    encoder_hidden=encoder_hidden,
                    topk=n_return_sequences,
                    return_diagnostics=return_diagnostics,
                )
        finally:
            if was_training:
                self.train()
