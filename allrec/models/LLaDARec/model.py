from dataclasses import dataclass
from logging import getLogger
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer

from .llada import LLaDAConfig, LLaDAModelLM, ModuleType, init_weights


@dataclass
class LLaDARec_Output:
    loss: torch.Tensor
    his_mask_loss: torch.Tensor
    target_mask_loss: torch.Tensor


class LLaDARec(AbstractModel):
    def __init__(self, config: dict, dataset: AbstractDataset, tokenizer: AbstractTokenizer):
        super().__init__(config, dataset, tokenizer)
        self.logger = getLogger()

        self.eval_protocol = self._normalize_eval_protocol(self.config.get("eval_protocol", "official"))
        self.mask_token_id = int(tokenizer.mask_token)
        self.temperature = float(self.config["temperature"])
        self.his_mask_w = float(self.config["his_mask_w"])

        requested_steps = int(self.config["gen_steps"])
        self.gen_steps = min(max(requested_steps, 1), int(self.tokenizer.n_digit))
        if requested_steps != self.gen_steps:
            self.log(
                f"[Model] Clamp gen_steps from {requested_steps} to {self.gen_steps} so it stays within [1, n_digit].",
                level="warning",
            )

        self.val_num_beams = int(self.config["val_num_beams"])
        self.num_beams = int(self.config["num_beams"])

        llada_config = LLaDAConfig(
            activation_type=self.config["activation_type"],
            attention_dropout=float(self.config["dropout_rate"]),
            bias_for_layer_norm=bool(self.config["bias_for_layer_norm"]),
            block_type=self.config["block_type"],
            d_model=int(self.config["d_model"]),
            mlp_ratio=int(self.config["mlp_ratio"]),
            embedding_dropout=float(self.config["dropout_rate"]),
            init_fn=self.config["init_fn"],
            layer_norm_type=self.config["layer_norm_type"],
            max_sequence_length=(int(self.config["max_item_seq_len"]) + 1) * int(self.tokenizer.n_digit),
            n_heads=int(self.config["n_heads"]),
            n_kv_heads=int(self.config["n_kv_heads"]),
            n_layers=int(self.config["n_layers"]),
            residual_dropout=float(self.config["dropout_rate"]),
            rope=bool(self.config["rope"]),
            rope_theta=float(self.config["rope_theta"]),
            weight_tying=bool(self.config["weight_tying"]),
            vocab_size=int(tokenizer.vocab_size),
            embedding_size=int(tokenizer.vocab_size),
            pad_token_id=int(tokenizer.padding_token),
            eos_token_id=int(tokenizer.eos_token),
            mask_token_id=self.mask_token_id,
            use_cache=False,
        )
        self.llada = LLaDAModelLM(llada_config)
        if not hasattr(self.llada.config, "use_cache"):
            self.llada.config.use_cache = False

        self.item_pos_emb = nn.Embedding(
            num_embeddings=int(self.config["max_item_seq_len"]) + 1,
            embedding_dim=int(self.config["d_model"]),
        )
        init_weights(self.llada.model.config, self.item_pos_emb, type_of_module=ModuleType.emb)

        self.loss_fct = nn.CrossEntropyLoss(ignore_index=tokenizer.ignored_label, reduction="none")

        item_id_to_tokens = self._build_item_id_to_tokens()
        pos_valid_tokens = self._build_pos_valid_tokens()
        digit_token_offsets = self._build_digit_token_offsets()
        digit_codebook_sizes = torch.tensor(self.tokenizer.codebook_sizes, dtype=torch.long)
        sem_id_key_powers = self._build_sem_id_key_powers(digit_codebook_sizes)
        token_lookup_keys, token_lookup_group_offsets, token_lookup_group_item_ids = self._build_token_lookup(
            item_id_to_tokens,
            digit_token_offsets,
            sem_id_key_powers,
        )

        self.register_buffer("item_id_to_tokens", item_id_to_tokens, persistent=False)
        self.register_buffer("pos_valid_tokens", pos_valid_tokens, persistent=False)
        self.register_buffer("digit_token_offsets", digit_token_offsets, persistent=False)
        self.register_buffer("digit_codebook_sizes", digit_codebook_sizes, persistent=False)
        self.register_buffer("sem_id_key_powers", sem_id_key_powers, persistent=False)
        self.register_buffer("token_lookup_keys", token_lookup_keys, persistent=False)
        self.register_buffer("token_lookup_group_offsets", token_lookup_group_offsets, persistent=False)
        self.register_buffer("token_lookup_group_item_ids", token_lookup_group_item_ids, persistent=False)

        self.log(f"[Model] scale logits by temperature: {self.temperature}")
        self.log(f"[Model] using num_beams={self.num_beams}, val_num_beams={self.val_num_beams}")
        self.log(f"[Model] evaluation protocol: {self.eval_protocol}")

    @staticmethod
    def _normalize_eval_protocol(eval_protocol: str) -> str:
        protocol = str(eval_protocol).strip().lower()
        if protocol in {"official", "official_semantic_id", "semantic_id"}:
            return "official"
        if protocol in {"allrec", "allrec_item_id", "item_id"}:
            return "allrec_item_id"
        raise ValueError(
            "Unsupported eval_protocol={!r}. Expected one of: "
            "'official', 'official_semantic_id', 'semantic_id', "
            "'allrec_item_id', 'allrec', 'item_id'.".format(eval_protocol)
        )

    def _build_item_id_to_tokens(self) -> torch.Tensor:
        item_id_to_tokens = torch.zeros((self.dataset.n_items, self.tokenizer.n_digit), dtype=torch.long)
        for item, tokens in self.tokenizer.item2tokens.items():
            item_id = self.dataset.item2id[item]
            item_id_to_tokens[item_id] = torch.tensor(tokens, dtype=torch.long)
        return item_id_to_tokens

    def _build_pos_valid_tokens(self) -> torch.Tensor:
        pos_valid_tokens = {}
        for tokens in self.tokenizer.item2tokens.values():
            for pos, token in enumerate(tokens):
                pos_valid_tokens.setdefault(pos, set()).add(int(token))

        max_token_num = max(len(values) for values in pos_valid_tokens.values())
        pos_valid_tokens_pt = torch.zeros((len(pos_valid_tokens), max_token_num), dtype=torch.long)
        for pos, values in pos_valid_tokens.items():
            sorted_values = sorted(values)
            pos_valid_tokens_pt[pos, :len(sorted_values)] = torch.tensor(sorted_values, dtype=torch.long)
        return pos_valid_tokens_pt

    def _build_digit_token_offsets(self) -> torch.Tensor:
        offsets = [1]
        for digit in range(1, self.tokenizer.n_digit):
            offsets.append(offsets[-1] + self.tokenizer.codebook_sizes[digit - 1])
        return torch.tensor(offsets, dtype=torch.long)

    def _build_sem_id_key_powers(self, digit_codebook_sizes: torch.Tensor) -> torch.Tensor:
        max_supported = torch.iinfo(torch.int64).max
        current = 1
        powers = []
        for size in digit_codebook_sizes.tolist():
            powers.append(current)
            current *= int(size)
            if current - 1 > max_supported:
                raise ValueError(
                    "LLaDARec semantic-id packing overflowed int64. "
                    f"Current codebook sizes={digit_codebook_sizes.tolist()} are not supported."
                )
        return torch.tensor(powers, dtype=torch.long)

    def _build_token_lookup(
        self,
        item_id_to_tokens: torch.Tensor,
        digit_token_offsets: torch.Tensor,
        sem_id_key_powers: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key_to_item_ids = {}
        collision_count = 0
        max_collision_group_size = 1
        for item_id in range(1, self.dataset.n_items):
            normalized_sem_ids = item_id_to_tokens[item_id] - digit_token_offsets
            sid_key = int((normalized_sem_ids.long() * sem_id_key_powers).sum().item())
            if sid_key in key_to_item_ids:
                collision_count += 1
                key_to_item_ids[sid_key].append(item_id)
                max_collision_group_size = max(max_collision_group_size, len(key_to_item_ids[sid_key]))
                continue
            key_to_item_ids[sid_key] = [item_id]

        sorted_keys = sorted(key_to_item_ids.keys())
        lookup_group_offsets = [0]
        lookup_group_item_ids = []
        for key in sorted_keys:
            group_item_ids = key_to_item_ids[key]
            lookup_group_item_ids.extend(group_item_ids)
            lookup_group_offsets.append(len(lookup_group_item_ids))

        if collision_count > 0:
            self.log(
                f"[Model] Detected {collision_count} collided items when building semantic-id lookup. "
                f"Max collision group size={max_collision_group_size}. SID decoding will randomly select one item "
                "from each collided group, matching TIGER-style arbitrary tie handling.",
                level="warning",
            )
        lookup_keys = torch.tensor(sorted_keys, dtype=torch.long)
        lookup_group_offsets_pt = torch.tensor(lookup_group_offsets, dtype=torch.long)
        lookup_group_item_ids_pt = torch.tensor(lookup_group_item_ids, dtype=torch.long)
        return lookup_keys, lookup_group_offsets_pt, lookup_group_item_ids_pt

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = sum(
            p.numel() for p in self.llada.get_input_embeddings().parameters() if p.requires_grad
        )
        return (
            f"#Embedding parameters: {emb_params}\n"
            f"#Non-embedding parameters: {total_params - emb_params}\n"
            f"#Total trainable parameters: {total_params}\n"
        )

    def add_item_pos_emb(self, input_ids: torch.Tensor) -> torch.Tensor:
        item_seq_len = input_ids.shape[1] // self.tokenizer.n_digit
        item_pos_idx = torch.arange(item_seq_len, device=input_ids.device)
        token_pos_idx = item_pos_idx.repeat_interleave(repeats=self.tokenizer.n_digit, dim=0)
        token_pos_emb = self.item_pos_emb(token_pos_idx).unsqueeze(0).expand(input_ids.shape[0], -1, -1)
        input_embeds = self.llada.model.transformer.wte(input_ids)
        return input_embeds + token_pos_emb

    def llada_forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        attention_bias: Optional[torch.Tensor] = None,
    ) -> CausalLMOutputWithPast:
        inputs_embeds = self.add_item_pos_emb(input_ids)
        input_ids = None
        return self.llada(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            attention_bias=attention_bias,
            output_hidden_states=True,
        )

    def his_mask_loss(self, input_tokens: torch.Tensor, input_attention_mask: torch.Tensor) -> CausalLMOutputWithPast:
        masked_input_tokens, masked_indices, p_mask = self.get_masked_seqs(input_tokens, input_attention_mask)
        outputs = self.llada_forward(input_ids=masked_input_tokens, attention_mask=input_attention_mask.long())
        logits = outputs.logits / self.temperature

        if not masked_indices.any():
            outputs.loss = logits.sum() * 0.0
            return outputs

        input_tokens = input_tokens.masked_fill(~input_attention_mask, self.tokenizer.ignored_label)
        token_loss = self.loss_fct(logits[masked_indices], input_tokens[masked_indices]) / p_mask[masked_indices]
        outputs.loss = token_loss.sum() / (input_tokens.shape[0] * input_tokens.shape[1])
        return outputs

    def target_mask_loss(
        self,
        input_tokens: torch.Tensor,
        input_attention_mask: torch.Tensor,
        label_tokens: torch.Tensor,
        label_attention_mask: torch.Tensor,
    ) -> CausalLMOutputWithPast:
        masked_label_tokens, masked_indices, p_mask = self.get_masked_seqs(
            label_tokens,
            label_attention_mask,
            is_target=True,
        )
        final_input_ids = torch.cat([input_tokens, masked_label_tokens], dim=1)
        final_attention_mask = torch.cat([input_attention_mask, label_attention_mask], dim=1)

        outputs = self.llada_forward(input_ids=final_input_ids, attention_mask=final_attention_mask.long())
        logits = outputs.logits[:, -masked_label_tokens.shape[1]:, :] / self.temperature
        label_tokens = label_tokens.masked_fill(~label_attention_mask, self.tokenizer.ignored_label)

        token_loss = self.loss_fct(logits[masked_indices], label_tokens[masked_indices]) / p_mask[masked_indices]
        outputs.loss = token_loss.sum() / (label_tokens.shape[0] * label_tokens.shape[1])
        return outputs

    def forward(self, batch: dict) -> LLaDARec_Output:
        input_tokens = self.item_id_to_tokens[batch["input_ids"]]
        input_tokens = input_tokens.reshape(input_tokens.shape[0], -1)
        input_attention_mask = input_tokens != 0

        target_item_ids = batch["labels"]
        if target_item_ids.dim() == 2:
            target_item_ids = target_item_ids.squeeze(1)
        target_item_ids = target_item_ids.long()
        label_tokens = self.item_id_to_tokens[target_item_ids].reshape(target_item_ids.shape[0], -1)
        label_attention_mask = torch.ones_like(label_tokens, dtype=torch.bool, device=label_tokens.device)

        his_inputs = torch.cat([input_tokens, label_tokens], dim=1)
        his_attention_mask = torch.cat([input_attention_mask, label_attention_mask], dim=1)
        his_outputs = self.his_mask_loss(his_inputs, his_attention_mask)
        target_outputs = self.target_mask_loss(
            input_tokens,
            input_attention_mask,
            label_tokens,
            label_attention_mask,
        )

        his_loss = his_outputs.loss
        target_loss = target_outputs.loss
        loss = target_loss + self.his_mask_w * his_loss
        return LLaDARec_Output(loss=loss, his_mask_loss=his_loss, target_mask_loss=target_loss)

    def get_masked_seqs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_target: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if is_target:
            return self.get_masked_targets(input_ids, attention_mask)
        return self.get_masked_seqs_his(input_ids, attention_mask)

    def get_masked_seqs_his(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, total_len = input_ids.shape
        masked_num = torch.randint(
            low=0,
            high=self.tokenizer.n_digit + 1,
            size=(batch_size, total_len // self.tokenizer.n_digit),
            device=input_ids.device,
        )
        masked_prob = torch.repeat_interleave(masked_num.float() / float(self.tokenizer.n_digit), self.tokenizer.n_digit, dim=1)
        masked_indices = torch.rand((batch_size, total_len), device=input_ids.device) < masked_prob

        noisy_batch = torch.where(masked_indices, self.mask_token_id, input_ids)
        noisy_batch = noisy_batch.masked_fill(~attention_mask, 0)
        masked_indices = masked_indices.masked_fill(~attention_mask, False)
        return noisy_batch, masked_indices, masked_prob

    def get_masked_targets(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, total_len = input_ids.shape
        mask_num = torch.randint(1, self.tokenizer.n_digit + 1, (batch_size,), device=input_ids.device)
        p_mask = mask_num.float() / float(self.tokenizer.n_digit)

        rand_scores = torch.rand((batch_size, total_len), device=input_ids.device)
        rand_scores = rand_scores.masked_fill(attention_mask == 0, 2.0)
        sorted_idx = torch.argsort(rand_scores, dim=1)

        row_indices = torch.arange(batch_size, device=input_ids.device).unsqueeze(1)
        sorted_input_ids = input_ids[row_indices, sorted_idx]
        sort_mask_pos = torch.arange(total_len, device=input_ids.device).unsqueeze(0) < mask_num.unsqueeze(1)
        sorted_input_ids[sort_mask_pos] = self.mask_token_id

        masked_input_ids = input_ids.clone()
        masked_input_ids[row_indices, sorted_idx] = sorted_input_ids
        mask_positions = masked_input_ids.eq(self.mask_token_id)
        return masked_input_ids, mask_positions, p_mask[:, None].repeat(1, total_len)

    def get_transfer_index(self, input_ids: torch.Tensor, logits: torch.Tensor, num_transfer_tokens: int) -> torch.Tensor:
        mask_index = input_ids.eq(self.mask_token_id)
        x0 = torch.argmax(logits, dim=-1)
        x0_p = F.softmax(logits, dim=-1).gather(index=x0.unsqueeze(-1), dim=-1).squeeze(-1)
        confidence = x0_p.masked_fill(~mask_index, float("-inf"))
        _, transfer_index = torch.topk(confidence, k=num_transfer_tokens, dim=-1)
        return transfer_index

    def map_token_sequences_to_item_ids(self, token_sequences: torch.Tensor) -> torch.Tensor:
        normalized_sem_ids = token_sequences.long() - self.digit_token_offsets.view(1, 1, -1)
        valid = normalized_sem_ids.ge(0) & normalized_sem_ids.lt(self.digit_codebook_sizes.view(1, 1, -1))
        sem_id_keys = (normalized_sem_ids * self.sem_id_key_powers.view(1, 1, -1)).sum(dim=-1)

        lookup_indices = torch.searchsorted(self.token_lookup_keys, sem_id_keys)
        max_lookup_index = max(self.token_lookup_keys.numel() - 1, 0)
        lookup_indices_clamped = lookup_indices.clamp(max=max_lookup_index)
        matched = lookup_indices < self.token_lookup_keys.numel()
        if self.token_lookup_keys.numel() > 0:
            matched = matched & (self.token_lookup_keys[lookup_indices_clamped] == sem_id_keys)
        matched = matched & valid.all(dim=-1)

        item_ids = torch.zeros_like(sem_id_keys, dtype=torch.long)
        if matched.any() and self.token_lookup_group_item_ids.numel() > 0:
            matched_lookup_indices = lookup_indices_clamped[matched]
            group_starts = self.token_lookup_group_offsets[matched_lookup_indices]
            group_ends = self.token_lookup_group_offsets[matched_lookup_indices + 1]
            group_sizes = group_ends - group_starts
            random_offsets = torch.floor(
                torch.rand(group_sizes.shape, device=item_ids.device) * group_sizes.to(dtype=torch.float32)
            ).to(dtype=torch.long)
            sampled_item_indices = group_starts + random_offsets
            item_ids[matched] = self.token_lookup_group_item_ids[sampled_item_indices]
        return item_ids

    def select_topk_unique_items(self, item_ids: torch.Tensor, topk: int) -> torch.Tensor:
        valid = item_ids > 0
        equality = item_ids.unsqueeze(2) == item_ids.unsqueeze(1)
        duplicate_from_previous = torch.tril(equality, diagonal=-1).any(dim=2)
        keep = valid & ~duplicate_from_previous
        keep_rank = keep.cumsum(dim=1)

        topk_item_ids = torch.zeros(item_ids.size(0), topk, dtype=torch.long, device=item_ids.device)
        selected = keep & (keep_rank <= topk)
        if selected.any():
            batch_idx, _ = selected.nonzero(as_tuple=True)
            topk_item_ids[batch_idx, keep_rank[selected] - 1] = item_ids[selected]
        return topk_item_ids

    def summarize_raw_candidate_stats(
        self,
        item_ids: torch.Tensor,
        topk: int,
    ) -> dict[str, torch.Tensor]:
        raw_topk_item_ids = item_ids[:, :topk]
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

    def summarize_semantic_candidate_stats(
        self,
        token_sequences: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return {
            "duplicate_count": torch.tensor(0.0, dtype=torch.float32, device=token_sequences.device),
            "invalid_count": torch.tensor(0.0, dtype=torch.float32, device=token_sequences.device),
            "candidate_count": torch.tensor(0.0, dtype=torch.float32, device=token_sequences.device),
        }

    def generate(
        self,
        batch: dict,
        n_return_sequences: int = 1,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        split = batch.get("split", "test")
        num_beams = self.val_num_beams if split == "val" else self.num_beams
        num_beams = max(num_beams, n_return_sequences)
        beam_token_sequences = self.beam_search(batch, n_return_sequences, num_beams=num_beams)
        if self.eval_protocol == "official":
            if return_diagnostics:
                diagnostics = self.summarize_semantic_candidate_stats(beam_token_sequences)
                return beam_token_sequences, diagnostics
            return beam_token_sequences

        beam_item_ids = self.map_token_sequences_to_item_ids(beam_token_sequences)
        topk_item_ids = self.select_topk_unique_items(beam_item_ids, n_return_sequences)
        if return_diagnostics:
            diagnostics = self.summarize_raw_candidate_stats(beam_item_ids, n_return_sequences)
            return topk_item_ids, diagnostics
        return topk_item_ids

    def beam_search(self, batch: dict, num_return_sequences: int = 1, num_beams: int = 1) -> torch.Tensor:
        if num_beams < num_return_sequences:
            raise ValueError(f"num_beams={num_beams} must be >= num_return_sequences={num_return_sequences}")

        input_ids = self.item_id_to_tokens[batch["input_ids"]].reshape(batch["input_ids"].shape[0], -1)
        attention_mask = input_ids != 0

        batch_size = input_ids.shape[0]
        n_digit = self.tokenizer.n_digit
        input_ids, attention_mask, beam_scores, beam_idx_offset = self.prepare_beam_search_inputs(
            input_ids,
            attention_mask,
            batch_size,
            num_beams,
        )

        num_transfer_tokens = max(1, n_digit // self.gen_steps)
        num_transferred = 0
        for step_idx in range(self.gen_steps):
            if step_idx == self.gen_steps - 1:
                num_transfer_tokens = n_digit - num_transferred

            outputs = self.llada_forward(input_ids=input_ids, attention_mask=attention_mask.long())
            logits = outputs.logits / self.temperature
            transfer_index = self.get_transfer_index(input_ids, logits, num_transfer_tokens)

            for transfer_slot in range(num_transfer_tokens):
                input_ids, beam_scores = self.beam_search_step(
                    logits,
                    input_ids,
                    transfer_index[:, transfer_slot],
                    beam_scores,
                    beam_idx_offset,
                    batch_size,
                    num_beams,
                )

            num_transferred += num_transfer_tokens

        selection_mask = torch.zeros(batch_size, num_beams, dtype=torch.bool, device=input_ids.device)
        selection_mask[:, :num_return_sequences] = True
        label_ids = input_ids[:, -n_digit:]
        return label_ids[selection_mask.view(-1), :].reshape(-1, num_return_sequences, n_digit)

    def beam_search_step(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        transfer_index: torch.Tensor,
        beam_scores: torch.Tensor,
        beam_idx_offset: torch.Tensor,
        batch_size: int,
        num_beams: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if batch_size * num_beams != logits.shape[0]:
            raise ValueError("Beam search shape mismatch.")

        vocab_size = logits.shape[-1]
        next_token_logits = logits.gather(
            index=transfer_index.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, vocab_size),
            dim=1,
        ).squeeze(1)
        next_token_scores = F.log_softmax(next_token_logits, dim=-1)

        history_len = input_ids.shape[1] - self.tokenizer.n_digit
        valid_tokens = self.pos_valid_tokens[transfer_index - history_len]
        valid_tokens = valid_tokens.masked_fill(valid_tokens == 0, self.mask_token_id)

        next_token_scores = next_token_scores.gather(index=valid_tokens, dim=1)
        next_token_scores = next_token_scores.masked_fill(valid_tokens == self.mask_token_id, float("-inf"))
        vocab_size = next_token_scores.shape[-1]

        next_token_scores = next_token_scores + beam_scores[:, None].expand_as(next_token_scores)
        next_token_scores = next_token_scores.view(batch_size, num_beams * vocab_size)
        next_token_scores, next_tokens = torch.topk(
            next_token_scores,
            2 * num_beams,
            dim=1,
            largest=True,
            sorted=True,
        )

        next_indices = torch.div(next_tokens, vocab_size, rounding_mode="floor")
        next_tokens = next_tokens % vocab_size

        beam_scores = next_token_scores[:, :num_beams].reshape(-1)
        beam_next_tokens = next_tokens[:, :num_beams].reshape(-1)
        beam_idx = next_indices[:, :num_beams].reshape(-1)

        input_ids = input_ids[beam_idx + beam_idx_offset]
        transfer_index = transfer_index[beam_idx + beam_idx_offset]

        valid_tokens = self.pos_valid_tokens[transfer_index - history_len]
        beam_next_tokens = valid_tokens.gather(index=beam_next_tokens.unsqueeze(1), dim=1).squeeze(1)
        row_idx = torch.arange(input_ids.shape[0], device=input_ids.device)
        input_ids[row_idx, transfer_index] = beam_next_tokens
        return input_ids, beam_scores

    def prepare_beam_search_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        batch_size: int,
        num_beams: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = input_ids.device
        beam_label_ids = torch.full(
            (batch_size * num_beams, self.tokenizer.n_digit),
            fill_value=self.mask_token_id,
            device=device,
            dtype=torch.long,
        )
        input_ids = input_ids.repeat_interleave(num_beams, dim=0)
        all_input_ids = torch.cat([input_ids, beam_label_ids], dim=-1)

        beam_label_attention_mask = torch.ones_like(beam_label_ids, dtype=torch.long, device=device)
        attention_mask = attention_mask.repeat_interleave(num_beams, dim=0)
        all_attention_mask = torch.cat([attention_mask, beam_label_attention_mask], dim=-1)

        beam_scores = torch.zeros((batch_size, num_beams), dtype=torch.float, device=device)
        beam_scores[:, 1:] = -1e9
        initial_beam_scores = beam_scores.view(batch_size * num_beams)
        beam_idx_offset = torch.arange(batch_size, device=device).repeat_interleave(num_beams) * num_beams
        return all_input_ids, all_attention_mask, initial_beam_scores, beam_idx_offset
