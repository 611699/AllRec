from typing import Callable, List, Optional
import math
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import LogitsProcessor, T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


@dataclass
class OMGModelOutput:
    loss: torch.Tensor
    logits: torch.Tensor


class ReasonResidualBlock(nn.Module):
    def __init__(self, input_size, output_size, dropout_rate=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(input_size)
        self.linear = nn.Linear(input_size, output_size)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)

        torch.nn.init.zeros_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)

    def forward(self, hidden_state):
        residual = hidden_state
        hidden_state = self.norm(hidden_state)
        hidden_state = self.linear(hidden_state)
        hidden_state = self.act(hidden_state)
        hidden_state = self.dropout(hidden_state)
        return hidden_state + residual


class SemanticIdLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        n_codebooks: int,
        prefix_allowed_tokens_fn: Callable[[torch.Tensor], torch.Tensor],
        codebook_size: int = 256,
    ):
        self.n_codebooks = n_codebooks
        self._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        self.codebook_size = codebook_size
        self.decoder_prefix_length = 1

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        current_length = input_ids.shape[1]
        log_probs = F.log_softmax(scores, dim=-1)
        token_mask = torch.full_like(log_probs, -1_000_000)

        if current_length <= self.n_codebooks:
            token_start = self.codebook_size * (current_length - 1) + 1
            token_end = self.codebook_size * current_length + 1
            token_mask[:, token_start:token_end] = 0
        else:
            token_start = self.codebook_size * (current_length - 1) + 1
            token_mask[:, token_start:] = 0

        if current_length > self.decoder_prefix_length:
            valid_prefix_mask = self._prefix_allowed_tokens_fn(
                input_ids[:, self.decoder_prefix_length:]
            )
            token_mask[~valid_prefix_mask] = -1_000_000

        return log_probs + token_mask


class OMG(AbstractModel):
    """
    同时融合行为 item embedding, 语义 token 和可选 reason 分支的生成式顺序推荐模型.
    """
    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer
    ):
        self._reject_deprecated_rl_config(config)
        super(OMG, self).__init__(config, dataset, tokenizer)

        self.register_buffer(
            "item_token_ids",
            self._build_item_token_ids(),
            persistent=False,
        )
        self.item_embedding = nn.Embedding(
            num_embeddings=self.dataset.n_items,
            embedding_dim=self.config["d_model"],
            padding_idx=0,
        ).to(self.config["device"])

        t5config = T5Config(
            vocab_size=tokenizer.vocab_size,
            d_model=config["d_model"],
            d_kv=config["d_kv"],
            d_ff=config["d_ff"],
            num_layers=config["num_layers"],
            num_decoder_layers=config["num_decoder_layers"],
            num_heads=config["num_heads"],
            dropout_rate=config["dropout_rate"],
            layer_norm_epsilon=config["layer_norm_epsilon"],
            initializer_factor=config["initializer_factor"],
            feed_forward_proj=config["feed_forward_proj"],
            is_encoder_decoder=True,
            use_cache=config["use_cache"],
            eos_token_id=tokenizer.eos_token,
            pad_token_id=tokenizer.pad_token,
        )

        self.num_beams = config["num_beams"]
        self.t5 = T5ForConditionalGeneration(t5config)
        self.semantic_id_logits_processor = SemanticIdLogitsProcessor(
            n_codebooks=config["n_codebook"],
            prefix_allowed_tokens_fn=tokenizer.exists_prefix,
            codebook_size=tokenizer.codebook_size,
        )
        self.cross_entropy_loss = nn.CrossEntropyLoss()
        
        self.num_reason_steps = (
            int(config["n_reason"])
            if bool(config.get("use_reason", True))
            else 0
        )
        if self.num_reason_steps > 0:
            self.reason_blocks = nn.ModuleList([
                ReasonResidualBlock(
                    self.config["d_model"],
                    self.config["d_model"],
                    self.config["reason_dropout_rate"],
                )
                for _ in range(2)
            ])
            self.reason_cross_entropy = nn.CrossEntropyLoss(reduction="none")
        
            self.register_buffer(
                "reason_semantic_weights",
                torch.tensor(
                    [
                        self._compute_reason_semantic_weight(
                            config["tau"],
                            config["alpha"],
                            self.num_reason_steps,
                            step_index + 1,
                        )
                        for step_index in range(self.num_reason_steps)
                    ],
                    dtype=torch.float32,
                ),
                persistent=False,
            )

        self.rl_filter_mode = config["rl_filter_mode"]
        self.rl_filter_ratio = config["rl_filter_ratio"]
        self.rl_use_similarity_reward = config["rl_reward_similarity"]
        self.rl_use_entropy_reward = config["rl_reward_entropy"]
        self.use_item_embedding = config.get("use_item_embedding", True)

    @staticmethod
    def _reject_deprecated_rl_config(config: dict) -> None:
        deprecated_keys = {
            "filter_mode": "rl_filter_mode",
            "filter_ratio": "rl_filter_ratio",
            "reward_1": "rl_reward_similarity",
            "reward_2": "rl_reward_entropy",
            "dapo": "rl_dapo",
            "gspo": "rl_gspo",
        }
        used_keys = [key for key in deprecated_keys if key in config]
        if used_keys:
            replacements = ", ".join(
                f"{key} -> {deprecated_keys[key]}" for key in used_keys
            )
            raise ValueError(
                "OMG no longer supports deprecated RL config keys: "
                f"{', '.join(used_keys)}. Use {replacements}."
            )

    @staticmethod
    def _compute_reason_semantic_weight(
        initial_weight: float,
        decay_rate: float,
        num_reason_steps: int,
        step_number: int,
    ) -> float:
        return initial_weight * (decay_rate ** (num_reason_steps - step_number))

    def _build_item_token_ids(self) -> torch.Tensor:
        item_token_ids = torch.zeros(
            (self.dataset.n_items, self.config["n_codebook"]),
            dtype=torch.long,
        )
        for raw_item_id, semantic_tokens in self.tokenizer.item2tokens.items():
            internal_item_id = self.dataset.item2id[raw_item_id]
            item_token_ids[internal_item_id] = torch.tensor(
                semantic_tokens,
                dtype=torch.long,
            )
        return item_token_ids

    def _map_semantic_tokens_to_item_ids(
        self,
        semantic_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        num_items, num_codebooks = self.item_token_ids.shape
        batch_size, generated_codebooks = semantic_token_ids.shape
        if generated_codebooks != num_codebooks:
            raise ValueError(
                "OMG generated semantic token length does not match the item token table: "
                f"{generated_codebooks} != {num_codebooks}."
            )

        token_matches = (
            semantic_token_ids.unsqueeze(1) == self.item_token_ids.unsqueeze(0)
        ).all(dim=2)

        # SID 冲突时保留官方适配前的随机选择行为。
        random_tiebreak_scores = (
            torch.rand((batch_size, num_items), device=semantic_token_ids.device) * 0.9 + 0.1
        )
        masked_scores = torch.where(
            token_matches,
            random_tiebreak_scores,
            torch.full_like(random_tiebreak_scores, -1.0),
        )

        item_ids = masked_scores.argmax(dim=1)
        has_match = token_matches.any(dim=1)
        item_ids = torch.where(
            has_match,
            item_ids,
            torch.zeros_like(item_ids),
        )
        return item_ids

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters()
                           if p.requires_grad)
        emb_params = sum(p.numel() for p in self.t5.get_input_embeddings().parameters() if p.requires_grad) + \
                    self.item_embedding.num_embeddings * self.item_embedding.embedding_dim
        return f'#Embedding parameters: {emb_params}\n' \
                f'#Non-embedding parameters: {total_params - emb_params}\n' \
                f'#Total trainable parameters: {total_params}\n'

    def get_item_embeddings(
        self,
        item_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if item_ids is None:
            item_ids = torch.arange(
                self.dataset.n_items,
                device=self.item_embedding.weight.device,
            ).unsqueeze(0)
            return self.get_item_embeddings(item_ids)

        semantic_token_ids = self.item_token_ids[item_ids]
        semantic_token_embeddings = self.t5.get_input_embeddings()(semantic_token_ids)

        if not self.use_item_embedding:
            return semantic_token_embeddings.mean(dim=2)

        behavior_embeddings = self.item_embedding(item_ids).unsqueeze(2)
        combined_embeddings = torch.cat(
            [behavior_embeddings, semantic_token_embeddings],
            dim=2,
        )
        return combined_embeddings.mean(dim=2)

    def forward(self, batch: dict, mode: Optional[str] = None) -> torch.Tensor:
        if mode == "rl_logits":
            return self.get_per_token_logits(
                input_ids=batch["input_ids"],
                output_ids=batch["output_ids"],
                attention_mask=batch["attention_mask"],
                seq_lens=batch["seq_lens"],
            )

        input_item_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        seq_lens = batch["seq_lens"]
        flattened_labels = batch["labels"].view(-1)
        valid_label_mask = flattened_labels != self.tokenizer.ignored_label
        target_item_ids = flattened_labels[valid_label_mask]

        batch_size = input_item_ids.shape[0]
        if target_item_ids.numel() != batch_size:
            raise ValueError(
                "OMG supervised training expects exactly one valid target item "
                f"per sample, but received {target_item_ids.numel()} targets "
                f"for batch size {batch_size}."
            )
        encoder_input_embeddings = self.get_item_embeddings(input_item_ids)
        target_semantic_token_ids = self.item_token_ids[target_item_ids]

        bos_token_ids = torch.tensor(
            [self.tokenizer.bos_token],
            device=input_item_ids.device,
        )
        bos_embedding = self.t5.get_input_embeddings()(bos_token_ids)
        bos_embedding = bos_embedding.unsqueeze(0).expand(batch_size, -1, -1)
        target_token_embeddings = self.t5.get_input_embeddings()(
            target_semantic_token_ids
        )
        decoder_input_embeddings = torch.cat(
            [bos_embedding, target_token_embeddings],
            dim=1,
        )

        decoder_target_token_ids = torch.cat(
            [
                target_semantic_token_ids,
                torch.full(
                    (batch_size, 1),
                    self.tokenizer.ignored_label,
                    dtype=torch.long,
                    device=target_semantic_token_ids.device,
                ),
            ],
            dim=1,
        )

        encoder = self.t5.get_encoder()
        encoder_outputs = encoder(
            inputs_embeds=encoder_input_embeddings,
            attention_mask=attention_mask,
            return_dict=True,
        )

        encoder_hidden_states = encoder_outputs.last_hidden_state
        sequence_representation = self._gather_sequence_output(
            encoder_hidden_states,
            seq_lens - 1,
        )

        reason_states = None
        if self.num_reason_steps > 0:
            reason_states = torch.stack(
                self._generate_reason_states(sequence_representation),
                dim=1,
            )
            encoder_last_hidden_state = torch.cat(
                [encoder_hidden_states, reason_states],
                dim=1,
            )
            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones(
                        (batch_size, self.num_reason_steps),
                        device=input_item_ids.device,
                        dtype=attention_mask.dtype,
                    ),
                ],
                dim=1,
            )
        else:
            encoder_last_hidden_state = encoder_hidden_states

        decoder = self.t5.get_decoder()
        decoder_outputs = decoder(
            inputs_embeds=decoder_input_embeddings,
            encoder_hidden_states=encoder_last_hidden_state,
            encoder_attention_mask=attention_mask,
            return_dict=True,
        )

        all_item_embeddings = self.get_item_embeddings().squeeze(0)
        reason_loss = sequence_representation.new_zeros(())
        if reason_states is not None:
            first_codebook_embeddings = self.t5.lm_head.weight[
                1:self.config["codebook_size"] + 1
            ]
            reason_collaborative_logits = torch.matmul(
                reason_states,
                all_item_embeddings.T,
            ).view(-1, self.dataset.n_items)
            reason_semantic_logits = torch.matmul(
                reason_states,
                first_codebook_embeddings.T,
            ).view(-1, self.config["codebook_size"])

            reason_target_item_ids = target_item_ids.repeat_interleave(
                self.num_reason_steps
            )
            reason_target_first_tokens = target_semantic_token_ids[:, 0].repeat_interleave(
                self.num_reason_steps
            )
            semantic_weights = torch.repeat_interleave(
                self.reason_semantic_weights.unsqueeze(0),
                repeats=batch_size,
                dim=0,
            ).view(-1)

            collaborative_reason_loss = self.reason_cross_entropy(
                reason_collaborative_logits,
                reason_target_item_ids,
            )
            semantic_reason_loss = self.reason_cross_entropy(
                reason_semantic_logits,
                reason_target_first_tokens - 1,
            )
            reason_loss = (
                collaborative_reason_loss * (1.0 - semantic_weights)
                + semantic_reason_loss * semantic_weights
            ).mean()

        scaled_sequence_representation = sequence_representation * (
            self.config["d_model"] ** -0.5
        )
        item_logits = torch.matmul(
            scaled_sequence_representation,
            all_item_embeddings.T,
        )
        collaborative_loss = self.cross_entropy_loss(
            item_logits,
            target_item_ids,
        )

        if self.t5.config.tie_word_embeddings:
            decoder_hidden_states = decoder_outputs.last_hidden_state * (
                self.config["d_model"] ** -0.5
            )
        else:
            decoder_hidden_states = decoder_outputs.last_hidden_state
        semantic_token_logits = self.t5.lm_head(decoder_hidden_states)
        semantic_loss = self.cross_entropy_loss(
            semantic_token_logits.view(-1, semantic_token_logits.shape[-1]),
            decoder_target_token_ids.view(-1),
        )

        total_loss = semantic_loss + 0.01 * collaborative_loss + 0.001 * reason_loss
        return OMGModelOutput(loss=total_loss, logits=semantic_token_logits)


    def generate(
        self,
        batch,
        n_return_sequences: int = 1,
        return_intermediate_outputs: bool = False,
        return_similarity_scores: bool = True,
        return_encoder_item_logits: bool = True,
        return_full_item_scores: bool = True,
        target_item_ids: Optional[torch.Tensor] = None,
    ):
        input_item_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        seq_lens = batch["seq_lens"]
        batch_size = input_item_ids.shape[0]
        encoder_input_embeddings = self.get_item_embeddings(input_item_ids)

        encoder = self.t5.get_encoder()
        encoder_outputs = encoder(
            inputs_embeds=encoder_input_embeddings,
            attention_mask=attention_mask,
            return_dict=True,
        )

        encoder_hidden_states = encoder_outputs.last_hidden_state
        sequence_representation = self._gather_sequence_output(
            encoder_hidden_states,
            seq_lens - 1,
        )

        if self.num_reason_steps > 0:
            reason_states = torch.stack(
                self._generate_reason_states(sequence_representation),
                dim=1,
            )
            encoder_hidden_states = torch.cat(
                [encoder_hidden_states, reason_states],
                dim=1,
            )
            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones(
                        (batch_size, self.num_reason_steps),
                        device=input_item_ids.device,
                        dtype=attention_mask.dtype,
                    ),
                ],
                dim=1,
            )
        encoder_outputs = BaseModelOutput(
            last_hidden_state=encoder_hidden_states
        )

        generation_num_beams = max(self.num_beams, n_return_sequences)
        generated_token_ids_with_bos = self.t5.generate(
            encoder_outputs=encoder_outputs,
            attention_mask=attention_mask,
            max_length=self.config["n_codebook"] + 1,
            num_beams=generation_num_beams,
            num_return_sequences=n_return_sequences,
            logits_processor=[self.semantic_id_logits_processor],
            decoder_start_token_id=self.tokenizer.bos_token,
        )
        generated_semantic_token_ids = generated_token_ids_with_bos[:, 1:]
        generated_item_ids = self._map_semantic_tokens_to_item_ids(
            generated_semantic_token_ids
        ).view(-1, n_return_sequences)

        if return_intermediate_outputs:
            similarity_scores = None
            encoder_item_logits = None
            generated_item_embeddings = None
            all_item_embeddings = None

            if return_similarity_scores:
                generated_item_embeddings = self.get_item_embeddings(
                    generated_item_ids
                )
                if return_full_item_scores:
                    all_item_embeddings = self.get_item_embeddings().squeeze(0)
                    similarity_scores = torch.matmul(
                        generated_item_embeddings,
                        all_item_embeddings.T,
                    )
                    similarity_scores = similarity_scores.view(
                        -1,
                        all_item_embeddings.shape[0],
                    )
                else:
                    if target_item_ids is None:
                        raise ValueError(
                            "target_item_ids is required when return_full_item_scores=False."
                        )
                    target_item_embeddings = self.get_item_embeddings(
                        target_item_ids.view(-1, 1)
                    ).squeeze(1)
                    target_item_embeddings = torch.repeat_interleave(
                        target_item_embeddings,
                        repeats=n_return_sequences,
                        dim=0,
                    )
                    generated_item_embeddings = generated_item_embeddings.reshape(
                        -1,
                        generated_item_embeddings.shape[-1],
                    )
                    similarity_scores = (
                        generated_item_embeddings * target_item_embeddings
                    ).sum(dim=1)

            if return_encoder_item_logits:
                if all_item_embeddings is None:
                    all_item_embeddings = self.get_item_embeddings().squeeze(0)
                encoder_item_logits = torch.matmul(
                    sequence_representation * (self.config["d_model"] ** -0.5),
                    all_item_embeddings.T,
                )
                encoder_item_logits = torch.repeat_interleave(
                    encoder_item_logits,
                    repeats=n_return_sequences,
                    dim=0,
                )
            return (
                generated_token_ids_with_bos,
                similarity_scores,
                encoder_item_logits,
            )
        return generated_item_ids


    def get_per_token_logits(
        self,
        input_ids: torch.Tensor,
        output_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = input_ids.shape[0]
        output_batch_size, _ = output_ids.shape
        if output_batch_size % batch_size != 0:
            raise ValueError(
                f"OMG RL output batch size {output_batch_size} must be a multiple "
                f"of input batch size {batch_size}."
            )
        n_return_sequences = output_batch_size // batch_size

        encoder_input_embeddings = self.get_item_embeddings(input_ids)
        decoder_input_embeddings = self.t5.get_input_embeddings()(output_ids)

        encoder = self.t5.get_encoder()
        encoder_outputs = encoder(
            inputs_embeds=encoder_input_embeddings,
            attention_mask=attention_mask,
            return_dict=True,
        )
        encoder_hidden_states = encoder_outputs.last_hidden_state
        sequence_representation = self._gather_sequence_output(
            encoder_hidden_states,
            seq_lens - 1,
        )

        if self.num_reason_steps > 0:
            reason_states = torch.stack(
                self._generate_reason_states(sequence_representation),
                dim=1,
            )
            encoder_hidden_states = torch.cat(
                [encoder_hidden_states, reason_states],
                dim=1,
            )
            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones(
                        (batch_size, self.num_reason_steps),
                        device=attention_mask.device,
                        dtype=attention_mask.dtype,
                    ),
                ],
                dim=1,
            )

        encoder_hidden_states = torch.repeat_interleave(
            encoder_hidden_states,
            repeats=n_return_sequences,
            dim=0,
        )
        attention_mask = torch.repeat_interleave(
            attention_mask,
            repeats=n_return_sequences,
            dim=0,
        )

        decoder = self.t5.get_decoder()
        decoder_outputs = decoder(
            inputs_embeds=decoder_input_embeddings,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=attention_mask,
            return_dict=True,
        )

        if self.t5.config.tie_word_embeddings:
            decoder_hidden_states = decoder_outputs.last_hidden_state * (
                self.config["d_model"] ** -0.5
            )
        else:
            decoder_hidden_states = decoder_outputs.last_hidden_state
        return self.t5.lm_head(decoder_hidden_states)


    def filter_rl_training_samples(self, training_dataset):
        filter_mode = self.rl_filter_mode
        if filter_mode in (None, "none", "None", False):
            return training_dataset

        max_samples = self.config.get("rl_filter_max_samples")
        if filter_mode == "random":
            shuffled_dataset = training_dataset.shuffle(
                seed=self.config.get("rand_seed", 2026)
            )
            if max_samples is None:
                max_samples = 20000
            return shuffled_dataset.select(
                range(min(int(max_samples), len(shuffled_dataset)))
            )

        if filter_mode != "semantic_correlation":
            raise ValueError("OMG rl_filter_mode must be one of: none, random, semantic_correlation.")

        # 筛选分数取决于首位语义编码，同名 SID 重新生成后也要核对。
        sid_name = os.path.splitext(os.path.basename(self.tokenizer.semantic_id_path))[0]
        cache_dir = os.path.join(self.dataset.processed_dir, "OMG", "rl_filter", sid_name)
        item_tokens = self.item_token_ids.detach().cpu()
        first_tokens = item_tokens[:, 0].contiguous()
        os.makedirs(cache_dir, exist_ok=True)
        cache_signature = (
            f"{self.config.get('tokenizer_datasets_mode', 'unknown')}"
            f"_seq{self.config.get('max_item_seq_len', 'unknown')}"
            f"_min{self.config.get('rl_filter_min_seq_len', 5)}"
        )
        cache_path = os.path.join(
            cache_dir,
            f"semantic_correlation_{cache_signature}"
            f"_len{len(training_dataset)}.pt",
        )

        semantic_correlations = None
        if os.path.exists(cache_path):
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
            if (
                isinstance(cached, dict)
                and cached.get("dataset_len") == len(training_dataset)
                and torch.is_tensor(cached.get("first_tokens"))
                and torch.equal(cached["first_tokens"], first_tokens)
                and torch.is_tensor(cached.get("correlations"))
                and cached["correlations"].shape == (len(training_dataset),)
            ):
                semantic_correlations = cached.get("correlations")
                self.log(f"[OMG RL] Loaded semantic-correlation filter cache: {cache_path}")

        if semantic_correlations is None:
            correlation_values = []
            ignored_label = self.tokenizer.ignored_label
            for sample_index in range(len(training_dataset)):
                sample = training_dataset[sample_index]
                input_ids = torch.as_tensor(sample["input_ids"], dtype=torch.long)
                labels = torch.as_tensor(sample["labels"], dtype=torch.long)
                if labels.ndim == 0:
                    target_item_id = labels
                else:
                    valid_labels = labels[labels != ignored_label]
                    target_item_id = (
                        valid_labels[-1]
                        if valid_labels.numel() > 0
                        else torch.tensor(0)
                    )
                valid_input = input_ids[input_ids != 0]
                if valid_input.numel() == 0 or target_item_id.item() <= 0:
                    correlation_values.append(1.0)
                    continue
                seq_first_tokens = item_tokens[valid_input, 0]
                target_first_token = item_tokens[target_item_id, 0]
                semantic_correlation = (
                    (seq_first_tokens == target_first_token)
                    .float()
                    .mean()
                    .item()
                )
                seq_len = int(sample["seq_lens"])
                if seq_len < int(self.config.get("rl_filter_min_seq_len", 5)):
                    semantic_correlation = 1.0
                correlation_values.append(semantic_correlation)
            semantic_correlations = torch.tensor(
                correlation_values,
                dtype=torch.float32,
            )
            torch.save(
                {
                    "dataset_len": len(training_dataset),
                    "first_tokens": first_tokens,
                    "correlations": semantic_correlations,
                },
                cache_path,
            )
            self.log(f"[OMG RL] Saved semantic-correlation filter cache: {cache_path}")

        correlation_threshold = torch.quantile(
            semantic_correlations,
            float(self.rl_filter_ratio),
        )
        selected_indices = torch.arange(len(training_dataset))[
            semantic_correlations <= correlation_threshold
        ].tolist()
        if max_samples is not None:
            selected_indices = selected_indices[: int(max_samples)]
        self.log(
            f"[OMG RL] Filtered train samples by semantic correlation: "
            f"{len(selected_indices)}/{len(training_dataset)}, "
            f"threshold={correlation_threshold.item():.6f}"
        )
        return training_dataset.select(selected_indices)


    @property
    def rl_reward_functions(self):
        reward_functions = []
        if self.rl_use_similarity_reward:
            reward_functions.append(self.similarity_reward_function)
        if self.rl_use_entropy_reward:
            reward_functions.append(self.entropy_reward_function)
        if not reward_functions:
            raise ValueError("OMG RL requires at least one reward: enable rl_reward_similarity or rl_reward_entropy.")
        return tuple(reward_functions)


    @property
    def rl_reward_weights(self):
        return self.config.get("rl_reward_weights")


    def similarity_reward_function(
        self,
        item_scores: torch.Tensor,
        target_item_ids: torch.Tensor,
    ) -> torch.Tensor:
        if item_scores.ndim == 1:
            return item_scores
        return torch.gather(
            item_scores,
            dim=1,
            index=target_item_ids.unsqueeze(1),
        ).squeeze(1)


    def entropy_reward_function(
        self,
        generated_token_ids: torch.Tensor,
        encoder_item_logits: torch.Tensor,
    ) -> torch.Tensor:
        first_semantic_token_ids = generated_token_ids[:, 1]
        semantic_entropy, num_generations = self.compute_semantic_entropy(
            first_semantic_token_ids
        )
        behavior_entropy, num_behavior_groups = self.compute_behavior_entropy(
            encoder_item_logits
        )
        normalized_semantic_entropy = semantic_entropy / math.log(
            max(num_generations, 2)
        )
        normalized_behavior_entropy = behavior_entropy / math.log(
            max(num_behavior_groups, 2)
        )
        reward = -torch.abs(normalized_behavior_entropy - normalized_semantic_entropy)
        return (
            reward - reward.mean()
        ) / (reward.std(unbiased=False) + 1e-4)


    def compute_semantic_entropy(
        self,
        first_semantic_token_ids: torch.Tensor,
    ):
        n_generations = int(self.config.get("rl_num_generations", 1))
        first_semantic_token_ids = first_semantic_token_ids.view(
            -1,
            n_generations,
        )
        counts = torch.zeros(
            first_semantic_token_ids.shape[0],
            self.tokenizer.codebook_size,
            device=first_semantic_token_ids.device,
        )
        ones = torch.ones_like(first_semantic_token_ids, dtype=torch.float)
        counts.scatter_add_(1, first_semantic_token_ids - 1, ones)
        probs = counts / counts.sum(dim=1, keepdim=True).clamp(min=1e-12)
        probs = probs.clamp(min=1e-12)
        entropy = -(probs * torch.log(probs)).sum(dim=1)
        return entropy, n_generations


    def compute_behavior_entropy(self, encoder_item_logits: torch.Tensor):
        n_generations = int(self.config.get("rl_num_generations", 1))
        item_logits = encoder_item_logits[::n_generations, 1:]
        item_probabilities = F.softmax(item_logits, dim=-1)
        all_first_semantic_token_ids = self.item_token_ids[1:, 0]
        counts = torch.zeros(
            item_logits.shape[0],
            self.tokenizer.codebook_size,
            device=item_logits.device,
        )
        counts.scatter_add_(
            1,
            all_first_semantic_token_ids.unsqueeze(0).repeat(
                item_logits.shape[0],
                1,
            ) - 1,
            item_probabilities,
        )
        semantic_group_probabilities = counts.clamp(min=1e-12)
        entropy = -(
            semantic_group_probabilities
            * torch.log(semantic_group_probabilities)
        ).sum(dim=1)
        num_semantic_groups = torch.unique(
            all_first_semantic_token_ids
        ).numel()
        return entropy, num_semantic_groups

    @staticmethod
    def _gather_sequence_output(
        encoder_hidden_states: torch.Tensor,
        sequence_positions: torch.Tensor,
    ) -> torch.Tensor:
        gather_indices = sequence_positions.view(-1, 1, 1).expand(
            -1,
            1,
            encoder_hidden_states.shape[-1],
        )
        return encoder_hidden_states.gather(
            dim=1,
            index=gather_indices,
        ).squeeze(1)

    @torch._dynamo.disable(recursive=False)
    def _generate_reason_states(
        self,
        sequence_representation: torch.Tensor,
    ) -> List[torch.Tensor]:
        current_reason_state = sequence_representation
        reason_states = []
        for _ in range(self.num_reason_steps):
            current_reason_state = self._advance_reason_state(
                current_reason_state,
                sequence_representation,
            )
            reason_states.append(current_reason_state)
        return reason_states

    def _advance_reason_state(
        self,
        reason_state: torch.Tensor,
        sequence_representation: torch.Tensor,
    ) -> torch.Tensor:
        reason_state = reason_state + sequence_representation
        for reason_block in self.reason_blocks:
            reason_state = reason_block(reason_state)
        return reason_state
