"""A pure causal T5 decoder for the TIGER architecture comparison."""

import copy
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, LogitsProcessor, T5Config
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.t5.modeling_t5 import T5PreTrainedModel, T5Stack

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


class DecoderOnlyConstrainedLogitsProcessor(LogitsProcessor):
    """Apply TIGER's SID constraints only after the decoder prompt."""

    def __init__(
        self,
        prompt_length: int,
        n_codebooks: int,
        prefix_allowed_tokens_fn: Callable[[torch.Tensor], torch.Tensor],
        codebook_size: int,
    ):
        self.prompt_length = int(prompt_length)
        self.n_codebooks = int(n_codebooks)
        self.prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        self.codebook_size = int(codebook_size)

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        target_prefix_length = input_ids.size(1) - self.prompt_length
        if not 0 <= target_prefix_length < self.n_codebooks:
            raise ValueError(
                "Unexpected generated target-prefix length: "
                f"{target_prefix_length}."
            )

        scores = F.log_softmax(scores, dim=-1)
        mask = torch.full_like(scores, -1_000_000)

        # Match TIGER's codebook ranges exactly.  At the final SID position,
        # TIGER admits the vocabulary tail, including EOS.
        virtual_tiger_length = target_prefix_length + 1
        start = self.codebook_size * (virtual_tiger_length - 1) + 1
        if virtual_tiger_length < self.n_codebooks:
            end = self.codebook_size * virtual_tiger_length + 1
            mask[:, start:end] = 0
        else:
            mask[:, start:] = 0

        if target_prefix_length > 0:
            target_prefix = input_ids[:, self.prompt_length:]
            valid_prefix = self.prefix_allowed_tokens_fn(target_prefix)
            if valid_prefix.ndim != 1 or valid_prefix.size(0) != input_ids.size(0):
                raise ValueError(
                    "prefix_allowed_tokens_fn must return a [batch] bool tensor."
                )
            mask[~valid_prefix] = -1_000_000

        return scores + mask


class T5DecoderOnlyForCausalLM(T5PreTrainedModel, GenerationMixin):
    """T5 causal stack with no encoder and no cross-attention parameters."""

    main_input_name = "input_ids"
    _tied_weights_keys = {
        "lm_head.weight": "decoder.embed_tokens.weight",
    }

    def __init__(self, config: T5Config):
        decoder_config = copy.deepcopy(config)
        decoder_config.is_decoder = True
        decoder_config.is_encoder_decoder = False
        super().__init__(decoder_config)

        self.model_dim = decoder_config.d_model
        self.decoder = T5Stack(decoder_config)
        for block in self.decoder.block:
            # T5 creates cross-attention whenever is_decoder=True.  Removing
            # the middle layer keeps causal masking while eliminating every
            # cross-attention parameter from the comparison model.
            if len(block.layer) != 3:
                raise RuntimeError("Unexpected T5 decoder block structure.")
            del block.layer[1]
        self.lm_head = nn.Linear(
            decoder_config.d_model,
            decoder_config.vocab_size,
            bias=False,
        )
        self.post_init()
        self.tie_weights()

    def get_input_embeddings(self):
        return self.decoder.embed_tokens

    def set_input_embeddings(self, new_embeddings):
        self.decoder.set_input_embeddings(new_embeddings)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def _build_safe_causal_mask(
        self,
        attention_mask: Optional[torch.Tensor],
        query_length: int,
        past_key_values,
        cache_position: Optional[torch.LongTensor],
    ) -> Optional[torch.Tensor]:
        """Build a causal mask with finite left-padding query rows.

        A conventional 2D left-padding mask gives early padding queries no
        visible key at all.  Under CUDA autocast, those fully masked rows can
        produce NaNs that later contaminate valid tokens.  Padding queries are
        therefore allowed to attend only to themselves, while valid queries
        still cannot attend padding keys or future tokens.
        """
        if attention_mask is None or attention_mask.ndim == 4:
            return attention_mask
        if attention_mask.ndim != 2:
            raise ValueError(
                "attention_mask must have shape [B, K] or [B, 1, Q, K]."
            )

        batch_size, key_length = attention_mask.shape
        if cache_position is None:
            past_length = (
                past_key_values.get_seq_length()
                if past_key_values is not None
                else 0
            )
            query_positions = torch.arange(
                past_length,
                past_length + query_length,
                device=attention_mask.device,
            )
        else:
            query_positions = cache_position[-query_length:]
        if query_positions.numel() != query_length:
            raise ValueError(
                "cache_position does not match the current query length."
            )

        key_positions = torch.arange(
            key_length, device=attention_mask.device
        )
        allowed = (
            key_positions.view(1, 1, 1, key_length)
            <= query_positions.view(1, 1, query_length, 1)
        )
        allowed = allowed & attention_mask.to(dtype=torch.bool).view(
            batch_size, 1, 1, key_length
        )

        empty_queries = ~allowed.any(dim=-1, keepdim=True)
        query_key_match = (
            key_positions.view(1, 1, 1, key_length)
            == query_positions.view(1, 1, query_length, 1)
        )
        allowed = allowed | (empty_queries & query_key_match)

        mask_dtype = self.get_input_embeddings().weight.dtype
        safe_mask = torch.zeros(
            (batch_size, 1, query_length, key_length),
            dtype=mask_dtype,
            device=attention_mask.device,
        )
        return safe_mask.masked_fill(
            ~allowed, torch.finfo(mask_dtype).min
        )

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: int = 0,
        **kwargs,
    ):
        del kwargs
        return_dict = (
            return_dict
            if return_dict is not None
            else self.config.use_return_dict
        )
        if input_ids is not None:
            query_length = input_ids.size(1)
        elif inputs_embeds is not None:
            query_length = inputs_embeds.size(1)
        else:
            raise ValueError("input_ids or inputs_embeds must be provided.")
        safe_attention_mask = self._build_safe_causal_mask(
            attention_mask,
            query_length=query_length,
            past_key_values=past_key_values,
            cache_position=cache_position,
        )
        decoder_outputs = self.decoder(
            input_ids=input_ids,
            attention_mask=safe_attention_mask,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=False,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
        )
        hidden_states = decoder_outputs.last_hidden_state
        if self.config.tie_word_embeddings:
            hidden_states = hidden_states * (self.model_dim ** -0.5)

        if not isinstance(logits_to_keep, int) or logits_to_keep < 0:
            raise ValueError("logits_to_keep must be a non-negative integer.")
        if logits_to_keep > hidden_states.size(1):
            raise ValueError(
                "logits_to_keep cannot exceed the current sequence length: "
                f"{logits_to_keep} > {hidden_states.size(1)}."
            )
        # GenerationMixin detects this argument and automatically requests one
        # position during generation.  This avoids materializing a
        # [batch * beams, full_prompt, vocab] tensor for decoder-only prefill.
        # Training requests the minimal target window from the wrapper below.
        logit_hidden_states = (
            hidden_states[:, -logits_to_keep:, :]
            if logits_to_keep > 0
            else hidden_states
        )
        logits = self.lm_head(logit_hidden_states)

        loss = None
        if labels is not None:
            if labels.shape != hidden_states.shape[:2]:
                raise ValueError(
                    "labels must match the full input sequence shape, got "
                    f"{tuple(labels.shape)} and "
                    f"{tuple(hidden_states.shape[:2])}."
                )
            loss_labels = (
                labels[:, -logits_to_keep:]
                if logits_to_keep > 0
                else labels
            )
            if logits.size(1) < 2:
                raise ValueError(
                    "At least two logit positions are required for shifted "
                    "causal-LM loss."
                )
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = loss_labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if not return_dict:
            output = (
                logits,
                decoder_outputs.past_key_values,
                decoder_outputs.hidden_states,
            )
            return ((loss,) + output) if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=decoder_outputs.past_key_values,
            hidden_states=decoder_outputs.hidden_states,
        )


class TIGER_DecoderOnly(AbstractModel):
    """TIGER with all history SIDs in one causal decoder prompt."""

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        super().__init__(config, dataset, tokenizer)
        if config.get("tokenizer_datasets_mode") != "slide_window":
            raise ValueError(
                "TIGER_DecoderOnly supports only tokenizer_datasets_mode="
                "'slide_window'."
            )

        self.item_id2tokens = self._map_item_tokens().to(config["device"])
        self.num_beams = int(config["num_beams"])
        self.constrained_generation = bool(
            config.get("constrained_generation", False)
        )
        self.prompt_length = (
            1 + tokenizer.max_history_sequence_len * tokenizer.n_codebook
        )

        t5_config = T5Config(
            vocab_size=tokenizer.vocab_size,
            d_model=config["d_model"],
            d_kv=config["d_kv"],
            d_ff=config["d_ff"],
            num_layers=int(config["decoder_only_num_layers"]),
            num_decoder_layers=int(config["decoder_only_num_layers"]),
            num_heads=config["num_heads"],
            dropout_rate=config["dropout_rate"],
            layer_norm_epsilon=config["layer_norm_epsilon"],
            initializer_factor=config["initializer_factor"],
            feed_forward_proj=config["feed_forward_proj"],
            is_decoder=True,
            is_encoder_decoder=False,
            use_cache=config["use_cache"],
            tie_word_embeddings=True,
            bos_token_id=tokenizer.bos_token,
            eos_token_id=tokenizer.eos_token,
            pad_token_id=tokenizer.pad_token,
        )
        self.decoder_lm = T5DecoderOnlyForCausalLM(t5_config)
        self.gradient_checkpointing = bool(
            config.get("gradient_checkpointing", False)
        )
        if self.gradient_checkpointing:
            self.decoder_lm.gradient_checkpointing_enable()
        self.clp = DecoderOnlyConstrainedLogitsProcessor(
            prompt_length=self.prompt_length,
            n_codebooks=tokenizer.n_codebook,
            prefix_allowed_tokens_fn=tokenizer.exists_prefix,
            codebook_size=tokenizer.codebook_size,
        )
        self.log(
            "[TIGER_DecoderOnly] "
            f"layers={config['decoder_only_num_layers']}, "
            f"prompt_length={self.prompt_length}, "
            f"use_cache={bool(config['use_cache'])}, "
            f"gradient_checkpointing={self.gradient_checkpointing}, "
            f"constrained_generation={self.constrained_generation}"
        )

    def _map_item_tokens(self) -> torch.Tensor:
        item_id2tokens = torch.zeros(
            (self.dataset.n_items, self.config["n_codebook"]),
            dtype=torch.long,
        )
        for item, tokens in self.tokenizer.item2tokens.items():
            item_id2tokens[self.dataset.item2id[item]] = torch.as_tensor(
                tokens, dtype=torch.long
            )
        return item_id2tokens

    def _map_tokens_item(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.size(1) != self.tokenizer.n_codebook:
            raise ValueError(
                "Generated SID length does not match n_codebook: "
                f"{tokens.size(1)} != {self.tokenizer.n_codebook}."
            )
        matches = (
            tokens.unsqueeze(1) == self.item_id2tokens.unsqueeze(0)
        ).all(dim=2)
        random_scores = torch.rand(
            matches.shape, dtype=torch.float, device=tokens.device
        )
        item_ids = torch.where(
            matches,
            random_scores,
            torch.full_like(random_scores, -1.0),
        ).argmax(dim=1)
        return torch.where(
            matches.any(dim=1), item_ids, torch.zeros_like(item_ids)
        )

    def _extract_target_items(
        self,
        labels: torch.LongTensor,
        batch_size: int,
    ) -> torch.LongTensor:
        label_rows = labels.reshape(batch_size, -1)
        valid = label_rows != self.tokenizer.ignored_label
        valid_per_row = valid.sum(dim=1)
        if not torch.all(valid_per_row == 1):
            raise ValueError(
                "Sliding-window samples must contain exactly one target item "
                f"per row, got {valid_per_row.tolist()}."
            )
        positions = valid.long().argmax(dim=1)
        return label_rows.gather(1, positions.unsqueeze(1)).squeeze(1)

    def _build_prompt(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
    ):
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError(
                "input_ids and attention_mask must both have shape [B, L]."
            )
        if input_ids.size(1) != self.tokenizer.max_history_sequence_len:
            raise ValueError(
                "Sliding-window history length must match "
                "tokenizer.max_history_sequence_len: "
                f"{input_ids.size(1)} != "
                f"{self.tokenizer.max_history_sequence_len}."
            )
        valid_items = attention_mask.to(dtype=torch.bool)
        if not torch.all(valid_items.any(dim=1)):
            raise ValueError("Every sliding-window sample needs history items.")

        batch_size = input_ids.size(0)
        max_history_tokens = input_ids.size(1) * self.tokenizer.n_codebook
        history_tokens = self.item_id2tokens[input_ids].reshape(
            batch_size, max_history_tokens
        )
        history_mask = torch.repeat_interleave(
            valid_items,
            repeats=self.tokenizer.n_codebook,
            dim=1,
        )
        history_lengths = history_mask.sum(dim=1)
        source_ranks = history_mask.long().cumsum(dim=1) - 1

        prompt_ids = torch.full(
            (batch_size, max_history_tokens + 1),
            int(self.tokenizer.pad_token),
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        prompt_mask = torch.zeros_like(prompt_ids)
        batch_indices = torch.arange(
            batch_size, device=input_ids.device
        ).unsqueeze(1).expand_as(history_tokens)
        destination = (
            max_history_tokens + 1 - history_lengths.unsqueeze(1) + source_ranks
        )
        prompt_ids[
            batch_indices[history_mask], destination[history_mask]
        ] = history_tokens[history_mask]
        prompt_mask[
            batch_indices[history_mask], destination[history_mask]
        ] = 1

        bos_positions = max_history_tokens - history_lengths
        prompt_ids.scatter_(
            1,
            bos_positions.unsqueeze(1),
            int(self.tokenizer.bos_token),
        )
        prompt_mask.scatter_(1, bos_positions.unsqueeze(1), 1)
        return prompt_ids, prompt_mask

    def _build_training_sequence(self, batch: dict):
        input_ids = batch["input_ids"]
        prompt_ids, prompt_mask = self._build_prompt(
            input_ids, batch["attention_mask"]
        )
        target_items = self._extract_target_items(
            batch["labels"], batch_size=input_ids.size(0)
        )
        target_tokens = self.item_id2tokens[target_items]

        model_input_ids = torch.cat((prompt_ids, target_tokens), dim=1)
        model_attention_mask = torch.cat(
            (prompt_mask, torch.ones_like(target_tokens)), dim=1
        )
        labels = torch.full_like(
            model_input_ids, self.tokenizer.ignored_label
        )
        labels[:, -self.tokenizer.n_codebook:] = target_tokens
        return model_input_ids, model_attention_mask, labels

    def forward(self, batch: dict, return_loss: bool = True):
        del return_loss
        input_ids, attention_mask, labels = self._build_training_sequence(batch)
        return self.decoder_lm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
            # The final target token has no next-token label, so n_codebook+1
            # contains every predictor position needed for exactly the same
            # shifted loss while skipping all history-vocabulary logits.
            logits_to_keep=self.tokenizer.n_codebook + 1,
            return_dict=True,
        )

    @torch.no_grad()
    def generate(
        self,
        batch: dict,
        n_return_sequences: int = 1,
        generate_heatmap: bool = False,
        return_tokens: bool = False,
    ):
        del generate_heatmap
        if n_return_sequences > self.num_beams:
            raise ValueError(
                "n_return_sequences cannot exceed num_beams for beam search."
            )

        prompt_ids, prompt_mask = self._build_prompt(
            batch["input_ids"], batch["attention_mask"]
        )
        generation_kwargs = {
            "attention_mask": prompt_mask,
            "max_new_tokens": self.tokenizer.n_codebook,
            "min_new_tokens": self.tokenizer.n_codebook,
            "num_beams": self.num_beams,
            "num_return_sequences": n_return_sequences,
            "use_cache": bool(self.config["use_cache"]),
            "pad_token_id": self.tokenizer.pad_token,
            "eos_token_id": self.tokenizer.eos_token,
        }
        if self.constrained_generation:
            generation_kwargs["logits_processor"] = [self.clp]

        sequences = self.decoder_lm.generate(
            input_ids=prompt_ids,
            **generation_kwargs,
        )
        target_tokens = sequences[:, -self.tokenizer.n_codebook:]
        item_ids = self._map_tokens_item(target_tokens).view(
            prompt_ids.size(0), n_return_sequences
        )
        if return_tokens:
            return item_ids, target_tokens.view(
                prompt_ids.size(0),
                n_return_sequences,
                self.tokenizer.n_codebook,
            )
        return item_ids

    @property
    def n_parameters(self) -> str:
        total = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
        embedding = sum(
            parameter.numel()
            for parameter in self.decoder_lm.get_input_embeddings().parameters()
            if parameter.requires_grad
        )
        return (
            "[Model] Trainable Parameters Breakdown:\n"
            "==============================\n"
            f"Embedding Parameters: {embedding:,}\n"
            f"Non-Embedding Parameters: {total - embedding:,}\n"
            f"Total Trainable Parameters: {total:,}\n"
        )
