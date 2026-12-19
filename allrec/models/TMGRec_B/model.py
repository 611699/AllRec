# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 TMGRec contributors.

"""TMGRec-B sequence generation with query-based context condensation."""

from dataclasses import dataclass
from typing import Callable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LogitsProcessor, T5Config
from transformers.modeling_outputs import BaseModelOutput

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer
from .query_condensation import encode_condensed_context
from .modeling_t5 import (
    DecoderPrefixT5ForConditionalGeneration,
    build_decoder_prompt,
    generation_start_token_id,
)


class DecoderPrefixConstrainedLogitsProcessor(LogitsProcessor):
    """Apply SID constraints only to the generated target SID."""

    def __init__(
        self,
        n_codebooks: int,
        prefix_allowed_tokens_fn: Callable[[torch.Tensor], torch.Tensor],
        codebook_size: int = 256,
    ):
        self.n_codebooks = int(n_codebooks)
        self._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        self.codebook_size = int(codebook_size)
        self.decoder_prefix_length = self.n_codebooks + 1

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        current_length = input_ids.size(1)
        target_prefix_length = current_length - self.decoder_prefix_length
        if target_prefix_length < 0:
            raise ValueError(
                "Decoder sequence is shorter than BOS + previous-item SID: "
                f"{current_length} < {self.decoder_prefix_length}."
            )

        scores = F.log_softmax(scores, dim=-1)
        mask = torch.full_like(scores, -1_000_000)
        target_sequence_length = target_prefix_length + 1
        if target_sequence_length < self.n_codebooks:
            start = self.codebook_size * (target_sequence_length - 1) + 1
            end = self.codebook_size * target_sequence_length + 1
            mask[:, start:end] = 0
        else:
            start = self.codebook_size * (target_sequence_length - 1) + 1
            mask[:, start:] = 0

        if target_prefix_length > 0:
            target_prefix = input_ids[:, self.decoder_prefix_length:]
            valid_prefix = self._prefix_allowed_tokens_fn(target_prefix)
            if valid_prefix.ndim != 1 or valid_prefix.size(0) != input_ids.size(0):
                raise ValueError(
                    "prefix_allowed_tokens_fn must return a [batch] bool tensor."
                )
            mask[~valid_prefix] = -1_000_000

        return scores + mask


class MLP(nn.Module):
    """Residual residual MLP for projecting frozen item features."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim_list: List[int],
        latent_dim: int,
        dropout_rate: float = 0.1,
        layer_norm_epsilon: float = 1e-12,
    ):
        super().__init__()
        if not hidden_dim_list:
            raise ValueError("hidden_dim_list must contain at least one dimension.")

        self.input_dropout = nn.Dropout(dropout_rate)
        self.mlp_blocks = nn.ModuleList()
        self.residual_connections = nn.ModuleList()

        dimensions = [input_dim] + list(hidden_dim_list)
        for in_dim, out_dim in zip(dimensions[:-1], dimensions[1:]):
            self.mlp_blocks.append(
                nn.Sequential(
                    nn.Linear(in_dim, out_dim),
                    nn.LayerNorm(out_dim, eps=layer_norm_epsilon),
                    nn.GELU(),
                    nn.Dropout(dropout_rate),
                )
            )
            self.residual_connections.append(
                nn.Linear(in_dim, out_dim, bias=False)
            )
        self.output_projection = nn.Linear(hidden_dim_list[-1], latent_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden_states = self.input_dropout(inputs)
        for block, residual in zip(
            self.mlp_blocks, self.residual_connections
        ):
            hidden_states = block(hidden_states) + residual(hidden_states)
        return self.output_projection(hidden_states)


@dataclass
class Output:
    loss: torch.Tensor
    logits: torch.Tensor
    generation_loss: torch.Tensor
    contrastive_loss: torch.Tensor
    weighted_contrastive_loss: torch.Tensor


def _config_bool(value, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError(f"{name} must be a boolean, got {value!r}.")


class TMGRec_B(AbstractModel):
    """Expose only the contrastive anchor to decoder cross-attention."""

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        self.num_encoder_layers = int(config["num_layers"])
        if self.num_encoder_layers < 1:
            raise ValueError(
                "TMGRec_B requires at least one encoder layer, got "
                f"num_layers={self.num_encoder_layers}."
            )
        if not hasattr(tokenizer, "item_dense_features"):
            raise ValueError(
                "The tokenizer must expose item_dense_features; use "
                "TMGRec_B_Tokenizer."
            )

        super().__init__(config, dataset, tokenizer)
        self.item_id2tokens = self._map_item_tokens().to(config["device"])
        self.keep_prefix_item_in_encoder = bool(
            config.get("keep_prefix_item_in_encoder", True)
        )
        self.decoder_bos_position = "before_target"
        self.val_num_beams = int(config["val_num_beams"])
        self.test_num_beams = int(config["test_num_beams"])
        if self.val_num_beams < 1 or self.test_num_beams < 1:
            raise ValueError(
                "val_num_beams and test_num_beams must both be positive, got "
                f"val_num_beams={self.val_num_beams}, "
                f"test_num_beams={self.test_num_beams}."
            )


        self.num_beams = self.test_num_beams
        self.constrained_generation = bool(
            config.get("constrained_generation", False)
        )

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
            decoder_start_token_id=tokenizer.bos_token,
        )
        self.t5 = DecoderPrefixT5ForConditionalGeneration(t5config)
        self.clp = DecoderPrefixConstrainedLogitsProcessor(
            n_codebooks=config["n_codebook"],
            prefix_allowed_tokens_fn=tokenizer.exists_prefix,
            codebook_size=tokenizer.codebook_size,
        )

        dense_features = torch.as_tensor(
            tokenizer.item_dense_features, dtype=torch.float32
        )
        expected_real_items = dataset.n_items - 1
        if dense_features.ndim != 2 or dense_features.size(0) != expected_real_items:
            raise ValueError(
                "item_dense_features must have shape [n_items - 1, feature_dim], "
                f"got {tuple(dense_features.shape)} for n_items={dataset.n_items}."
            )
        padding_feature = torch.zeros(1, dense_features.size(1))
        self.register_buffer(
            "item_dense_features",
            torch.cat((padding_feature, dense_features), dim=0),
        )

        self.item_dense_features_mlp = MLP(
            input_dim=dense_features.size(1),
            hidden_dim_list=config["hidden_dim_list"],
            latent_dim=config["d_model"],
            dropout_rate=config["dropout_rate"],
            layer_norm_epsilon=config["layer_norm_epsilon"],
        )
        self.normalize_text_projection_before_fusion = _config_bool(
            config.get("normalize_text_projection_before_fusion", True),
            "normalize_text_projection_before_fusion",
        )
        self.use_fusion_layernorm_dropout = _config_bool(
            config.get("use_fusion_layernorm_dropout", False),
            "use_fusion_layernorm_dropout",
        )
        if self.use_fusion_layernorm_dropout:
            self.encoder_input_layernorm = nn.LayerNorm(
                config["d_model"], eps=config["layer_norm_epsilon"]
            )
            self.encoder_input_dropout = nn.Dropout(config["dropout_rate"])
        self.semantic_loss_reduction = str(
            config.get("semantic_loss_reduction", "sum")
        ).lower()
        if self.semantic_loss_reduction not in {"mean", "sum"}:
            raise ValueError(
                "semantic_loss_reduction must be either 'mean' or 'sum', "
                f"got {self.semantic_loss_reduction!r}."
            )
        self.temperature = float(config["temperature"])
        if self.temperature <= 0:
            raise ValueError("temperature must be greater than zero.")
        self.contrastive_loss_weight = float(config["contrastive_loss_weight"])
        if self.contrastive_loss_weight < 0:
            raise ValueError("contrastive_loss_weight must be non-negative.")
        self.use_contrastive_loss = _config_bool(
            config.get("use_contrastive_loss", True),
            "use_contrastive_loss",
        )
        self.normalize_cl_repr = _config_bool(
            config.get("normalize_cl_repr", True),
            "normalize_cl_repr",
        )
        self.use_text_rerank = _config_bool(
            config.get("use_text_rerank", False),
            "use_text_rerank",
        )
        if self.use_text_rerank and not self.use_contrastive_loss:
            raise ValueError(
                "use_text_rerank=True requires use_contrastive_loss=True."
            )
        self._eval_item_representations = None
        # Deliberately no semantic-position or item-position embedding.
        self.log(
            "[TMGRec_B] "
            f"temperature={self.temperature}, "
            f"use_contrastive_loss={self.use_contrastive_loss}, "
            f"contrastive_loss_weight={self.contrastive_loss_weight}, "
            f"normalize_cl_repr={self.normalize_cl_repr}, "
            f"use_text_rerank={self.use_text_rerank}, "
            "decoder_context=last_valid_contrastive_position, "
            "normalize_text_projection_before_fusion="
            f"{self.normalize_text_projection_before_fusion}, "
            "use_fusion_layernorm_dropout="
            f"{self.use_fusion_layernorm_dropout}, "
            "explicit_position_embeddings=False, semantic_loss_reduction="
            f"{self.semantic_loss_reduction}"
        )

    @property
    def decoder_prompt_length(self) -> int:
        return self.tokenizer.n_codebook + 1

    def _map_item_tokens(self) -> torch.Tensor:
        item_id2tokens = torch.zeros(
            (self.dataset.n_items, self.config["n_codebook"]),
            dtype=torch.long,
        )
        for item, tokens in self.tokenizer.item2tokens.items():
            item_id = self.dataset.item2id[item]
            item_id2tokens[item_id] = torch.as_tensor(tokens, dtype=torch.long)
        return item_id2tokens

    def _map_tokens_item(self, tokens: torch.Tensor) -> torch.Tensor:
        n_items, sid_length = self.item_id2tokens.shape
        batch_size, generated_length = tokens.shape
        if sid_length != generated_length:
            raise ValueError(
                "Sequence length mismatch: generated SID has "
                f"{generated_length} tokens, expected {sid_length}."
            )

        matches = (
            tokens.unsqueeze(1) == self.item_id2tokens.unsqueeze(0)
        ).all(dim=2)
        rand_scores = torch.rand(
            (batch_size, n_items), device=tokens.device
        ) * 0.9 + 0.1
        masked_scores = torch.where(
            matches,
            rand_scores,
            torch.full_like(rand_scores, -1.0),
        )
        item_ids = masked_scores.argmax(dim=1)
        return torch.where(
            matches.any(dim=1), item_ids, torch.zeros_like(item_ids)
        )

    @property
    def n_parameters(self) -> str:
        total_params = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
        embedding_params = sum(
            parameter.numel()
            for parameter in self.t5.get_input_embeddings().parameters()
            if parameter.requires_grad
        )
        return (
            "[Model] Trainable Parameters Breakdown:\n"
            "==============================\n"
            f"Embedding Parameters: {embedding_params:,}\n"
            f"Non-Embedding Parameters: {total_params - embedding_params:,}\n"
            f"Total Trainable Parameters: {total_params:,}\n"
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
                "TMGRec_B expects exactly one target item per row, "
                f"got valid-label counts {valid_per_row.tolist()}."
            )
        target_positions = valid.long().argmax(dim=1)
        return label_rows.gather(1, target_positions.unsqueeze(1)).squeeze(1)

    def _prepare_encoder_and_prefix_items(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.LongTensor, torch.Tensor, torch.LongTensor]:
        """Extract the last valid item and optionally remove it from the encoder."""
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError(
                "input_ids and attention_mask must both have shape [B, L]."
            )

        valid = attention_mask.to(dtype=torch.bool)
        if not torch.all(valid.any(dim=1)):
            raise ValueError(
                "Every sample needs a previous item for decoder prefixing."
            )

        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        last_valid_positions = positions.unsqueeze(0).expand_as(input_ids)
        last_valid_positions = last_valid_positions.masked_fill(
            ~valid, -1
        ).max(dim=1).values
        prefix_item_ids = input_ids.gather(
            1, last_valid_positions.unsqueeze(1)
        ).squeeze(1)

        if self.keep_prefix_item_in_encoder:
            return input_ids, attention_mask, prefix_item_ids

        encoder_input_ids = input_ids.clone()
        encoder_attention_mask = attention_mask.clone()
        encoder_input_ids.scatter_(
            1,
            last_valid_positions.unsqueeze(1),
            int(self.tokenizer.pad_token),
        )
        encoder_attention_mask.scatter_(
            1,
            last_valid_positions.unsqueeze(1),
            0,
        )
        return encoder_input_ids, encoder_attention_mask, prefix_item_ids

    def _build_item_representations(
        self,
        item_ids: torch.LongTensor,
        projected_text: torch.Tensor = None,
    ) -> torch.Tensor:
        """Build modality-only encoder representations for arbitrary items."""
        if projected_text is None:
            text_features = self.item_dense_features[item_ids]
            projected_text = self.item_dense_features_mlp(text_features)
        expected_shape = (*item_ids.shape, self.t5.config.d_model)
        if projected_text.shape != expected_shape:
            raise ValueError(
                "projected_text must match item IDs plus d_model, got "
                f"{tuple(projected_text.shape)} and {tuple(expected_shape)}."
            )
        if self.normalize_text_projection_before_fusion:
            projected_text = F.normalize(projected_text, dim=-1)

        item_representations = projected_text
        if self.use_fusion_layernorm_dropout:
            item_representations = self.encoder_input_layernorm(
                item_representations
            )
            item_representations = self.encoder_input_dropout(
                item_representations
            )
        return item_representations

    def _build_encoder_inputs(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.FloatTensor, torch.Tensor, torch.LongTensor]:
        encoder_item_ids, encoder_item_mask, prefix_item_ids = (
            self._prepare_encoder_and_prefix_items(input_ids, attention_mask)
        )

        encoder_inputs = self._build_item_representations(encoder_item_ids)
        # T5 keeps its native internal dropout in every fusion mode.
        return encoder_inputs, encoder_item_mask, prefix_item_ids

    def _encode_decoder_context(
        self,
        encoder_inputs: torch.FloatTensor,
        encoder_attention_mask: torch.Tensor,
    ) -> Tuple[BaseModelOutput, torch.Tensor, torch.Tensor]:
        encoder = self.t5.get_encoder()
        encoder_outputs = encode_condensed_context(
            encoder,
            inputs_embeds=encoder_inputs,
            attention_mask=encoder_attention_mask,
        )
        last_layer_context = encoder_outputs.last_hidden_state
        # Pass the raw condensed state to the decoder with gradients connected.
        decoder_context = last_layer_context
        decoder_attention_mask = torch.ones(
            (decoder_context.size(0), 1),
            dtype=encoder_attention_mask.dtype,
            device=encoder_attention_mask.device,
        )
        return (
            BaseModelOutput(last_hidden_state=decoder_context),
            decoder_attention_mask,
            last_layer_context,
        )

    @staticmethod
    def _last_valid_hidden_state(
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        valid = attention_mask.to(
            dtype=torch.bool, device=hidden_states.device
        )
        if valid.shape != hidden_states.shape[:2]:
            raise ValueError(
                "attention_mask must match the first two hidden-state dimensions."
            )
        if not torch.all(valid.any(dim=1)):
            raise ValueError("Every sample needs at least one valid history item.")
        positions = torch.arange(
            hidden_states.size(1), device=hidden_states.device
        ).unsqueeze(0).expand_as(valid)
        last_positions = positions.masked_fill(~valid, -1).max(dim=1).values
        return hidden_states.gather(
            1,
            last_positions.view(-1, 1, 1).expand(
                -1, 1, hidden_states.size(-1)
            ),
        ).squeeze(1)

    def _normalized_anchor_query(
        self,
        last_layer_context: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Build the CL/rerank query, optionally applying L2 normalization."""
        query = self._last_valid_hidden_state(
            last_layer_context, encoder_attention_mask
        )
        if self.normalize_cl_repr:
            query = F.normalize(query, dim=-1)
        return query

    def _all_item_text_projections(self) -> torch.Tensor:
        return self.item_dense_features_mlp(
            self.item_dense_features[1:]
        )

    def _all_item_text_representations(self) -> torch.Tensor:
        candidates = self._all_item_text_projections()
        if self.normalize_cl_repr:
            candidates = F.normalize(candidates, dim=-1)
        return candidates

    def _contrastive_logits(
        self,
        last_layer_context: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute cosine or raw dot-product logits according to normalize_cl_repr."""
        query = self._normalized_anchor_query(
            last_layer_context, encoder_attention_mask
        )
        candidates = self._all_item_text_representations()
        logits = torch.matmul(
            query, candidates.transpose(0, 1)
        )
        return logits / self.temperature

    def _contrastive_loss(
        self,
        last_layer_context: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        target_item_ids: torch.LongTensor,
    ) -> torch.Tensor:
        logits = self._contrastive_logits(
            last_layer_context, encoder_attention_mask
        )
        return F.cross_entropy(logits, target_item_ids - 1)

    def _generation_loss(
        self,
        logits: torch.Tensor,
        target_tokens: torch.LongTensor,
    ) -> torch.Tensor:
        """Reduce the per-position batch-mean SID cross entropies."""
        n_codebook = target_tokens.size(1)
        supervised_start = self.decoder_prompt_length - 1
        supervised_end = supervised_start + n_codebook
        if logits.size(1) < supervised_end:
            raise RuntimeError(
                "Decoder logits are shorter than the supervised SID span: "
                f"{logits.size(1)} < {supervised_end}."
            )
        supervised_logits = logits[
            :, supervised_start:supervised_end, :
        ]
        step_losses = [
            F.cross_entropy(
                supervised_logits[:, position, :],
                target_tokens[:, position],
            )
            for position in range(n_codebook)
        ]
        step_losses = torch.stack(step_losses)
        if self.semantic_loss_reduction == "mean":
            return step_losses.mean()
        return step_losses.sum()

    def forward(self, batch: dict, return_loss: bool = True) -> Output:
        del return_loss  # Kept for the shared model API.
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        batch_size = input_ids.size(0)

        target_item_ids = self._extract_target_items(
            batch["labels"], batch_size=batch_size
        )
        target_tokens = self.item_id2tokens[target_item_ids]
        encoder_inputs, encoder_attention_mask, prefix_item_ids = (
            self._build_encoder_inputs(input_ids, attention_mask)
        )
        encoder_outputs, decoder_attention_mask, last_layer_context = (
            self._encode_decoder_context(
                encoder_inputs, encoder_attention_mask
            )
        )
        prefix_tokens = self.item_id2tokens[prefix_item_ids]
        generation_outputs = self.t5(
            encoder_outputs=encoder_outputs,
            attention_mask=decoder_attention_mask,
            decoder_prefix_ids=prefix_tokens,
            target_ids=target_tokens,
            prefix_ignored_label=self.tokenizer.ignored_label,
            decoder_start_token_id=self.tokenizer.bos_token,
            decoder_bos_position=self.decoder_bos_position,
        )
        generation_loss = self._generation_loss(
            generation_outputs.logits,
            target_tokens,
        )
        if self.use_contrastive_loss:
            contrastive_loss = self._contrastive_loss(
                last_layer_context,
                decoder_attention_mask,
                target_item_ids,
            )
            weighted_contrastive_loss = (
                self.contrastive_loss_weight * contrastive_loss
            )
        else:
            contrastive_loss = generation_loss.new_zeros(())
            weighted_contrastive_loss = generation_loss.new_zeros(())
        total_loss = generation_loss + weighted_contrastive_loss
        return Output(
            loss=total_loss,
            logits=generation_outputs.logits,
            generation_loss=generation_loss,
            contrastive_loss=contrastive_loss,
            weighted_contrastive_loss=weighted_contrastive_loss,
        )

    @torch.no_grad()
    def prepare_rerank_items(self) -> torch.Tensor:
        """Project the catalog once per evaluation, reserving row zero for padding."""
        if self.training:
            raise RuntimeError("Reranking representations require evaluation mode.")
        if self._eval_item_representations is None:
            self._eval_item_representations = F.pad(
                self._all_item_text_representations(), (0, 0, 1, 0)
            )
        return self._eval_item_representations

    def train(self, mode: bool = True):
        if mode:
            self._eval_item_representations = None
        return super().train(mode)

    def load_state_dict(self, *args, **kwargs):
        self._eval_item_representations = None
        return super().load_state_dict(*args, **kwargs)

    def _rerank_by_text(
        self,
        item_ids: torch.LongTensor,
        generated_tokens: torch.LongTensor,
        last_layer_context: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
    ) -> Tuple[torch.LongTensor, torch.LongTensor]:
        query = self._normalized_anchor_query(
            last_layer_context, encoder_attention_mask
        )
        valid = item_ids > 0
        safe_ids = item_ids.masked_fill(~valid, 0)
        if self.training:
            # Training-mode calls must retain gradients and dropout.
            candidates = self.item_dense_features_mlp(self.item_dense_features[safe_ids])
            if self.normalize_cl_repr:
                candidates = F.normalize(candidates, dim=-1)
        else:
            candidates = self.prepare_rerank_items()[safe_ids]
        scores = (query.unsqueeze(1) * candidates).sum(dim=-1)
        scores = scores.masked_fill(~valid, float("-inf"))
        rerank_indices = torch.argsort(scores, dim=-1, descending=True, stable=True)
        item_ids = item_ids.gather(1, rerank_indices)
        token_indices = rerank_indices.unsqueeze(-1).expand_as(generated_tokens)
        generated_tokens = generated_tokens.gather(1, token_indices)
        return item_ids, generated_tokens

    def generate(
        self,
        batch: dict,
        n_return_sequences: int = 1,
        generate_heatmap: bool = False,
        return_tokens: bool = False,
    ):
        del generate_heatmap  # Reserved by the generation interface.

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        batch_size = input_ids.size(0)
        encoder_inputs, encoder_attention_mask, prefix_item_ids = (
            self._build_encoder_inputs(input_ids, attention_mask)
        )
        encoder_outputs, decoder_attention_mask, last_layer_context = (
            self._encode_decoder_context(
                encoder_inputs, encoder_attention_mask
            )
        )
        prefix_tokens = self.item_id2tokens[prefix_item_ids]
        decoder_prompt_ids = build_decoder_prompt(
            decoder_prefix_ids=prefix_tokens,
            decoder_start_token_id=self.tokenizer.bos_token,
            decoder_bos_position=self.decoder_bos_position,
        )
        generation_decoder_start_token_id = generation_start_token_id(
            decoder_prompt_ids=decoder_prompt_ids,
            decoder_start_token_id=self.tokenizer.bos_token,
            decoder_bos_position=self.decoder_bos_position,
        )

        generation_length = self.decoder_prompt_length + self.tokenizer.n_digit
        generation_kwargs = {
            "max_length": generation_length,
            "num_beams": self.num_beams,
            "num_return_sequences": n_return_sequences,
            "decoder_start_token_id": generation_decoder_start_token_id,
            "decoder_input_ids": decoder_prompt_ids,
            "use_cache": bool(self.config["use_cache"]),
        }
        if self.constrained_generation:
            generation_kwargs["logits_processor"] = [self.clp]
        else:
            generation_kwargs["min_length"] = generation_length

        generated_sequences = self.t5.generate(
            encoder_outputs=encoder_outputs,
            attention_mask=decoder_attention_mask,
            **generation_kwargs,
        )
        generated_tokens = generated_sequences[:, self.decoder_prompt_length:]
        if generated_tokens.size(1) != self.tokenizer.n_codebook:
            raise RuntimeError(
                "Generation returned an unexpected number of target SID tokens: "
                f"{generated_tokens.size(1)} != {self.tokenizer.n_codebook}."
            )

        item_ids = self._map_tokens_item(generated_tokens)
        item_ids = item_ids.view(batch_size, n_return_sequences)
        generated_tokens = generated_tokens.view(
            batch_size, n_return_sequences, self.tokenizer.n_codebook
        )
        if self.use_text_rerank and n_return_sequences > 1:
            item_ids, generated_tokens = self._rerank_by_text(
                item_ids,
                generated_tokens,
                last_layer_context,
                decoder_attention_mask,
            )

        if return_tokens:
            return item_ids, generated_tokens
        return item_ids
