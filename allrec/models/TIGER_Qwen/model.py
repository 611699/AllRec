from contextlib import nullcontext
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


@dataclass
class Output:
    loss: torch.Tensor
    logits: torch.Tensor


class TIGER_Qwen(AbstractModel):
    """SID-only generative recommender with a from-scratch Qwen3.5 decoder.

    Item SIDs are concatenated into a causal token stream.  In
    ``slide_window`` mode, history tokens are ignored by the loss and only the
    final target SID is supervised.  In ``unified`` mode, the first item's SID
    is ignored and every later item SID is supervised in one causal sequence.

    Generation is deliberately unconstrained: only the number of newly
    generated SID tokens is fixed.
    """

    _SUPPORTED_TRAIN_MODES = {"slide_window", "unified"}

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        super().__init__(config, dataset, tokenizer)

        self.train_sample_mode = str(
            config.get("tokenizer_datasets_mode", "slide_window")
        ).lower()
        if self.train_sample_mode not in self._SUPPORTED_TRAIN_MODES:
            raise ValueError(
                f"Unsupported tokenizer_datasets_mode={self.train_sample_mode!r}. "
                f"Expected one of {sorted(self._SUPPORTED_TRAIN_MODES)}."
            )

        self.item_id2tokens = self._map_item_tokens().to(config["device"])
        qwen_config = Qwen3_5TextConfig(
            vocab_size=tokenizer.vocab_size,
            hidden_size=config["hidden_size"],
            intermediate_size=config["intermediate_size"],
            num_hidden_layers=config["num_hidden_layers"],
            num_attention_heads=config["num_attention_heads"],
            num_key_value_heads=config["num_key_value_heads"],
            head_dim=config["head_dim"],
            hidden_act=config["hidden_act"],
            max_position_embeddings=config["max_position_embeddings"],
            initializer_range=config["initializer_range"],
            rms_norm_eps=config["rms_norm_eps"],
            use_cache=config["use_cache"],
            tie_word_embeddings=config["tie_word_embeddings"],
            attention_bias=config["attention_bias"],
            attention_dropout=config["attention_dropout"],
            linear_conv_kernel_dim=config["linear_conv_kernel_dim"],
            linear_key_head_dim=config["linear_key_head_dim"],
            linear_value_head_dim=config["linear_value_head_dim"],
            linear_num_key_heads=config["linear_num_key_heads"],
            linear_num_value_heads=config["linear_num_value_heads"],
            pad_token_id=tokenizer.pad_token,
            bos_token_id=tokenizer.bos_token,
            eos_token_id=tokenizer.eos_token,
        )
        self.qwen = Qwen3_5ForCausalLM(qwen_config)
        self.num_beams = int(config["num_beams"])
        self.compute_dtype = self._resolve_compute_dtype(
            config.get("compute_dtype", "bfloat16")
        )

        self.log(
            "[TIGER_Qwen] "
            "backbone=Qwen3_5ForCausalLM, pretrained=False, "
            f"train_sample_mode={self.train_sample_mode}, "
            f"compute_dtype={self.compute_dtype}, "
            "constrained_generation=False"
        )

    @staticmethod
    def _resolve_compute_dtype(dtype_name: str) -> torch.dtype:
        normalized_name = str(dtype_name).lower()
        dtype_mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
        }
        if normalized_name not in dtype_mapping:
            raise ValueError(
                "TIGER_Qwen compute_dtype must be one of "
                f"{sorted(dtype_mapping)}, got {dtype_name!r}."
            )
        return dtype_mapping[normalized_name]

    def _compute_autocast_context(self, device: torch.device):
        if device.type != "cuda":
            return nullcontext()
        return torch.autocast(
            device_type="cuda",
            dtype=self.compute_dtype,
        )

    def _map_item_tokens(self) -> torch.Tensor:
        item_id2tokens = torch.zeros(
            (self.dataset.n_items, self.config["n_codebook"]),
            dtype=torch.long,
        )
        for item, tokens in self.tokenizer.item2tokens.items():
            item_id = self.dataset.item2id[item]
            item_id2tokens[item_id] = torch.as_tensor(tokens)
        return item_id2tokens

    def _map_tokens_item(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.dim() != 2:
            raise ValueError(
                f"Expected generated tokens with shape [B, D], got {tokens.shape}."
            )
        if tokens.size(1) != self.item_id2tokens.size(1):
            raise ValueError(
                f"Expected SID length {self.item_id2tokens.size(1)}, got "
                f"{tokens.size(1)}."
            )

        matches = (
            tokens.unsqueeze(1) == self.item_id2tokens.unsqueeze(0)
        ).all(dim=-1)
        random_scores = torch.rand(
            matches.shape,
            dtype=torch.float,
            device=tokens.device,
        ) * 0.9 + 0.1
        masked_scores = torch.where(
            matches,
            random_scores,
            torch.full_like(random_scores, -1.0),
        )
        item_ids = masked_scores.argmax(dim=1)
        return torch.where(
            matches.any(dim=1),
            item_ids,
            torch.zeros_like(item_ids),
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
            for parameter in self.qwen.get_input_embeddings().parameters()
            if parameter.requires_grad
        )
        return (
            "[Model] Trainable Parameters Breakdown:\n"
            "==============================\n"
            f"Embedding Parameters: {embedding_params:,}\n"
            f"Non-Embedding Parameters: {total_params - embedding_params:,}\n"
            f"Total Trainable Parameters: {total_params:,}\n"
        )

    def _check_sequence_length(self, sequence_length: int) -> None:
        maximum = self.qwen.config.max_position_embeddings
        if sequence_length > maximum:
            raise ValueError(
                f"Qwen token sequence length {sequence_length} exceeds "
                f"max_position_embeddings={maximum}."
            )

    def _pack_training_rows(
        self,
        token_rows: List[torch.Tensor],
        label_rows: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        maximum_length = max(row.numel() for row in token_rows)
        self._check_sequence_length(maximum_length)

        input_ids = pad_sequence(
            token_rows,
            batch_first=True,
            padding_value=self.tokenizer.pad_token,
        )
        labels = pad_sequence(
            label_rows,
            batch_first=True,
            padding_value=self.tokenizer.ignored_label,
        )
        lengths = torch.as_tensor(
            [row.numel() for row in token_rows],
            device=input_ids.device,
        )
        positions = torch.arange(
            input_ids.size(1),
            device=input_ids.device,
        ).unsqueeze(0)
        attention_mask = positions < lengths.unsqueeze(1)
        return input_ids, attention_mask.long(), labels

    def _extract_slide_targets(self, labels: torch.Tensor) -> torch.Tensor:
        labels = labels.view(labels.size(0), -1)
        valid = labels != self.tokenizer.ignored_label
        valid_counts = valid.sum(dim=1)
        if not torch.all(valid_counts == 1):
            raise ValueError(
                "slide_window mode expects exactly one valid target item per "
                f"row, got counts={valid_counts.tolist()}."
            )
        target_positions = valid.long().argmax(dim=1)
        return labels.gather(1, target_positions.unsqueeze(1)).squeeze(1)

    def _build_slide_training_inputs(
        self,
        batch: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_item_ids = batch["input_ids"]
        item_attention_mask = batch["attention_mask"].bool()
        target_item_ids = self._extract_slide_targets(batch["labels"])

        token_rows = []
        label_rows = []
        for row_index in range(input_item_ids.size(0)):
            history_items = input_item_ids[row_index][
                item_attention_mask[row_index]
            ]
            history_tokens = self.item_id2tokens[history_items].reshape(-1)
            target_tokens = self.item_id2tokens[
                target_item_ids[row_index]
            ]
            row_tokens = torch.cat(
                [
                    input_item_ids.new_tensor([self.tokenizer.bos_token]),
                    history_tokens,
                    target_tokens,
                ]
            )
            row_labels = torch.full_like(
                row_tokens,
                self.tokenizer.ignored_label,
            )
            row_labels[-self.tokenizer.n_codebook :] = target_tokens
            token_rows.append(row_tokens)
            label_rows.append(row_labels)

        return self._pack_training_rows(token_rows, label_rows)

    def _build_unified_training_inputs(
        self,
        batch: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_item_ids = batch["input_ids"]
        item_attention_mask = batch["attention_mask"].bool()
        item_labels = batch["labels"]
        if item_labels.shape != input_item_ids.shape:
            raise ValueError(
                "unified mode expects item-level labels with the same shape "
                f"as input_ids, got labels={tuple(item_labels.shape)} and "
                f"input_ids={tuple(input_item_ids.shape)}."
            )

        token_rows = []
        label_rows = []
        for row_index in range(input_item_ids.size(0)):
            valid_positions = item_attention_mask[row_index]
            item_ids = input_item_ids[row_index][valid_positions]
            supervised_items = (
                item_labels[row_index][valid_positions]
                != self.tokenizer.ignored_label
            )
            if item_ids.numel() < 2:
                raise ValueError(
                    "unified mode requires at least two items per training row."
                )

            # The first item is context only, regardless of malformed labels.
            supervised_items[0] = False
            item_tokens = self.item_id2tokens[item_ids]
            flattened_tokens = item_tokens.reshape(-1)
            flattened_labels = item_tokens.clone()
            flattened_labels[~supervised_items] = self.tokenizer.ignored_label
            flattened_labels = flattened_labels.reshape(-1)

            row_tokens = torch.cat(
                [
                    input_item_ids.new_tensor([self.tokenizer.bos_token]),
                    flattened_tokens,
                ]
            )
            row_labels = torch.cat(
                [
                    input_item_ids.new_tensor(
                        [self.tokenizer.ignored_label]
                    ),
                    flattened_labels,
                ]
            )
            token_rows.append(row_tokens)
            label_rows.append(row_labels)

        return self._pack_training_rows(token_rows, label_rows)

    def _build_training_inputs(
        self,
        batch: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.train_sample_mode == "slide_window":
            return self._build_slide_training_inputs(batch)
        return self._build_unified_training_inputs(batch)

    def forward(self, batch: dict, return_loss: bool = True) -> Output:
        del return_loss
        input_ids, attention_mask, labels = self._build_training_inputs(batch)
        with self._compute_autocast_context(input_ids.device):
            outputs = self.qwen(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
                return_dict=True,
            )
        return Output(loss=outputs.loss, logits=outputs.logits)

    def _build_generation_inputs(
        self,
        batch: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        input_item_ids = batch["input_ids"]
        item_attention_mask = batch["attention_mask"].bool()
        prompt_rows = []
        for row_index in range(input_item_ids.size(0)):
            history_items = input_item_ids[row_index][
                item_attention_mask[row_index]
            ]
            history_tokens = self.item_id2tokens[history_items].reshape(-1)
            prompt_rows.append(
                torch.cat(
                    [
                        input_item_ids.new_tensor(
                            [self.tokenizer.bos_token]
                        ),
                        history_tokens,
                    ]
                )
            )

        maximum_length = max(row.numel() for row in prompt_rows)
        self._check_sequence_length(
            maximum_length + self.tokenizer.n_codebook
        )
        prompt_ids = input_item_ids.new_full(
            (len(prompt_rows), maximum_length),
            self.tokenizer.pad_token,
        )
        prompt_attention_mask = input_item_ids.new_zeros(
            (len(prompt_rows), maximum_length)
        )
        for row_index, prompt in enumerate(prompt_rows):
            prompt_ids[row_index, -prompt.numel() :] = prompt
            prompt_attention_mask[row_index, -prompt.numel() :] = 1
        return prompt_ids, prompt_attention_mask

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
                f"n_return_sequences={n_return_sequences} exceeds "
                f"num_beams={self.num_beams}."
            )

        prompt_ids, prompt_attention_mask = self._build_generation_inputs(batch)
        with self._compute_autocast_context(prompt_ids.device):
            generated_sequences = self.qwen.generate(
                input_ids=prompt_ids,
                attention_mask=prompt_attention_mask,
                max_new_tokens=self.tokenizer.n_codebook,
                min_new_tokens=self.tokenizer.n_codebook,
                num_beams=self.num_beams,
                num_return_sequences=n_return_sequences,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token,
                bos_token_id=self.tokenizer.bos_token,
                eos_token_id=self.tokenizer.eos_token,
                use_cache=True,
            )
        generated_tokens = generated_sequences[:, -self.tokenizer.n_codebook :]
        item_ids = self._map_tokens_item(generated_tokens).view(
            -1,
            n_return_sequences,
        )
        if return_tokens:
            return item_ids, generated_tokens.view(
                prompt_ids.size(0),
                n_return_sequences,
                self.tokenizer.n_codebook,
            )
        return item_ids
