from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn
from transformers import LogitsProcessor, T5Config, T5ForConditionalGeneration

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer
from allrec.models.MACRec.tokenizer import TASK2ID


@dataclass
class MACRecOutput:
    loss: torch.Tensor | None = None


class MACRecConstrainedLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        n_codebook: int,
        codebook_size: int,
        modality: str,
        eos_token: int,
        prefix_allowed_tokens_fn: Callable[[torch.Tensor], torch.Tensor],
    ):
        self.n_codebook = n_codebook
        self.codebook_size = codebook_size
        self.modality = modality
        self.eos_token = eos_token
        self.prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        if modality == "text":
            self.modality_digit_offset = 0
        elif modality == "image":
            self.modality_digit_offset = n_codebook
        else:
            raise ValueError(f"Unknown MACRec modality: {modality}")

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # input_ids includes the decoder start token. generated_len is the number
        # of semantic tokens already emitted.
        generated_len = input_ids.shape[1] - 1
        mask = torch.full_like(scores, -1000000.0)
        if generated_len < self.n_codebook:
            # Token layout:
            #   text  codebooks: [1, n_codebook * codebook_size]
            #   image codebooks: [n_codebook * codebook_size + 1, 2 * n_codebook * codebook_size]
            #   eos + task-id tokens live after those ranges and are never opened here.
            digit = self.modality_digit_offset + generated_len
            start = digit * self.codebook_size + 1
            end = (digit + 1) * self.codebook_size + 1
            mask[:, start:end] = 0.0
            if generated_len > 0:
                valid_prefix = self.prefix_allowed_tokens_fn(input_ids[:, 1:])
                mask[~valid_prefix] = -1000000.0
        else:
            mask[:, self.eos_token] = 0.0
        return scores + mask


class MACRec(AbstractModel):
    def __init__(self, config: dict, dataset: AbstractDataset, tokenizer: AbstractTokenizer):
        super().__init__(config, dataset, tokenizer)
        self.item_id2text_tokens = tokenizer.item_id2text_tokens.to(config["device"])
        self.item_id2image_tokens = tokenizer.item_id2image_tokens.to(config["device"])
        self.text_token_tuple_to_item_id = tokenizer.text_token_tuple_to_item_id
        self.image_token_tuple_to_item_id = tokenizer.image_token_tuple_to_item_id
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
        self.t5 = T5ForConditionalGeneration(t5config)
        self.num_beams = int(config["num_beams"])
        self.text_clp = MACRecConstrainedLogitsProcessor(
            tokenizer.n_codebook,
            tokenizer.codebook_size,
            "text",
            tokenizer.eos_token,
            tokenizer.exists_prefix_text,
        )
        self.image_clp = MACRecConstrainedLogitsProcessor(
            tokenizer.n_codebook,
            tokenizer.codebook_size,
            "image",
            tokenizer.eos_token,
            tokenizer.exists_prefix_image,
        )
        self.implicit_weight = float(config["macrec_implicit_weight"])
        self.implicit_temperature = float(config["macrec_implicit_temperature"])

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = sum(p.numel() for p in self.t5.get_input_embeddings().parameters() if p.requires_grad)
        return (
            f"[MACRec] Trainable Parameters Breakdown:\n"
            f"Embedding Parameters: {emb_params:,}\n"
            f"Non-Embedding Parameters: {total_params - emb_params:,}\n"
            f"Total Trainable Parameters: {total_params:,}"
        )

    def forward(self, batch: dict, return_loss=True) -> MACRecOutput:
        del return_loss
        outputs = self.t5(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["decoder_labels"],
        )
        loss = outputs.loss
        if self.implicit_weight > 0:
            implicit_loss = self._implicit_alignment_loss(batch)
            loss = loss + self.implicit_weight * implicit_loss
        return MACRecOutput(loss=loss)

    def _mean_pool_encoder(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        encoder_outputs = self.t5.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden = encoder_outputs.last_hidden_state
        denom = attention_mask.sum(dim=1, keepdim=True).clamp_min(1).to(hidden.dtype)
        return (hidden * attention_mask.unsqueeze(-1).to(hidden.dtype)).sum(dim=1) / denom

    def _build_implicit_source_ids(self, source_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Official MACRec strips the task/prompt token, keeps only semantic IDs,
        # and appends EOS before encoder mean-pooling.
        eos_token = int(self.tokenizer.eos_token)
        rows = []
        for row in source_ids:
            semantic_ids = row[(row > 0) & (row < eos_token)]
            semantic_ids = torch.cat(
                [semantic_ids, row.new_tensor([eos_token], dtype=row.dtype)],
                dim=0,
            )
            rows.append(semantic_ids)
        processed = torch.stack(rows, dim=0)
        attention_mask = (processed != self.tokenizer.pad_token).long()
        return processed, attention_mask

    def _implicit_alignment_loss(self, batch: dict) -> torch.Tensor:
        task_mask = (batch["task_id"] == TASK2ID["item2image"]) | (batch["task_id"] == TASK2ID["image2item"])
        if task_mask.sum() <= 1:
            return batch["input_ids"].new_tensor(0.0, dtype=torch.float32)
        source_ids, source_mask = self._build_implicit_source_ids(batch["input_ids"][task_mask])
        target_ids = batch["decoder_labels"][task_mask].clone()
        target_ids[target_ids == self.tokenizer.ignored_label] = self.tokenizer.pad_token
        target_mask = (target_ids != self.tokenizer.pad_token).long()
        source_emb = F.normalize(self._mean_pool_encoder(source_ids, source_mask), dim=-1)
        target_emb = F.normalize(self._mean_pool_encoder(target_ids, target_mask), dim=-1)
        logits = torch.matmul(source_emb, target_emb.T) / self.implicit_temperature
        labels = torch.arange(logits.size(0), device=logits.device)
        return F.cross_entropy(logits, labels)

    @torch.no_grad()
    def _generate_modality(self, input_ids, attention_mask, modality: str, n_return_sequences: int):
        logits_processor = [self.text_clp if modality == "text" else self.image_clp]
        outputs = self.t5.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.tokenizer.n_codebook + 2,
            num_beams=max(self.num_beams, n_return_sequences),
            num_return_sequences=n_return_sequences,
            logits_processor=logits_processor,
            output_scores=True,
            return_dict_in_generate=True,
            early_stopping=True,
        )
        sequences = outputs.sequences[:, 1:1 + self.tokenizer.n_codebook]
        scores = outputs.sequences_scores
        item_ids = self._tokens_to_items(sequences, modality)
        return item_ids.view(input_ids.size(0), n_return_sequences), scores.view(input_ids.size(0), n_return_sequences)

    def _tokens_to_items(self, sequences: torch.Tensor, modality: str) -> torch.Tensor:
        mapping = self.text_token_tuple_to_item_id if modality == "text" else self.image_token_tuple_to_item_id
        item_ids = []
        for seq in sequences.detach().cpu().tolist():
            item_ids.append(mapping.get(tuple(int(x) for x in seq), 0))
        return torch.tensor(item_ids, dtype=torch.long, device=sequences.device)

    @torch.no_grad()
    def generate(self, batch: dict, n_return_sequences=1):
        candidates_per_modality = max(int(n_return_sequences), self.num_beams)
        text_items, text_scores = self._generate_modality(
            batch["text_input_ids"],
            batch["text_attention_mask"],
            "text",
            candidates_per_modality,
        )
        image_items, image_scores = self._generate_modality(
            batch["image_input_ids"],
            batch["image_attention_mask"],
            "image",
            candidates_per_modality,
        )
        return self._ensemble_candidates(text_items, text_scores, image_items, image_scores, int(n_return_sequences))

    def _ensemble_candidates(self, text_items, text_scores, image_items, image_scores, topk: int) -> torch.Tensor:
        # Same interleave + (avg + 1) merge as official MACRec `ensemble.get_topk_results_ensemble`.
        bsz = text_items.size(0)
        final = torch.zeros((bsz, topk), dtype=torch.long, device=text_items.device)
        for b in range(bsz):
            item_id2score: dict[int, float] = {}
            text_row = text_items[b].tolist()
            image_row = image_items[b].tolist()
            text_sc = text_scores[b].tolist()
            image_sc = image_scores[b].tolist()
            if len(text_row) != len(image_row):
                raise ValueError(
                    f"MACRec ensemble: text/image beam counts differ ({len(text_row)} vs {len(image_row)}); "
                    "official code assumes one paired image candidate per text candidate."
                )
            n = len(text_row)
            for i in range(n):
                for item_id, score in ((text_row[i], float(text_sc[i])), (image_row[i], float(image_sc[i]))):
                    if item_id <= 0:
                        continue
                    if item_id in item_id2score:
                        item_id2score[item_id] = (score + item_id2score[item_id]) / 2.0 + 1.0
                    else:
                        item_id2score[item_id] = score
            ranked = sorted(item_id2score.keys(), key=lambda k: item_id2score[k], reverse=True)
            if len(ranked) < topk:
                for item in torch.cat([text_items[b], image_items[b]]).tolist():
                    if item > 0 and item not in ranked:
                        ranked.append(item)
                    if len(ranked) >= topk:
                        break
            if ranked:
                final[b, : min(topk, len(ranked))] = torch.tensor(
                    ranked[:topk], dtype=torch.long, device=text_items.device
                )
        return final
