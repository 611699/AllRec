from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from transformers import LogitsProcessor, T5Config, T5ForConditionalGeneration

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


@dataclass
class MQL4GRecOutput:
    loss: torch.Tensor | None = None


class MQL4GRecConstrainedLogitsProcessor(LogitsProcessor):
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
            raise ValueError(f"Unknown modality: {modality}")

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        generated_len = input_ids.shape[1] - 1
        mask = torch.full_like(scores, -1000000.0)
        if generated_len < self.n_codebook:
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


class MQL4GRec(AbstractModel):
    """MQL4GRec (ICLR'25)：与 MACRec 同一套生成式脚手架，索引阶段为双流 RQVAE而非 CrossRQ."""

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
        self.text_clp = MQL4GRecConstrainedLogitsProcessor(
            tokenizer.n_codebook,
            tokenizer.codebook_size,
            "text",
            tokenizer.eos_token,
            tokenizer.exists_prefix_text,
        )
        self.image_clp = MQL4GRecConstrainedLogitsProcessor(
            tokenizer.n_codebook,
            tokenizer.codebook_size,
            "image",
            tokenizer.eos_token,
            tokenizer.exists_prefix_image,
        )

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = sum(p.numel() for p in self.t5.get_input_embeddings().parameters() if p.requires_grad)
        return (
            f"[MQL4GRec] Trainable Parameters Breakdown:\n"
            f"Embedding Parameters: {emb_params:,}\n"
            f"Non-Embedding Parameters: {total_params - emb_params:,}\n"
            f"Total Trainable Parameters: {total_params:,}"
        )

    def forward(self, batch: dict, return_loss=True) -> MQL4GRecOutput:
        del return_loss
        outputs = self.t5(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["decoder_labels"],
        )
        return MQL4GRecOutput(loss=outputs.loss)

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
        sequences = outputs.sequences[:, 1 : 1 + self.tokenizer.n_codebook]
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
        # 对齐官方 ensemble.py/MACRec：同 beam 序号文本/图像配对后做 (avg+1) 融合。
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
                    f"MQL4GRec ensemble: text/image beam counts differ ({len(text_row)} vs {len(image_row)})."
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
                final[b, : min(topk, len(ranked))] = torch.tensor(ranked[:topk], dtype=torch.long, device=text_items.device)
        return final
