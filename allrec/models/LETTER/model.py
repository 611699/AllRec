from typing import Optional

import torch
from torch.nn import CrossEntropyLoss
from transformers import T5Config
from transformers.modeling_outputs import BaseModelOutput, Seq2SeqLMOutput
from transformers.models.t5.modeling_t5 import T5ForConditionalGeneration

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer

from .decoding import ConstrainedLogitsProcessor, Output


class LetterRankingT5(T5ForConditionalGeneration):
    """
    LETTER 论文中的 T5 变体：对 lm_logits 按 temperature 缩放后再计算 CE（ranking-oriented loss）。

    对应官方仓库 ``LETTER-TIGER/modeling_letter.py`` 中的 ``LETTER`` 类，此处改名为避免与
    ``AbstractModel`` 子类 ``LETTER`` 冲突。
    """

    def __init__(self, config: T5Config):
        super().__init__(config)
        self.temperature = 1.0

    def set_hyper(self, temperature: float):
        self.temperature = temperature

    def ranking_loss(self, lm_logits: torch.Tensor, labels: Optional[torch.Tensor]):
        if labels is None:
            return None
        t_logits = lm_logits / self.temperature
        loss_fct = CrossEntropyLoss(ignore_index=-100)
        labels = labels.to(lm_logits.device)
        return loss_fct(t_logits.view(-1, t_logits.size(-1)), labels.view(-1))

    def total_loss(self, lm_logits, labels, decoder_input_ids):
        return self.ranking_loss(lm_logits, labels)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        encoder_outputs=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        cross_attn_head_mask=None,
        past_key_values=None,
        use_cache=None,
        labels=None,
        inputs_embeds=None,
        decoder_inputs_embeds=None,
        head_mask=None,
        decoder_head_mask=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        cache_position=None,
        **kwargs,
    ):
        # 与 transformers>=4.4x 的 T5 前向对齐；5.x 已移除 model_parallel / head_mask 等旧路径。
        del head_mask, decoder_head_mask, cross_attn_head_mask, cache_position
        # 保留形参以兼容旧调用；当前环境下的 T5Stack.forward 不接受这些参数。

        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if encoder_outputs is None:
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        elif return_dict and not isinstance(encoder_outputs, BaseModelOutput):
            encoder_outputs = BaseModelOutput(
                last_hidden_state=encoder_outputs[0],
                hidden_states=encoder_outputs[1] if len(encoder_outputs) > 1 else None,
                attentions=encoder_outputs[2] if len(encoder_outputs) > 2 else None,
            )

        hidden_states = encoder_outputs[0]

        if labels is not None and decoder_input_ids is None and decoder_inputs_embeds is None:
            decoder_input_ids = self._shift_right(labels)

        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            inputs_embeds=decoder_inputs_embeds,
            past_key_values=past_key_values,
            encoder_hidden_states=hidden_states,
            encoder_attention_mask=attention_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        sequence_output = decoder_outputs[0]

        if self.config.tie_word_embeddings:
            sequence_output = sequence_output * (self.model_dim**-0.5)

        lm_logits = self.lm_head(sequence_output)
        loss = self.total_loss(lm_logits, labels, decoder_input_ids)

        if not return_dict:
            output = (lm_logits,) + decoder_outputs[1:] + encoder_outputs
            return ((loss,) + output) if loss is not None else output

        return Seq2SeqLMOutput(
            loss=loss,
            logits=lm_logits,
            past_key_values=decoder_outputs.past_key_values,
            decoder_hidden_states=decoder_outputs.hidden_states,
            decoder_attentions=decoder_outputs.attentions,
            cross_attentions=decoder_outputs.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
            encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )


class LETTER(AbstractModel):
    """
    LETTER-TIGER：与 TIGER 相同的语义 token 序列建模与约束 beam 解码，骨干替换为带 ranking temperature 的 T5。
    """

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        super().__init__(config, dataset, tokenizer)

        self.item_id2tokens = self._map_item_tokens().to(self.config["device"])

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
        self.t5 = LetterRankingT5(t5config)
        if config.get("letter_ranking_temperature") is not None:
            self.t5.set_hyper(float(config["letter_ranking_temperature"]))

        self.clp = ConstrainedLogitsProcessor(
            n_codebooks=config["n_codebook"],
            prefix_allowed_tokens_fn=tokenizer.exists_prefix,
            num_beams=config["num_beams"],
            codebook_size=tokenizer.codebook_size,
        )

    def _map_item_tokens(self) -> torch.Tensor:
        item_id2tokens = torch.zeros(
            (self.dataset.n_items, self.config["n_codebook"]), dtype=torch.long
        )
        for item in self.tokenizer.item2tokens:
            item_id = self.dataset.item2id[item]
            item_id2tokens[item_id] = torch.LongTensor(self.tokenizer.item2tokens[item])
        return item_id2tokens

    def _map_tokens_item(self, tokens) -> torch.Tensor:
        N, L = self.item_id2tokens.shape
        B, L2 = tokens.shape
        assert L == L2, "Sequence length mismatch!"
        tokens_exp = tokens.unsqueeze(1)
        itemid2token_exp = self.item_id2tokens.unsqueeze(0)
        matches = (tokens_exp == itemid2token_exp).all(dim=2)
        rand_scores = torch.rand((B, N), device=tokens.device) * 0.9 + 0.1
        masked_scores = torch.where(matches, rand_scores, torch.full_like(rand_scores, -1.0))
        item_ids = masked_scores.argmax(dim=1)
        has_match = matches.any(dim=1)
        item_ids = torch.where(has_match, item_ids, torch.full_like(item_ids, 0))
        return item_ids

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = sum(
            p.numel() for p in self.t5.get_input_embeddings().parameters() if p.requires_grad
        )
        return (
            f"[Model] Trainable Parameters Breakdown:\n"
            f"==============================\n"
            f"Embedding Parameters: {emb_params:,}\n"
            f"Non-Embedding Parameters: {total_params - emb_params:,}\n"
            f"Total Trainable Parameters: {total_params:,}\n"
        )

    def forward(self, batch: dict, return_loss=True) -> Output:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels_mask = batch["labels"].view(-1) != self.tokenizer.ignored_label
        labels = batch["labels"].view(-1)[labels_mask]
        B, L = input_ids.shape

        input_tokens = self.item_id2tokens[input_ids]
        labels_tokens = self.item_id2tokens[labels]

        bos_emb = self.t5.get_input_embeddings()(
            torch.tensor([self.tokenizer.bos_token], device=input_ids.device)
        )
        input_embs = self.t5.get_input_embeddings()(input_tokens)
        input_embs = input_embs.view(B, L * self.config["n_codebook"], self.config["d_model"])
        labels_embs = self.t5.get_input_embeddings()(labels_tokens)

        input_embedding_fut = bos_emb.unsqueeze(0).repeat(B, 1, 1)
        input_embedding_fut = torch.cat([input_embedding_fut, labels_embs], axis=1)

        labels_tokens = torch.cat(
            [
                labels_tokens,
                -100
                * torch.ones((B, 1), dtype=torch.long, device=labels_tokens.device),
            ],
            axis=1,
        )
        attention_mask = torch.repeat_interleave(
            attention_mask, repeats=self.config["n_codebook"], dim=1
        )

        outputs = self.t5(
            inputs_embeds=input_embs,
            attention_mask=attention_mask,
            decoder_inputs_embeds=input_embedding_fut,
            labels=labels_tokens,
        )
        loss, logits = outputs.loss, outputs.logits
        return Output(loss=loss, logits=logits)

    def generate(self, batch, n_return_sequences=1, generate_heatmap=False):
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        B, L = input_ids.shape
        input_tokens = self.item_id2tokens[input_ids]
        input_embs = self.t5.get_input_embeddings()(input_tokens)
        input_embs = input_embs.view(B, L * self.config["n_codebook"], self.config["d_model"])
        attention_mask = torch.repeat_interleave(
            attention_mask, repeats=self.config["n_codebook"], dim=1
        )
        outputs = self.t5.generate(
            inputs_embeds=input_embs,
            attention_mask=attention_mask,
            max_length=self.tokenizer.n_digit + 1,
            num_beams=self.num_beams,
            num_return_sequences=n_return_sequences,
            logits_processor=[self.clp],
            decoder_start_token_id=self.tokenizer.bos_token,
        )
        outputs = outputs[:, 1:]
        outputs = self._map_tokens_item(outputs)
        outputs = outputs.view(-1, n_return_sequences)
        return outputs
