"""PLB-T5 for AllRec. See https://github.com/yuyq18/PLB and root NOTICE."""
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from transformers import T5Config, T5ForConditionalGeneration

from allrec.model import AbstractModel
from .balance import PrefixBalance
from .generation import Catalog


class PLB(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        keys = ("d_model", "d_kv", "d_ff", "num_layers", "num_decoder_layers",
                "num_heads", "dropout_rate", "layer_norm_epsilon", "initializer_factor",
                "feed_forward_proj")
        self.t5 = T5ForConditionalGeneration(T5Config(
            **{key: config[key] for key in keys},
            vocab_size=tokenizer.vocab_size,
            decoder_start_token_id=tokenizer.pad_token,
            pad_token_id=tokenizer.pad_token,
            eos_token_id=tokenizer.eos_token,
            use_cache=False,
        ))
        self.register_buffer("codes", tokenizer.codes, persistent=False)
        self.catalog = Catalog(self.codes[1:])
        self.balance = PrefixBalance(config, self.codes.size(1) + 1)

    def history(self, batch):
        tokens = self.codes[batch["input_ids"]].flatten(1)
        lengths = batch["attention_mask"].sum(1, keepdim=True) * self.codes.size(1)
        inputs = F.pad(tokens, (0, 1))
        inputs.scatter_(1, lengths.long(), self.tokenizer.eos_token)
        return inputs, inputs.ne(self.tokenizer.pad_token).long()

    def teacher_force(self, batch):
        inputs, mask = self.history(batch)
        labels = batch["labels"]
        targets = self.codes[labels[labels.ne(self.tokenizer.ignored_label)]]
        groups = targets[:, 0] - self.tokenizer.group_start
        labels = F.pad(targets, (0, 1), value=self.tokenizer.eos_token)
        decoder = F.pad(targets, (1, 0), value=self.tokenizer.pad_token)
        outputs = self.t5(input_ids=inputs, attention_mask=mask, decoder_input_ids=decoder)
        return outputs.logits, labels, groups

    def forward(self, batch):
        logits, labels, groups = self.teacher_force(batch)
        return SimpleNamespace(loss=self.balance(logits, labels, groups))

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        inputs, mask = self.history(batch)
        beams = max(self.config["num_beams"], n_return_sequences)
        return self.catalog.search(self.t5, inputs, mask, beams, n_return_sequences)
