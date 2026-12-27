"""ReSOT target-domain T5 with catalog-constrained multimodal generation."""
import torch
from torch import nn
from transformers import T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

from allrec.model import AbstractModel


class Catalog(nn.Module):
    """以有序边表存储合法前缀，解码时在设备端批量查询。"""
    def __init__(self, codes, size):
        super().__init__()
        self.size = size
        state = torch.zeros(len(codes), dtype=torch.long)
        for level, digit in enumerate(codes.T):
            keys, state = torch.unique(state * size + digit, sorted=True, return_inverse=True)
            self.register_buffer(f"edges_{level}", keys, persistent=False)
        if len(keys) != len(codes):
            raise ValueError("ReSOT 的物品 SID 必须唯一。")
        self.register_buffer("items", state.argsort() + 1, persistent=False)

    def advance(self, state, level):
        keys = getattr(self, f"edges_{level}")
        query = state.unsqueeze(-1) * self.size + torch.arange(self.size, device=state.device)
        index = torch.searchsorted(keys, query).clamp_max(len(keys) - 1)
        return index, keys[index] == query


class ReSOT(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.register_buffer("tokens", tokenizer.tokens, persistent=False)
        self.catalogs = nn.ModuleList(Catalog(codes, tokenizer.size) for codes in tokenizer.codes)
        keys = ("d_model", "d_kv", "d_ff", "num_layers", "num_decoder_layers", "num_heads", "dropout_rate")
        self.t5 = T5ForConditionalGeneration(T5Config(
            vocab_size=tokenizer.vocab_size, decoder_start_token_id=0, eos_token_id=1,
            pad_token_id=0, use_cache=False, **{key: config[key] for key in keys}
        ))

    def forward(self, batch):
        return self.t5(**batch)

    def _decode(self, batch, modality, width):
        catalog = self.catalogs[modality]
        history = self.tokens[modality, batch["input_ids"]].flatten(1)
        length = batch["seq_lens"].reshape(-1, 1) * self.tokenizer.n_digit
        ids = torch.nn.functional.pad(history, (0, 1)).scatter_(1, length, 1)
        mask = ids.ne(0)
        hidden = self.t5.encoder(input_ids=ids, attention_mask=mask).last_hidden_state

        state = ids.new_zeros(len(ids), 1)
        prefix = state.unsqueeze(-1)
        scores = hidden.new_zeros(state.shape, dtype=torch.float32)
        for level in range(self.tokenizer.n_digit + 1):
            beams = state.size(1)
            logits = self.t5(
                encoder_outputs=BaseModelOutput(last_hidden_state=hidden.repeat_interleave(beams, 0)),
                attention_mask=mask.repeat_interleave(beams, 0),
                decoder_input_ids=prefix.flatten(0, 1),
            ).logits[:, -1]
            probs = logits.float().log_softmax(-1).view(len(ids), beams, -1)
            if level == self.tokenizer.n_digit:
                scores = (scores + probs[:, :, 1]) / (level + 1)
                break
            start = 2 + (modality * self.tokenizer.n_digit + level) * catalog.size
            nodes, valid = catalog.advance(state, level)
            candidates = scores.unsqueeze(-1) + probs[:, :, start:start + catalog.size]
            candidates = candidates.masked_fill(~valid, -torch.inf).flatten(1)
            count = min(width, len(getattr(catalog, f"edges_{level}")))
            scores, chosen = candidates.topk(count, dim=1)
            state = nodes.flatten(1).gather(1, chosen)
            parents = chosen // catalog.size
            history = prefix.gather(1, parents.unsqueeze(-1).expand(-1, -1, prefix.size(-1)))
            prefix = torch.cat((history, (start + chosen % catalog.size).unsqueeze(-1)), dim=2)
        return catalog.items[state], scores

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        width = max(self.config["num_beams"], n_return_sequences)
        text, a = self._decode(batch, 0, width)
        image, b = self._decode(batch, 1, width)
        # 两路均命中时取平均分加 1，仅保留一份候选。
        matches = text.unsqueeze(2) == image.unsqueeze(1)
        other = b.unsqueeze(1).expand_as(matches).masked_fill(~matches, -torch.inf).amax(2)
        a = torch.where(matches.any(2), (a + other) / 2 + 1, a)
        b = b.masked_fill(matches.any(1), -torch.inf)
        top = torch.cat((a, b), 1).topk(n_return_sequences, dim=1).indices
        return torch.cat((text, image), 1).gather(1, top)
