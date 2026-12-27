"""BLOGER joint quantizer and sequential recommender."""
import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutput

from allrec.model import AbstractModel
from .backbone import Recommender
from .rqvae.quantizer import RQVAE


class Catalog(nn.Module):
    """以有序边表存储合法前缀，解码时在设备端批量查询。"""
    def __init__(self, codes, size):
        super().__init__()
        self.size = size
        state = torch.zeros(len(codes), dtype=torch.long)
        for level, digit in enumerate(codes.T):
            keys, state = torch.unique(state * size + digit, sorted=True, return_inverse=True)
            self.register_buffer(f"edges_{level}", keys, persistent=False)
        self.register_buffer("items", state.argsort() + 1, persistent=False)

    def advance(self, state, level):
        keys = getattr(self, f"edges_{level}")
        query = state.unsqueeze(-1) * self.size + torch.arange(self.size, device=state.device)
        index = torch.searchsorted(keys, query).clamp_max(len(keys) - 1)
        return index, keys[index] == query


class BLOGER(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.register_buffer("features", tokenizer.features, persistent=False)
        self.rq = RQVAE(self.features.size(-1), config)
        self.rec = Recommender(config, tokenizer.vocab_size)

    def assign(self, batch):
        lengths = batch["seq_lens"].view(-1)
        labels = batch["labels"]
        if labels.size(1) > 1:
            labels = labels.gather(1, (lengths - 1).unsqueeze(1))
        ids = torch.cat((batch["input_ids"], labels), dim=1)
        codes, probs, loss = self.rq(self.features[ids], ids.ne(0))
        return (codes, probs, lengths), loss

    def forward(self, batch):
        with torch.no_grad():
            inputs, _ = self.assign(batch)
        return self.rec(*inputs)

    @torch.no_grad()
    def build_catalog(self):
        codes = torch.cat([self.rq(x, codes_only=True)
                           for x in self.features[1:].split(self.config["rqvae_batch_size"])])
        unique, groups = torch.unique(codes, dim=0, return_inverse=True)
        self.catalog = Catalog(unique, self.tokenizer.size)
        self.tokens = torch.nn.functional.pad(codes + self.rec.offset, (0, 0, 1, 0))
        # 将同一 SID 的物品连续存放，生成时按组采样，不访问目标标签。
        self.item_order = groups.argsort(stable=True) + 1
        self.group_sizes = groups.bincount(minlength=len(unique))
        self.group_start = self.group_sizes.cumsum(0) - self.group_sizes
        self.log(f"[BLOGER] SID collision_rate={1 - len(unique) / len(codes):.6f}")

    def _decode(self, batch, width):
        catalog = self.catalog
        history = self.tokens[batch["input_ids"]].flatten(1)
        length = batch["seq_lens"].reshape(-1, 1) * self.tokenizer.n_digit
        ids = torch.nn.functional.pad(history, (0, 1)).scatter_(1, length, 1)
        mask = ids.ne(0)
        hidden = self.rec.t5.encoder(input_ids=ids, attention_mask=mask).last_hidden_state

        state = ids.new_zeros(len(ids), 1)
        prefix = state.unsqueeze(-1)
        scores = hidden.new_zeros(state.shape, dtype=torch.float32)
        for level in range(self.tokenizer.n_digit + 1):
            beams = state.size(1)
            logits = self.rec.t5(
                encoder_outputs=BaseModelOutput(last_hidden_state=hidden.repeat_interleave(beams, 0)),
                attention_mask=mask.repeat_interleave(beams, 0),
                decoder_input_ids=prefix.flatten(0, 1),
            ).logits[:, -1]
            probs = logits.float().log_softmax(-1).view(len(ids), beams, -1)
            if level == self.tokenizer.n_digit:
                scores = (scores + probs[:, :, 1]) / (level + 1)
                break
            start = 2 + level * catalog.size
            nodes, valid = catalog.advance(state, level)
            candidates = scores.unsqueeze(-1) + probs[:, :, start:start + catalog.size]
            candidates = candidates.masked_fill(~valid, -torch.inf).flatten(1)
            count = min(width, len(getattr(catalog, f"edges_{level}")))
            scores, chosen = candidates.topk(count, dim=1)
            state = nodes.flatten(1).gather(1, chosen)
            parents = chosen // catalog.size
            history = prefix.gather(1, parents.unsqueeze(-1).expand(-1, -1, prefix.size(-1)))
            prefix = torch.cat((history, (start + chosen % catalog.size).unsqueeze(-1)), dim=2)
        return catalog.items[state.gather(1, scores.argsort(dim=1, descending=True))] - 1

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        if not hasattr(self, "catalog"):
            self.build_catalog()
        width = max(self.config["num_beams"], n_return_sequences)
        groups = self._decode(batch, width)[:, :n_return_sequences]
        sizes = self.group_sizes[groups]
        offsets = (torch.rand(groups.shape, device=groups.device) * sizes).long()
        items = self.item_order[self.group_start[groups] + offsets]
        # 整个物品库的唯一 SID 数可能少于评估 K，空位不计命中。
        return torch.nn.functional.pad(items, (0, n_return_sequences - items.size(1)))
