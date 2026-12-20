"""AllRec adaptation of junchen-fu/DIGER (gradient-fix, FrqUD)."""
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F
from transformers import T5Config, T5Model
from transformers.modeling_outputs import Seq2SeqLMOutput

from allrec.model import AbstractModel
from .rqvae import RQVAE


class Recommender(nn.Module):
    def __init__(self, c):
        super().__init__()
        keys = ('d_model', 'd_kv', 'd_ff', 'num_layers', 'num_decoder_layers', 'num_heads',
                'dropout_rate', 'layer_norm_epsilon', 'initializer_factor', 'feed_forward_proj')
        self.t5 = T5Model(T5Config(vocab_size=1, use_cache=False,
                                  **{k: c[k] for k in keys}))
        self.tokens = nn.ModuleList(nn.Embedding(c['codebook_size'], c['d_model'])
                                    for _ in range(c['n_quantizers'] + 1))

    def encode(self, codes):
        mask = codes.ne(-1).flatten(1)
        x = torch.stack([emb(codes[:, :, i].clamp_min(0))
                         for i, emb in enumerate(self.tokens)], 2).flatten(1, 2)
        x = torch.where(mask.unsqueeze(-1), x, self.t5.shared.weight[0])
        return self.t5.encoder(inputs_embeds=x, attention_mask=mask).last_hidden_state, mask

    def decode(self, memory, mask, prefix):
        x = [self.t5.shared.weight[0].expand(len(prefix), -1)]
        x.extend(self.tokens[i](prefix[:, i]) for i in range(prefix.size(1)))
        return self.t5.decoder(inputs_embeds=torch.stack(x, 1), encoder_hidden_states=memory,
                               encoder_attention_mask=mask, use_cache=False).last_hidden_state


class DIGER(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.size = config['codebook_size']
        self.width = config['n_quantizers'] + 1
        if (self.size < 2 or self.width < 2 or self.size ** self.width > 2**63
                or not max(config['topk']) <= config['num_beams'] <= self.size):
            raise ValueError('Check code range, max(topk) <= num_beams <= codebook_size')
        self.register_buffer('features', tokenizer.features, persistent=False)
        dim = self.features.size(1)
        self.rq = RQVAE(config, dim)
        checkpoint = torch.load(tokenizer.rq_path, map_location='cpu', weights_only=True)
        if checkpoint['n_items'] != len(self.features):
            raise ValueError('Pretrained RQ-VAE item count mismatch. Repeat DIGER pretraining.')
        self.rq.load_state_dict(checkpoint['state_dict'])
        self.rq.encoder.requires_grad_(False)
        self.rq.decoder.requires_grad_(False)
        self.rec = Recommender(config)
        self.register_buffer('codes', torch.full((dataset.n_items, self.width), -1, dtype=torch.long))
        self.register_buffer('powers', torch.tensor([self.size ** i for i in reversed(range(self.width))]),
                             persistent=False)
        self.refresh_codes()

    @torch.no_grad()
    def refresh_codes(self):
        # Assign collision suffixes in ascending AllRec item ID order, starting at zero.
        counts = Counter()
        rows = []
        for digits in self.rq.catalog_ids(self.features).tolist():
            prefix = tuple(digits)
            suffix = counts[prefix]
            if suffix >= self.size:
                raise ValueError(f'DIGER collision suffix overflow for {prefix}')
            rows.append(digits + [suffix])
            counts[prefix] += 1
        self.codes[1:] = torch.tensor(rows, device=self.codes.device)

    def training_losses(self, batch):
        ids = batch['input_ids']
        valid = batch['attention_mask'].bool() & ids.ne(0)
        target = batch['labels'].gather(1, batch['seq_lens'].view(-1, 1) - 1).flatten()
        # One stochastic assignment per distinct non-padding item in this batch.
        combined = torch.cat((ids[valid], target))
        unique, inverse = combined.unique(return_inverse=True)
        n = len(target)
        history = torch.zeros_like(ids)
        history[valid] = inverse[:-n]
        target_idx = inverse[-n:]
        soft, recon, vq = self.rq.assignments(self.features[unique - 1])
        cached = F.one_hot(self.codes[unique, :-1], self.size).to(soft)
        # Hard Sinkhorn IDs in forward, gradients through current noisy probabilities.
        prob = cached + (soft - soft.detach())
        mixtures = torch.stack([prob[:, i] @ self.rec.tokens[i].weight
                                for i in range(self.width - 1)], dim=1)
        suffix = self.rec.tokens[-1](self.codes[ids, -1].clamp_min(0))
        x = torch.cat((mixtures[history], suffix.unsqueeze(2)), 2).flatten(1, 2)
        mask = valid.repeat_interleave(self.width, dim=1)
        start = self.rec.t5.shared.weight[0]
        x = torch.where(mask.unsqueeze(-1), x, start)
        decoder = torch.cat((start.expand(n, 1, -1), mixtures[target_idx]), dim=1)
        hidden = self.rec.t5(inputs_embeds=x, attention_mask=mask,
                             decoder_inputs_embeds=decoder).last_hidden_state
        logits = torch.stack([F.linear(hidden[:, i], emb.weight)
                              for i, emb in enumerate(self.rec.tokens)], dim=1).float()
        semantic = -(prob[target_idx] * logits[:, :-1].log_softmax(-1)).sum() / (n * self.width)
        collision = F.cross_entropy(logits[:, -1], self.codes[target, -1]) / self.width
        return semantic, collision, recon[target_idx].mean(), vq[target_idx].mean()

    def forward(self, batch):
        return Seq2SeqLMOutput(loss=sum(self.training_losses(batch)))

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        memory, mask = self.rec.encode(self.codes[batch['input_ids']])
        b = memory.size(0)
        beams = self.config['num_beams']
        prefix = self.codes.new_empty(b, 1, 0)
        scores = memory.new_zeros(b, 1)
        for step, emb in enumerate(self.rec.tokens):
            hidden = self.rec.decode(memory, mask, prefix.flatten(0, 1))
            logits = F.linear(hidden[:, -1], emb.weight).view(b, -1, self.size)
            candidates = scores.unsqueeze(-1) + logits.log_softmax(-1)
            scores, indices = candidates.flatten(1).topk(beams)
            parent = indices // self.size
            prefix = prefix.gather(1, parent.unsqueeze(-1).expand(-1, -1, step))
            prefix = torch.cat((prefix, (indices % self.size).unsqueeze(-1)), 2)
            if step == 0:
                memory = memory.repeat_interleave(beams, dim=0)
                mask = mask.repeat_interleave(beams, dim=0)
        # Unconstrained official decoding. An invalid code occupies its rank but cannot hit.
        keys, order = (self.codes[1:] * self.powers).sum(-1).sort()
        predicted = (prefix[:, :n_return_sequences] * self.powers).sum(-1)
        pos = torch.searchsorted(keys, predicted).clamp_max(len(keys) - 1)
        return torch.where(keys[pos] == predicted, order[pos] + 1, -1)
