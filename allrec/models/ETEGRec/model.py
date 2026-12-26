"""AllRec adaptation of RUCAIBox/ETEGRec."""
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F
from transformers import T5Config, T5Model
from transformers.modeling_outputs import Seq2SeqLMOutput

from allrec.model import AbstractModel
from .rqvae import RQVAE, mlp


class Recommender(nn.Module):
    def __init__(self, c, feature_dim):
        super().__init__()
        keys = ('d_model', 'd_kv', 'd_ff', 'num_layers', 'num_decoder_layers', 'num_heads',
                'dropout_rate', 'layer_norm_epsilon', 'initializer_factor', 'feed_forward_proj')
        self.t5 = T5Model(T5Config(vocab_size=1, use_cache=False,
                                  **{k: c[k] for k in keys}))
        self.tokens = nn.ModuleList(nn.Embedding(c['codebook_size'], c['d_model'])
                                    for _ in range(c['n_quantizers'] + 1))
        self.enc_adapter = mlp([c['d_model'], c['e_dim']])
        self.dec_adapter = mlp([c['d_model'], feature_dim])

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


class ETEGRec(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.size = config['codebook_size']
        self.width = config['n_quantizers'] + 1
        if (self.size < 2 or self.width < 2 or self.size ** self.width > 2**63
                or not max(config['topk']) <= config['num_beams'] <= self.size
                or config['cycle'] < 2):
            raise ValueError('Check code range, max(topk) <= num_beams <= codebook_size and cycle >= 2')
        self.register_buffer('features', tokenizer.cf, persistent=False)
        dim = self.features.size(1)
        self.rq = RQVAE(config, dim)
        checkpoint = torch.load(tokenizer.rq_path, map_location='cpu', weights_only=True)
        if checkpoint['n_items'] != len(self.features):
            raise ValueError('Pretrained RQ-VAE item count mismatch. Repeat ETEGRec pretraining.')
        if checkpoint.get('input_dim') != dim:
            raise ValueError(
                f"ETEGRec 预训练输入维度 {checkpoint.get('input_dim')} 与当前 SASRec_plus "
                f"协同向量维度 {dim} 不匹配，请重新预训练 RQ-VAE"
            )
        self.rq.load_state_dict(checkpoint['state_dict'])
        self.rec = Recommender(config, dim)
        self.register_buffer('codes', torch.full((dataset.n_items, self.width), -1, dtype=torch.long))
        self.register_buffer('powers', torch.tensor([self.size ** i for i in reversed(range(self.width))]),
                             persistent=False)
        self.refresh_codes()
        self.id_phase = False
        self.align = False

    @torch.no_grad()
    def refresh_codes(self):
        # Assign collision suffixes in ascending AllRec item ID order, starting at zero.
        counts = Counter()
        rows = []
        for chunk in self.features.split(4096):
            latent = self.rq.encoder(chunk)
            for digits in self.rq.quantize(latent)[2].argmin(-1).tolist():
                prefix = tuple(digits)
                suffix = counts[prefix]
                if suffix >= self.size:
                    raise ValueError(f'ETEGRec collision suffix overflow for {prefix}')
                rows.append(digits + [suffix])
                counts[prefix] += 1
        self.codes[1:] = torch.tensor(rows, device=self.codes.device)

    def set_phase(self, epoch):
        self.id_phase = epoch % self.config['cycle'] == 0
        self.align = epoch >= self.config['warm_epoch']
        self.rq.requires_grad_(self.id_phase).train(self.id_phase)
        self.rec.requires_grad_(not self.id_phase).train(not self.id_phase)

    def forward(self, batch):
        target = batch['labels'].gather(1, batch['seq_lens'].view(-1, 1) - 1).flatten()
        unique, inverse = target.unique(return_inverse=True)
        first = torch.full_like(unique, len(target))
        first.scatter_reduce_(0, inverse, torch.arange(len(target), device=target.device), 'amin')
        if self.id_phase or self.align:
            x = self.features[unique - 1]
            recon, quant_loss, item_dist = self.rq(x)
        if self.id_phase:
            loss = F.mse_loss(recon, x) + quant_loss
            if not self.align:
                return Seq2SeqLMOutput(loss=loss)

        labels = self.codes[target]
        memory, mask = self.rec.encode(self.codes[batch['input_ids']])
        decoded = self.rec.decode(memory, mask, labels[:, :-1])
        if not self.id_phase:
            logits = torch.stack([F.linear(decoded[:, i], emb.weight)
                                  for i, emb in enumerate(self.rec.tokens)], 1)
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        if self.align:
            pooled = (memory * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            seq = self.rec.enc_adapter(pooled[first])
            seq_dist = self.rq.quantize(seq)[2]
            # Official vq.py passes squared distances directly to log_softmax.
            p = seq_dist.flatten(0, 1).log_softmax(-1)
            q = item_dist.flatten(0, 1).log_softmax(-1)
            kl = (F.kl_div(p, q, reduction='batchmean', log_target=True)
                  + F.kl_div(q, p, reduction='batchmean', log_target=True))
            pref = self.rec.dec_adapter(decoded[first, 0])
            sim = F.normalize(pref) @ F.normalize(recon).T / self.config['tau']
            gold = torch.arange(len(unique), device=sim.device)
            cl = F.cross_entropy(sim, gold) + F.cross_entropy(sim.T, gold)
            loss = loss + self.config['kl_weight'] * kl + self.config['contrastive_weight'] * cl
        return Seq2SeqLMOutput(loss=loss)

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
