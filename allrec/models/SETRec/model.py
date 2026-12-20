"""SETRec with the pretrained T5 backend, adapted from https://github.com/Linxyhaha/SETRec."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, T5Model
from transformers.modeling_outputs import SequenceClassifierOutput

from allrec.model import AbstractModel


def _set_bias(self, query_length, key_length, device=None, cache_position=None):
    """Share relative positions within items and exclude sibling attention."""
    idx = torch.arange(key_length, device=device)
    inside = (idx >= self.prompt_length) & (idx < key_length - self.response_length)
    item_pos = self.prompt_length + (idx - self.prompt_length) // self.set_width
    pos = torch.where(inside, item_pos, idx)
    distance = pos[None, :] - pos[:, None]
    buckets = self._relative_position_bucket(
        distance, bidirectional=True, num_buckets=self.relative_attention_num_buckets,
        max_distance=self.relative_attention_max_distance)
    bias = self.relative_attention_bias(buckets).permute(2, 0, 1).unsqueeze(0)
    siblings = distance.eq(0) & idx[:, None].ne(idx[None, :])
    return bias.masked_fill(siblings, torch.finfo(bias.dtype).min)


def _mlp(dims):
    layers = []
    for i, (src, dst) in enumerate(zip(dims, dims[1:])):
        if i:
            layers.append(nn.ReLU())
        layer = nn.Linear(src, dst)
        nn.init.xavier_normal_(layer.weight)
        nn.init.zeros_(layer.bias)
        layers.append(layer)
    return nn.Sequential(*layers)


class SETRec(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.width = config['n_sem'] + 1
        if self.width < 2 or not 0 <= config['beta'] <= 1:
            raise ValueError('SETRec requires n_sem >= 1 and beta in [0, 1]')
        source = config['base_model']
        self.t5 = T5Model.from_pretrained(source)
        self.t5.config.use_cache = False
        vocab = AutoTokenizer.from_pretrained(source)
        for name, text in [('prompt', 'What would user be likely to purchase next after buying items'),
                           ('response', '?;')]:
            ids = vocab(text, add_special_tokens=False, return_tensors='pt')['input_ids']
            self.register_buffer(name, ids, persistent=False)
        # The first encoder block computes the relative bias shared by all layers.
        attention = self.t5.encoder.block[0].layer[0].SelfAttention
        attention.set_width = self.width
        attention.compute_bias = _set_bias.__get__(attention)
        attention.prompt_length = self.prompt.size(1)
        attention.response_length = self.response.size(1)
        hidden = self.t5.config.d_model
        self.register_buffer('cf', tokenizer.cf, persistent=False)
        self.register_buffer('text', tokenizer.text, persistent=False)
        self.cf_proj = nn.Linear(self.cf.size(1), hidden)
        dims = [self.text.size(1), *config['ae_layers'], hidden * config['n_sem']]
        self.encoder = _mlp(dims)
        self.decoder = _mlp(dims[::-1])
        self.queries = nn.Embedding(self.width, hidden)

    def _scores(self, batch, reconstruct):
        ids = batch['input_ids']
        valid = batch['attention_mask'].bool()
        b = ids.size(0)
        # Catalog rows are zero-based, AllRec item IDs start at one.
        sem = self.encoder(self.text)
        cf = self.cf_proj(self.cf)
        catalog = torch.cat((cf[:, None], sem.view(len(cf), self.width - 1, -1)), dim=1)
        history = catalog[(ids - 1).clamp_min(0)].flatten(1, 2)
        prompt = self.t5.shared(self.prompt).expand(b, -1, -1)
        response = self.t5.shared(self.response).expand(b, -1, -1)
        inputs = torch.cat((prompt, history, response), dim=1)
        mask = F.pad(valid.repeat_interleave(self.width, dim=1),
                     (prompt.size(1), response.size(1)), value=True)
        # Each query attends to itself and cross-attends to the entire valid history.
        diagonal = torch.eye(self.width, dtype=torch.bool, device=ids.device)
        query_mask = inputs.new_zeros(1, 1, self.width, self.width)
        query_mask.masked_fill_(~diagonal, torch.finfo(inputs.dtype).min)
        hidden = self.t5(inputs_embeds=inputs, attention_mask=mask,
                         decoder_inputs_embeds=self.queries.weight.expand(b, -1, -1),
                         decoder_attention_mask=query_mask).last_hidden_state
        queries = hidden.transpose(0, 1)
        scores = torch.bmm(queries, catalog.permute(1, 2, 0))
        mse = None
        if reconstruct:
            rows = ids[valid] - 1
            mse = F.mse_loss(self.decoder(sem[rows]), self.text[rows])
        return scores, mse

    def forward(self, batch):
        scores, mse = self._scores(batch, reconstruct=True)
        targets = batch['labels'].reshape(len(batch['input_ids']), -1)
        if targets.size(1) > 1:
            targets = targets.gather(1, batch['seq_lens'].reshape(-1, 1) - 1)
        gold = (targets.flatten() - 1).repeat(self.width)
        loss = F.cross_entropy(scores.flatten(0, 1), gold) + self.config['alpha'] * mse
        return SequenceClassifierOutput(loss=loss)

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        scores, _ = self._scores(batch, reconstruct=False)
        beta = self.config['beta']
        ranking = (1 - beta) * scores[0] + beta * scores[1:].sum(0)
        k = min(n_return_sequences, ranking.size(1))
        items = ranking.topk(k, dim=1).indices + 1
        return F.pad(items, (0, n_return_sequences - k), value=-1)
