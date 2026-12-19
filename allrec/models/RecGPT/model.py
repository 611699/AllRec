"""Single-dataset RecGPT: upstream FSQ, hybrid attention, semantic auxiliary path.

Paper: https://arxiv.org/abs/2506.06270
Source reference: HKUDS/RecGPT@cd19656e455f514a94fd1e41f43aa38381d0a90c.
Uses AllRec sliding-window last-target supervision rather than multi-domain
full-sequence pretraining. No pretrained language-model weights are loaded.
"""

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2Model

from allrec.model import AbstractModel
from allrec.models.RecGPT.decoding import CatalogDecoder


@dataclass
class Output:
    loss: torch.Tensor | None
    logits: torch.Tensor


class RecGPT(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.n_tokens = tokenizer.n_codebook
        self.num_beams = int(config['num_beams'])
        self.constrained_generation = bool(config['constrained_generation'])
        self.decoding_temperature = float(config['decoding_temperature'])
        if self.num_beams < 1 or self.decoding_temperature <= 0:
            raise ValueError('RecGPT num_beams and decoding_temperature must be positive.')
        tokens = torch.full((dataset.n_items, self.n_tokens), tokenizer.pad_token, dtype=torch.long)
        for item, path in tokenizer.item2tokens.items():
            tokens[dataset.item2id[item]] = torch.tensor(path)
        self.register_buffer('item_id2tokens', tokens)
        self.register_buffer('item_text_features', tokenizer.item_text_features.clone(), persistent=False)
        self.semantic_metadata = tokenizer.metadata
        gpt_config = GPT2Config(
            vocab_size=tokenizer.vocab_size,
            n_positions=config['max_item_seq_len'] * self.n_tokens,
            n_embd=config['n_embd'], n_layer=config['n_layer'], n_head=config['n_head'],
            n_inner=config['n_inner'], activation_function=config['activation_function'],
            resid_pdrop=config['resid_pdrop'], embd_pdrop=config['embd_pdrop'],
            attn_pdrop=config['attn_pdrop'], layer_norm_epsilon=config['layer_norm_epsilon'],
            initializer_range=config['initializer_range'], pad_token_id=tokenizer.pad_token,
            use_cache=False, attn_implementation='eager',
        )
        self.gpt2 = GPT2Model(gpt_config)
        chunk_dimension = self.item_text_features.shape[1] // self.n_tokens
        self.auxiliary_projection = nn.Linear(chunk_dimension, config['n_embd'], bias=False)
        self.norm_auxiliary = nn.LayerNorm(config['n_embd'])
        self.norm_tokens = nn.LayerNorm(config['n_embd'])
        self.prediction_head = nn.Linear(config['n_embd'], tokenizer.vocab_size, bias=False)
        self.catalog_decoder = CatalogDecoder(tokens, tokenizer.codebook_size)
        self.log(f'[RecGPT] official tanh FSQ, constrained_generation={self.constrained_generation}')

    def get_extra_state(self):
        return self.semantic_metadata

    def set_extra_state(self, state):
        if state != self.semantic_metadata:
            raise RuntimeError('RecGPT checkpoint text/item/FSQ metadata differs from the tokenizer.')

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        saved = state.get(prefix + 'item_id2tokens')
        if saved is not None and not torch.equal(saved.detach().cpu(), self.item_id2tokens.cpu()):
            raise RuntimeError('RecGPT checkpoint SID mapping differs from the tokenizer.')
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def _history_states(self, batch, output_attentions=False):
        item_ids, item_mask = batch['input_ids'], batch['attention_mask'].bool()
        batch_size, history_length = item_ids.shape
        tokens = self.item_id2tokens[item_ids].flatten(1, 2)
        valid = item_mask.repeat_interleave(self.n_tokens, dim=1)
        token_embeddings = self.norm_tokens(self.gpt2.wte(tokens)) * valid[..., None]
        chunks = self.item_text_features[item_ids].reshape(
            batch_size, history_length * self.n_tokens, -1
        )
        auxiliary = self.norm_auxiliary(self.auxiliary_projection(chunks)) * valid[..., None]
        inputs = token_embeddings + auxiliary
        # Paper Eq. (7): within-item bidirectional; previous-item-only across items.
        # Use the full additive mask so modern Transformers does not add a second
        # strictly causal token mask that would undo intra-item bidirectionality.
        positions = torch.arange(tokens.shape[1], device=tokens.device) // self.n_tokens
        allowed = (positions[:, None] >= positions[None, :])[None, None] & valid[:, None, None, :]
        attention_mask = inputs.new_zeros(allowed.shape).masked_fill(
            ~allowed, torch.finfo(inputs.dtype).min
        )
        outputs = self.gpt2(
            inputs_embeds=inputs, attention_mask=attention_mask,
            use_cache=False, output_attentions=output_attentions, return_dict=True,
        )
        return outputs

    def _next_logits(self, batch):
        states = self._history_states(batch).last_hidden_state
        lengths = batch['attention_mask'].long().sum(-1)
        if (lengths <= 0).any():
            raise ValueError('RecGPT requires at least one historical item per sample.')
        positions = (lengths[:, None] - 1) * self.n_tokens + torch.arange(
            self.n_tokens, device=states.device
        )
        last_item = states.gather(1, positions[..., None].expand(-1, -1, states.shape[-1]))
        # The entire current item predicts the next K tokens in one forward pass.
        return self.prediction_head(last_item)

    def forward(self, batch, return_loss=True):
        logits = self._next_logits(batch)
        loss = None
        if return_loss:
            labels = batch['labels'].reshape(logits.shape[0], -1)
            valid = labels != self.tokenizer.ignored_label
            if not (valid.sum(-1) == 1).all():
                raise ValueError('RecGPT slide_window expects exactly one target item per sample.')
            targets = self.item_id2tokens[labels[valid]]
            loss = F.cross_entropy(logits.reshape(-1, self.tokenizer.vocab_size), targets.reshape(-1))
        return Output(loss=loss, logits=logits)

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1, generate_heatmap=False, return_tokens=False):
        if not 1 <= n_return_sequences <= self.num_beams:
            raise ValueError('RecGPT requires 1 <= n_return_sequences <= num_beams.')
        logits = self._next_logits(batch)
        log_probs = F.log_softmax(logits.float() / self.decoding_temperature, dim=-1)
        item_ids, paths = self.catalog_decoder(
            log_probs[..., :self.tokenizer.codebook_size], self.num_beams,
            n_return_sequences, self.constrained_generation,
        )
        return (item_ids, paths) if return_tokens else item_ids
