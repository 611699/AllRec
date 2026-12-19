"""GenPlugin on T5, adapted from KDEGroup/GenPlugin LETTER-TIGER and -RAR."""

import random

import torch
from torch import nn
import torch.nn.functional as F
from transformers import T5Config, T5EncoderModel, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

from allrec.model import AbstractModel
from .collaborative import CollaborativeSASRec


class GenPlugin(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.width = tokenizer.n_digit
        self.size = tokenizer.codebook_size
        self.eos = tokenizer.eos_token
        self.beams = int(config["num_beams"])
        if self.beams < max(config["topk"]) or max(config["topk"]) >= dataset.n_items:
            raise ValueError("GenPlugin requires topk <= num_beams and topk <= catalog size.")
        if min(config["kl_temperature"], config["contrast_temperature"]) <= 0:
            raise ValueError("Contrast and KL temperatures must be positive.")
        if not 1 <= config["ssg_topk"] <= tokenizer.vocab_size:
            raise ValueError("Invalid ssg_topk for this SID vocabulary.")
        if not all(0 <= config[key] <= 1 for key in ("ssg_batch_probability", "ssg_token_probability")):
            raise ValueError("SSG probabilities must be between 0 and 1.")
        cfg = T5Config(
            vocab_size=tokenizer.vocab_size, pad_token_id=0, decoder_start_token_id=0,
            eos_token_id=self.eos, use_cache=False, tie_word_embeddings=True,
            **{key: config[key] for key in (
                "d_model", "d_kv", "d_ff", "num_layers", "num_decoder_layers",
                "num_heads", "dropout_rate", "layer_norm_epsilon", "feed_forward_proj"
            )}
        )
        self.t5 = T5ForConditionalGeneration(cfg)
        # The language view has its own encoder but feeds the exact same decoder and head.
        self.text_encoder = T5EncoderModel(cfg).encoder
        self.text_encoder.embed_tokens = None
        text = torch.from_numpy(tokenizer.text_embs)
        self.register_buffer("text_table", F.pad(text, (0, 0, 1, 0)), persistent=False)
        self.projection = nn.Sequential(
            nn.Linear(text.shape[1], config["projection_dim"]),
            nn.Linear(config["projection_dim"], cfg.d_model),
        )
        cf_config = dict(config, activation_function="gelu_new")
        for key in ("n_embd", "n_head", "n_inner", "temperature", "resid_pdrop",
                    "embd_pdrop", "attn_pdrop", "initializer_range", "layer_norm_epsilon"):
            cf_config[key] = config["cf_" + key]
        self.cf = CollaborativeSASRec(cf_config, dataset, tokenizer)
        self.cf.stage = "cf"

        codes = [tokenizer.item2tokens[item] for item in tokenizer.id2item[1:]]
        self.register_buffer("item_id2tokens", torch.tensor([(0,) * self.width] + codes))
        self._build_trie(codes)
        self.register_buffer("rar_active", torch.tensor(False))
        self.epoch = 0
        self.set_stage("pretrain")

    def _build_trie(self, codes):
        # Rows index legal prefixes. A final child is the 1-based AllRec item ID.
        nodes = {(): 0}
        for depth in range(self.width):
            children = {}
            edges = torch.full((len(nodes), self.size), -1, dtype=torch.long)
            for item_id, code in enumerate(codes, start=1):
                child = children.setdefault(code[:depth + 1], len(children))
                digit = code[depth] - depth * self.size - 1
                edges[nodes[code[:depth]], digit] = item_id if depth + 1 == self.width else child
            self.register_buffer(f"edges_{depth}", edges, persistent=False)
            nodes = children

    def set_stage(self, stage):
        if stage not in ("pretrain", "rar"):
            raise ValueError(f"Unknown GenPlugin stage: {stage}")
        self.memory = None
        self.stage = stage
        self.rar_active.fill_(stage == "rar")
        self.requires_grad_(stage == "pretrain")
        self.cf.requires_grad_(False)
        if stage == "rar":
            # Freeze shared input and output embeddings along with both encoders.
            self.t5.decoder.block.requires_grad_(True)
            self.t5.decoder.final_layer_norm.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        # RAR freezes encoder parameters, but keeps encoder dropout during training.
        super().train(mode)
        self.cf.eval()
        return self

    def get_extra_state(self):
        return list(self.tokenizer.id2item)

    def set_extra_state(self, mapping):
        if mapping != list(self.tokenizer.id2item):
            raise ValueError("GenPlugin checkpoint item order does not match the dataset.")

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        if not torch.equal(self.item_id2tokens.cpu(), state_dict["item_id2tokens"].cpu()):
            raise ValueError("GenPlugin checkpoint SID mapping does not match the current cache.")
        result = super().load_state_dict(state_dict, strict=strict, **kwargs)
        self.set_stage("rar" if self.rar_active.item() else "pretrain")
        return result

    def encode_id(self, ids, lengths):
        # [B,L] -> [B,L*D+1]. EOS immediately follows each user's last valid SID.
        tokens = F.pad(self.item_id2tokens[ids].flatten(1), (0, 1))
        tokens.scatter_(1, lengths[:, None] * self.width, self.eos)
        mask = tokens.ne(0)
        return self.t5.encoder(input_ids=tokens, attention_mask=mask).last_hidden_state, mask

    def _context(self, ids, batch):
        states, mask = self.encode_id(ids, batch["seq_lens"])
        if self.stage == "rar":
            if self.memory is None:
                raise RuntimeError("Rebuild GenPlugin retrieval after restoring the encoder.")
            split = "train" if self.training else ("test" if "test" in self.memory else "val")
            neighbors, valid = self.memory[split].lookup(batch["row_id"])
            states = torch.cat((neighbors.to(states.dtype), states), dim=1)
            mask = torch.cat((valid, mask), dim=1)
        return states, mask

    def _decode(self, states, mask, labels, decoder_embeddings=None):
        return self.t5(encoder_outputs=BaseModelOutput(last_hidden_state=states),
                       attention_mask=mask, labels=labels, decoder_inputs_embeds=decoder_embeddings,
                       return_dict=True)

    def _ssg(self, logits, labels):
        cfg = self.config
        if (not self.training or self.epoch < cfg["ssg_start_epoch"]
                or random.random() >= cfg["ssg_batch_probability"]):
            return None
        # The official SSG normalizes the raw top-k logits, with a shared draw per position.
        scores, tokens = logits[:, :-1].float().topk(cfg["ssg_topk"], dim=-1)
        weights = scores / (scores.sum(-1, keepdim=True) + 1e-9)
        predicted = (self.t5.shared(tokens) * weights.unsqueeze(-1)).sum(-2)
        gold = self.t5.shared(labels[:, :-1])
        replace = [False] + [random.random() < cfg["ssg_token_probability"]
                             for _ in range(self.width - 1)]
        mixed = torch.where(torch.tensor(replace, device=gold.device)[None, :, None],
                            predicted.to(gold.dtype), gold)
        bos = self.t5.shared.weight[0].view(1, 1, -1).expand(labels.shape[0], -1, -1)
        return torch.cat((bos, mixed), dim=1)

    def _alignment(self, ids, text, id_logits, text_logits):
        # As upstream, mask each view then drop its final column before aligning item slots.
        batch_size, length, dim = text.shape
        ids = ids[:, :-1].reshape(batch_size, length - 1, self.width, dim).sum(2).flatten(0, 1)
        text = text[:, :-1].flatten(0, 1)
        similarity = (ids @ text.T) / self.config["contrast_temperature"]
        target = torch.arange(len(ids), device=ids.device)
        contrast = F.cross_entropy(similarity, target) + F.cross_entropy(similarity.T, target)
        a = id_logits[:, :-1].float() / self.config["kl_temperature"]
        b = text_logits[:, :-1].float() / self.config["kl_temperature"]
        kl = (F.kl_div(a.log_softmax(-1), b.softmax(-1), reduction="none").sum(-1)
              + F.kl_div(b.log_softmax(-1), a.softmax(-1), reduction="none").sum(-1)).mean()
        return self.config["contrast_weight"] * contrast + self.config["kl_weight"] * kl

    def forward(self, batch):
        lengths = batch["seq_lens"]
        ids = batch["input_ids"][:, :int(lengths.max())]
        targets = batch["labels"]
        if targets.shape[1] > 1:  # Training labels are aligned to the last valid history item.
            targets = targets.gather(1, lengths[:, None] - 1)
        labels = F.pad(self.item_id2tokens[targets.squeeze(1)], (0, 1), value=self.eos)
        if self.stage == "rar":
            return self._decode(*self._context(ids, batch), labels)

        text_ids = F.pad(ids, (0, 1))
        text_mask = torch.arange(text_ids.shape[1], device=ids.device)[None, :] <= lengths[:, None]
        text_states = self.text_encoder(inputs_embeds=self.projection(self.text_table[text_ids]),
                                        attention_mask=text_mask).last_hidden_state
        text_out = self._decode(text_states, text_mask, labels)
        mixed = self._ssg(text_out.logits, labels)
        states, mask = self.encode_id(ids, lengths)
        output = self._decode(states, mask, labels, mixed)
        alignment = self._alignment(states * mask.unsqueeze(-1), text_states * text_mask.unsqueeze(-1),
                                    output.logits, text_out.logits)
        output.loss = output.loss + text_out.loss + alignment
        return output

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1):
        """Fixed-length constrained beam search. Only complete catalog SIDs can be returned."""
        if not 1 <= n_return_sequences <= self.beams:
            raise ValueError("Requested too many GenPlugin predictions.")
        states, mask = self._context(batch["input_ids"], batch)
        batch_size = len(states)
        nodes = mask.new_zeros((batch_size, 1), dtype=torch.long)
        scores = states.new_zeros(nodes.shape, dtype=torch.float32)
        prefixes = nodes.unsqueeze(-1)
        for depth in range(self.width + 1):
            width = nodes.shape[1]
            hidden = self.t5.decoder(
                input_ids=prefixes.flatten(0, 1),
                encoder_hidden_states=states.repeat_interleave(width, dim=0),
                encoder_attention_mask=mask.repeat_interleave(width, dim=0),
                use_cache=False,
            ).last_hidden_state[:, -1]
            logits = self.t5.lm_head(hidden * self.t5.config.d_model ** -0.5)
            log_probs = logits.float().log_softmax(-1)
            if depth == self.width:
                # The official T5 trie includes EOS. Score it before ranking completed items.
                scores = scores + log_probs[:, self.eos].reshape_as(scores)
                break
            start = 1 + depth * self.size
            step = log_probs[:, start:start + self.size]
            children = getattr(self, f"edges_{depth}")[nodes]
            step = (step.reshape_as(children) + scores.unsqueeze(-1)).masked_fill(children < 0, -torch.inf)
            scores, choice = step.flatten(1).topk(min(self.beams, width * self.size), dim=1)
            nodes = children.flatten(1).gather(1, choice).clamp_min(0)
            parents = (choice // self.size).unsqueeze(-1).expand(-1, -1, depth + 1)
            prefixes = torch.cat((prefixes.gather(1, parents), (start + choice % self.size).unsqueeze(-1)), -1)
        order = scores.topk(n_return_sequences, dim=1).indices
        return nodes.masked_fill(~scores.isfinite(), 0).gather(1, order)
