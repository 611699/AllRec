"""CARD's autoregressive T5 recommender in the AllRec model contract.

Architecture and four-token teacher forcing follow HAI-UESTC/CARD/model/main.py.
The item-ID input, causal compression expansion and collision-safe item ranking
are AllRec adapters. No pretrained T5 weights or shared framework changes.
"""
import warnings

import torch
from transformers import T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

from allrec.model import AbstractModel


class CARD(AbstractModel):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        self.n_digit = tokenizer.n_digit
        self.num_beams = int(config["card_num_beams"])
        self.constrained_generation = bool(config.get("card_constrained_generation", False))
        if self.num_beams < 1:
            raise ValueError("card_num_beams must be positive")
        mapping = torch.zeros(dataset.n_items, self.n_digit, dtype=torch.long)
        for item, tokens in tokenizer.item2tokens.items():
            mapping[dataset.item2id[item]] = torch.as_tensor(tokens, dtype=torch.long)
        if dataset.n_items < 2 or (mapping[1:] <= 0).any():
            raise ValueError("Every non-padding CARD item must have a complete SID")
        offset = 1
        for position, size in enumerate(tokenizer.codebook_sizes):
            if ((mapping[1:, position] < offset) | (mapping[1:, position] >= offset + size)).any():
                raise ValueError("CARD semantic IDs must use position-specific vocabulary offsets")
            offset += size
        self.register_buffer("item_id2tokens", mapping)
        self._build_prefix_tree(mapping)
        self.t5 = T5ForConditionalGeneration(T5Config(
            vocab_size=tokenizer.vocab_size,
            d_model=config["card_d_model"], d_ff=config["card_d_ff"],
            d_kv=config["card_d_kv"], num_layers=config["card_num_layers"],
            num_decoder_layers=config["card_num_decoder_layers"],
            num_heads=config["card_num_heads"], dropout_rate=config["card_dropout_rate"],
            pad_token_id=tokenizer.pad_token, eos_token_id=tokenizer.eos_token,
            decoder_start_token_id=tokenizer.bos_token, feed_forward_proj="relu",
            is_encoder_decoder=True, use_cache=True,
        ))

    def _build_prefix_tree(self, mapping):
        children, leaves = [{}], {}
        for item_id, sid in enumerate(mapping.tolist()[1:], start=1):
            node = 0
            for token in sid:
                if token not in children[node]:
                    children[node][token] = len(children)
                    children.append({})
                node = children[node][token]
            leaves.setdefault(node, []).append(item_id)
        self._leaf_items = leaves
        self._sid_items = {}
        for item_id, sid in enumerate(mapping.tolist()[1:], start=1):
            self._sid_items.setdefault(tuple(sid), []).append(item_id)
        self.n_unique_sids = len(leaves)
        if self.n_unique_sids < len(mapping) - 1:
            warnings.warn("CARD SID collisions remain: tied items are ranked by ascending item ID; "
                          "no random collision resolution or extra SID digit is used.",
                          UserWarning, stacklevel=2)
        offsets, edge_tokens, edge_nodes = [0], [], []
        for edges in children:
            for token, child in sorted(edges.items()):
                edge_tokens.append(token)
                edge_nodes.append(child)
            offsets.append(len(edge_tokens))
        # CSR adjacency is linear in the number of prefixes, not items x vocabulary.
        self.register_buffer("_tree_offsets", torch.tensor(offsets), persistent=False)
        self.register_buffer("_tree_tokens", torch.tensor(edge_tokens), persistent=False)
        self.register_buffer("_tree_nodes", torch.tensor(edge_nodes), persistent=False)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # The SID lookup dictionaries and prefix trie describe the tokenizer of
        # this dataset. Reject mismatched artifacts before nn.Module replaces the
        # persistent mapping buffer and silently desynchronizes those structures.
        mapping = state_dict.get(prefix + "item_id2tokens")
        if mapping is not None and (
                not isinstance(mapping, torch.Tensor)
                or not torch.equal(mapping.detach().cpu(), self.item_id2tokens.detach().cpu())):
            raise ValueError(
                "CARD checkpoint SID mapping differs from the current dataset/tokenizer. "
                "Load the matching dataset and CARD tokenizer artifacts; item IDs and "
                "semantic IDs must agree before restoring this checkpoint.")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def _encode_history(self, item_ids, attention_mask):
        if item_ids.ndim != 2 or item_ids.shape != attention_mask.shape:
            raise ValueError("CARD expects equally shaped [batch, history] IDs and masks")
        if ((item_ids < 0) | (item_ids >= self.dataset.n_items)).any():
            raise ValueError("CARD history contains an out-of-range item ID")
        mask = attention_mask.bool() & item_ids.ne(0)
        tokens = self.item_id2tokens[item_ids].masked_fill(~mask.unsqueeze(-1), 0)
        tokens = tokens.flatten(1)
        mask = mask.repeat_interleave(self.n_digit, dim=1)
        # A fully empty history remains a valid, explicitly masked padding context.
        # Keep one PAD visible to avoid all-masked softmax on some attention kernels.
        if mask.shape[1] == 0:
            raise ValueError("CARD history width must be positive")
        mask = mask.clone()
        mask[~mask.any(dim=1), 0] = True
        return tokens, mask

    def _prepare_training_inputs(self, batch):
        item_ids, mask, labels = batch["input_ids"], batch["attention_mask"], batch["labels"]
        if labels.ndim == 1:
            labels = labels.unsqueeze(1)
        if labels.ndim != 2 or labels.shape[0] != item_ids.shape[0]:
            raise ValueError("CARD labels must have shape [B], [B, 1] or [B, history]")
        valid = labels.ne(self.tokenizer.ignored_label)
        rows, positions = valid.nonzero(as_tuple=True)
        if not len(rows):
            raise ValueError("CARD training batch has no supervised targets")
        targets = labels[rows, positions]
        if ((targets <= 0) | (targets >= self.dataset.n_items)).any():
            raise ValueError("CARD targets must be valid non-padding item IDs")
        history, history_mask = item_ids[rows], mask[rows].bool()
        if labels.shape[1] == item_ids.shape[1]:
            # In compression mode labels[b, t] predicts the item after input[b, t].
            # Each target gets its own truncated encoder history (no future leakage).
            history_mask = history_mask & (
                torch.arange(item_ids.shape[1], device=item_ids.device)[None, :] <= positions[:, None])
        elif labels.shape[1] != 1:
            raise ValueError("CARD per-position labels must match history length")
        tokens, token_mask = self._encode_history(history, history_mask)
        return tokens, token_mask, self.item_id2tokens[targets]

    def forward(self, batch, return_loss=True):
        tokens, mask, labels = self._prepare_training_inputs(batch)
        # Official CARD predicts exactly the SID digits; no additional EOS target.
        return self.t5(input_ids=tokens, attention_mask=mask, labels=labels,
                       use_cache=False, return_dict=True)

    def calculate_loss(self, batch):
        return self.forward(batch).loss

    @staticmethod
    def _grouped_topk(scores, sources, batch_size, width):
        """Select finite candidates per sample without manufacturing dead beams."""
        counts = torch.bincount(sources, minlength=batch_size)
        starts = counts.cumsum(0) - counts
        columns = torch.arange(len(scores), device=scores.device) - starts[sources]
        dense = scores.new_full((batch_size, int(counts.max())), -torch.inf)
        dense[sources, columns] = scores
        values, indices = dense.topk(min(width, dense.shape[1]), dim=1)
        live = torch.isfinite(values)
        return (indices + starts[:, None])[live], values[live]

    @torch.no_grad()
    def generate(self, batch, n_return_sequences=1, return_tokens=False, **kwargs):
        """Official unconstrained beam search, or opt-in valid-prefix search.

        Invalid official beams retain a zero placeholder at their ranking position;
        they are not replaced by arbitrary valid items or moved below valid beams.
        """
        if self.constrained_generation:
            return self._generate_constrained(batch, n_return_sequences, return_tokens)
        requested = int(n_return_sequences)
        if requested < 1:
            raise ValueError("n_return_sequences must be positive")
        tokens, mask = self._encode_history(batch["input_ids"], batch["attention_mask"])
        width = max(self.num_beams, requested)
        generated = self.t5.generate(
            input_ids=tokens, attention_mask=mask, max_new_tokens=self.n_digit,
            num_beams=width, num_return_sequences=width, do_sample=False,
            return_dict_in_generate=True, output_scores=True,
        )
        # HF may terminate all beams early; restore fixed SID width before lookup.
        sequences = generated.sequences[:, 1:]
        sids = torch.zeros((len(sequences), self.n_digit), dtype=torch.long, device=tokens.device)
        length = min(sequences.shape[1], self.n_digit)
        sids[:, :length] = sequences[:, :length]
        sids = sids.view(len(tokens), width, self.n_digit).tolist()
        finite = getattr(generated, "sequences_scores", None)
        finite = (torch.isfinite(finite).view(len(tokens), width).tolist()
                  if finite is not None else [[True] * width for _ in tokens])
        predictions = torch.zeros((len(tokens), requested), dtype=torch.long, device=tokens.device)
        for row, candidates in enumerate(sids):
            ranked, seen = [], set()
            for column, sid in enumerate(candidates):
                items = self._sid_items.get(tuple(sid), []) if finite[row][column] else []
                unseen = [item for item in items if item not in seen]
                ranked.extend(unseen or [0])
                seen.update(unseen)
                if len(ranked) >= requested:
                    break
            predictions[row, :min(len(ranked), requested)] = torch.tensor(ranked[:requested], device=tokens.device)
        if return_tokens:
            return predictions, self.item_id2tokens[predictions]
        return predictions

    @torch.no_grad()
    def _generate_constrained(self, batch, n_return_sequences=1, return_tokens=False):
        """Return unique item IDs [B, K], zero-padded only if the catalog has < K.

        Exact live-prefix constraints are applied to cumulative full-vocabulary
        log probabilities. Variable live-beam counts avoid the invalid duplicate
        branches produced by fixed-width generation on tiny SID tries. All SIDs
        have the same length, so length normalization cannot change their ranking.
        """
        requested = int(n_return_sequences)
        if requested < 1:
            raise ValueError("n_return_sequences must be positive")
        tokens, mask = self._encode_history(batch["input_ids"], batch["attention_mask"])
        batch_size, device = len(tokens), tokens.device
        encoded = self.t5.encoder(input_ids=tokens, attention_mask=mask, return_dict=True)
        prefixes = torch.full((batch_size, 1), self.tokenizer.bos_token, dtype=torch.long, device=device)
        nodes = torch.zeros(batch_size, dtype=torch.long, device=device)
        sources = torch.arange(batch_size, device=device)
        scores = torch.zeros(batch_size, device=device)
        width = min(max(self.num_beams, requested), self.n_unique_sids)
        for _ in range(self.n_digit):
            outputs = self.t5(
                encoder_outputs=BaseModelOutput(last_hidden_state=encoded.last_hidden_state[sources]),
                attention_mask=mask[sources], decoder_input_ids=prefixes,
                use_cache=False, return_dict=True,
            )
            log_probs = outputs.logits[:, -1].float().log_softmax(-1)
            starts = self._tree_offsets[nodes]
            counts = self._tree_offsets[nodes + 1] - starts
            owners = torch.repeat_interleave(torch.arange(len(nodes), device=device), counts)
            local = torch.arange(len(owners), device=device) - torch.repeat_interleave(counts.cumsum(0) - counts, counts)
            edges = starts[owners] + local
            next_tokens = self._tree_tokens[edges]
            next_scores = scores[owners] + log_probs[owners, next_tokens]
            if not torch.isfinite(next_scores).all():
                raise FloatingPointError("CARD generated non-finite candidate scores")
            next_sources = sources[owners]
            selected, scores = self._grouped_topk(next_scores, next_sources, batch_size, width)
            prefixes = torch.cat((prefixes[owners[selected]], next_tokens[selected, None]), dim=1)
            nodes = self._tree_nodes[edges[selected]]
            sources = next_sources[selected]

        ranked = [[] for _ in range(batch_size)]
        for source, node in zip(sources.tolist(), nodes.tolist()):
            ranked[source].extend(self._leaf_items[node])
        predictions = torch.zeros((batch_size, requested), dtype=torch.long, device=device)
        for row, items in enumerate(ranked):
            items = items[:requested]
            predictions[row, :len(items)] = torch.tensor(items, device=device)
        if return_tokens:
            return predictions, self.item_id2tokens[predictions]
        return predictions
