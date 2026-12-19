"""Beam search over the K parallel RecGPT token distributions.

Trie constraints are optional. Unmatched unconstrained paths retain their rank
and map to item 0; no catalog reranking or candidate backfill is performed.
"""

import torch
from torch import nn


class CatalogDecoder(nn.Module):
    def __init__(self, item_tokens, codebook_size):
        super().__init__()
        self.codebook_size = codebook_size
        self.n_tokens = item_tokens.shape[1]
        if codebook_size ** self.n_tokens >= 2 ** 63:
            raise ValueError('RecGPT SID integer lookup would exceed int64.')
        paths = item_tokens[1:].cpu().tolist()
        mapping = {}
        levels = [dict() for _ in range(self.n_tokens)]
        for item_id, path in enumerate(paths, start=1):
            key = 0
            for depth, token in enumerate(path):
                levels[depth].setdefault(key, set()).add(token)
                key = key * codebook_size + token
            # Same collision policy as upstream's code_to_item_dict assignment.
            mapping[key] = item_id
        keys = sorted(mapping)
        self.register_buffer('path_keys', torch.tensor(keys, dtype=torch.long), persistent=False)
        self.register_buffer('path_items', torch.tensor([mapping[k] for k in keys]), persistent=False)
        for depth, nodes in enumerate(levels):
            parents = sorted(nodes)
            edges, pointers = [], [0]
            for parent in parents:
                edges.extend(sorted(nodes[parent]))
                pointers.append(len(edges))
            self.register_buffer(f'parents_{depth}', torch.tensor(parents), persistent=False)
            self.register_buffer(f'pointers_{depth}', torch.tensor(pointers), persistent=False)
            self.register_buffer(f'edges_{depth}', torch.tensor(edges), persistent=False)

    def _children(self, depth, keys):
        parents = getattr(self, f'parents_{depth}')
        pointers = getattr(self, f'pointers_{depth}')
        edges = getattr(self, f'edges_{depth}')
        position = torch.searchsorted(parents, keys.contiguous())
        safe = position.clamp(max=len(parents) - 1)
        matched = (position < len(parents)) & (parents[safe] == keys)
        begin, end = pointers[safe], pointers[safe + 1]
        counts = torch.where(matched, end - begin, 0)
        width = max(1, int(counts.max().item()))
        offsets = torch.arange(width, device=keys.device)
        indices = (begin[..., None] + offsets).clamp(max=len(edges) - 1)
        return edges[indices], offsets < counts[..., None]

    def forward(self, log_probs, width, n_return_sequences, constrained):
        batch_size = log_probs.shape[0]
        scores = log_probs.new_zeros(batch_size, 1)
        paths = torch.empty(batch_size, 1, 0, dtype=torch.long, device=log_probs.device)
        keys = torch.zeros(batch_size, 1, dtype=torch.long, device=log_probs.device)
        for depth in range(self.n_tokens):
            if constrained:
                choices, valid = self._children(depth, keys)
                batch_index = torch.arange(batch_size, device=keys.device)[:, None, None]
                increments = log_probs[batch_index, depth, choices]
                increments = increments.masked_fill(~valid, -torch.inf)
            else:
                # Only the best `width` tokens per position can enter a top-width
                # Cartesian-product beam. This avoids [B,beam,vocab] expansion.
                increments, choices = log_probs[:, depth].topk(min(width, self.codebook_size), dim=-1)
                choices = choices[:, None].expand(-1, keys.shape[1], -1)
                increments = increments[:, None].expand_as(choices)
            candidate_scores = scores[..., None] + increments
            n_choices = choices.shape[-1]
            scores, selected = candidate_scores.flatten(1).topk(
                min(width, candidate_scores.shape[1] * n_choices), dim=-1
            )
            parent = selected // n_choices
            chosen = choices.flatten(1).gather(1, selected)
            paths = torch.cat([
                paths.gather(1, parent[..., None].expand(-1, -1, depth)), chosen[..., None]
            ], dim=-1)
            keys = keys.gather(1, parent) * self.codebook_size + chosen
        if scores.shape[1] < n_return_sequences:
            missing = n_return_sequences - scores.shape[1]
            scores = torch.cat([scores, scores.new_full((batch_size, missing), -torch.inf)], dim=1)
            keys = torch.cat([keys, keys.new_zeros(batch_size, missing)], dim=1)
            paths = torch.cat([paths, paths.new_full((batch_size, missing, self.n_tokens), self.codebook_size)], dim=1)
        scores, keys, paths = (value[:, :n_return_sequences] for value in (scores, keys, paths))
        position = torch.searchsorted(self.path_keys, keys.contiguous())
        safe = position.clamp(max=len(self.path_keys) - 1)
        valid = (position < len(self.path_keys)) & (self.path_keys[safe] == keys) & torch.isfinite(scores)
        item_ids = torch.where(valid, self.path_items[safe], 0)
        paths = paths.masked_fill(~torch.isfinite(scores)[..., None], self.codebook_size)
        return item_ids, paths
