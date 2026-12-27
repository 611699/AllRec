"""Group-parallel constrained beam search for fixed-length catalog codes."""
import torch
from torch import nn


class Catalog(nn.Module):
    def __init__(self, codes):
        super().__init__()
        # Each row represents a valid prefix. Column j is the next SID digit
        # within this level. Store only actual children, padded per level.
        parents = torch.unique(codes[:, :1], dim=0, sorted=True)
        self.register_buffer("groups", parents.flatten(), persistent=False)
        self.depth = codes.size(1) - 1
        for level in range(self.depth):
            children, inverse = torch.unique(
                codes[:, :level + 2], dim=0, sorted=True, return_inverse=True
            )
            _, counts = torch.unique_consecutive(children[:, :-1], dim=0, return_counts=True)
            width = int(counts.max())
            index = torch.arange(width) + (counts.cumsum(0) - counts)[:, None]
            index[torch.arange(width) >= counts[:, None]] = -1
            self.register_buffer(f"edges_{level}", index, persistent=False)
            self.register_buffer(f"tokens_{level}", children[:, -1].contiguous(), persistent=False)

        # Resolve a collision uniformly among items with the same grouped code.
        order = inverse.argsort()
        sizes = inverse.bincount()
        self.register_buffer("items", order + 1, persistent=False)
        self.register_buffer("sizes", sizes, persistent=False)
        self.register_buffer("starts", sizes.cumsum(0) - sizes, persistent=False)
        self.has_collisions = bool((sizes > 1).any())

    def search(self, t5, inputs, mask, beams, k):
        batch = inputs.size(0)
        groups = self.groups.numel()
        encoder = t5.encoder(input_ids=inputs, attention_mask=mask).last_hidden_state

        def next_scores(prefix):
            repeats = prefix.size(0) // batch
            out = t5(encoder_outputs=(encoder.repeat_interleave(repeats, 0),),
                     attention_mask=mask.repeat_interleave(repeats, 0),
                     decoder_input_ids=prefix, use_cache=False)
            return out.logits[:, -1].float().log_softmax(-1)

        start = inputs.new_zeros(batch, 1)
        scores = next_scores(start)[:, self.groups].reshape(-1, 1)
        nodes = torch.arange(groups, device=inputs.device).repeat(batch).view(-1, 1)
        prefix = torch.stack((torch.zeros_like(nodes), self.groups[nodes]), dim=-1)
        for level in range(self.depth):
            edges = getattr(self, f"edges_{level}")[nodes]
            tokens = getattr(self, f"tokens_{level}")[edges]
            logp = next_scores(prefix.flatten(0, 1)).view(*nodes.shape, -1)
            candidates = scores.unsqueeze(-1) + logp.gather(2, tokens)
            candidates = candidates.masked_fill(edges < 0, -torch.inf).flatten(1)
            scores, selected = candidates.topk(min(beams, candidates.size(1)), dim=1)
            nodes = edges.flatten(1).gather(1, selected).clamp_min(0)
            parents = selected // edges.size(2)
            prefix = prefix.gather(1, parents.unsqueeze(-1).expand(-1, -1, prefix.size(2)))
            token = tokens.flatten(1).gather(1, selected)
            prefix = torch.cat((prefix, token.unsqueeze(-1)), dim=2)

        # All paths have equal length. Include EOS before comparing groups.
        eos = next_scores(prefix.flatten(0, 1))[:, t5.config.eos_token_id]
        scores = (scores + eos.view_as(scores)).view(batch, -1)
        best, indices = scores.topk(k, dim=1)
        leaves = nodes.reshape(batch, -1).gather(1, indices)
        offsets = self.starts[leaves]
        if self.has_collisions:
            offsets = offsets + (torch.rand_like(best) * self.sizes[leaves]).long()
        return self.items[offsets].masked_fill(~best.isfinite(), 0)
