"""Adapted from https://github.com/yuyq18/PLB (Apache-2.0, see root NOTICE).

Aggregate sufficient statistics across ranks before updating the two buffers.
"""
import torch
from torch import distributed as dist, nn
from torch.nn import functional as F


@torch.no_grad()
def group_means(values, groups, sync=True):
    # Fixed size even if a rank contains only one group.
    membership = (torch.arange(2, device=groups.device)[:, None] == groups).float()
    stats = torch.cat((membership @ values.float(), membership.sum(1, keepdim=True)), dim=1)
    if sync and dist.is_initialized():
        dist.all_reduce(stats)
    return stats[:, :-1] / stats[:, -1:].clamp_min(1), stats[:, -1:] > 0


class PrefixBalance(nn.Module):
    def __init__(self, config, length):
        super().__init__()
        self.eta = config["eta_dro"]
        self.alpha = config["erm_alpha"]
        self.scale = config["adaptive_bias_scale"]
        self.register_buffer("group_prob_running_avg", torch.full((2,), 0.5))
        self.register_buffer("group_step_weights", torch.full((2, length), 0.5))

    def forward(self, logits, labels, groups):
        # All targets have the same length, including the group token and EOS.
        logits = logits.float()
        if self.training:
            with torch.no_grad():
                probs = logits.softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
                means, present = group_means(probs.mean(1, keepdim=True), groups)
                avg = self.group_prob_running_avg
                avg.lerp_(means[:, 0], 0.01 * present[:, 0].float())
                scores = (avg + 1e-8).log()
                bias = self.scale * (scores - scores.mean())
            # The last two vocabulary entries are the routing tokens.
            logits = logits.clone()
            logits[:, 0, -2:] += bias

        losses = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        return self.reduce_prefixes(losses, groups)

    def reduce_prefixes(self, losses, groups):
        steps = torch.arange(1, losses.size(1) + 1, device=losses.device)
        prefixes = losses.cumsum(1) / steps
        weights = self.group_step_weights
        # Validation batches have already been gathered without DDP padding.
        with torch.no_grad():
            means, _ = group_means(prefixes, groups, sync=self.training)
            weights.mul_((self.eta * means).exp().clamp_max(1e3))
            weights.div_(weights.sum(0, keepdim=True) + 1e-8)
        dro = (prefixes * weights[groups]).mean()
        return self.alpha * losses.mean() + (1 - self.alpha) * dro
