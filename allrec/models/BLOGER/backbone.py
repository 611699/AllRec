"""T5 with hard SID inputs and differentiable soft assignment gradients."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import T5Config, T5ForConditionalGeneration


class Recommender(nn.Module):
    def __init__(self, cfg, vocab_size):
        super().__init__()
        keys = ("d_model", "d_kv", "d_ff", "num_layers", "num_decoder_layers", "num_heads", "dropout_rate")
        self.t5 = T5ForConditionalGeneration(T5Config(
            vocab_size=vocab_size, decoder_start_token_id=0, eos_token_id=1,
            pad_token_id=0, use_cache=False, **{key: cfg[key] for key in keys}
        ))
        self.register_buffer("offset", 2 + torch.arange(cfg["n_codebook"]) * cfg["codebook_size"])

    def forward(self, codes, probs, lengths):
        # 仅乘各层所属词表区间，避免构造包含大量零的全词表概率张量。
        weight = self.t5.shared.weight
        books = weight[2:].view(len(self.offset), probs.size(-1), -1)
        soft = torch.einsum("btlk,lkd->btld", probs, books)
        tokens = codes + self.offset
        hard = F.embedding(tokens, weight)
        embeds = soft + (hard - soft).detach()
        history = embeds[:, :-1].flatten(1, 2)
        end = (lengths * len(self.offset)).view(-1, 1)
        history = F.pad(history, (0, 0, 0, 1))
        pos = torch.arange(history.size(1), device=history.device)
        special = F.embedding((pos == end).long(), weight)
        inputs = torch.where((pos < end).unsqueeze(-1), history, special)
        decoder = torch.cat((weight[0].expand(len(tokens), 1, -1), embeds[:, -1]), dim=1)
        labels = F.pad(tokens[:, -1], (0, 1), value=1)
        return self.t5(inputs_embeds=inputs, attention_mask=pos <= end,
                       decoder_inputs_embeds=decoder, labels=labels)


def outer_gradients(model, batch, cfg):
    """在同一训练批次上可微地模拟一步 SGD，真实推荐参数及 AdamW 状态不变。"""
    inputs, id_loss = model.assign(batch)
    rec = model.rec
    params = dict(rec.named_parameters())
    inner = rec(*inputs).loss
    grads = torch.autograd.grad(inner, tuple(params.values()), create_graph=True)
    updated = {name: p - cfg["lr"] * grad for (name, p), grad in zip(params.items(), grads)}
    outer = torch.func.functional_call(rec, updated, inputs).loss
    quantizer = tuple(model.rq.parameters())
    g_id = torch.autograd.grad(id_loss, quantizer, retain_graph=True)
    g_rec = torch.autograd.grad(outer, quantizer, allow_unused=True)
    return id_loss.detach(), outer.detach(), g_id, g_rec


def combine(g, r, gamma, pcgrad):
    if r is None:
        return gamma * g
    if pcgrad:
        # 仅移除与量化梯度冲突的推荐梯度分量，每个参数张量单独投影。
        scale = (g * r).sum().clamp_max(0) / g.square().sum().clamp_min(torch.finfo(g.dtype).tiny)
        r = r - scale * g
    return gamma * g + r
