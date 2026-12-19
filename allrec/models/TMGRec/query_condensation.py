# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 TMGRec contributors.

"""Single-query context condensation with full-history keys and values.

Relative biases retain the actual history coordinates. Full-shape dropout masks
preserve the sampling order; changed matrix shapes can affect floating-point rounding."""

import torch
from torch.nn import functional as F
from transformers.masking_utils import create_bidirectional_mask
from transformers.modeling_outputs import BaseModelOutput


def _query_row(states, positions):
    """Gather each sample's query row along the sequence dimension."""
    shape = [states.size(0)] + [1] * (states.ndim - 1)
    index = positions.view(shape)
    size = list(states.shape)
    size[-2] = 1
    return states.gather(-2, index.expand(size))


def _aligned_dropout(states, p, training, full_shape, positions):
    if not training or p == 0:
        return states
    # Match the dropout operator, dtype, device, full shape, and sampling order.
    # Sample full-shape masks before gathering the single query row.
    mask = F.dropout(states.new_ones(full_shape), p=p, training=True)
    return states * _query_row(mask, positions)


def _clamp_fp16(states):
    if states.dtype == torch.float16:
        maximum = torch.finfo(states.dtype).max
        bound = torch.where(torch.isinf(states).any(), maximum - 1000, maximum)
        states = torch.clamp(states, min=-bound, max=bound)
    return states


def _condense_last_block(block, hidden_states, position_bias, positions):
    batch_size, length, width = hidden_states.shape
    self_attention, feed_forward = block.layer
    attention = self_attention.SelfAttention
    normalized = self_attention.layer_norm(hidden_states)
    residual = _query_row(hidden_states, positions)

    def heads(states):
        return states.view(batch_size, -1, attention.n_heads,
                           attention.key_value_proj_dim).transpose(1, 2)

    query = heads(attention.q(_query_row(normalized, positions)))
    key = heads(attention.k(normalized))
    value = heads(attention.v(normalized))
    scores = torch.matmul(query, key.transpose(3, 2))
    # The bias includes padding; gather the query at its actual history position.
    scores += _query_row(position_bias.expand(batch_size, -1, -1, -1), positions)
    weights = F.softmax(scores.float(), dim=-1).type_as(scores)
    weights = _aligned_dropout(
        weights, attention.dropout, attention.training,
        (batch_size, attention.n_heads, length, length), positions,
    )
    output = torch.matmul(weights, value).transpose(1, 2).contiguous()
    output = attention.o(output.view(batch_size, 1, attention.inner_dim))
    hidden_states = residual + _aligned_dropout(
        output, self_attention.dropout.p, self_attention.dropout.training,
        (batch_size, length, width), positions,
    )
    hidden_states = _clamp_fp16(hidden_states)

    dense = feed_forward.DenseReluDense
    forwarded = feed_forward.layer_norm(hidden_states)
    if hasattr(dense, "wi_0"):
        forwarded = dense.act(dense.wi_0(forwarded)) * dense.wi_1(forwarded)
    else:
        forwarded = dense.act(dense.wi(forwarded))
    forwarded = _aligned_dropout(
        forwarded, dense.dropout.p, dense.dropout.training,
        (batch_size, length, forwarded.size(-1)), positions,
    )
    if (isinstance(dense.wo.weight, torch.Tensor)
            and forwarded.dtype != dense.wo.weight.dtype
            and dense.wo.weight.dtype != torch.int8):
        forwarded = forwarded.to(dense.wo.weight.dtype)
    forwarded = dense.wo(forwarded)
    hidden_states = hidden_states + _aligned_dropout(
        forwarded, feed_forward.dropout.p, feed_forward.dropout.training,
        (batch_size, length, width), positions,
    )
    return _clamp_fp16(hidden_states)


def encode_condensed_context(encoder, inputs_embeds, attention_mask):
    """Encode history and return the single condensed state with shape [B, 1, D]."""
    if encoder.is_decoder or attention_mask.shape != inputs_embeds.shape[:2]:
        raise ValueError("Condensation requires encoder inputs [B,L,D] and mask [B,L].")
    valid = attention_mask.to(dtype=torch.bool, device=inputs_embeds.device)
    if not torch.all(valid.any(dim=1)):
        raise ValueError("Every sample needs at least one valid history item.")
    length = inputs_embeds.size(1)
    positions = torch.arange(length, device=inputs_embeds.device).expand_as(valid)
    positions = positions.masked_fill(~valid, -1).max(dim=1).values
    cache_position = torch.arange(length, device=inputs_embeds.device)
    extended_mask = create_bidirectional_mask(
        config=encoder.config, inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
    )
    hidden_states = encoder.dropout(inputs_embeds)
    position_bias = None
    for block in encoder.block[:-1]:
        outputs = block(
            hidden_states, extended_mask, position_bias,
            use_cache=False, output_attentions=False, return_dict=True,
            cache_position=cache_position,
        )
        hidden_states, position_bias = outputs[:2]

    final_block = encoder.block[-1]
    if position_bias is None:
        # A one-layer encoder computes the relative bias from its own attention module.
        position_bias = final_block.layer[0].SelfAttention.compute_bias(
            length, length, device=hidden_states.device,
            cache_position=cache_position,
        )
        if extended_mask is not None:
            position_bias = position_bias + extended_mask[:, :, :, :length]

    if final_block.gradient_checkpointing and final_block.training:
        # Capture positions and masks for gradient-checkpoint recomputation.
        def last_layer(states, bias):
            return _condense_last_block(final_block, states, bias, positions)
        hidden_states = final_block._gradient_checkpointing_func(
            last_layer, hidden_states, position_bias,
        )
    else:
        hidden_states = _condense_last_block(
            final_block, hidden_states, position_bias, positions,
        )
    hidden_states = encoder.final_layer_norm(hidden_states)
    hidden_states = _aligned_dropout(
        hidden_states, encoder.dropout.p, encoder.dropout.training,
        inputs_embeds.shape, positions,
    )
    return BaseModelOutput(last_hidden_state=hidden_states)
