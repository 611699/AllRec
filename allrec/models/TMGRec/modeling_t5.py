# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 TMGRec contributors.

"""Local T5 extension for decoder-side item prefixes.

The backbone and generation implementation remain the installed Transformers
T5 implementation. This module changes only how teacher-forcing decoder
inputs and labels are assembled for the decoder-prefix objective, while
explicitly accepting precomputed encoder memory.
"""

from typing import Optional, Tuple

import torch
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.t5.modeling_t5 import T5ForConditionalGeneration


DECODER_BOS_POSITIONS = ("sequence_start", "before_target")


def validate_decoder_bos_position(decoder_bos_position: str) -> str:
    """Validate and return the configured decoder BOS placement."""
    if decoder_bos_position not in DECODER_BOS_POSITIONS:
        allowed = ", ".join(DECODER_BOS_POSITIONS)
        raise ValueError(
            f"decoder_bos_position must be one of ({allowed}), "
            f"got {decoder_bos_position!r}."
        )
    return decoder_bos_position


def build_decoder_prompt(
    decoder_prefix_ids: torch.LongTensor,
    decoder_start_token_id: int,
    decoder_bos_position: str = "sequence_start",
) -> torch.LongTensor:
    """Build either ``BOS + prefix`` or ``prefix + BOS``."""
    if decoder_prefix_ids.ndim != 2:
        raise ValueError("decoder_prefix_ids must have shape [B, K].")
    decoder_bos_position = validate_decoder_bos_position(decoder_bos_position)
    bos = torch.full(
        (decoder_prefix_ids.size(0), 1),
        int(decoder_start_token_id),
        dtype=decoder_prefix_ids.dtype,
        device=decoder_prefix_ids.device,
    )
    if decoder_bos_position == "sequence_start":
        return torch.cat((bos, decoder_prefix_ids), dim=1)
    return torch.cat((decoder_prefix_ids, bos), dim=1)


def generation_start_token_id(
    decoder_prompt_ids: torch.LongTensor,
    decoder_start_token_id: int,
    decoder_bos_position: str,
):
    """Return the start ID that makes Transformers preserve the exact prompt."""
    decoder_bos_position = validate_decoder_bos_position(decoder_bos_position)
    if decoder_bos_position == "before_target":
        return decoder_prompt_ids[:, 0]
    return int(decoder_start_token_id)


class DecoderPrefixT5ForConditionalGeneration(T5ForConditionalGeneration):
    """T5 whose training forward can consume an unsupervised decoder prefix."""

    @staticmethod
    def build_prefixed_decoder_inputs(
        decoder_prefix_ids: torch.LongTensor,
        target_ids: torch.LongTensor,
        decoder_start_token_id: int,
        ignored_label: int = -100,
        decoder_bos_position: str = "sequence_start",
    ) -> Tuple[torch.LongTensor, torch.LongTensor]:
        """Build decoder inputs and target-only next-token labels."""
        if decoder_prefix_ids.ndim != 2 or target_ids.ndim != 2:
            raise ValueError(
                "decoder_prefix_ids and target_ids must both have shape [B, K]."
            )
        if decoder_prefix_ids.shape != target_ids.shape:
            raise ValueError(
                "Decoder prefix and target SID shapes must match, got "
                f"{tuple(decoder_prefix_ids.shape)} and {tuple(target_ids.shape)}."
            )

        batch_size, prefix_length = decoder_prefix_ids.shape
        decoder_prompt_ids = build_decoder_prompt(
            decoder_prefix_ids=decoder_prefix_ids,
            decoder_start_token_id=decoder_start_token_id,
            decoder_bos_position=decoder_bos_position,
        )
        decoder_input_ids = torch.cat(
            (decoder_prompt_ids, target_ids), dim=1
        )

        ignored_prefix = torch.full(
            (batch_size, prefix_length),
            int(ignored_label),
            dtype=target_ids.dtype,
            device=target_ids.device,
        )
        ignored_tail = torch.full(
            (batch_size, 1),
            int(ignored_label),
            dtype=target_ids.dtype,
            device=target_ids.device,
        )
        labels = torch.cat((ignored_prefix, target_ids, ignored_tail), dim=1)
        return decoder_input_ids, labels

    def forward(
        self,
        *args,
        encoder_outputs: Optional[BaseModelOutput] = None,
        decoder_prefix_ids: Optional[torch.LongTensor] = None,
        target_ids: Optional[torch.LongTensor] = None,
        prefix_ignored_label: int = -100,
        decoder_start_token_id: Optional[int] = None,
        decoder_bos_position: str = "sequence_start",
        decoder_input_ids: Optional[torch.LongTensor] = None,
        decoder_inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        """Run ordinary T5 or assemble the decoder-prefix training objective."""
        has_prefix_objective = (
            decoder_prefix_ids is not None or target_ids is not None
        )
        if has_prefix_objective:
            if decoder_prefix_ids is None or target_ids is None:
                raise ValueError(
                    "decoder_prefix_ids and target_ids must be provided together."
                )
            if decoder_input_ids is not None or decoder_inputs_embeds is not None:
                raise ValueError(
                    "Do not provide decoder inputs together with the prefix objective."
                )
            if labels is not None:
                raise ValueError(
                    "Labels are constructed internally for the prefix objective."
                )
            start_token_id = decoder_start_token_id
            if start_token_id is None:
                start_token_id = self.config.decoder_start_token_id
            if start_token_id is None:
                raise ValueError("decoder_start_token_id must be configured.")

            decoder_input_ids, labels = self.build_prefixed_decoder_inputs(
                decoder_prefix_ids=decoder_prefix_ids,
                target_ids=target_ids,
                decoder_start_token_id=start_token_id,
                ignored_label=prefix_ignored_label,
                decoder_bos_position=decoder_bos_position,
            )

        return super().forward(
            *args,
            encoder_outputs=encoder_outputs,
            decoder_input_ids=decoder_input_ids,
            decoder_inputs_embeds=decoder_inputs_embeds,
            labels=labels,
            **kwargs,
        )


__all__ = [
    "DecoderPrefixT5ForConditionalGeneration",
    "build_decoder_prompt",
    "generation_start_token_id",
    "validate_decoder_bos_position",
]
