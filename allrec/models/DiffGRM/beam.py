import torch
import torch.nn.functional as F


def _resolve_beam_width(model, split: str) -> int:
    beam_cfg = model.config["vectorized_beam_search"]
    split_cfg = beam_cfg[split]
    return int(split_cfg["beam_act"])


def _resolve_final_step_strategy(model) -> str:
    strategy = str(model.config["cpd_final_step_strategy"]).lower()
    if strategy not in {"official", "global_topb"}:
        raise ValueError(
            "DiffGRM cpd_final_step_strategy must be one of "
            "{'official', 'global_topb'}, "
            f"but got {model.config['cpd_final_step_strategy']}."
        )
    return strategy


def _resolve_postprocess_strategy(model) -> str:
    strategy = str(model.config["cpd_postprocess_strategy"]).lower()
    if strategy not in {"official", "item_zero_fill"}:
        raise ValueError(
            "DiffGRM cpd_postprocess_strategy must be one of "
            "{'official', 'item_zero_fill'}, "
            f"but got {model.config['cpd_postprocess_strategy']}."
        )
    return strategy


def confidence_guided_parallel_decode(
    model,
    encoder_hidden: torch.Tensor,
    topk: int,
    return_diagnostics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    论文里的 CPD:
    - 第一步从 fully-masked 输入上, 在所有 (digit, token) 对里全局取 top-B.
    - 中间步骤在所有 (beam, remaining_digit, token) 候选里全局取 top-B.
    - 最后一个未填 digit 可通过配置切换:
      * official: 每个 beam 只取该最后一位的 best token
      * global_topb: 最后一步也继续在全局 (beam, digit, token) 候选里取 top-B
    - 最终把 SID beams 直接规整为 item-id topK, 交给 AllRec 原生 evaluator.
    """

    device = encoder_hidden.device
    batch_size = encoder_hidden.size(0)
    n_digit = model.n_digit
    codebook_size = model.codebook_size
    split = str(model.config["current_split"])
    beam_width = _resolve_beam_width(model, split)
    beam_width = max(beam_width, topk)
    final_step_strategy = _resolve_final_step_strategy(model)
    postprocess_strategy = _resolve_postprocess_strategy(model)

    cross_key_values = model._build_cross_key_values(encoder_hidden)

    full_mask_inputs = torch.zeros(batch_size, n_digit, dtype=torch.long, device=device)
    full_mask_positions = torch.ones(batch_size, n_digit, dtype=torch.float, device=device)
    initial_logits = model.forward_decoder_only(
        {
            "decoder_input_ids": full_mask_inputs,
            "encoder_hidden": encoder_hidden,
            "mask_positions": full_mask_positions,
        },
        digit=None,
        cross_key_values=cross_key_values,
    ).logits
    initial_log_probs = F.log_softmax(initial_logits, dim=-1)

    initial_scores, initial_indices = torch.topk(
        initial_log_probs.view(batch_size, -1),
        k=beam_width,
        dim=-1,
    )

    beam_codebooks = torch.full(
        (batch_size, beam_width, n_digit),
        fill_value=model.tokenizer.mask_token,
        dtype=torch.long,
        device=device,
    )
    beam_scores = initial_scores

    first_digit = initial_indices // codebook_size
    first_token = initial_indices % codebook_size
    batch_index = torch.arange(batch_size, device=device).unsqueeze(1)
    beam_index = torch.arange(beam_width, device=device).unsqueeze(0)
    beam_codebooks[batch_index, beam_index, first_digit] = first_token

    expanded_encoder_hidden = encoder_hidden.repeat_interleave(beam_width, dim=0)
    expanded_cross_key_values = model.expand_cross_key_values(cross_key_values, beam_width)

    for _ in range(1, n_digit - 1):
        mask_positions = (beam_codebooks == model.tokenizer.mask_token).float()
        decoder_input_ids = beam_codebooks.clamp_min(0).view(batch_size * beam_width, n_digit)

        logits = model.forward_decoder_only(
            {
                "decoder_input_ids": decoder_input_ids,
                "encoder_hidden": expanded_encoder_hidden,
                "mask_positions": mask_positions.view(batch_size * beam_width, n_digit),
            },
            digit=None,
            cross_key_values=expanded_cross_key_values,
        ).logits
        log_probs = F.log_softmax(logits, dim=-1).view(batch_size, beam_width, n_digit, codebook_size)

        masked_log_probs = log_probs.masked_fill(mask_positions.unsqueeze(-1) == 0, float("-inf"))
        candidate_scores = beam_scores.unsqueeze(-1).unsqueeze(-1) + masked_log_probs
        best_scores, flat_indices = torch.topk(
            candidate_scores.view(batch_size, -1),
            k=beam_width,
            dim=-1,
        )

        parent_beam = flat_indices // (n_digit * codebook_size)
        remain = flat_indices % (n_digit * codebook_size)
        digit_index = remain // codebook_size
        token_index = remain % codebook_size

        next_beam_codebooks = beam_codebooks[batch_index, parent_beam].clone()
        next_beam_codebooks.scatter_(2, digit_index.unsqueeze(-1), token_index.unsqueeze(-1))

        beam_codebooks = next_beam_codebooks
        beam_scores = best_scores

    if n_digit > 1:
        mask_positions = (beam_codebooks == model.tokenizer.mask_token).float()
        decoder_input_ids = beam_codebooks.clamp_min(0).view(batch_size * beam_width, n_digit)

        logits = model.forward_decoder_only(
            {
                "decoder_input_ids": decoder_input_ids,
                "encoder_hidden": expanded_encoder_hidden,
                "mask_positions": mask_positions.view(batch_size * beam_width, n_digit),
            },
            digit=None,
            cross_key_values=expanded_cross_key_values,
        ).logits
        log_probs = F.log_softmax(logits, dim=-1).view(batch_size, beam_width, n_digit, codebook_size)

        if final_step_strategy == "official":
            last_mask_pos = torch.argmax(mask_positions, dim=-1)
            batch_index = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, beam_width)
            beam_index = torch.arange(beam_width, device=device).unsqueeze(0).expand(batch_size, -1)
            final_logits = log_probs[batch_index, beam_index, last_mask_pos]
            best_token_log_probs, best_tokens = torch.max(final_logits, dim=-1)

            beam_codebooks.scatter_(2, last_mask_pos.unsqueeze(-1), best_tokens.unsqueeze(-1))
            beam_scores = beam_scores + best_token_log_probs
        else:
            masked_log_probs = log_probs.masked_fill(mask_positions.unsqueeze(-1) == 0, float("-inf"))
            candidate_scores = beam_scores.unsqueeze(-1).unsqueeze(-1) + masked_log_probs
            best_scores, flat_indices = torch.topk(
                candidate_scores.view(batch_size, -1),
                k=beam_width,
                dim=-1,
            )

            parent_beam = flat_indices // (n_digit * codebook_size)
            remain = flat_indices % (n_digit * codebook_size)
            digit_index = remain // codebook_size
            token_index = remain % codebook_size

            next_beam_codebooks = beam_codebooks[batch_index, parent_beam].clone()
            next_beam_codebooks.scatter_(2, digit_index.unsqueeze(-1), token_index.unsqueeze(-1))

            beam_codebooks = next_beam_codebooks
            beam_scores = best_scores

    item_ids = model.map_codebooks_to_item_ids(beam_codebooks.view(-1, n_digit)).view(batch_size, beam_width)
    diagnostics = model.summarize_raw_candidate_stats(item_ids, beam_scores, topk)
    if postprocess_strategy == "official":
        topk_item_ids = model.select_topk_official_items(beam_codebooks, beam_scores, topk)
    else:
        topk_item_ids = model.select_topk_unique_items(item_ids, beam_scores, topk)
    if return_diagnostics:
        return topk_item_ids, diagnostics
    return topk_item_ids
