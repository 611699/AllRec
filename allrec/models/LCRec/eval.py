"""Beam-search recommendation evaluation and OHRec-style grouped metrics."""

from __future__ import annotations

import json
import math
import os
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Iterable

import torch
import torch.distributed as dist

from allrec.efficiency import finish_ranking, generate, start_ranking
from .cache import LCRecCacheBundle
from .data import build_eval_examples, render_eval_prompt
from .prompts import TASK_PROMPTS


def _mean_metrics(rows: list[dict[str, float]], keys: list[str]) -> OrderedDict:
    return OrderedDict(
        (key, sum(row[key] for row in rows) / len(rows) if rows else None)
        for key in keys
    )


def _sample_metrics(
    predictions: list[str | None], target: str, topk: list[int]
) -> dict[str, float]:
    try:
        rank = predictions.index(target)
    except ValueError:
        rank = None
    values = {}
    for k in topk:
        hit = float(rank is not None and rank < k)
        values[f"recall@{k}"] = hit
        values[f"ndcg@{k}"] = hit / math.log2(rank + 2) if hit else 0.0
    return values


class _SIDTrie:
    END = "__end__"

    def __init__(self, sequences: Iterable[tuple[int, ...]], eos_token_id: int):
        self.root: dict = {}
        self.eos_token_id = int(eos_token_id)
        for sequence in sequences:
            node = self.root
            for token_id in sequence:
                node = node.setdefault(int(token_id), {})
            node[self.END] = True

    def allowed(self, generated: list[int]) -> list[int]:
        node = self.root
        for token_id in generated:
            if int(token_id) == self.eos_token_id:
                return [self.eos_token_id]
            if int(token_id) not in node:
                return [self.eos_token_id]
            node = node[int(token_id)]
        allowed = [int(key) for key in node if key != self.END]
        if self.END in node:
            allowed.append(self.eos_token_id)
        return allowed or [self.eos_token_id]


def _semantic_id_maps(tokenizer, bundle: LCRecCacheBundle):
    item_to_ids = {}
    ids_to_item = {}
    for item, tokens in bundle.item_indices.items():
        token_ids = tuple(
            tokenizer.encode(token, add_special_tokens=False)[0] for token in tokens
        )
        if len(token_ids) != len(tokens):
            raise RuntimeError(f"LCRec SID tokenization failed for item {item}.")
        if token_ids in ids_to_item:
            raise RuntimeError(f"LCRec duplicate semantic ID: {token_ids}")
        item_to_ids[item] = token_ids
        ids_to_item[token_ids] = item
    return item_to_ids, ids_to_item


def _generated_row_to_item(
    row: list[int], ids_to_item: dict[tuple[int, ...], str], eos_token_id: int
) -> str | None:
    """Accept only a complete generated SID; any extra/non-SID token is wrong."""
    generated = []
    for token_id in row:
        if int(token_id) == int(eos_token_id):
            break
        generated.append(int(token_id))
    return ids_to_item.get(tuple(generated))


def _prompt_ids(config: dict) -> list[int]:
    value = config.get("eval_prompt_ids", "all")
    if isinstance(value, str) and value.strip().lower() == "all":
        return list(range(len(TASK_PROMPTS["seqrec"])))
    if isinstance(value, int):
        result = [value]
    elif isinstance(value, str):
        result = [int(part.strip()) for part in value.split(",") if part.strip()]
    else:
        result = [int(part) for part in value]
    if not result or any(index < 0 or index >= len(TASK_PROMPTS["seqrec"]) for index in result):
        raise ValueError("LCRec eval_prompt_ids contains an invalid sequential prompt id.")
    return result


def _distributed_identity() -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


@torch.no_grad()
def _generate_local_predictions(config, model, tokenizer, bundle, examples, efficiency=None):
    rank, world_size = _distributed_identity()
    device = next(model.parameters()).device
    item_to_ids, ids_to_item = _semantic_id_maps(tokenizer, bundle)
    constrained_generation = bool(config.get("constrained_generation", False))
    trie = (
        _SIDTrie(ids_to_item, tokenizer.eos_token_id)
        if constrained_generation
        else None
    )
    prompt_ids = _prompt_ids(config)
    num_beams = int(config["num_beams"])
    max_k = max(int(value) for value in config["topk"])
    if num_beams < max_k:
        raise ValueError(f"LCRec num_beams={num_beams} must be at least max(topk)={max_k}.")
    local_indices = list(range(rank, len(examples), world_size))
    batch_size = int(config["per_device_eval_batch_size"])
    local_payload = {index: {} for index in local_indices}
    tokenizer.padding_side = "left"
    model.eval()
    model.config.use_cache = True
    for prompt_index, prompt_id in enumerate(prompt_ids):
        for start in range(0, len(local_indices), batch_size):
            batch_indices = local_indices[start : start + batch_size]
            prompts = [render_eval_prompt(bundle, examples[index], prompt_id) for index in batch_indices]
            encoded = tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=int(config["model_max_length"]),
                return_tensors="pt",
            ).to(device)
            generation_start = encoded["input_ids"].size(1)

            def prefix_allowed_tokens_fn(batch_id, sentence):
                del batch_id
                generated = sentence[generation_start:].tolist()
                return trie.allowed(generated)

            output = generate(
                efficiency, len(batch_indices) if prompt_index == 0 else 0, model.generate,
                **encoded,
                max_new_tokens=int(config["eval_max_new_tokens"]),
                num_beams=num_beams,
                num_return_sequences=num_beams,
                do_sample=False,
                early_stopping=True,
                length_penalty=0.0,
                prefix_allowed_tokens_fn=(
                    prefix_allowed_tokens_fn
                    if constrained_generation
                    else None
                ),
                return_dict_in_generate=True,
                output_scores=True,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            if efficiency:
                efficiency.begin_prediction()
            generated = output.sequences[:, generation_start:].detach().cpu()
            sequence_scores = output.sequences_scores.detach().float().cpu()
            for batch_offset, example_index in enumerate(batch_indices):
                candidates = []
                for beam_offset in range(num_beams):
                    output_index = batch_offset * num_beams + beam_offset
                    row = generated[output_index].tolist()
                    item = _generated_row_to_item(
                        row, ids_to_item, tokenizer.eos_token_id
                    )
                    candidates.append(
                        (item, float(sequence_scores[output_index]))
                    )
                candidates.sort(key=lambda pair: pair[1], reverse=True)
                # Invalid generations and duplicate items must retain their
                # original beam ranks.  Dropping either would move later valid
                # items forward and artificially inflate NDCG/Recall.
                local_payload[example_index][prompt_id] = [
                    item for item, _ in candidates[:num_beams]
                ]
            if efficiency:
                efficiency.pause()
    return local_payload, prompt_ids, item_to_ids


def _merge_payload(local_payload: dict) -> dict:
    _, world_size = _distributed_identity()
    if world_size == 1:
        return local_payload
    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, local_payload)
    merged = {}
    for shard in gathered:
        overlap = set(merged).intersection(shard)
        if overlap:
            raise RuntimeError(f"Duplicate LCRec distributed eval rows: {sorted(overlap)[:3]}")
        merged.update(shard)
    return merged


def evaluate_ranking_examples(config, model, tokenizer, bundle, examples, *, split="val", parent=None):
    """Evaluate generated top-K item rankings without changing training state."""
    efficiency = start_ranking(config, model, split)
    was_training = model.training
    previous_use_cache = model.config.use_cache
    previous_padding_side = tokenizer.padding_side
    try:
        local_payload, prompt_ids, _ = _generate_local_predictions(
            config, model, tokenizer, bundle, examples, efficiency
        )
        payload = _merge_payload(local_payload)
    finally:
        model.config.use_cache = previous_use_cache
        tokenizer.padding_side = previous_padding_side
        model.train(was_training)
    if sorted(payload) != list(range(len(examples))):
        raise RuntimeError("LCRec distributed ranking evaluation did not cover every example.")
    topk = sorted({int(value) for value in config["topk"]})
    metric_keys = [f"{metric}@{k}" for metric in ("ndcg", "recall") for k in topk]
    sample_rows = []
    for index, example in enumerate(examples):
        per_prompt = [
            _sample_metrics(payload[index][prompt_id], example.target, topk)
            for prompt_id in prompt_ids
        ]
        sample_rows.append(
            {key: sum(row[key] for row in per_prompt) / len(per_prompt) for key in metric_keys}
        )
    finish_ranking(efficiency, parent)
    return _mean_metrics(sample_rows, metric_keys), prompt_ids, sample_rows


def _train_statistics(dataset, bundle: LCRecCacheBundle):
    transition_pairs = set()
    sid2_pairs = set()
    sid1_pairs = set()
    target_counts = Counter()
    recent_counts = Counter()
    for sequence in dataset.all_item_seqs.values():
        train_sequence = sequence[:-2]
        target_counts.update(train_sequence)
        recent_counts.update(train_sequence[:-1])
        for previous, target in zip(train_sequence[:-1], train_sequence[1:]):
            transition_pairs.add((previous, target))
            previous_sid = bundle.item_indices[previous]
            target_sid = bundle.item_indices[target]
            sid2_pairs.add((tuple(previous_sid[:2]), tuple(target_sid[:2])))
            sid1_pairs.add((previous_sid[0], target_sid[0]))
    return transition_pairs, sid2_pairs, sid1_pairs, target_counts, recent_counts


def _mask_summary(rows, indices, metric_keys):
    selected = [rows[index] for index in indices]
    return {
        "samples": len(selected),
        "metrics": _mean_metrics(selected, metric_keys),
    }


def _frequency_thresholds(dataset, recent_counts: Counter) -> tuple[int, int]:
    frequencies = sorted(Counter(recent_counts[item] for item in dataset.id_mapping["id2item"][1:]).items())
    if len(frequencies) < 3:
        raise ValueError("LCRec recent-frequency grouping requires at least three distinct counts.")
    cumulative = []
    running = 0
    for frequency, count in frequencies:
        running += count
        cumulative.append((frequency, running))
    total = running
    best = None
    for low_pos, (low_frequency, low_count) in enumerate(cumulative[:-2]):
        for medium_pos in range(low_pos + 1, len(cumulative) - 1):
            medium_frequency, cumulative_medium = cumulative[medium_pos]
            sizes = (low_count, cumulative_medium - low_count, total - cumulative_medium)
            deviations = tuple(
                abs(10 * size - target * total)
                for size, target in zip(sizes, (3, 4, 3))
            )
            score = (
                sum(deviations),
                max(deviations),
                deviations,
                low_pos,
                medium_pos,
            )
            if best is None or score < best[0]:
                best = (score, low_frequency, medium_frequency)
    return int(best[1]), int(best[2])


def _build_group_results(config, dataset, bundle, examples, sample_rows, metric_keys):
    transition_pairs, sid2_pairs, sid1_pairs, target_counts, recent_counts = _train_statistics(
        dataset, bundle
    )
    result = OrderedDict()
    result["overall"] = {
        "samples": len(sample_rows),
        "metrics": _mean_metrics(sample_rows, metric_keys),
    }

    transition_masks = OrderedDict()
    if bool(config.get("log_transition_level1_metrics", True)):
        transition_masks.update([("Seen transition", []), ("Unseen transition", [])])
    if bool(config.get("log_transition_level2_metrics", False)):
        transition_masks.update(
            [("Unseen + SID2 seen", []), ("Unseen + SID2 unseen", [])]
        )
    if bool(config.get("log_transition_level3_metrics", False)):
        transition_masks.update(
            [
                ("Unseen + SID2 unseen + SID1 seen", []),
                ("Unseen + SID2 unseen + SID1 unseen", []),
            ]
        )
    for index, example in enumerate(examples):
        previous = example.history[-1]
        target = example.target
        seen = (previous, target) in transition_pairs
        sid2_seen = (
            tuple(bundle.item_indices[previous][:2]),
            tuple(bundle.item_indices[target][:2]),
        ) in sid2_pairs
        sid1_seen = (
            bundle.item_indices[previous][0],
            bundle.item_indices[target][0],
        ) in sid1_pairs
        names = []
        if bool(config.get("log_transition_level1_metrics", True)):
            names.append("Seen transition" if seen else "Unseen transition")
        if not seen and bool(config.get("log_transition_level2_metrics", False)):
            names.append("Unseen + SID2 seen" if sid2_seen else "Unseen + SID2 unseen")
        if (
            not seen
            and not sid2_seen
            and bool(config.get("log_transition_level3_metrics", False))
        ):
            names.append(
                "Unseen + SID2 unseen + SID1 seen"
                if sid1_seen
                else "Unseen + SID2 unseen + SID1 unseen"
            )
        for name in names:
            transition_masks[name].append(index)
    result["transition"] = OrderedDict(
        (name, _mask_summary(sample_rows, indices, metric_keys))
        for name, indices in transition_masks.items()
    )

    if bool(config.get("log_item_frequency_groups", True)):
        target_masks = OrderedDict((name, []) for name in ("0", "1-5", "6-10", ">10"))
        for index, example in enumerate(examples):
            count = target_counts[example.target]
            name = "0" if count == 0 else "1-5" if count <= 5 else "6-10" if count <= 10 else ">10"
            target_masks[name].append(index)
        result["target_item_frequency"] = OrderedDict()
        for name, indices in target_masks.items():
            summary = _mask_summary(sample_rows, indices, metric_keys)
            summary["items"] = len({examples[index].target for index in indices})
            result["target_item_frequency"][name] = summary

    if bool(config.get("log_sequence_length_groups", True)):
        length_masks = OrderedDict((name, []) for name in ("0-5", "6-10", "11-15", "16+"))
        for index, example in enumerate(examples):
            length = len(example.history)
            name = "0-5" if length <= 5 else "6-10" if length <= 10 else "11-15" if length <= 15 else "16+"
            length_masks[name].append(index)
        result["sequence_length"] = OrderedDict(
            (name, _mask_summary(sample_rows, indices, metric_keys))
            for name, indices in length_masks.items()
        )

    if bool(config.get("log_recent_item_frequency_transition_metrics", True)):
        low_max, medium_max = _frequency_thresholds(dataset, recent_counts)
        frequency_masks = OrderedDict(
            [
                (f"Low frequency (0-{low_max})", []),
                (f"Medium frequency ({low_max + 1}-{medium_max})", []),
                (f"High frequency ({medium_max + 1}+)", []),
            ]
        )
        for index, example in enumerate(examples):
            count = recent_counts[example.history[-1]]
            name = list(frequency_masks)[0] if count <= low_max else list(frequency_masks)[1] if count <= medium_max else list(frequency_masks)[2]
            frequency_masks[name].append(index)
        nested = OrderedDict()
        for frequency_name, frequency_indices in frequency_masks.items():
            frequency_set = set(frequency_indices)
            nested[frequency_name] = {
                **_mask_summary(sample_rows, frequency_indices, metric_keys),
                "transition": OrderedDict(
                    (
                        transition_name,
                        _mask_summary(
                            sample_rows,
                            [index for index in transition_indices if index in frequency_set],
                            metric_keys,
                        ),
                    )
                    for transition_name, transition_indices in transition_masks.items()
                ),
            }
        result["recent_item_frequency_transition"] = {
            "thresholds": {"low_max": low_max, "medium_max": medium_max},
            "groups": nested,
        }
    return result


def _log_groups(logger, groups, metric_keys):
    def render(prefix, values):
        metrics = " | ".join(
            f"{key}=" + (f"{values['metrics'][key]:.5f}" if values["metrics"][key] is not None else "N/A")
            for key in metric_keys
        )
        logger.info("[LCRec][test] %s | samples=%d | %s", prefix, values["samples"], metrics)

    render("Overall", groups["overall"])
    for name, values in groups.get("transition", {}).items():
        render(name, values)
    for name, values in groups.get("target_item_frequency", {}).items():
        render(f"Target frequency {name}", values)
    for name, values in groups.get("sequence_length", {}).items():
        render(f"Sequence length {name}", values)
    nested = groups.get("recent_item_frequency_transition", {}).get("groups", {})
    for frequency_name, frequency_values in nested.items():
        render(frequency_name, frequency_values)
        for transition_name, transition_values in frequency_values["transition"].items():
            render(f"  {transition_name}", transition_values)


def evaluate_lcrec(config, model, tokenizer, dataset, bundle, checkpoint, logger):
    examples = build_eval_examples(config, dataset)
    _, prompt_ids, sample_rows = evaluate_ranking_examples(
        config, model, tokenizer, bundle, examples, split="test"
    )
    topk = sorted({int(value) for value in config["topk"]})
    metric_keys = [f"{metric}@{k}" for metric in ("ndcg", "recall") for k in topk]
    groups = _build_group_results(
        config, dataset, bundle, examples, sample_rows, metric_keys
    )
    rank, _ = _distributed_identity()
    if rank == 0:
        _log_groups(logger, groups, metric_keys)
        output_path = Path(checkpoint) / "lcrec_test_results.json"
        output = {
            "checkpoint": str(checkpoint),
            "num_beams": int(config["num_beams"]),
            "prompt_ids": prompt_ids,
            "groups": groups,
        }
        output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("[LCRec] Saved test results: %s", output_path)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return groups
