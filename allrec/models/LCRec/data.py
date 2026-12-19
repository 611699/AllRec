"""LC-Rec six-task instruction data built from AllRec datasets."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

import torch
from torch.utils.data import Dataset

from .cache import LCRecCacheBundle
from .prompts import SFT_TEMPLATE, TASK_PROMPTS


def sid_string(bundle: LCRecCacheBundle, raw_item: str) -> str:
    return "".join(bundle.item_indices[raw_item])


def _history_sids(bundle: LCRecCacheBundle, items: Iterable[str]) -> str:
    return ", ".join(sid_string(bundle, item) for item in items)


def _history_titles(bundle: LCRecCacheBundle, items: Iterable[str]) -> str:
    return ", ".join(f'"{bundle.item_texts[item]["title"]}"' for item in items)


def _render_instruction(record: dict, rng: random.Random) -> tuple[str, str]:
    task = record["task"]
    prompt = rng.choice(TASK_PROMPTS[task])
    fields = dict(record["fields"])
    if task == "itemsearch":
        fields["explicit_preference"] = rng.choice(fields.pop("explicit_preferences"))
        fields["query"] = rng.choice(fields.pop("queries"))
    elif task == "preferenceobtain":
        fields["explicit_preference"] = rng.choice(fields.pop("explicit_preferences"))
    instruction = prompt["instruction"].format(**fields)
    response = prompt["response"].format(**fields)
    return instruction, response


def _bounded_sample(records: list[dict], limit: int, seed: int) -> list[dict]:
    if int(limit) <= 0 or len(records) <= int(limit):
        return records
    rng = random.Random(seed)
    selected = sorted(rng.sample(range(len(records)), int(limit)))
    return [records[index] for index in selected]


def build_training_records(config: dict, dataset, bundle: LCRecCacheBundle) -> list[dict]:
    """Construct the official six alignment task families."""
    max_history = int(config["max_item_seq_len"])
    task_records: dict[str, list[dict]] = {str(task).lower(): [] for task in config["tasks"]}
    tasks = set(task_records)

    if tasks.intersection({"seqrec", "fusionseqrec"}):
        for sequence in dataset.all_item_seqs.values():
            train_sequence = sequence[:-2]
            for target_index in range(1, len(train_sequence)):
                history = train_sequence[:target_index][-max_history:]
                target = train_sequence[target_index]
                if "seqrec" in tasks:
                    task_records["seqrec"].append(
                        {
                            "task": "seqrec",
                            "fields": {
                                "inters": _history_sids(bundle, history),
                                "item": sid_string(bundle, target),
                            },
                        }
                    )
                if "fusionseqrec" in tasks:
                    target_text = bundle.item_texts[target]
                    task_records["fusionseqrec"].append(
                        {
                            "task": "fusionseqrec",
                            "fields": {
                                "inters": _history_sids(bundle, history),
                                "inter_titles": _history_titles(bundle, history),
                                "title": target_text["title"],
                                "description": target_text["description"],
                                "item": sid_string(bundle, target),
                            },
                        }
                    )

    for raw_item in dataset.id_mapping["id2item"][1:]:
        text = bundle.item_texts[raw_item]
        semantic_id = sid_string(bundle, raw_item)
        if "item2index" in tasks:
            task_records["item2index"].append(
                {
                    "task": "item2index",
                    "fields": {
                        "title": text["title"],
                        "description": text["description"],
                        "item": semantic_id,
                    },
                }
            )
        if "index2item" in tasks:
            task_records["index2item"].append(
                {
                    "task": "index2item",
                    "fields": {
                        "item": semantic_id,
                        "title": text["title"],
                        "description": text["description"],
                    },
                }
            )

    if "itemsearch" in tasks:
        for user, augmentation in bundle.augmentations.items():
            intention = augmentation["intentions"]["train"]
            preferences = augmentation["preferences"]
            task_records["itemsearch"].append(
                {
                    "task": "itemsearch",
                    "fields": {
                        "inters": _history_sids(bundle, intention["inters"]),
                        "explicit_preferences": [
                            preferences["overall_preference"],
                            preferences["long_term_preference"],
                            preferences["short_term_preference"],
                        ],
                        "queries": [
                            intention["user_related_intention"],
                            intention["item_related_intention"],
                        ],
                        "user_related_intention": intention["user_related_intention"],
                        "item_related_intention": intention["item_related_intention"],
                        "item": sid_string(bundle, intention["item"]),
                    },
                }
            )

    if "preferenceobtain" in tasks:
        for user, augmentation in bundle.augmentations.items():
            history = dataset.all_item_seqs[user][:-3][-max_history:]
            preferences = augmentation["preferences"]
            task_records["preferenceobtain"].append(
                {
                    "task": "preferenceobtain",
                    "fields": {
                        "inters": _history_sids(bundle, history),
                        "explicit_preferences": [
                            preferences["overall_preference"],
                            preferences["long_term_preference"],
                            preferences["short_term_preference"],
                        ],
                    },
                }
            )

    prompt_counts = [int(value) for value in config["train_prompt_sample_num"]]
    sample_limits = [int(value) for value in config["train_data_sample_num"]]
    configured_tasks = [str(task).lower() for task in config["tasks"]]
    if not (len(configured_tasks) == len(prompt_counts) == len(sample_limits)):
        raise ValueError("LCRec tasks, train_prompt_sample_num, and train_data_sample_num must align.")
    merged = []
    for task_offset, (task, repeat, limit) in enumerate(
        zip(configured_tasks, prompt_counts, sample_limits)
    ):
        bounded = _bounded_sample(
            task_records[task], limit=limit, seed=int(config["rand_seed"]) + task_offset
        )
        for record in bounded:
            merged.extend([record] * max(repeat, 0))
    return merged


def build_validation_records(config: dict, dataset, bundle: LCRecCacheBundle) -> list[dict]:
    max_history = int(config["max_item_seq_len"])
    records = []
    for sequence in dataset.all_item_seqs.values():
        if len(sequence) < 3:
            continue
        records.append(
            {
                "task": "seqrec",
                "fields": {
                    "inters": _history_sids(bundle, sequence[:-2][-max_history:]),
                    "item": sid_string(bundle, sequence[-2]),
                },
            }
        )
    return records


@dataclass(frozen=True)
class EvalExample:
    user: str
    history: tuple[str, ...]
    target: str


def build_eval_examples(config: dict, dataset) -> list[EvalExample]:
    max_history = int(config["max_item_seq_len"])
    return [
        EvalExample(user=user, history=tuple(sequence[:-1][-max_history:]), target=sequence[-1])
        for user, sequence in dataset.all_item_seqs.items()
        if len(sequence) >= 2
    ]


def build_validation_examples(config: dict, dataset) -> list[EvalExample]:
    """Use the leave-one-out validation target, matching the AllRec scaffold."""
    max_history = int(config["max_item_seq_len"])
    return [
        EvalExample(user=user, history=tuple(sequence[:-2][-max_history:]), target=sequence[-2])
        for user, sequence in dataset.all_item_seqs.items()
        if len(sequence) >= 3
    ]


def render_eval_prompt(bundle: LCRecCacheBundle, example: EvalExample, prompt_id: int) -> str:
    prompts = TASK_PROMPTS["seqrec"]
    instruction = prompts[int(prompt_id)]["instruction"].format(
        inters=_history_sids(bundle, example.history)
    )
    return SFT_TEMPLATE.format(instruction=instruction, response="")


class LCRecInstructionDataset(Dataset):
    def __init__(self, records: list[dict], seed: int, dynamic_sampling: bool = False):
        self.records = records
        self.seed = int(seed)
        self.dynamic_sampling = bool(dynamic_sampling)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, str]:
        # Official LC-Rec samples instructions on every training fetch, so the
        # same base record can use different prompts/semantic views in later
        # epochs.  Validation remains index-deterministic for stable loss logs.
        rng = random if self.dynamic_sampling else random.Random(
            self.seed + int(index) * 104729
        )
        instruction, response = _render_instruction(self.records[index], rng)
        return {
            "prompt": SFT_TEMPLATE.format(instruction=instruction, response=""),
            "response": response,
        }


class LCRecCollator:
    """Right-pad causal-LM inputs and mask prompt tokens from the loss."""

    def __init__(self, tokenizer, only_train_response: bool):
        self.tokenizer = tokenizer
        self.only_train_response = bool(only_train_response)

    def __call__(self, batch: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        rows = []
        for example in batch:
            prompt_ids = self.tokenizer(
                example["prompt"], add_special_tokens=True, truncation=False
            )["input_ids"]
            response_ids = self.tokenizer(
                example["response"], add_special_tokens=False, truncation=False
            )["input_ids"] + [self.tokenizer.eos_token_id]
            # Preserve the complete instruction and response, including long
            # item descriptions; do not turn them into response-only samples.
            input_ids = prompt_ids + response_ids
            if self.only_train_response:
                labels = [-100] * len(prompt_ids) + response_ids
            else:
                labels = list(input_ids)
            rows.append((input_ids, labels))
        max_size = max(len(input_ids) for input_ids, _ in rows)
        input_batch = []
        label_batch = []
        mask_batch = []
        for input_ids, labels in rows:
            padding = max_size - len(input_ids)
            input_batch.append(input_ids + [self.tokenizer.pad_token_id] * padding)
            label_batch.append(labels + [-100] * padding)
            mask_batch.append([1] * len(input_ids) + [0] * padding)
        return {
            "input_ids": torch.tensor(input_batch, dtype=torch.long),
            "attention_mask": torch.tensor(mask_batch, dtype=torch.long),
            "labels": torch.tensor(label_batch, dtype=torch.long),
        }
