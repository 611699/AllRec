"""Dedicated HuggingFace full-parameter trainer for LCRec."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import (
    AddedToken,
    AutoModelForImageTextToText,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from allrec.efficiency import attach_epoch_monitor
from .cache import LCRecCacheBundle
from .data import (
    LCRecCollator,
    LCRecInstructionDataset,
    build_training_records,
    build_validation_examples,
    build_validation_records,
)
from .eval import evaluate_ranking_examples
from .hf_utils import resolve_hf_source, secure_run_file_name


@dataclass(frozen=True)
class LCRecTrainingResult:
    checkpoint: str
    tokenizer: object
    model: torch.nn.Module
    train_examples: int
    validation_examples: int


class LCRecTrainer(Trainer):
    """Select and retain exactly one checkpoint by validation ranking quality."""

    def __init__(self, *args, lcrec_config, bundle, validation_examples, logger, **kwargs):
        super().__init__(*args, **kwargs)
        self.lcrec_config = lcrec_config
        self.lcrec_bundle = bundle
        self.lcrec_validation_examples = validation_examples
        self.lcrec_logger = logger

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        metrics = super().evaluate(
            eval_dataset=eval_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )
        ranking, prompt_ids, _ = evaluate_ranking_examples(
            self.lcrec_config,
            self.accelerator.unwrap_model(self.model),
            self.processing_class,
            self.lcrec_bundle,
            self.lcrec_validation_examples,
            parent=getattr(self, "efficiency", None),
        )
        if hasattr(self, "efficiency_epoch_callback"):
            self.efficiency_epoch_callback.emit()
        metrics.update(
            {f"{metric_key_prefix}_{key}": float(value) for key, value in ranking.items()}
        )
        if self.is_world_process_zero():
            self.lcrec_logger.info(
                "[LCRec] Validation ranking | prompts=%s | %s",
                prompt_ids,
                ranking,
            )
        return metrics

    def _save_checkpoint(self, model, trial):
        # SaveStrategy.BEST reaches here only when val_metric improves.  Always
        # overwrite the same AllRec-style run directory, so no epoch snapshots
        # or additional "best" copy can remain on disk.
        checkpoint_dir = Path(self._get_output_dir(trial=trial))
        self.state.best_model_checkpoint = str(checkpoint_dir)
        self.state.best_global_step = self.state.global_step
        self.save_model(str(checkpoint_dir), _internal_call=True)


def resolve_gradient_accumulation_steps(config: dict, world_size: int) -> int:
    """Keep the configured global batch invariant on one or two GPUs."""
    world_size = max(int(world_size), 1)
    micro_batch = int(config["per_device_train_batch_size"])
    global_batch = int(config["global_train_batch_size"])
    denominator = world_size * micro_batch
    if global_batch % denominator != 0:
        raise ValueError(
            "LCRec global_train_batch_size must be divisible by "
            f"world_size * per_device_train_batch_size ({global_batch} % "
            f"{world_size}*{micro_batch} != 0)."
        )
    resolved = global_batch // denominator
    configured = config.get("gradient_accumulation_steps", "auto")
    if str(configured).lower() != "auto" and int(configured) != resolved:
        raise ValueError(
            "LCRec gradient_accumulation_steps conflicts with the fixed global "
            f"batch: configured={configured}, required={resolved}."
        )
    return resolved


def _semantic_tokens(bundle: LCRecCacheBundle) -> list[str]:
    return sorted({token for tokens in bundle.item_indices.values() for token in tokens})


def load_tokenizer(source: str, bundle: LCRecCacheBundle):
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
        else:
            tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    semantic_tokens = [AddedToken(token, special=True, normalized=False) for token in _semantic_tokens(bundle)]
    tokenizer.add_tokens(semantic_tokens, special_tokens=True)
    for token in _semantic_tokens(bundle):
        token_ids = tokenizer.encode(token, add_special_tokens=False)
        if len(token_ids) != 1:
            raise RuntimeError(f"LCRec semantic token is not atomic: {token!r} -> {token_ids}")
    return tokenizer


def train_lcrec(
    config: dict,
    dataset,
    bundle: LCRecCacheBundle,
    checkpoint_path: str | None,
    logger,
) -> LCRecTrainingResult:
    """Train Qwen with LC-Rec's six alignment tasks or load a checkpoint."""
    sid_suffix = f"-sid{int(config['n_codebook'])}_k{int(config['codebook_size'])}"
    if checkpoint_path:
        if not Path(checkpoint_path).resolve().name.endswith(sid_suffix):
            raise ValueError(
                f"LCRec checkpoint directory must end with {sid_suffix} to match "
                "the configured SID length and codebook size."
            )
        tokenizer = load_tokenizer(checkpoint_path, bundle)
        dtype = torch.bfloat16 if bool(config.get("bf16")) else torch.float16
        model = AutoModelForImageTextToText.from_pretrained(
            checkpoint_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        model.to(device)
        if model.get_input_embeddings().num_embeddings != len(tokenizer):
            raise ValueError(
                "LCRec checkpoint vocabulary does not match current semantic-index tokens."
            )
        return LCRecTrainingResult(
            checkpoint=str(Path(checkpoint_path).resolve()),
            tokenizer=tokenizer,
            model=model,
            train_examples=0,
            validation_examples=0,
        )

    train_records = build_training_records(config, dataset, bundle)
    validation_records = build_validation_records(config, dataset, bundle)
    if not train_records or not validation_records:
        raise ValueError("LCRec requires non-empty training and validation records.")
    train_dataset = LCRecInstructionDataset(
        train_records,
        seed=int(config["rand_seed"]),
        dynamic_sampling=True,
    )
    validation_dataset = LCRecInstructionDataset(
        validation_records,
        seed=int(config["rand_seed"]) + 1,
        dynamic_sampling=False,
    )
    validation_examples = build_validation_examples(config, dataset)
    if len(validation_examples) != len(validation_dataset):
        raise RuntimeError("LCRec validation loss and ranking rows are misaligned.")
    model_source = resolve_hf_source(config["base_model"], config)
    tokenizer = load_tokenizer(model_source, bundle)
    dtype = torch.bfloat16 if bool(config.get("bf16")) else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(
        model_source,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.resize_token_embeddings(len(tokenizer))
    # Qwen3.5-0.8B is distributed as a unified vision-language checkpoint.
    # LC-Rec is text-only, so the unused vision tower is frozen while every
    # language-model parameter remains trainable.  This also prevents DDP from
    # treating the vision parameters as missing gradients.
    if hasattr(model, "model") and hasattr(model.model, "visual"):
        model.model.visual.requires_grad_(False)
    model.config.use_cache = False
    if bool(config.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    output_dir = (
        Path(config["ckpt_dir"])
        / "LCRec"
        / f"{secure_run_file_name(config)}{sid_suffix}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    world_size = max(int(os.environ.get("WORLD_SIZE", 1)), 1)
    gradient_accumulation_steps = resolve_gradient_accumulation_steps(
        config, world_size=world_size
    )
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        seed=int(config["rand_seed"]),
        data_seed=int(config["rand_seed"]),
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(config["per_device_eval_batch_size"]),
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=float(config["epochs"]),
        learning_rate=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
        warmup_ratio=float(config["warmup_rate"]),
        lr_scheduler_type=str(config["lr_scheduler_type"]),
        bf16=bool(config.get("bf16", True)),
        fp16=bool(config.get("fp16", False)),
        gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
        logging_steps=int(config["logging_steps"]),
        eval_strategy="epoch",
        save_strategy="best",
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model=str(config["val_metric"]),
        greater_is_better=True,
        ddp_find_unused_parameters=bool(config.get("ddp_find_unused_parameters", False)),
        remove_unused_columns=False,
        report_to=[],
    )
    collator = LCRecCollator(
        tokenizer,
        only_train_response=bool(config["only_train_response"]),
    )
    trainer = LCRecTrainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
        processing_class=tokenizer,
        lcrec_config=config,
        bundle=bundle,
        validation_examples=validation_examples,
        logger=logger,
    )
    logger.info(
        "[LCRec] train_examples=%d validation_examples=%d global_batch=%d",
        len(train_dataset),
        len(validation_dataset),
        int(config["per_device_train_batch_size"])
        * world_size
        * gradient_accumulation_steps,
    )
    attach_epoch_monitor(trainer, config, "SFT", logger.info)
    trainer.train()
    best_dir = trainer.state.best_model_checkpoint
    if not best_dir or not Path(best_dir).is_dir():
        raise RuntimeError("LCRec training finished without an NDCG@10 best checkpoint.")
    model.config.use_cache = True
    return LCRecTrainingResult(
        checkpoint=str(Path(best_dir).resolve()),
        tokenizer=tokenizer,
        model=trainer.model,
        train_examples=len(train_dataset),
        validation_examples=len(validation_dataset),
    )
