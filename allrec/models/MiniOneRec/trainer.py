# 本文件封装 MiniOneRec 的两个训练阶段:
# SFT 负责让预训练 LLM 学会输出 SID，RL 使用 MiniOneRec/ReReTrainer 做 GRPO 接续训练。
from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime

import numpy as np

from allrec.efficiency import attach_epoch_monitor, get_monitor, suspend_training
from allrec.models.MiniOneRec.data import (
    MiniOneRecCompactSFTJsonlDataset,
    MiniOneRecCompactTokenizer,
    MiniOneRecRLDataset,
    MiniOneRecSFTJsonlDataset,
    compact_lm_collate,
    normalize_rl_reward_types,
    validate_compact_scratch_config,
)
from allrec.models.MiniOneRec.eval import build_eval_dataloader, evaluate_model
from allrec.models.MiniOneRec.llm import resolve_base_model
from allrec.models.MiniOneRec.sid_utils import clean_generated_sid, parse_sid_tokens
from allrec.utils import Colors, get_file_name, log


def _load_sid_tokens(index_path: str) -> list[str]:
    # 方法说明：从 index.json 收集所有 SID token，供 HF tokenizer.add_tokens 扩展词表。
    with open(index_path, "r", encoding="utf-8") as f:
        index = json.load(f)
    tokens = set()
    for value in index.values():
        for token in value:
            tokens.add(str(token))
    return sorted(tokens)


def _clean_generated_sid(value: str) -> str:
    return clean_generated_sid(value)


def _parse_sid_tokens(value: str) -> list[str]:
    return parse_sid_tokens(value)


_LOG_VALUE_WIDTH = 15


def _format_metric_value(key: str, value) -> str:
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if key.endswith("_count"):
        try:
            return str(int(value))
        except (TypeError, ValueError):
            return str(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        numeric_value = float(value)
        if not np.isfinite(numeric_value):
            return str(numeric_value)
        return f"{numeric_value:.8f}"
    return str(value)


def _format_metrics_for_log(metrics: dict | None) -> str:
    if not metrics:
        return "{}"
    rendered = []
    for key, value in metrics.items():
        key_text = str(key)
        value_text = _format_metric_value(key_text, value)
        rendered.append(f"{key_text}={value_text:<{_LOG_VALUE_WIDTH}}")
    return " | ".join(rendered)


def _format_colored_metrics_for_console(metrics: dict | None) -> str:
    if not metrics:
        return "{}"
    rendered = []
    for key, value in metrics.items():
        key_text = str(key)
        value_text = f"{_format_metric_value(str(key), value):<{_LOG_VALUE_WIDTH}}"
        rendered.append(f"{Colors.GREEN}{key_text}{Colors.RESET}={Colors.MAGENTA}{value_text}{Colors.RESET}")
    return " | ".join(rendered)


class MiniOneRecSFTTrainer:
    """
    MiniOneRec SFT 专用训练器。

    训练循环保持 AllRec 的 epoch 组织方式: step 级记录 loss/lr，step/epoch 都可做生成式验证；
    早停只统计 step 间隔触发的验证，epoch 级验证只记录结果；
    checkpoint 仍按 HuggingFace LLM 的 save_pretrained 格式保存。
    """

    def __init__(self, config: dict, bundle, model, tokenizer, logger, output_dir: str, base_model: str):
        self.config = config
        self.bundle = bundle
        self.model = model
        self.tokenizer = tokenizer
        self.logger = logger
        self.output_dir = output_dir
        self.base_model = base_model
        self.accelerator = config["accelerator"]
        self.saved_model_ckpt = output_dir
        self.final_checkpoint_dir = os.path.join(output_dir, "final_checkpoint")
        os.makedirs(output_dir, exist_ok=True)

    def fit(self, train_dataloader, val_dataloader) -> tuple[str, str]:
        # 方法说明：执行 MiniOneRec SFT 训练；train_dataloader batch 是 CausalLM 输入张量 dict。
        try:
            import torch
            from torch.optim import AdamW
            from tqdm import tqdm
            from transformers.optimization import get_scheduler
        except ImportError as exc:
            raise ImportError("MiniOneRec SFT trainer requires torch, tqdm and transformers.") from exc

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        # trainable_params: list[Parameter]；freeze_LLM=True 时主要是新增 SID token 的 embedding 行，
        # train_from_scratch=True 或普通全量微调时则包含模型全部可训练参数。
        if not trainable_params:
            raise ValueError("MiniOneRec SFT has no trainable parameters.")

        sft_start_time = time.time()
        n_epochs = int(self.config.get("epochs", 1))
        grad_accum = self._gradient_accumulation_steps()
        # Warmup / scheduler 按“完成的一步(optimizer step/global_step)”计算，而不是 micro-batch。
        steps_per_epoch = max(1, (len(train_dataloader) + grad_accum - 1) // grad_accum)
        total_n_steps = max(1, steps_per_epoch * n_epochs)
        warmup_rate = float(self.config.get("warmup_rate", 0.0))
        warmup_steps = int(total_n_steps * warmup_rate)
        weight_decay = float(self.config.get("weight_decay", 0.0))
        # 超参数说明：epochs 是 SFT epoch 数；warmup_rate 是 optimizer step 级 warmup 比例；
        # weight_decay/lr/max_grad_norm 分别控制 AdamW 权重衰减、学习率和梯度裁剪。
        if bool(self.config.get("freeze_LLM", False)) and weight_decay != 0.0:
            self.log(
                "[MiniOneRec SFT] freeze_LLM=True ignores weight_decay to keep frozen base token rows unchanged.",
                level="warning",
            )
            weight_decay = 0.0

        optimizer = AdamW(
            trainable_params,
            lr=float(self.config.get("lr", 3e-4)),
            weight_decay=weight_decay,
        )
        scheduler = get_scheduler(
            name=str(self.config.get("lr_scheduler_type", "cosine")),
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_n_steps,
        )

        self.model, optimizer, scheduler, train_dataloader, val_dataloader = self.accelerator.prepare(
            self.model, optimizer, scheduler, train_dataloader, val_dataloader
        )
        trainable_params_for_clip = [p for p in self.model.parameters() if p.requires_grad]
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        if hasattr(unwrapped_model, "config"):
            unwrapped_model.config.use_cache = False

        self.log(
            f"[MiniOneRec SFT] epochs={n_epochs}, optimizer_steps/epoch={steps_per_epoch}, "
            f"val_batches={len(val_dataloader)}, "
            f"grad_accum={grad_accum}, total_optimizer_steps={total_n_steps}, warmup_rate={warmup_rate}, "
            f"warmup_steps={warmup_steps}"
        )

        best_eval_index = 0
        best_global_step = 0
        best_val_score = -1.0
        best_checkpoint_saved = False
        global_step = 0
        log_steps = max(1, int(self.config.get("log_steps", 1)))
        eval_steps = int(self.config.get("eval_steps", 0) or 0)
        eval_patience_mode = str(self.config.get("eval_patience_mode", "step")).strip().lower()
        # 超参数说明：eval_patience_mode=step 时每 eval_steps 个 optimizer step 做早停评估；
        # epoch 时每个 epoch 结束做早停评估。patience 统计连续未提升的评估次数。
        if eval_patience_mode not in {"step", "epoch"}:
            raise ValueError(
                "MiniOneRec eval_patience_mode must be one of: step, epoch. "
                f"Got eval_patience_mode={self.config.get('eval_patience_mode')}."
            )
        if eval_patience_mode == "step" and eval_steps <= 0:
            raise ValueError("MiniOneRec eval_patience_mode='step' requires eval_steps > 0.")
        patience = self.config.get("patience")
        patience = None if patience is None else int(patience)
        val_metric = str(self.config.get("val_metric", "ndcg@10"))
        patience_eval_index = 0
        early_stop = False

        self.log(
            f"[MiniOneRec SFT] eval_patience_mode={eval_patience_mode}, eval_steps={eval_steps}, "
            "global_step counts optimizer steps, not micro-batches."
        )

        def update_best_checkpoint(
            all_results: dict,
            eval_index: int,
            current_global_step: int,
            label: str,
        ) -> bool:
            # 方法说明：根据 val_metric 更新 best checkpoint；val_metric 通常是 ndcg@10。
            nonlocal best_eval_index, best_global_step, best_val_score, best_checkpoint_saved
            val_score = self._get_val_score(all_results, val_metric)
            if val_score <= best_val_score:
                return False
            best_val_score = val_score
            best_eval_index = eval_index
            best_global_step = current_global_step
            best_checkpoint_saved = True
            self._save_checkpoint(self.saved_model_ckpt)
            if self.accelerator.is_main_process:
                self.log(
                    f"[MiniOneRec SFT][{label}] Saved best checkpoint to {self.saved_model_ckpt}"
                )
            return True

        efficiency = get_monitor(self)
        for epoch in range(n_epochs):
            if efficiency:
                efficiency.stage = "SFT"
                efficiency.start("train")
            train_start_time = time.time()
            self.model.train()
            optimizer.zero_grad()
            epoch_step_loss_accum = torch.tensor(0.0, device=self.accelerator.device)
            epoch_step_count = 0
            step_loss_accum = torch.tensor(0.0, device=self.accelerator.device)
            step_micro_count = 0
            # step_* 统计一次 optimizer step 内的 micro-batch 平均 loss；
            # epoch_* 统计整个 epoch 的 optimizer-step 平均 loss。

            progress_bar = tqdm(
                train_dataloader,
                total=len(train_dataloader),
                desc=f"{Colors.CYAN}MiniOneRec SFT{Colors.RESET} {Colors.YELLOW}[Epoch {epoch + 1:>3}{Colors.RESET}]",
                disable=not self.accelerator.is_main_process,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{postfix}]",
            )

            for batch_idx, batch in enumerate(progress_bar):
                outputs = self.model(**batch)
                loss = outputs.loss
                step_loss_accum += loss.detach()
                step_micro_count += 1
                self.accelerator.backward(loss / grad_accum)

                should_step = (batch_idx + 1) % grad_accum == 0 or (batch_idx + 1) == len(train_dataloader)
                if should_step:
                    max_grad_norm = self.config.get("max_grad_norm")
                    if max_grad_norm is not None:
                        # 超参数说明：max_grad_norm 非空时对可训练参数做全局范数裁剪。
                        self.accelerator.clip_grad_norm_(trainable_params_for_clip, float(max_grad_norm))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    lr = scheduler.get_last_lr()[0]
                    step_loss = self.accelerator.reduce(
                        step_loss_accum / max(1, step_micro_count),
                        reduction="mean"
                    ).item()
                    epoch_step_loss_accum += (step_loss_accum / max(1, step_micro_count)).detach()
                    epoch_step_count += 1
                    step_loss_accum.zero_()
                    step_micro_count = 0
                    progress_bar.set_postfix(loss=f"{step_loss:.6f}", lr=f"{lr:.8f}")
                    if global_step % log_steps == 0:
                        self.log(
                            f"[MiniOneRec SFT][Epoch {epoch + 1:>3d}][Step {global_step:>7d}] "
                            f"{_format_metrics_for_log({'loss': step_loss, 'lr': lr})}"
                        )
                        self._swanlab_log({"Loss/step_loss": step_loss, "lr/step": lr}, step=global_step)

                    if eval_patience_mode == "step" and global_step % eval_steps == 0:
                        with suspend_training(efficiency):
                            patience_eval_index += 1
                            eval_start_time = time.time()
                            all_results = self.evaluate(val_dataloader, split="val")
                            eval_time = time.time() - eval_start_time
                            self._log_eval_results(
                                all_results,
                                prefix=f"[MiniOneRec SFT][Step Eval {patience_eval_index}][Step {global_step}]",
                                swanlab_prefix="Val_Step_Metric",
                                swanlab_step=global_step,
                                eval_time=eval_time,
                            )
                            update_best_checkpoint(
                                all_results,
                                eval_index=patience_eval_index,
                                current_global_step=global_step,
                                label=f"Step {global_step}",
                            )

                            if patience is not None and patience > 0 and patience_eval_index - best_eval_index >= patience:
                                self.log(
                                    f"[MiniOneRec SFT] Early stopping at step {global_step}; "
                                    f"best_step={best_global_step}, best_val_score={best_val_score}"
                                )
                                early_stop = True
                                break
                            self.model.train()

            if early_stop:
                if efficiency:
                    efficiency.finish()
                    efficiency.log_epoch(self.log, epoch + 1)
                break

            local_avg_loss = epoch_step_loss_accum / max(1, epoch_step_count)
            avg_loss = self.accelerator.reduce(local_avg_loss, reduction="mean").item()
            if efficiency:
                efficiency.finish()
            train_time = time.time() - train_start_time
            train_metrics = {"train_loss": avg_loss}
            if not efficiency:
                train_metrics["train_time_sec"] = train_time
            self.log(
                f"[MiniOneRec SFT][Epoch {epoch + 1:>3d}] "
                f"{_format_metrics_for_log(train_metrics)}"
            )
            self._swanlab_log(
                {"Loss/epoch_loss": avg_loss, "lr/epoch": scheduler.get_last_lr()[0]},
                step=epoch + 1,
            )

            eval_start_time = time.time()
            all_results = self.evaluate(val_dataloader, split="val")
            eval_time = time.time() - eval_start_time
            self._log_eval_results(
                all_results,
                prefix=f"[MiniOneRec SFT][Epoch {epoch + 1}]",
                swanlab_prefix="Val_Epoch_Metric",
                swanlab_step=epoch + 1,
                eval_time=eval_time,
            )
            if efficiency:
                efficiency.log_epoch(self.log, epoch + 1)
            if eval_patience_mode == "epoch":
                patience_eval_index += 1
                update_best_checkpoint(
                    all_results,
                    eval_index=patience_eval_index,
                    current_global_step=global_step,
                    label=f"Epoch {epoch + 1}",
                )
                if patience is not None and patience > 0 and patience_eval_index - best_eval_index >= patience:
                    self.log(
                        f"[MiniOneRec SFT] Early stopping at epoch {epoch + 1}; "
                        f"best_epoch_eval_index={best_eval_index}, best_step={best_global_step}, "
                        f"best_val_score={best_val_score}"
                    )
                    early_stop = True
            if early_stop:
                break

        self._save_checkpoint(self.final_checkpoint_dir)
        best_dir = self.saved_model_ckpt if best_checkpoint_saved else self.final_checkpoint_dir
        if not best_checkpoint_saved:
            self._save_checkpoint(self.saved_model_ckpt)
            best_dir = self.saved_model_ckpt
        self.log(
            f"[MiniOneRec SFT] Best {eval_patience_mode} eval index: {best_eval_index}, "
            f"best step: {best_global_step}, best val score: {best_val_score}"
        )
        if not best_checkpoint_saved:
            self.log(
                f"[MiniOneRec SFT] No {eval_patience_mode}-level validation improved/saved a checkpoint; "
                f"use final checkpoint as SFT output: {self.final_checkpoint_dir}",
                level="warning",
            )
        self.log(f"[MiniOneRec SFT] Final checkpoint: {self.final_checkpoint_dir}")
        self.log(
            f"[MiniOneRec SFT] Finished at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}; "
            f"total time: {time.time() - sft_start_time:.2f}s"
        )
        return best_dir, self.final_checkpoint_dir

    def evaluate(self, dataloader, split: str = "val"):
        # 方法说明：SFT 期间复用生成式评估，返回 recall/ndcg/invalid_rate 等指标。
        return evaluate_model(
            self.config,
            self.bundle,
            self.model,
            self.tokenizer,
            split=split,
            accelerator=self.accelerator,
            base_model_for_prefix=self.base_model,
            dataloader=dataloader,
            parent=getattr(self, "efficiency", None),
        )

    def _get_val_score(self, results: dict, val_metric: str) -> float:
        if val_metric not in results:
            raise KeyError(f"val_metric={val_metric} not found in MiniOneRec SFT validation results: {results}")
        return float(results[val_metric])

    def _log_eval_results(
        self,
        results: dict,
        prefix: str,
        swanlab_prefix: str,
        swanlab_step: int,
        eval_time: float,
    ) -> None:
        if not self.accelerator.is_main_process:
            return
        print(_format_colored_metrics_for_console(results))
        for key, value in results.items():
            self._swanlab_log({f"{swanlab_prefix}/{key}": value}, step=swanlab_step)
        self.log(
            f"{prefix} Val Results: {_format_metrics_for_log(results)}"
            + ("" if self.config.get("log_efficiency", False) else f", Val Time: {eval_time:.2f}s")
        )

    def _gradient_accumulation_steps(self) -> int:
        # 方法说明：由目标全局 train_batch_size 和单卡 micro_batch_size 推导梯度累积步数。
        batch_size = int(self.config.get("train_batch_size", 128))
        micro_batch_size = max(1, int(self.config.get("micro_batch_size", 4)))
        # 超参数说明：train_batch_size 是期望的全局有效 batch；micro_batch_size 是单次前向的样本数。
        grad_accum = max(1, batch_size // micro_batch_size)
        if batch_size % micro_batch_size != 0:
            self.log(
                f"[MiniOneRec SFT] train_batch_size={batch_size} is not divisible by "
                f"micro_batch_size={micro_batch_size}; use grad_accum={grad_accum}.",
                level="warning",
            )
        return grad_accum

    def _save_checkpoint(self, checkpoint_dir: str) -> None:
        self.accelerator.wait_for_everyone()
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        state_dict = self.accelerator.get_state_dict(self.model)
        if self.accelerator.is_main_process:
            unwrapped_model.save_pretrained(
                checkpoint_dir,
                state_dict=state_dict,
            )
            self.tokenizer.save_pretrained(checkpoint_dir)
        self.accelerator.wait_for_everyone()

    def _swanlab_log(self, values: dict, step: int) -> None:
        if not self.config.get("use_swanlab") or not self.accelerator.is_main_process:
            return
        from swanlab import log as swanlab_log

        swanlab_log(values, step=step)

    def log(self, message, level: str = "info"):
        return log(message, self.accelerator, self.logger, level=level)


class MiniOneRecStageRunner:
    # 方法说明：负责 MiniOneRec 的 SFT/RL 两阶段运行，以及模型/tokenizer 初始化。
    def __init__(self, config: dict, bundle, logger):
        self.config = config
        self.bundle = bundle
        self.logger = logger
        self.base_model = resolve_base_model(config)
        checkpoint_root = os.path.expanduser(
            os.path.join(
                str(config.get("ckpt_dir", "ckpt")),
                str(config["model"]),
            )
        )
        self.sft_output_dir = os.path.abspath(
            os.path.join(checkpoint_root, self._checkpoint_name())
        )
        self.rl_output_dir = os.path.abspath(
            os.path.join(checkpoint_root, self._checkpoint_name("_rl"))
        )

    def _checkpoint_name(self, suffix: str = "") -> str:
        checkpoint_name = get_file_name(self.config, suffix=suffix)
        if len(checkpoint_name) > 255:
            checkpoint_name = checkpoint_name[:245] + checkpoint_name[-10:]
        return checkpoint_name

    @staticmethod
    def _config_has_value(value) -> bool:
        return value is not None and str(value).strip() != ""

    @staticmethod
    def _config_bool(value) -> bool:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "1", "yes", "y"}:
                return True
            if normalized in {"false", "0", "no", "n"}:
                return False
            raise ValueError(f"Invalid boolean config value: {value}")
        return bool(value)

    def _apply_scratch_model_overrides(self, model_config) -> None:
        # 方法说明：train_from_scratch=True 时，用 scratch_* 超参数覆盖 HF config 后从随机初始化训练。
        if not bool(self.config.get("train_from_scratch", False)):
            return

        int_overrides = {
            "scratch_hidden_size": "hidden_size",
            "scratch_intermediate_size": "intermediate_size",
            "scratch_num_hidden_layers": "num_hidden_layers",
            "scratch_num_attention_heads": "num_attention_heads",
            "scratch_num_key_value_heads": "num_key_value_heads",
            "scratch_max_position_embeddings": "max_position_embeddings",
        }
        applied = {}
        # 超参数说明：scratch_hidden_size/num_hidden_layers/num_attention_heads 等控制从零训练时的 LLM 规模。
        for config_key, attr in int_overrides.items():
            value = self.config.get(config_key)
            if not self._config_has_value(value):
                continue
            if not hasattr(model_config, attr):
                raise ValueError(
                    f"MiniOneRec {config_key} cannot be applied because base config "
                    f"{type(model_config).__name__} has no attribute '{attr}'."
                )
            value = int(value)
            if value <= 0:
                raise ValueError(f"MiniOneRec {config_key} must be positive, got {value}.")
            setattr(model_config, attr, value)
            applied[attr] = value

        rope_theta = self.config.get("scratch_rope_theta")
        # 超参数说明：scratch_rope_theta 控制 RoPE 位置编码频率尺度。
        if self._config_has_value(rope_theta):
            if not hasattr(model_config, "rope_theta"):
                raise ValueError(
                    f"MiniOneRec scratch_rope_theta cannot be applied because base config "
                    f"{type(model_config).__name__} has no attribute 'rope_theta'."
                )
            model_config.rope_theta = float(rope_theta)
            applied["rope_theta"] = model_config.rope_theta

        tie_word_embeddings = self.config.get("scratch_tie_word_embeddings")
        # 超参数说明：scratch_tie_word_embeddings 控制输入/输出 embedding 是否共享权重。
        if self._config_has_value(tie_word_embeddings):
            if not hasattr(model_config, "tie_word_embeddings"):
                raise ValueError(
                    f"MiniOneRec scratch_tie_word_embeddings cannot be applied because base config "
                    f"{type(model_config).__name__} has no attribute 'tie_word_embeddings'."
                )
            model_config.tie_word_embeddings = self._config_bool(tie_word_embeddings)
            applied["tie_word_embeddings"] = model_config.tie_word_embeddings

        hidden_size = int(getattr(model_config, "hidden_size", 0))
        num_heads = int(getattr(model_config, "num_attention_heads", 0))
        if hidden_size <= 0 or num_heads <= 0:
            raise ValueError(
                "MiniOneRec scratch model config must define positive hidden_size and num_attention_heads."
            )
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"MiniOneRec scratch_hidden_size={hidden_size} must be divisible by "
                f"scratch_num_attention_heads={num_heads}."
            )

        if hasattr(model_config, "num_key_value_heads"):
            kv_heads_raw = getattr(model_config, "num_key_value_heads")
            user_set_kv = self._config_has_value(self.config.get("scratch_num_key_value_heads"))
            if kv_heads_raw is not None and int(kv_heads_raw) > num_heads:
                if user_set_kv:
                    raise ValueError(
                        f"MiniOneRec scratch_num_key_value_heads={int(kv_heads_raw)} cannot exceed "
                        f"scratch_num_attention_heads={num_heads}."
                    )
                model_config.num_key_value_heads = num_heads
                applied["num_key_value_heads"] = num_heads

        if hasattr(model_config, "head_dim"):
            model_config.head_dim = hidden_size // num_heads
            applied["head_dim"] = model_config.head_dim

        if applied:
            self._log(f"[MiniOneRec] Applied train_from_scratch model config overrides: {applied}")

    @staticmethod
    def _model_parameter_summary(model) -> str:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        emb_params = 0
        seen_embedding_weights = set()
        for embedding_layer in (model.get_input_embeddings(), model.get_output_embeddings()):
            if embedding_layer is None:
                continue
            for param in embedding_layer.parameters():
                key = id(param)
                if key in seen_embedding_weights:
                    continue
                seen_embedding_weights.add(key)
                if param.requires_grad:
                    emb_params += param.numel()
        non_emb_params = max(0, trainable_params - emb_params)
        max_width = len(str(max(total_params, trainable_params, emb_params, non_emb_params)))
        return (
            "[MiniOneRec Model] Parameters:\n"
            f"#Embedding trainable parameters:     {emb_params:>{max_width}}\n"
            f"#Non-embedding trainable parameters: {non_emb_params:>{max_width}}\n"
            f"#Total trainable parameters:         {trainable_params:>{max_width}}\n"
            f"#Total parameters:                   {total_params:>{max_width}}"
        )

    def _log_model_architecture(self, model, stage: str) -> None:
        accelerator = self.config.get("accelerator")
        if accelerator is not None and not accelerator.is_main_process:
            return
        self._log(f"[MiniOneRec][{stage}] Model architecture:\n{model}")
        self._log(self._model_parameter_summary(model))

    def _configure_gradient_checkpointing(self, model, enabled: bool, stage: str) -> None:
        # 方法说明：训练阶段开启/关闭 gradient checkpointing；开启后必须禁用 use_cache。
        if enabled:
            if not hasattr(model, "gradient_checkpointing_enable"):
                raise ValueError(
                    f"MiniOneRec {stage} gradient_checkpointing=True but model "
                    f"{type(model).__name__} does not support gradient_checkpointing_enable()."
                )
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            model.gradient_checkpointing_enable()
        elif hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()

        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        self._log(
            f"[MiniOneRec][{stage}] gradient_checkpointing={bool(enabled)}, "
            "training_use_cache=False"
        )

    def run_sft(self) -> str:
        # 方法说明：构建模型/tokenizer、扩展 SID 词表、创建 SFT dataloader 并启动 SFTTrainer。
        # SFT 初始化有三种组合：
        # - train_from_scratch=False, compact=False: 加载预训练 LLM，追加 SID token 后微调。
        # - train_from_scratch=True, compact=False: 使用 HF config 随机初始化，但仍保留自然语言 tokenizer。
        # - train_from_scratch=True, compact=True: 随机初始化，并把 vocab_size 改成紧凑 SID 词表大小。
        # freeze_LLM=True 只适用于第一种路线，用于只学习新增 SID token 行。
        try:
            import torch
            from torch.utils.data import DataLoader
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq
        except ImportError as exc:
            raise ImportError(
                "MiniOneRec SFT requires torch and transformers. Install dependencies before running."
            ) from exc

        os.makedirs(self.sft_output_dir, exist_ok=True)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        train_from_scratch = bool(self.config.get("train_from_scratch", False))
        freeze_llm = bool(self.config.get("freeze_LLM", False))
        use_compact_vocab = validate_compact_scratch_config(self.config)
        # 超参数说明：train_from_scratch=True 随机初始化模型；freeze_LLM=True 只训练新增 SID token embedding；
        # scratch_vocab_mode=compact_and_reshape 时不使用 HF 自然语言词表，只保留紧凑 SID 词表。
        if train_from_scratch and freeze_llm:
            raise ValueError("MiniOneRec train_from_scratch=True is incompatible with freeze_LLM=True.")
        if use_compact_vocab:
            tokenizer = MiniOneRecCompactTokenizer.from_index(self.bundle.index_path, self.config)
            model_config = AutoConfig.from_pretrained(self.base_model, trust_remote_code=True)
            self._apply_scratch_model_overrides(model_config)
            model_config.vocab_size = len(tokenizer)
            model_config.pad_token_id = tokenizer.pad_token_id
            model_config.bos_token_id = tokenizer.bos_token_id
            model_config.eos_token_id = tokenizer.eos_token_id
            try:
                model = AutoModelForCausalLM.from_config(model_config, trust_remote_code=True)
            except TypeError:
                model = AutoModelForCausalLM.from_config(model_config)
            if hasattr(model, "generation_config"):
                model.generation_config.pad_token_id = tokenizer.pad_token_id
                model.generation_config.bos_token_id = tokenizer.bos_token_id
                model.generation_config.eos_token_id = tokenizer.eos_token_id
            self._log(
                "[MiniOneRec] scratch_vocab_mode=compact_and_reshape; "
                f"vocab_size={len(tokenizer)}, semantic_token_offset={tokenizer.semantic_token_offset}, "
                f"level_offsets={tokenizer.level_offsets}, level_sizes={tokenizer.level_sizes}."
            )
            if dtype != torch.float32:
                model = model.to(dtype=dtype)
        else:
            if train_from_scratch:
                model_config = AutoConfig.from_pretrained(self.base_model, trust_remote_code=True)
                self._apply_scratch_model_overrides(model_config)
                model = AutoModelForCausalLM.from_config(model_config)
                if dtype != torch.float32:
                    model = model.to(dtype=dtype)
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    self.base_model,
                    torch_dtype=dtype,
                    trust_remote_code=True,
                )
            tokenizer = AutoTokenizer.from_pretrained(self.base_model, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
            tokenizer.padding_side = "left"

            original_vocab_size = len(tokenizer)
            new_tokens = _load_sid_tokens(self.bundle.index_path)
            added = tokenizer.add_tokens(new_tokens)
            # new_tokens 是所有 SID 原子 token；加入 HF tokenizer 后，completion 可逐 token 生成 SID。
            if added > 0:
                model.resize_token_embeddings(len(tokenizer))
                self._log(f"[MiniOneRec] Added {added} SID tokens to LLM tokenizer.")

            if freeze_llm:
                # 冻结策略：所有参数 requires_grad=False，只放开新增 SID token 行；
                # mask_grad 把原始 vocab 行的梯度清零，避免预训练词向量被更新。
                for param in model.parameters():
                    param.requires_grad = False
                embedding_layer = model.get_input_embeddings()
                embedding_layer.weight.requires_grad = True

                def mask_grad(grad):
                    grad[:original_vocab_size].zero_()
                    return grad

                embedding_layer.weight.register_hook(mask_grad)
                output_embedding_layer = model.get_output_embeddings()
                output_weight_is_input = (
                    output_embedding_layer is not None
                    and getattr(output_embedding_layer, "weight", None) is embedding_layer.weight
                )
                if output_embedding_layer is not None and not output_weight_is_input:
                    output_embedding_layer.weight.requires_grad = True
                    output_embedding_layer.weight.register_hook(mask_grad)
                    if getattr(output_embedding_layer, "bias", None) is not None:
                        output_embedding_layer.bias.requires_grad = True

                        def mask_bias_grad(grad):
                            grad[:original_vocab_size].zero_()
                            return grad

                        output_embedding_layer.bias.register_hook(mask_bias_grad)
                self._log(
                    f"[MiniOneRec] freeze_LLM=True; only SID token rows "
                    f"{original_vocab_size}:{len(tokenizer)} receive gradients."
                )

        self._configure_gradient_checkpointing(
            model,
            bool(self.config.get("gradient_checkpointing", False)),
            stage="SFT",
        )
        self._log_model_architecture(model, stage="SFT Init")

        if use_compact_vocab:
            train_dataset = MiniOneRecCompactSFTJsonlDataset(
                self.bundle.sft_train_jsonl,
                tokenizer,
                max_len=int(self.config.get("cutoff_len", 2048)),
            )
            data_collator = lambda features: compact_lm_collate(features, pad_token_id=tokenizer.pad_token_id)
            # compact_lm_collate 输出 input_ids/attention_mask/labels: [batch_size, max_seq_len]。
        else:
            train_dataset = MiniOneRecSFTJsonlDataset(
                self.bundle.sft_train_jsonl,
                tokenizer,
                max_len=int(self.config.get("cutoff_len", 2048)),
            )
            data_collator = DataCollatorForSeq2Seq(
                tokenizer,
                pad_to_multiple_of=8,
                return_tensors="pt",
                padding=True,
            )
            # HF 模式 DataCollatorForSeq2Seq 负责 padding，labels 中 -100 的 prompt 部分不计 loss。
        if len(train_dataset) == 0:
            raise ValueError(
                "MiniOneRec SFT prompt cache is empty. Check the AllRec split, max_item_seq_len, "
                "SID coverage, and tasks."
            )

        train_dataloader = DataLoader(
            train_dataset,
            batch_size=int(self.config.get("micro_batch_size", 4)),
            shuffle=True,
            collate_fn=data_collator,
            num_workers=int(self.config.get("data_loader_num_workers", 0)),
            pin_memory=bool(self.config.get("pin_memory", True)),
        )
        self._log(f"[MiniOneRec] SFT train dataloader has record num: {len(train_dataset)}")

        val_dataloader = build_eval_dataloader(
            self.config,
            self.bundle,
            tokenizer,
            split="val",
        )
        self._log(f"[MiniOneRec] SFT validation dataloader has record num: {len(val_dataloader.dataset)}")

        trainer = MiniOneRecSFTTrainer(
            self.config,
            self.bundle,
            model,
            tokenizer,
            self.logger,
            self.sft_output_dir,
            self.base_model,
        )
        best_dir, final_dir = trainer.fit(train_dataloader, val_dataloader)
        self._log(f"[MiniOneRec] SFT best checkpoint: {best_dir}")
        self._log(f"[MiniOneRec] SFT final checkpoint: {final_dir}")
        return best_dir

    def run_rl(self, sft_checkpoint_dir: str) -> str:
        # 方法说明：基于 SFT checkpoint 启动 GRPO/ReReTrainer，并组合规则、排序、语义或协同 reward。
        try:
            import torch
            from datasets import Dataset as HFDataset
            from transformers import TrainerCallback
            from trl import GRPOConfig
        except ImportError as exc:
            raise ImportError(
                "MiniOneRec RL requires datasets and trl. Install dependencies before using "
                "train_stage='sft_rl' or train_stage='rl'."
            ) from exc

        from allrec.models.MiniOneRec.re_re_trainer import ReReTrainer

        os.makedirs(self.rl_output_dir, exist_ok=True)
        use_compact_vocab = validate_compact_scratch_config(self.config)
        processing_class = (
            MiniOneRecCompactTokenizer.from_pretrained(sft_checkpoint_dir)
            if use_compact_vocab else None
        )
        train_data = MiniOneRecRLDataset(self.bundle.rl_train_jsonl)
        eval_data = MiniOneRecRLDataset(self.bundle.val_jsonl)
        if len(train_data) == 0 or len(eval_data) == 0:
            raise ValueError(
                "MiniOneRec RL requires non-empty train and validation prompt caches. "
                "Run SFT/cache preparation on a dataset with enough sliding-window samples first, "
                "and check rl_tasks."
            )
        prompt2history = dict(train_data.prompt2history)
        prompt2history.update(eval_data.prompt2history)
        history2target = dict(train_data.history2target)
        history2target.update(eval_data.history2target)

        train_dataset = HFDataset.from_dict({
            key: [train_data[i][key] for i in range(len(train_data))]
            for key in train_data[0].keys()
        }).shuffle(seed=int(self.config.get("rand_seed", 2026)))
        eval_dataset = HFDataset.from_dict({
            key: [eval_data[i][key] for i in range(len(eval_data))]
            for key in eval_data[0].keys()
        }).shuffle(seed=int(self.config.get("rand_seed", 2026)))
        # train_dataset/eval_dataset 是 HuggingFace Dataset；
        # 每行至少包含 prompt/completion/history_item_ids/history_key/target_sid/target_item_id。

        num_generations = int(self.config.get("rl_num_generations", 4))
        reward_types = normalize_rl_reward_types(self.config.get("rl_reward_type", "rule"))
        # 超参数说明：rl_num_generations 是每个 prompt 采样/beam 的 completion 数 G；
        # rl_reward_type 可组合 rule/ranking/semantic/hepo/collaborative 等 reward。
        reward_type_set = set(reward_types)
        sid_to_item_id = None

        def load_sid_to_item_id() -> dict[str, int]:
            nonlocal sid_to_item_id
            if sid_to_item_id is None:
                with open(self.bundle.sid_to_item_id_path, "r", encoding="utf-8") as f:
                    sid_to_item_id = {str(k): int(v) for k, v in json.load(f).items()}
            return sid_to_item_id

        def history_ids_from_kwargs(idx, history_item_ids=None, **_kwargs) -> list[int]:
            # history_item_ids 来自 HFDataset 的列，可能被 datasets/accelerate 包成 list、np.ndarray 或标量；
            # 这里统一清洗成正整数 list[int]，供 collaborative_reward 索引 embedding。
            if history_item_ids is None:
                return []
            value = history_item_ids[idx]
            if value is None:
                return []
            if isinstance(value, np.ndarray):
                value = value.tolist()
            if isinstance(value, (int, np.integer)):
                value = [int(value)]
            item_ids = []
            for item_id in value:
                try:
                    item_id = int(item_id)
                except (TypeError, ValueError):
                    continue
                if item_id > 0:
                    item_ids.append(item_id)
            return item_ids

        def target_from_kwargs(prompts, idx, target_completion=None, history_key=None, **_kwargs):
            # target 优先从 batch 列 target_completion 取；
            # 若没有，则用 history_key 或 prompt2history/history2target 反查，兼容不同 RL 数据构造方式。
            if target_completion is not None:
                return target_completion[idx]
            if history_key is not None:
                return history2target[history_key[idx]]
            return history2target[prompt2history[prompts[idx]]]

        def rule_reward(prompts, completions, **reward_kwargs):
            # 方法说明：精确匹配 target SID 得 1，否则 0。
            # prompts/completions 均为 list[str]，长度 B*G；reward 返回同长度 list[float]。
            rewards = []
            for idx, completion in enumerate(completions):
                target = target_from_kwargs(prompts, idx, **reward_kwargs)
                rewards.append(1.0 if _clean_generated_sid(completion) == _clean_generated_sid(target) else 0.0)
            return rewards

        ndcg_rewards = [-1.0 / math_log2(i + 2) for i in range(num_generations)]
        denom = sum(ndcg_rewards)
        ndcg_rewards = [-x / denom for x in ndcg_rewards]
        # ndcg_rewards: list[float]，长度 G；rank 越靠前负奖励绝对值越大。
        # ranking_reward 只在同组至少命中目标时使用这些负奖励，否则整组给 0，避免无命中组被过度惩罚。

        def ranking_reward(prompts, completions, **reward_kwargs):
            # 方法说明：同一 prompt 的 G 个 completion 中若命中目标，则按 rank 给非命中样本负奖励。
            # 这里假设 completions 已按每 G 条组成一个 prompt group；第 i%G 个 completion 代表该组内 rank。
            targets = [target_from_kwargs(prompts, idx, **reward_kwargs) for idx in range(len(prompts))]
            rewards = []
            hit = False
            group_scores = []
            for i, (target, completion) in enumerate(zip(targets, completions)):
                if _clean_generated_sid(completion) == _clean_generated_sid(target):
                    hit = True
                    group_scores.append(0.0)
                else:
                    group_scores.append(ndcg_rewards[i % num_generations])
                if (i + 1) % num_generations == 0:
                    rewards.extend(group_scores if hit else [0.0] * len(group_scores))
                    hit = False
                    group_scores = []
            return rewards

        semantic_reward_state = None
        if "semantic" in reward_type_set:
            if not os.path.exists(self.bundle.semantic_reward_emb_path):
                raise FileNotFoundError(
                    "MiniOneRec rl_reward_type containing 'semantic' requires semantic reward embeddings at "
                    f"{self.bundle.semantic_reward_emb_path}. Rebuild MiniOneRec cache with "
                    "train_stage='sft_rl' or train_stage='rl' "
                    "or delete stale cache so it can be regenerated from AllRec shared feature caches."
                )
            semantic_item_embs = torch.tensor(
                np.load(self.bundle.semantic_reward_emb_path),
                dtype=torch.float32,
            )
            semantic_item_embs = torch.nn.functional.normalize(semantic_item_embs, dim=1)
            semantic_reward_state = (load_sid_to_item_id(), semantic_item_embs)
            # semantic_reward_state = (sid_to_item_id, semantic_item_embs)；
            # semantic_item_embs 形状 [n_items, d]，第 0 行 padding，用于非法 SID 的零 reward。

        def semantic_reward(prompts, completions, **reward_kwargs):
            # 方法说明：把预测 SID/目标 SID 映射为 item_id，取 semantic item embedding 的余弦相似度作为 reward。
            # pred_ids/target_ids: list[int]，长度 B*G；非法 SID 映射为 0，对应 embedding 第 0 行和 reward 0。
            sid_to_item_id, semantic_item_embs = semantic_reward_state
            pred_ids = []
            target_ids = []
            max_item_id = semantic_item_embs.shape[0] - 1
            for idx, completion in enumerate(completions):
                target_sid = _clean_generated_sid(target_from_kwargs(prompts, idx, **reward_kwargs))
                pred_sid = _clean_generated_sid(completion)
                target_id = sid_to_item_id.get(target_sid, 0)
                pred_id = sid_to_item_id.get(pred_sid, 0)
                if target_id < 0 or target_id > max_item_id:
                    target_id = 0
                if pred_id < 0 or pred_id > max_item_id:
                    pred_id = 0
                target_ids.append(target_id)
                pred_ids.append(pred_id)

            target_emb = semantic_item_embs[torch.tensor(target_ids, dtype=torch.long)]
            pred_emb = semantic_item_embs[torch.tensor(pred_ids, dtype=torch.long)]
            rewards = torch.nn.functional.cosine_similarity(pred_emb, target_emb, dim=-1)
            rewards = torch.where(torch.tensor(pred_ids, dtype=torch.long) == 0, torch.zeros_like(rewards), rewards)
            return rewards.tolist()

        collaborative_reward_state = None
        # 设计取舍：AllRec 不加载开源实现使用的完整 SASRec checkpoint，因此 "sasrec"
        # 仅作为兼容配置名，实际执行 collaborative embedding cosine + HEPO。
        collaborative_reward_types = {"cf", "collaborative", "cf_hepo", "collaborative_hepo", "sasrec"}
        if reward_type_set & collaborative_reward_types:
            if "sasrec" in reward_type_set:
                self._log(
                    "[MiniOneRec] rl_reward_type='sasrec' uses the shared collaborative item embedding cache "
                    "plus HEPO. Full SASRec sequence-forward reward requires a saved SASRec model, not only "
                    "SASRec_plus_item_collaborative_embs.json."
                )
            collaborative_path = os.path.join(self.bundle.processed_dir, "SASRec_plus_item_collaborative_embs.json")
            if not os.path.exists(collaborative_path):
                raise FileNotFoundError(
                    "MiniOneRec collaborative RL reward requires shared item collaborative embeddings at "
                    f"{collaborative_path}. Generate them first with SASRec_plus and "
                    "save_item_collaborative_embs=True."
                )
            with open(collaborative_path, "r", encoding="utf-8") as f:
                collaborative_embs = np.asarray(json.load(f), dtype=np.float32)
            if (collaborative_embs.ndim != 2 or not collaborative_embs.shape[1]
                    or not np.isfinite(collaborative_embs).all()):
                raise ValueError(
                    f"MiniOneRec SASRec_plus embeddings must be a finite 2-D matrix with positive width, got shape={collaborative_embs.shape}."
                )

            sid_map = load_sid_to_item_id()
            max_item_id = max(sid_map.values()) if sid_map else 0
            if collaborative_embs.shape[0] == max_item_id:
                with_padding = np.zeros((max_item_id + 1, collaborative_embs.shape[1]), dtype=np.float32)
                with_padding[1:] = collaborative_embs
                collaborative_embs = with_padding
            elif collaborative_embs.shape[0] < max_item_id + 1:
                raise ValueError(
                    "MiniOneRec item_collaborative_embs row mismatch: "
                    f"got {collaborative_embs.shape[0]} rows, but SID map requires item id up to {max_item_id}. "
                    "Expected [n_items, d] or [n_items-1, d]."
                )

            collaborative_item_embs = torch.tensor(collaborative_embs, dtype=torch.float32)
            if bool(self.config.get("rl_cf_reward_normalize", True)):
                collaborative_item_embs = torch.nn.functional.normalize(collaborative_item_embs, dim=1)
                collaborative_item_embs[0].zero_()
            collaborative_reward_state = (sid_map, collaborative_item_embs)
            # collaborative_reward_state = (sid_to_item_id, collaborative_item_embs)；
            # collaborative_item_embs 形状 [n_items, d_cf]，history_ids 可直接索引。
            self._log(
                f"[MiniOneRec] Loaded collaborative RL reward embeddings: "
                f"{collaborative_path}, shape={tuple(collaborative_item_embs.shape)}"
            )

        def collaborative_reward(prompts, completions, **reward_kwargs):
            # 方法说明：用历史 item 协同 embedding 均值作为用户上下文，与预测 item embedding 做余弦相似度。
            # history_ids_from_kwargs 返回 list[int]，每个 prompt 的长度可以不同；
            # context 是这些历史 item embedding 的均值，形状 [1, d_cf]。
            sid_map, collaborative_item_embs = collaborative_reward_state
            max_item_id = collaborative_item_embs.shape[0] - 1
            rewards = []
            for idx, completion in enumerate(completions):
                pred_sid = _clean_generated_sid(completion)
                pred_id = int(sid_map.get(pred_sid, 0))
                history_ids = [
                    item_id for item_id in history_ids_from_kwargs(idx, **reward_kwargs)
                    if 0 < item_id <= max_item_id
                ]
                if pred_id <= 0 or pred_id > max_item_id or not history_ids:
                    rewards.append(0.0)
                    continue

                history_embs = collaborative_item_embs[torch.tensor(history_ids, dtype=torch.long)]
                context = history_embs.mean(dim=0, keepdim=True)
                context = torch.nn.functional.normalize(context, dim=1)
                pred_emb = collaborative_item_embs[pred_id].view(1, -1)
                reward = torch.sum(context * pred_emb, dim=1).item()
                rewards.append(float(reward))
            return rewards

        def hepo_schedule(length: int) -> list[float]:
            # 超参数说明：rl_hepo_level_rewards 指定 SID 前缀逐层命中奖励；缺省时随匹配层数递增。
            raw = self.config.get("rl_hepo_level_rewards")
            if raw is None:
                if length == 3:
                    return [0.2, 0.5, 1.0]
                return [float(i + 1) / float(length) for i in range(length)]
            if isinstance(raw, str):
                raw = [part.strip() for part in raw.split(",") if part.strip()]
            values = [float(value) for value in raw]
            if len(values) >= length:
                return values[:length]
            values.extend([values[-1]] * (length - len(values)))
            return values

        def hepo_reward(prompts, completions, **reward_kwargs):
            # 方法说明：按 SID token 前缀连续匹配层数给部分奖励，缓解完整 SID 稀疏命中奖励。
            rewards = []
            for idx, completion in enumerate(completions):
                target_parts = _parse_sid_tokens(target_from_kwargs(prompts, idx, **reward_kwargs))
                completion_parts = _parse_sid_tokens(completion)
                if not target_parts or not completion_parts:
                    rewards.append(0.0)
                    continue

                matched = 0
                for pred_token, target_token in zip(completion_parts, target_parts):
                    if pred_token != target_token:
                        break
                    matched += 1
                if matched == 0:
                    rewards.append(0.0)
                    continue
                schedule = hepo_schedule(len(target_parts))
                rewards.append(float(schedule[min(matched, len(schedule)) - 1]))
            return rewards

        reward_funcs = []
        seen_reward_func_names = set()
        # reward_funcs 最终是 callable 或 callable list；ReReTrainer 会对每个 completion 调用所有 reward 并加权求和。

        def append_reward_func(func):
            name = func.__name__
            if name not in seen_reward_func_names:
                reward_funcs.append(func)
                seen_reward_func_names.add(name)
            # 去重是为了允许 rl_reward_type="ranking,rule" 这类组合时不重复加入 rule_reward。

        for reward_type in reward_types:
            if reward_type == "rule":
                append_reward_func(rule_reward)
            elif reward_type == "ranking":
                append_reward_func(rule_reward)
                append_reward_func(ranking_reward)
            elif reward_type == "ranking_only":
                append_reward_func(ranking_reward)
            elif reward_type == "semantic":
                append_reward_func(semantic_reward)
            elif reward_type == "hepo":
                append_reward_func(hepo_reward)
            elif reward_type in {"cf", "collaborative"}:
                append_reward_func(collaborative_reward)
            elif reward_type in {"cf_hepo", "collaborative_hepo", "sasrec"}:
                append_reward_func(collaborative_reward)
                append_reward_func(hepo_reward)

        reward_funcs = reward_funcs[0] if len(reward_funcs) == 1 else reward_funcs
        # TRL/本地 ReReTrainer 同时支持单个 callable 和 callable list；
        # 只有一个 reward 时传 callable，可以保持与原 GRPOTrainer 接口兼容。

        class MiniOneRecRLLogCallback(TrainerCallback):
            def __init__(self, logger, accelerator):
                self.logger = logger
                self.accelerator = accelerator

            def _log(self, message: str) -> None:
                if self.logger is not None and self.accelerator.is_main_process:
                    self.logger.info(message)

            def on_epoch_begin(self, args, state, control, **kwargs):
                if state.epoch is not None:
                    self._log(f"[MiniOneRec RL][Epoch {state.epoch:.2f}] begin")

            def on_epoch_end(self, args, state, control, **kwargs):
                if state.epoch is not None:
                    self._log(f"[MiniOneRec RL][Epoch {state.epoch:.2f}] end")

            def on_log(self, args, state, control, logs=None, **kwargs):
                if not logs:
                    return
                self._log(
                    f"[MiniOneRec RL][Step {state.global_step:>7d}] "
                    f"{_format_metrics_for_log(logs)}"
                )

            def on_evaluate(self, args, state, control, metrics=None, **kwargs):
                self._log(
                    f"[MiniOneRec RL][Step {state.global_step:>7d}][Epoch {state.epoch}] "
                    f"Eval Results: {_format_metrics_for_log(metrics or {})}"
                )

            def on_save(self, args, state, control, **kwargs):
                self._log(
                    f"[MiniOneRec RL][Step {state.global_step}][Epoch {state.epoch}] "
                    "Saved checkpoint"
                )

        class MiniOneRecRLBestCheckpointCallback(TrainerCallback):
            def __init__(
                self,
                logger,
                accelerator,
                metric_name: str,
                greater_is_better: bool,
                save_total_limit: int,
            ):
                self.logger = logger
                self.accelerator = accelerator
                self.metric_name = metric_name
                self.greater_is_better = greater_is_better
                self.save_total_limit = max(1, int(save_total_limit))
                self.best_metric = None
                self.checkpoint_metrics = {}
                self.current_eval_metric = None

            def _log(self, message: str, level: str = "info") -> None:
                if self.logger is not None and self.accelerator.is_main_process:
                    getattr(self.logger, level)(message)

            def _metric_value(self, metrics: dict | None):
                if not metrics:
                    return None
                candidates = [self.metric_name]
                if self.metric_name.startswith("eval_"):
                    candidates.append(self.metric_name[len("eval_"):])
                else:
                    candidates.append(f"eval_{self.metric_name}")
                for key in candidates:
                    if key in metrics:
                        return float(metrics[key])
                return None

            def _is_better(self, value: float, best: float | None) -> bool:
                if best is None:
                    return True
                return value > best if self.greater_is_better else value < best

            @staticmethod
            def _checkpoint_step(path: str):
                name = os.path.basename(path.rstrip(os.sep))
                if not name.startswith("checkpoint-"):
                    return None
                try:
                    return int(name.split("-")[-1])
                except ValueError:
                    return None

            def _checkpoint_path(self, args, step: int) -> str:
                return os.path.join(args.output_dir, f"checkpoint-{int(step)}")

            def _refresh_checkpoint_metrics(self, args, state) -> None:
                # checkpoint_metrics: dict[path, metric]，从 Trainer log_history 中恢复每个 checkpoint 对应指标。
                for record in getattr(state, "log_history", []) or []:
                    metric = self._metric_value(record)
                    step = record.get("step")
                    if metric is None or step is None:
                        continue
                    self.checkpoint_metrics[self._checkpoint_path(args, int(step))] = metric

            def _metric_for_sort(self, path: str):
                metric = self.checkpoint_metrics.get(path)
                missing_value = float("-inf") if self.greater_is_better else float("inf")
                if metric is None:
                    return missing_value
                return float(metric)

            def _prune_worst_checkpoints(self, args, state) -> None:
                if not self.accelerator.is_main_process:
                    return
                self._refresh_checkpoint_metrics(args, state)
                if not os.path.isdir(args.output_dir):
                    return
                checkpoints = []
                for name in os.listdir(args.output_dir):
                    path = os.path.join(args.output_dir, name)
                    if os.path.isdir(path) and self._checkpoint_step(path) is not None:
                        checkpoints.append(path)
                if len(checkpoints) <= self.save_total_limit:
                    return

                protected = {getattr(state, "best_model_checkpoint", None)}
                protected = {os.path.abspath(path) for path in protected if path}

                def worst_key(path: str):
                    metric = self._metric_for_sort(path)
                    # Sort worst first; unknown metrics are treated as worst.
                    metric_key = metric if self.greater_is_better else -metric
                    return (metric_key, self._checkpoint_step(path) or -1)

                candidates = [
                    path for path in checkpoints
                    if os.path.abspath(path) not in protected
                ]
                candidates.sort(key=worst_key)
                while len(checkpoints) > self.save_total_limit and candidates:
                    victim = candidates.pop(0)
                    metric = self.checkpoint_metrics.get(victim)
                    shutil.rmtree(victim, ignore_errors=True)
                    checkpoints.remove(victim)
                    self.checkpoint_metrics.pop(victim, None)
                    self._log(
                        f"[MiniOneRec RL] Pruned worst checkpoint: {victim} "
                        f"({self.metric_name}={metric})"
                    )

            def on_evaluate(self, args, state, control, metrics=None, **kwargs):
                metric = self._metric_value(metrics)
                self.current_eval_metric = metric
                if metric is None:
                    control.should_save = False
                    raise ValueError(
                        f"MiniOneRec RL best-only checkpointing requires metric "
                        f"{self.metric_name!r}, but eval metrics only contain: "
                        f"{sorted((metrics or {}).keys())}"
                    )

                if self.best_metric is None and getattr(state, "best_metric", None) is not None:
                    self.best_metric = float(state.best_metric)

                if self._is_better(metric, self.best_metric):
                    self.best_metric = metric
                    checkpoint_path = self._checkpoint_path(args, state.global_step)
                    state.best_metric = metric
                    state.best_model_checkpoint = checkpoint_path
                    control.should_save = True
                    self.checkpoint_metrics[checkpoint_path] = metric
                    self._log(
                        f"[MiniOneRec RL] New best checkpoint candidate at step {state.global_step}: "
                        f"{self.metric_name}={metric:.8f}"
                    )
                else:
                    control.should_save = False
                    self._log(
                        f"[MiniOneRec RL] Skip checkpoint at step {state.global_step}: "
                        f"{self.metric_name}={metric:.8f}, best={self.best_metric:.8f}"
                    )
                return control

            def on_save(self, args, state, control, **kwargs):
                checkpoint_path = self._checkpoint_path(args, state.global_step)
                if self.current_eval_metric is not None:
                    self.checkpoint_metrics[checkpoint_path] = float(self.current_eval_metric)
                self._prune_worst_checkpoints(args, state)
                return control

        rl_eval_strategy = str(self.config.get("rl_eval_strategy", "epoch")).strip().lower()
        # 超参数说明：rl_eval_strategy/rl_save_strategy 控制 TRL 评估和保存频率，支持 no/steps/epoch。
        if rl_eval_strategy == "step":
            rl_eval_strategy = "steps"
        if rl_eval_strategy not in {"no", "steps", "epoch"}:
            raise ValueError(
                "MiniOneRec rl_eval_strategy must be one of: no, steps, epoch. "
                f"Got rl_eval_strategy={self.config.get('rl_eval_strategy')}."
            )
        rl_eval_steps = max(1, int(self.config.get("rl_eval_steps", self.config.get("rl_log_steps", 1))))
        rl_save_strategy = str(self.config.get("rl_save_strategy", rl_eval_strategy)).strip().lower()
        if rl_save_strategy == "step":
            rl_save_strategy = "steps"
        if rl_save_strategy not in {"no", "steps", "epoch"}:
            raise ValueError(
                "MiniOneRec rl_save_strategy must be one of: no, steps, epoch. "
                f"Got rl_save_strategy={self.config.get('rl_save_strategy')}."
            )
        rl_save_steps = max(1, int(self.config.get("rl_save_steps", rl_eval_steps)))
        rl_save_only_best = bool(self.config.get("rl_save_only_best", False))
        rl_save_total_limit = int(self.config.get("rl_save_total_limit", 20))
        rl_metric_for_best_model = str(self.config.get("rl_metric_for_best_model", "eval_loss"))
        rl_greater_is_better = bool(self.config.get("rl_greater_is_better", False))
        # 超参数说明：rl_save_only_best=True 时只保存基于 rl_metric_for_best_model 的最优 checkpoint，
        # rl_save_total_limit 控制最多保留的 checkpoint 数。
        if rl_save_only_best:
            if rl_eval_strategy == "no":
                raise ValueError("MiniOneRec rl_save_only_best=True requires rl_eval_strategy != 'no'.")
            if rl_save_strategy != rl_eval_strategy:
                raise ValueError(
                    "MiniOneRec rl_save_only_best=True requires rl_save_strategy to match rl_eval_strategy."
                )
            if rl_eval_strategy == "steps" and rl_save_steps != rl_eval_steps:
                raise ValueError(
                    "MiniOneRec rl_save_only_best=True requires rl_save_steps == rl_eval_steps "
                    "so every save decision is based on a fresh full eval metric."
                )

        args = GRPOConfig(
            # GRPOConfig 中 per_device_*_batch_size 必须能被 rl_num_generations 整除；
            # beta 是 KL 惩罚权重，temperature 控制 RL 生成探索强度。
            # 注意这里的 rl_train_batch_size/rl_eval_batch_size 是 per-device batch，
            # ReReTrainer 的 sampler 会把每个 prompt 重复 G=rl_num_generations 次，所以实际唯一 prompt 数更少。
            output_dir=self.rl_output_dir,
            save_total_limit=None if rl_save_only_best else rl_save_total_limit,
            eval_strategy=rl_eval_strategy,
            eval_steps=rl_eval_steps,
            max_completion_length=int(self.config.get("eval_max_new_tokens", 128)),
            num_generations=num_generations,
            temperature=float(self.config.get("rl_temperature", 1.0)),
            sync_ref_model=bool(self.config.get("rl_sync_ref_model", False)),
            per_device_eval_batch_size=int(self.config.get("rl_eval_batch_size", 8)),
            per_device_train_batch_size=int(self.config.get("rl_train_batch_size", 8)),
            gradient_accumulation_steps=int(self.config.get("rl_gradient_accumulation_steps", 1)),
            dataloader_drop_last=bool(self.config.get("rl_dataloader_drop_last", True)),
            logging_strategy="steps",
            logging_steps=int(self.config.get("rl_log_steps", 1)),
            logging_first_step=True,
            learning_rate=float(self.config.get("rl_learning_rate", 1e-6)),
            beta=float(self.config.get("rl_beta", 0.04)),
            warmup_ratio=float(self.config.get("rl_warmup_ratio", 0.03)),
            max_grad_norm=float(self.config.get("rl_max_grad_norm", 0.3)),
            num_train_epochs=int(self.config.get("rl_num_train_epochs", 1)),
            bf16=bool(torch.cuda.is_available()),
            optim=str(self.config.get("rl_optim", "paged_adamw_32bit")),
            gradient_checkpointing=bool(self.config.get("rl_gradient_checkpointing", False)),
            lr_scheduler_type="cosine",
            save_strategy=rl_save_strategy,
            save_steps=rl_save_steps,
            load_best_model_at_end=bool(self.config.get("rl_load_best_model_at_end", False)),
            metric_for_best_model=rl_metric_for_best_model,
            greater_is_better=rl_greater_is_better,
            use_vllm=False,
            remove_unused_columns=False,
            report_to="none",
        )
        callbacks = [MiniOneRecRLLogCallback(self.logger, self.config["accelerator"])]
        if rl_save_only_best:
            callbacks.append(
                MiniOneRecRLBestCheckpointCallback(
                    self.logger,
                    self.config["accelerator"],
                    rl_metric_for_best_model,
                    rl_greater_is_better,
                    rl_save_total_limit,
                )
            )
        trainer = ReReTrainer(
            model=sft_checkpoint_dir,
            base_model=sft_checkpoint_dir,
            dapo=bool(self.config.get("rl_dapo", False)),
            gspo=bool(self.config.get("rl_gspo", False)),
            add_gt=bool(self.config.get("rl_add_gt", False)),
            dynamic_sampling=bool(self.config.get("rl_dynamic_sampling", False)),
            beam_search=bool(self.config.get("rl_beam_search", True)),
            use_constrained_decoding=bool(self.config.get("use_constrained_decoding", True)),
            generation_use_cache=bool(self.config.get("generation_use_cache", True)),
            eval_rec_metrics=bool(self.config.get("rl_eval_rec_metrics", False)),
            eval_beam=int(self.config.get("rl_eval_beam", 20)),
            eval_topk=[int(k) for k in self.config.get("topk", [5, 10])],
            info_file=self.bundle.info_path,
            prompt2history=prompt2history,
            history2target=history2target,
            reward_funcs=reward_funcs,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            args=args,
            callbacks=callbacks,
        )
        self._log_model_architecture(trainer.model, stage="RL Init")
        attach_epoch_monitor(trainer, self.config, "RL", self._log)
        rl_start_time = time.time()
        trainer.train()
        trainer.save_model(self.rl_output_dir)
        trainer.accelerator.wait_for_everyone()
        if trainer.accelerator.is_main_process:
            trainer.processing_class.save_pretrained(self.rl_output_dir)
        trainer.accelerator.wait_for_everyone()
        self._log(f"[MiniOneRec] RL final checkpoint: {self.rl_output_dir}")
        self._log(
            f"[MiniOneRec RL] Finished at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}; "
            f"total time: {time.time() - rl_start_time:.2f}s"
        )
        return self.rl_output_dir

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger.info(message)


def math_log2(x: float) -> float:
    import math
    return math.log2(x)
