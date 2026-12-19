from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from logging import getLogger

import numpy as np

from allrec.efficiency import get_monitor, suspend_training
from allrec.models.OneRecThink.data import (
    OneRecThinkAlignmentDataset,
    OneRecThinkChatSFTDataset,
    lm_collate,
)
from allrec.models.OneRecThink.eval import (
    build_eval_dataloader,
    evaluate_checkpoint,
    evaluate_direct,
)
from allrec.models.OneRecThink.reconstruct import reconstruct_reasoning_activation_data
from allrec.utils import Colors, get_file_name, log


MODEL_REGISTRY = {
    "qwen3": {
        "0.6b": "Qwen/Qwen3-0.6B",
        "1.7b": "Qwen/Qwen3-1.7B",
    }
}


def resolve_base_model(config: dict) -> str:
    # 方法说明：base_model 显式配置优先；否则由 llm_family/llm_size 查默认 HF 模型名。
    explicit = str(config.get("base_model") or "").strip()
    if explicit:
        return explicit
    family = str(config.get("llm_family", "qwen3")).lower()
    size = str(config.get("llm_size", "0.6b")).lower()
    try:
        return MODEL_REGISTRY[family][size]
    except KeyError as exc:
        supported = ", ".join(sorted(MODEL_REGISTRY.get(family, {})))
        raise ValueError(
            f"Unsupported OneRecThink LLM choice: family={family}, size={size}. "
            f"Supported sizes: {supported or 'none'}"
        ) from exc


def special_tokens(codebook_size: int = 256) -> list[str]:
    # 方法说明：生成 OneRecThink 专用 SID token 列表，包含 begin/end 和 4 个 codebook 的所有 code token。
    # 这些 token 会作为 additional_special_tokens 加进 HF tokenizer；
    # 加入后 tokenizer 会把 "<s_a_12>" 当成一个整体 token，而不是拆成 "<"、"s"、"_"、数字等碎片。
    # 这点对推荐很关键：如果 SID 被拆碎，模型生成一条 item id 的长度和约束解码 trie 都会变得不稳定。
    tokens = ["<|sid_begin|>", "<|sid_end|>"]
    for prefix in ("s_a", "s_b", "s_c", "s_d"):
        for idx in range(int(codebook_size)):
            tokens.append(f"<{prefix}_{idx}>")
    return tokens


def add_special_tokens_keep_existing(tokenizer, token_list: list[str]) -> int:
    # 方法说明：向 HF tokenizer 追加 SID special tokens，同时保留已有 additional_special_tokens。
    import inspect

    special_tokens_dict = {"additional_special_tokens": token_list}
    parameters = inspect.signature(tokenizer.add_special_tokens).parameters
    if "replace_additional_special_tokens" in parameters:
        return tokenizer.add_special_tokens(
            special_tokens_dict,
            replace_additional_special_tokens=False,
        )
    if "replace_extra_special_tokens" in parameters:
        return tokenizer.add_special_tokens(
            special_tokens_dict,
            replace_extra_special_tokens=False,
        )

    existing = list(getattr(tokenizer, "additional_special_tokens", None) or [])
    merged = existing + [token for token in token_list if token not in set(existing)]
    return tokenizer.add_special_tokens({"additional_special_tokens": merged})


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


def _round_up(value: int, multiple: int) -> int:
    return ((int(value) + int(multiple) - 1) // int(multiple)) * int(multiple)


def _checkpoint_metric(config: dict, stage_prefix: str) -> str:
    # 超参数说明：*_checkpoint_metric 决定保存 best checkpoint 的指标；loss 越低越好，ndcg@10 越高越好。
    metric = str(
        config.get(
            f"{stage_prefix}_checkpoint_metric",
            config.get("stage_checkpoint_metric", "loss"),
        )
    ).strip().lower()
    if metric not in {"loss", "ndcg@10"}:
        raise ValueError(
            "OneRecThink checkpoint metric must be one of: loss, ndcg@10. "
            f"Got {stage_prefix}_checkpoint_metric={metric!r}."
        )
    if stage_prefix == "alignment" and metric != "loss":
        raise ValueError("OneRecThink alignment_checkpoint_metric only supports loss.")
    if metric == "ndcg@10":
        metrics = {str(name).lower() for name in config.get("metrics", [])}
        topk = {int(k) for k in config.get("topk", [])}
        if "ndcg" not in metrics or 10 not in topk:
            raise ValueError(
                "OneRecThink checkpoint metric ndcg@10 requires metrics to contain "
                "'ndcg' and topk to contain 10."
            )
    return metric


def _metric_improved(metric: str, value: float, best_value: float) -> bool:
    return value < best_value if metric == "loss" else value > best_value


def _stage_config(config: dict, stage_prefix: str, key: str, default=None):
    # 优先读取 rec_eval_steps / ra_eval_steps 等阶段专属配置；
    # 若未配置，则回退到 stage_eval_steps 这类通用配置。
    return config.get(f"{stage_prefix}_{key}", config.get(f"stage_{key}", default))


@dataclass
class StageSelectionState:
    # 单阶段 checkpoint 选择状态；eval_count 是 selection event 次数，不等于 epoch 或 global_step。
    metric: str
    best_metric_value: float
    eval_count: int = 0
    best_eval_index: int = 0
    best_global_step: int = 0
    best_epoch: int = 0
    best_checkpoint: str | None = None
    last_selection_step: int = -1

    @classmethod
    def create(cls, metric: str) -> "StageSelectionState":
        initial = float("inf") if metric == "loss" else float("-inf")
        return cls(metric=metric, best_metric_value=initial)


@dataclass
class StageFitResult:
    # 单阶段训练结果：selected_checkpoint 是按配置返回给下一阶段的 checkpoint，final_checkpoint 始终保存最后状态。
    selected_checkpoint: str
    final_checkpoint: str
    best_metric_value: float
    best_global_step: int
    best_epoch: int
    final_global_step: int
    early_stopped: bool


class OneRecThinkHFStageTrainer:
    # 方法说明：负责一个 HF 训练阶段，包括 dataloader、optimizer/scheduler、验证、早停和 checkpoint。
    # 这个类被 alignment/rec/RA 三个阶段复用，但每个阶段通过 stage_prefix 读取不同超参数：
    # - alignment_*: 只训练 SID token embedding，用 loss 选 checkpoint。
    # - rec_*: 训练 history->target SID，可用 loss 或 ndcg@10 选 checkpoint。
    # - ra_*: 训练 thinking+SID，并在外层 run_ra 中跨 epoch 维护同一个 best selection state。
    # global_step 统一表示 optimizer step，而不是 micro-batch step；日志、warmup、eval_steps 都按它计数。
    def __init__(
        self,
        config: dict,
        model,
        tokenizer,
        logger,
        stage_name: str,
        output_dir: str,
        stage_prefix: str,
        bundle=None,
        eval_data_kind: str | None = None,
        num_epochs_override: int | None = None,
        selection_state: StageSelectionState | None = None,
        global_step_offset: int = 0,
        epoch_number_offset: int = 0,
        swanlab_step_offset: int = 0,
        is_stage_final_fit: bool = True,
    ):
        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        self.logger = logger
        self.stage_name = stage_name
        self.output_dir = output_dir
        self.stage_prefix = stage_prefix
        # stage_prefix 用于读取 alignment_*/rec_*/ra_* 超参数，避免三个阶段共享同一组训练配置。
        self.bundle = bundle
        self.eval_data_kind = eval_data_kind
        self.num_epochs_override = num_epochs_override
        self.global_step_offset = int(global_step_offset)
        self.epoch_number_offset = int(epoch_number_offset)
        self.swanlab_step_offset = int(swanlab_step_offset)
        # offset 用于 RA 外层多轮训练：第 2 轮 epoch/global_step 不能从 0 重新记，
        # 否则日志、swanlab step、early stopping 记录和 checkpoint metadata 会对不上。
        self.is_stage_final_fit = bool(is_stage_final_fit)
        self.accelerator = config["accelerator"]
        self.checkpoint_metric = _checkpoint_metric(config, stage_prefix)
        self.eval_generation_metrics = bool(
            _stage_config(
                config,
                stage_prefix,
                "eval_generation_metrics",
                stage_prefix in {"rec", "ra"},
            )
        )
        if self.checkpoint_metric != "loss":
            # 若 checkpoint 依赖 ndcg@10，则必须启用生成式验证；否则无法得到该指标。
            self.eval_generation_metrics = True
        self.selection_state = selection_state or StageSelectionState.create(self.checkpoint_metric)
        if self.selection_state.metric != self.checkpoint_metric:
            raise ValueError(
                f"OneRecThink {stage_name} selection state metric "
                f"{self.selection_state.metric!r} does not match {self.checkpoint_metric!r}."
            )
        self.best_checkpoint = os.path.join(output_dir, "best_checkpoint")
        self.final_checkpoint = os.path.join(output_dir, "final_checkpoint")
        os.makedirs(output_dir, exist_ok=True)

    def _using_deepspeed(self) -> bool:
        distributed_type = getattr(getattr(self.accelerator, "state", None), "distributed_type", None)
        value = getattr(distributed_type, "value", distributed_type)
        return str(value).lower() == "deepspeed"

    def _configure_deepspeed_stage(
        self,
        *,
        micro_batch: int,
        effective_batch: int,
        grad_accum: int,
        lr: float,
        weight_decay: float,
        adam_beta1: float,
        adam_beta2: float,
        adam_epsilon: float,
        warmup_steps: int,
    ) -> None:
        # 方法说明：Accelerate 的 DeepSpeedPlugin 初始化时使用 auto 占位，本函数在每个 stage 开始前写入实际数值。
        plugin = getattr(getattr(self.accelerator, "state", None), "deepspeed_plugin", None)
        if plugin is None:
            raise RuntimeError("OneRecThink use_deepspeed=True but Accelerator has no DeepSpeed plugin.")

        ds_config = plugin.deepspeed_config
        ds_config["gradient_accumulation_steps"] = int(grad_accum)
        ds_config["train_micro_batch_size_per_gpu"] = int(micro_batch)
        ds_config["train_batch_size"] = int(effective_batch)

        max_grad_norm = self.config.get("max_grad_norm")
        if max_grad_norm is None:
            ds_config.pop("gradient_clipping", None)
        else:
            ds_config["gradient_clipping"] = float(max_grad_norm)

        optimizer_config = ds_config.setdefault("optimizer", {"type": "AdamW", "params": {}})
        optimizer_config["type"] = "AdamW"
        optimizer_params = optimizer_config.setdefault("params", {})
        optimizer_params["lr"] = float(lr)
        optimizer_params["betas"] = [float(adam_beta1), float(adam_beta2)]
        optimizer_params["eps"] = float(adam_epsilon)
        optimizer_params["weight_decay"] = float(weight_decay)

        scheduler_config = ds_config.setdefault("scheduler", {"type": "WarmupLR", "params": {}})
        scheduler_config["type"] = "WarmupLR"
        scheduler_params = scheduler_config.setdefault("params", {})
        scheduler_params["warmup_min_lr"] = 0
        scheduler_params["warmup_max_lr"] = float(lr)
        scheduler_params["warmup_num_steps"] = int(warmup_steps)

        self.accelerator.gradient_accumulation_steps = int(grad_accum)

    @staticmethod
    def _current_lr(optimizer, scheduler) -> float:
        try:
            values = scheduler.get_last_lr()
            if values:
                return float(values[0])
        except Exception:
            pass
        try:
            return float(optimizer.param_groups[0]["lr"])
        except Exception:
            return float("nan")

    def fit(self, train_dataset, val_dataset) -> StageFitResult:
        # 方法说明：执行单阶段 CausalLM 训练；train_dataset/val_dataset 返回 dict[list[int]]，collate 后为张量 batch。
        # 训练 batch 结构：
        # - batch["input_ids"]: LongTensor[micro_batch, seq_len]
        # - batch["attention_mask"]: LongTensor[micro_batch, seq_len]
        # - batch["labels"]: LongTensor[micro_batch, seq_len]，prompt/忽略区域为 -100。
        # 对 DeepSpeed，accelerator.accumulate 接管梯度累积；普通 AdamW 路径手动 loss/grad_accum 后再 step。
        try:
            import torch
            from torch.optim import AdamW
            from torch.utils.data import DataLoader
            from tqdm import tqdm
            from transformers.optimization import get_scheduler
        except ImportError as exc:
            raise ImportError("OneRecThink trainer requires torch, tqdm and transformers.") from exc

        if len(train_dataset) == 0:
            raise ValueError(f"OneRecThink {self.stage_name} train dataset is empty.")
        if len(val_dataset) == 0:
            raise ValueError(f"OneRecThink {self.stage_name} validation dataset is empty.")

        micro_batch = int(self.config.get(f"{self.stage_prefix}_micro_batch_size", 1))
        target_batch = int(self.config.get(f"{self.stage_prefix}_train_batch_size", micro_batch))
        per_step_batch = max(1, micro_batch * int(getattr(self.accelerator, "num_processes", 1)))
        grad_accum = max(1, int(np.ceil(target_batch / per_step_batch)))
        effective_batch = per_step_batch * grad_accum
        # 超参数说明：*_micro_batch_size 是单 GPU dataloader batch；
        # *_train_batch_size 是期望全局 batch，实际 effective_batch = micro_batch*world_size*grad_accum。
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=micro_batch,
            shuffle=True,
            collate_fn=lambda features: lm_collate(features, pad_token_id=self.tokenizer.pad_token_id),
            num_workers=int(self.config.get("data_loader_num_workers", 0)),
            pin_memory=bool(self.config.get("pin_memory", True)),
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=micro_batch,
            shuffle=False,
            collate_fn=lambda features: lm_collate(features, pad_token_id=self.tokenizer.pad_token_id),
            num_workers=int(self.config.get("data_loader_num_workers", 0)),
            pin_memory=bool(self.config.get("pin_memory", True)),
        )
        metric_dataloader = None
        if self.eval_generation_metrics:
            # metric_dataloader 用于生成式 val 指标，batch 元素是 eval record dict，不走 lm_collate。
            # LM loss 只能衡量 next-token 拟合程度，不一定等价于推荐排序质量；
            # 因此 rec/RA 阶段可额外跑 generate -> item_id -> Evaluator，直接得到 ndcg/recall。
            if self.bundle is None or self.eval_data_kind not in {"rec", "ra"}:
                raise ValueError(
                    f"OneRecThink {self.stage_name} requires bundle and eval_data_kind "
                    "for generation metrics."
                )
            metric_dataloader = build_eval_dataloader(
                self.config,
                self.bundle,
                self.tokenizer,
                split="val",
                mode="direct",
                data_kind=self.eval_data_kind,
            )
        n_epochs = int(self.num_epochs_override or self.config.get(f"{self.stage_prefix}_epochs", 1))
        steps_per_epoch = max(1, int(np.ceil(len(train_dataset) / effective_batch)))
        total_steps = max(1, steps_per_epoch * n_epochs)
        warmup_rate = float(self.config.get(f"{self.stage_prefix}_warmup_rate", 0.0))
        warmup_steps = int(total_steps * warmup_rate)
        # 超参数说明：*_epochs 是阶段训练轮数；*_warmup_rate 是 optimizer step 级 warmup 比例。

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        # trainable_params: list[Parameter]，alignment 阶段通常只包含 SID token adapter 参数；
        # rec/RA 阶段取决于当前 checkpoint 是否已合并 PEFT，通常是完整 CausalLM 参数。
        if not trainable_params:
            raise ValueError(f"OneRecThink {self.stage_name} has no trainable parameters.")
        trainable_param_count = sum(int(p.numel()) for p in trainable_params)
        lr = float(self.config.get(f"{self.stage_prefix}_lr", 1e-5))
        weight_decay = float(self.config.get(f"{self.stage_prefix}_weight_decay", 0.0))
        # 超参数说明：*_lr/*_weight_decay 是该阶段 AdamW 参数；adam_beta*/adam_epsilon 为全局 AdamW 超参数。
        adam_beta1 = float(self.config.get("adam_beta1", 0.9))
        adam_beta2 = float(self.config.get("adam_beta2", 0.999))
        adam_epsilon = float(self.config.get("adam_epsilon", 1e-8))
        use_deepspeed = self._using_deepspeed()
        if use_deepspeed:
            try:
                from accelerate.utils.deepspeed import DummyOptim, DummyScheduler
            except ImportError as exc:
                raise ImportError("OneRecThink DeepSpeed training requires accelerate DeepSpeed utilities.") from exc
            self._configure_deepspeed_stage(
                micro_batch=micro_batch,
                effective_batch=effective_batch,
                grad_accum=grad_accum,
                lr=lr,
                weight_decay=weight_decay,
                adam_beta1=adam_beta1,
                adam_beta2=adam_beta2,
                adam_epsilon=adam_epsilon,
                warmup_steps=warmup_steps,
            )
            optimizer = DummyOptim(
                trainable_params,
                lr=lr,
                weight_decay=weight_decay,
                betas=(adam_beta1, adam_beta2),
                eps=adam_epsilon,
            )
            scheduler = DummyScheduler(
                optimizer,
                total_num_steps=total_steps,
                warmup_num_steps=warmup_steps,
            )
        else:
            optimizer = AdamW(
                trainable_params,
                lr=lr,
                weight_decay=weight_decay,
                betas=(adam_beta1, adam_beta2),
                eps=adam_epsilon,
            )
            scheduler = get_scheduler(
                name=str(self.config.get("lr_scheduler_type", "linear")),
                optimizer=optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
        prepared = [
            self.model,
            optimizer,
            scheduler,
            train_dataloader,
            val_dataloader,
        ]
        # prepared 经 accelerator.prepare 后，model 可能被 DDP/DeepSpeed 包裹，dataloader 也会被切分到各进程。
        if metric_dataloader is not None:
            prepared.append(metric_dataloader)
        prepared = self.accelerator.prepare(*prepared)
        self.model, optimizer, scheduler, train_dataloader, val_dataloader = prepared[:5]
        if metric_dataloader is not None:
            metric_dataloader = prepared[5]
        unwrapped = self.accelerator.unwrap_model(self.model)
        if hasattr(unwrapped, "config"):
            unwrapped.config.use_cache = False
        # 训练时 use_cache=False，否则 gradient checkpointing/反向传播可能与 KV cache 冲突。

        self.log(
            f"[OneRecThink {self.stage_name}] train_records={len(train_dataset)}, "
            f"val_records={len(val_dataset)}, epochs={n_epochs}, micro_batch={micro_batch}, "
            f"world_size={getattr(self.accelerator, 'num_processes', 1)}, grad_accum={grad_accum}, "
            f"effective_global_batch={effective_batch}, optimizer_steps/epoch={steps_per_epoch}, "
            f"total_optimizer_steps={total_steps}, "
            f"warmup_steps={warmup_steps}, trainable_params={trainable_param_count}, "
            f"optimizer_backend={'deepspeed' if use_deepspeed else 'torch'}, "
            f"scheduler={'WarmupLR' if use_deepspeed else str(self.config.get('lr_scheduler_type', 'linear'))}, "
            f"checkpoint_metric={self.checkpoint_metric}, "
            f"eval_generation_metrics={self.eval_generation_metrics}"
        )

        patience = _stage_config(self.config, self.stage_prefix, "patience")
        patience = None if patience is None else int(patience)
        eval_interval = max(1, int(_stage_config(self.config, self.stage_prefix, "eval_interval", 1)))
        eval_steps = int(_stage_config(self.config, self.stage_prefix, "eval_steps", 0) or 0)
        log_steps = max(1, int(_stage_config(self.config, self.stage_prefix, "log_steps", 1)))
        # 超参数说明：*_eval_patience_mode=step 时按 eval_steps 做早停评估；
        # epoch 时按 eval_interval 个 epoch 做早停评估。log_steps 按 optimizer step 计。
        eval_patience_mode = str(
            _stage_config(self.config, self.stage_prefix, "eval_patience_mode", "epoch")
        ).strip().lower()
        if eval_patience_mode not in {"step", "epoch"}:
            raise ValueError(
                "OneRecThink eval_patience_mode must be one of: step, epoch. "
                f"Got {self.stage_prefix}_eval_patience_mode={eval_patience_mode!r}."
            )
        if eval_patience_mode == "step" and eval_steps <= 0:
            raise ValueError(
                f"OneRecThink {self.stage_prefix}_eval_patience_mode='step' "
                f"requires {self.stage_prefix}_eval_steps > 0."
            )
        global_step = self.global_step_offset
        early_stopped = False
        start_time = time.time()
        last_validation_results = None
        last_validation_step = -1
        last_epoch_number = self.epoch_number_offset

        self.log(
            f"[OneRecThink {self.stage_name}] eval_patience_mode={eval_patience_mode}, "
            f"eval_steps={eval_steps}, eval_interval={eval_interval}, patience={patience}, "
            f"log_steps={log_steps}; global_step counts optimizer steps."
        )

        def run_validation(label: str, epoch_number: int, selection_event: bool):
            # 方法说明：执行一次验证；selection_event=True 时才更新 best checkpoint 和 early stopping 状态。
            # last_validation_step 用来避免同一个 global_step 同时触发 monitor 和 selection 时重复跑生成式评估。
            # 生成式评估会调用 model.generate，成本明显高于 loss 验证，因此这里复用同一步的结果。
            nonlocal last_validation_results, last_validation_step
            eval_start = time.time()
            if last_validation_step == global_step and last_validation_results is not None:
                results = last_validation_results
            else:
                results = self.evaluate_validation(val_dataloader, metric_dataloader)
                last_validation_results = results
                last_validation_step = global_step
            eval_time = time.time() - eval_start
            self._log_eval_results(
                results,
                prefix=f"[OneRecThink {self.stage_name}][{label}]",
                swanlab_prefix=(
                    f"OneRecThink/{self.stage_prefix}/"
                    f"{'Val_Selection_Metric' if selection_event else 'Val_Monitor_Metric'}"
                ),
                swanlab_step=self.swanlab_step_offset + global_step,
                eval_time=eval_time,
            )
            if not selection_event:
                self.model.train()
                return False

            state = self.selection_state
            state.eval_count += 1
            state.last_selection_step = global_step
            metric_value = float(results[self.checkpoint_metric])
            if _metric_improved(self.checkpoint_metric, metric_value, state.best_metric_value):
                state.best_metric_value = metric_value
                state.best_eval_index = state.eval_count
                state.best_global_step = global_step
                state.best_epoch = epoch_number
                state.best_checkpoint = self.best_checkpoint
                # best_checkpoint 始终写到 output_dir/best_checkpoint；后续 _select_checkpoint 决定传给下一阶段的是 best 还是 final。
                self._save_checkpoint(
                    self.best_checkpoint,
                    metadata=self._checkpoint_metadata(
                        checkpoint_type="best",
                        epoch=epoch_number,
                        global_step=global_step,
                        results=results,
                    ),
                )
                self.log(
                    f"[OneRecThink {self.stage_name}][{label}] Saved best checkpoint: "
                    f"metric={self.checkpoint_metric}, value={metric_value:.8f}, "
                    f"path={self.best_checkpoint}"
                )

            should_stop = (
                patience is not None
                and patience > 0
                and state.eval_count - state.best_eval_index >= patience
            )
            if should_stop:
                self.log(
                    f"[OneRecThink {self.stage_name}] Early stopping at epoch={epoch_number}, "
                    f"step={global_step}; best_epoch={state.best_epoch}, "
                    f"best_step={state.best_global_step}, "
                    f"best_{self.checkpoint_metric}={state.best_metric_value:.8f}"
                )
            self.model.train()
            return should_stop

        def assert_finite_tensor(value, label: str) -> None:
            # 方法说明：分布式检查 loss/grad_norm 是否全进程有限，避免保存 NaN checkpoint。
            local_finite = torch.isfinite(value.detach()).all().float()
            finite_count = self.accelerator.reduce(local_finite, reduction="sum").item()
            if finite_count < float(getattr(self.accelerator, "num_processes", 1)):
                try:
                    local_value = float(value.detach().float().mean().item())
                except Exception:
                    local_value = float("nan")
                raise FloatingPointError(
                    f"OneRecThink {self.stage_name} got non-finite {label} "
                    f"at epoch={epoch_number}, global_step={global_step}, "
                    f"local_value={local_value}. Stop before saving a bad checkpoint."
                )

        efficiency = get_monitor(self)
        for epoch in range(n_epochs):
            # 最后一轮可能还会执行 final step 验证，下一轮开始前再汇总。
            if efficiency:
                if epoch:
                    efficiency.log_epoch(self.log, last_epoch_number)
                efficiency.stage = self.stage_name
                efficiency.start("train")
            epoch_number = self.epoch_number_offset + epoch + 1
            last_epoch_number = epoch_number
            epoch_start_time = time.time()
            self.model.train()
            optimizer.zero_grad()
            epoch_step_loss_accum = torch.tensor(0.0, device=self.accelerator.device)
            epoch_step_count = 0
            step_loss_accum = torch.tensor(0.0, device=self.accelerator.device)
            step_micro_count = 0
            # step_loss_accum/step_micro_count 在一次 optimizer step 内累计 micro-batch loss；
            # epoch_step_loss_accum/epoch_step_count 在 epoch 内累计 optimizer-step 平均 loss。
            progress = tqdm(
                train_dataloader,
                total=len(train_dataloader),
                desc=(
                    f"{Colors.CYAN}OneRecThink {self.stage_name}{Colors.RESET} "
                    f"{Colors.YELLOW}[Epoch {epoch_number:>3}{Colors.RESET}]"
                ),
                disable=not self.accelerator.is_main_process,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{postfix}]",
            )
            for batch_idx, batch in enumerate(progress):
                # batch 是 dict[str, LongTensor]：
                # input_ids/attention_mask/labels 均为 [micro_batch, seq_len]，已位于 accelerator.device。
                if use_deepspeed:
                    with self.accelerator.accumulate(self.model):
                        outputs = self.model(**batch)
                        loss = outputs.loss
                        assert_finite_tensor(loss, f"train loss at micro_batch={batch_idx + 1}")
                        step_loss_accum += loss.detach()
                        step_micro_count += 1
                        self.accelerator.backward(loss)
                        should_step = self.accelerator.sync_gradients
                else:
                    outputs = self.model(**batch)
                    loss = outputs.loss
                    assert_finite_tensor(loss, f"train loss at micro_batch={batch_idx + 1}")
                    step_loss_accum += loss.detach()
                    step_micro_count += 1
                    self.accelerator.backward(loss / grad_accum)
                    # 普通 AdamW 路径下手动除以 grad_accum，使多个 micro-batch 的梯度平均后等价于更大的 batch。
                    should_step = (batch_idx + 1) % grad_accum == 0 or (batch_idx + 1) == len(train_dataloader)
                if should_step:
                    max_grad_norm = self.config.get("max_grad_norm")
                    if max_grad_norm is not None:
                        # 超参数说明：max_grad_norm 控制梯度裁剪上限；DeepSpeed 时实际裁剪由 ds_config 执行。
                        grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), float(max_grad_norm))
                        if grad_norm is not None:
                            assert_finite_tensor(
                                torch.as_tensor(grad_norm, device=self.accelerator.device),
                                "gradient norm",
                            )
                    if not use_deepspeed:
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()
                    global_step += 1
                    # global_step 只在实际 optimizer.step 发生时递增；梯度累积中的 micro-batch 不单独计步。
                    local_step_loss = step_loss_accum / max(1, step_micro_count)
                    step_loss = self.accelerator.reduce(local_step_loss, reduction="mean").item()
                    epoch_step_loss_accum += local_step_loss.detach()
                    epoch_step_count += 1
                    step_loss_accum.zero_()
                    step_micro_count = 0
                    lr = self._current_lr(optimizer, scheduler)
                    progress.set_postfix(loss=f"{step_loss:.6f}", lr=f"{lr:.8f}")
                    if global_step % log_steps == 0:
                        self.log(
                            f"[OneRecThink {self.stage_name}][Epoch {epoch_number:>3d}]"
                            f"[Step {global_step:>7d}] "
                            f"{_format_metrics_for_log({'loss': step_loss, 'lr': lr})}"
                        )
                        self._swanlab_log(
                            {
                                f"OneRecThink/{self.stage_prefix}/Loss/step_loss": step_loss,
                                f"OneRecThink/{self.stage_prefix}/lr/step": lr,
                            },
                            step=self.swanlab_step_offset + global_step,
                        )

                    if eval_patience_mode == "step" and global_step % eval_steps == 0:
                        with suspend_training(efficiency):
                            if run_validation(
                                label=(
                                    f"Step Eval {self.selection_state.eval_count + 1}"
                                    f"][Step {global_step}"
                                ),
                                epoch_number=epoch_number,
                                selection_event=True,
                            ):
                                early_stopped = True
                                break

            local_epoch_loss = epoch_step_loss_accum / max(1, epoch_step_count)
            train_loss = self.accelerator.reduce(local_epoch_loss, reduction="mean").item()
            if efficiency:
                efficiency.finish()
            train_time = time.time() - epoch_start_time
            train_metrics = {"train_loss": train_loss}
            if not efficiency:
                train_metrics["train_time_sec"] = train_time
            train_metrics["global_step"] = global_step
            self.log(
                f"[OneRecThink {self.stage_name}][Epoch {epoch_number:>3d}] "
                f"{_format_metrics_for_log(train_metrics)}"
            )
            self._swanlab_log(
                {
                    f"OneRecThink/{self.stage_prefix}/Loss/epoch_loss": train_loss,
                    f"OneRecThink/{self.stage_prefix}/lr/epoch": self._current_lr(optimizer, scheduler),
                },
                step=self.swanlab_step_offset + global_step,
            )

            if early_stopped:
                break

            epoch_eval_due = epoch_number % eval_interval == 0
            if (
                self.is_stage_final_fit
                and epoch == n_epochs - 1
                and eval_patience_mode == "epoch"
            ):
                epoch_eval_due = True
            if epoch_eval_due:
                early_stopped = run_validation(
                    label=f"Epoch {epoch_number}",
                    epoch_number=epoch_number,
                    selection_event=eval_patience_mode == "epoch",
                )
                if early_stopped:
                    break

        if (
            eval_patience_mode == "step"
            and self.is_stage_final_fit
            and not early_stopped
            and self.selection_state.last_selection_step != global_step
        ):
            run_validation(
                label=(
                    f"Final Step Eval {self.selection_state.eval_count + 1}"
                    f"][Step {global_step}"
                ),
                epoch_number=last_epoch_number,
                selection_event=True,
            )

        if efficiency and n_epochs:
            efficiency.log_epoch(self.log, last_epoch_number)
        final_results = last_validation_results or {}
        # final checkpoint 无论是否是最优都会保存，方便复现最后训练状态；
        # allrec_trainer_state.json 中记录 final_results，若从未验证则为空 dict。
        self._save_checkpoint(
            self.final_checkpoint,
            metadata=self._checkpoint_metadata(
                checkpoint_type="final",
                epoch=last_epoch_number,
                global_step=global_step,
                results=final_results,
            ),
        )
        best_dir = self.selection_state.best_checkpoint or self.final_checkpoint
        selected_dir = self._select_checkpoint(best_dir, self.final_checkpoint)
        self.log(
            f"[OneRecThink {self.stage_name}] best_eval_index={self.selection_state.best_eval_index}, "
            f"best_epoch={self.selection_state.best_epoch}, "
            f"best_step={self.selection_state.best_global_step}, "
            f"best_{self.checkpoint_metric}={self.selection_state.best_metric_value:.8f}, "
            f"final_checkpoint={self.final_checkpoint}, selected_checkpoint={selected_dir}, "
            f"elapsed={time.time() - start_time:.2f}s"
        )
        return StageFitResult(
            selected_checkpoint=selected_dir,
            final_checkpoint=self.final_checkpoint,
            best_metric_value=self.selection_state.best_metric_value,
            best_global_step=self.selection_state.best_global_step,
            best_epoch=self.selection_state.best_epoch,
            final_global_step=global_step,
            early_stopped=early_stopped,
        )

    def evaluate_loss(self, dataloader) -> float:
        # 方法说明：只计算 LM validation loss，跨进程按 batch 数加权平均。
        import torch

        self.model.eval()
        try:
            total_loss = torch.tensor(0.0, device=self.accelerator.device)
            n_batches = 0
            for batch in dataloader:
                with torch.no_grad():
                    outputs = self.model(**batch)
                total_loss += outputs.loss.detach()
                n_batches += 1
            n_batches_tensor = torch.tensor(float(n_batches), device=self.accelerator.device)
            loss_sum = self.accelerator.reduce(total_loss, reduction="sum")
            batch_count = self.accelerator.reduce(n_batches_tensor, reduction="sum").clamp_min(1.0)
            value = (loss_sum / batch_count).item()
        finally:
            self.model.train()
        if not np.isfinite(float(value)):
            raise FloatingPointError(
                f"OneRecThink {self.stage_name} validation loss is not finite: {value}. "
                "Stop before generation metrics and checkpoint selection."
            )
        return value

    def evaluate_validation(self, val_dataloader, metric_dataloader) -> dict[str, float]:
        # 方法说明：验证结果至少包含 loss；若启用生成式指标，则追加 ndcg/recall/invalid_rate 等。
        results = {"loss": self.evaluate_loss(val_dataloader)}
        if self.eval_generation_metrics:
            metric_results = evaluate_direct(
                self.config,
                self.bundle,
                self.model,
                self.tokenizer,
                split="val",
                accelerator=self.accelerator,
                dataloader=metric_dataloader,
                data_kind=self.eval_data_kind,
                parent=getattr(self, "efficiency", None),
            )
            results.update((str(key), float(value)) for key, value in metric_results.items())
        for key, value in results.items():
            if not np.isfinite(float(value)):
                raise FloatingPointError(
                    f"OneRecThink {self.stage_name} validation result {key} is not finite: {value}. "
                    "Stop before checkpoint selection."
                )
        if self.checkpoint_metric not in results:
            raise ValueError(
                f"OneRecThink validation results do not contain "
                f"{self.checkpoint_metric}: {results}"
            )
        self.model.train()
        return results

    def _log_eval_results(
        self,
        results: dict,
        prefix: str,
        swanlab_prefix: str,
        swanlab_step: int,
        eval_time: float,
    ) -> None:
        if self.accelerator.is_main_process:
            print(_format_colored_metrics_for_console(results))
        self._swanlab_log(
            {f"{swanlab_prefix}/{key}": value for key, value in results.items()},
            step=swanlab_step,
        )
        self.log(
            f"{prefix} Val Results: {_format_metrics_for_log(results)}"
            + ("" if self.config.get("log_efficiency", False) else f", Val Time: {eval_time:.2f}s")
        )

    def _checkpoint_metadata(
        self,
        checkpoint_type: str,
        epoch: int,
        global_step: int,
        results: dict,
    ) -> dict:
        return {
            "stage": self.stage_prefix,
            "stage_name": self.stage_name,
            "checkpoint_type": checkpoint_type,
            "checkpoint_metric": self.checkpoint_metric,
            "epoch": int(epoch),
            "global_step": int(global_step),
            "validation_results": {str(key): float(value) for key, value in results.items()},
        }

    def _save_checkpoint(self, checkpoint_dir: str, metadata: dict | None = None) -> None:
        # 方法说明：保存 HuggingFace/PEFT checkpoint、tokenizer 和 AllRec 训练元信息。
        self.accelerator.wait_for_everyone()
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        is_peft_model = hasattr(unwrapped_model, "peft_config")
        state_dict = self.accelerator.get_state_dict(self.model)
        if self.accelerator.is_main_process:
            os.makedirs(checkpoint_dir, exist_ok=True)
            if is_peft_model:
                try:
                    unwrapped_model.save_pretrained(
                        checkpoint_dir,
                        state_dict=state_dict,
                        save_embedding_layers=True,
                    )
                except TypeError:
                    try:
                        unwrapped_model.save_pretrained(checkpoint_dir, state_dict=state_dict)
                    except TypeError:
                        unwrapped_model.save_pretrained(checkpoint_dir)
            else:
                unwrapped_model.save_pretrained(checkpoint_dir, state_dict=state_dict)
            self.tokenizer.save_pretrained(checkpoint_dir)
            if metadata is not None:
                with open(
                    os.path.join(checkpoint_dir, "allrec_trainer_state.json"),
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(metadata, f, indent=2, ensure_ascii=False)
        self.accelerator.wait_for_everyone()

    def _select_checkpoint(self, best_dir: str, final_dir: str) -> str:
        # 超参数说明：*_checkpoint_selection=best 返回验证最优；final/latest/latest_epoch 返回阶段最后 checkpoint。
        selection = str(
            self.config.get(
                f"{self.stage_prefix}_checkpoint_selection",
                self.config.get("stage_checkpoint_selection", "final"),
            )
        ).lower()
        if selection == "best":
            return best_dir
        if selection in {"final", "latest", "latest_epoch"}:
            return final_dir
        raise ValueError("OneRecThink checkpoint selection must be one of: final, latest, latest_epoch, best")

    def _swanlab_log(self, values: dict, step: int) -> None:
        if not self.config.get("use_swanlab") or not self.accelerator.is_main_process:
            return
        from swanlab import log as swanlab_log

        swanlab_log(values, step=step)

    def log(self, message, level: str = "info"):
        return log(message, self.accelerator, self.logger, level=level)


class OneRecThinkStageRunner:
    # 方法说明：串联 OneRecThink 三个阶段，并负责模型/tokenizer 加载、SID token 扩表和 PEFT merge。
    # 阶段输入输出关系：
    # 1. run_alignment(base_model) -> merged alignment checkpoint。
    # 2. run_rec(alignment checkpoint) -> rec selected checkpoint。
    # 3. run_ra(rec checkpoint) -> RA final/best checkpoint。
    # 每个 checkpoint 都是 HuggingFace save_pretrained 目录，包含扩展后的 tokenizer，下一阶段可直接加载。
    def __init__(self, config: dict, bundle, logger=None):
        self.config = config
        self.bundle = bundle
        self.logger = logger or getLogger()
        self.base_model = resolve_base_model(config)
        checkpoint_root = os.path.expanduser(
            os.path.join(
                str(config.get("ckpt_dir", "ckpt")),
                str(config["model"]),
            )
        )
        self.checkpoint_root = os.path.abspath(
            os.path.join(checkpoint_root, self._checkpoint_name())
        )
        self.sft_dir = os.path.join(self.checkpoint_root, "sft")
        self.alignment_dir = os.path.join(self.sft_dir, "alignment")
        self.rec_dir = os.path.join(self.sft_dir, "rec")
        self.ra_dir = os.path.join(self.checkpoint_root, "ra")
        self._experiment_step_offset = 0
        self._log(
            f"[OneRecThink] Checkpoint root: {self.checkpoint_root}; "
            f"sft_dir={self.sft_dir}; ra_dir={self.ra_dir}"
        )

    def _checkpoint_name(self) -> str:
        checkpoint_name = get_file_name(self.config)
        if len(checkpoint_name) > 255:
            checkpoint_name = checkpoint_name[:245] + checkpoint_name[-10:]
        return checkpoint_name

    def run_alignment(self) -> str:
        # 方法说明：Itemic Alignment 只训练新增 SID token embedding，之后 merge 成普通 HF checkpoint。
        accelerator = self.config.get("accelerator")
        model, tokenizer, token_ids, _original_vocab = self._load_model_and_tokenizer(self.base_model)
        expanded_base_dir = os.path.join(self.alignment_dir, "expanded_base")
        self._save_expanded_base(model, tokenizer, expanded_base_dir)
        model = self._apply_trainable_tokens_adapter(model, token_ids)
        self._maybe_enable_gradient_checkpointing(model)
        train_dataset = OneRecThinkAlignmentDataset(
            self.bundle.alignment_train_jsonl,
            tokenizer,
            max_len=int(self.config.get("cutoff_len", 4096)),
        )
        val_dataset = OneRecThinkAlignmentDataset(
            self.bundle.alignment_val_jsonl,
            tokenizer,
            max_len=int(self.config.get("cutoff_len", 4096)),
        )
        trainer = OneRecThinkHFStageTrainer(
            self.config,
            model,
            tokenizer,
            self.logger,
            stage_name="Alignment",
            output_dir=self.alignment_dir,
            stage_prefix="alignment",
            swanlab_step_offset=self._experiment_step_offset,
        )
        fit_result = trainer.fit(train_dataset, val_dataset)
        self._experiment_step_offset += fit_result.final_global_step
        del trainer
        self._free_memory(model, accelerator)
        merged_dir = os.path.join(self.alignment_dir, "merged_checkpoint")
        return self._merge_peft_checkpoint(
            expanded_base_dir,
            fit_result.selected_checkpoint,
            merged_dir,
        )

    def run_rec(self, initial_model: str) -> str:
        # 方法说明：Semantic ID Recommendation SFT，从 alignment checkpoint 学习 history -> target SID。
        # 输入 initial_model 已经包含扩展词表和 alignment 后的 SID embedding；
        # 本阶段再用 chat SFT 让 LLM 学会把用户历史中的 SID 序列自回归生成成目标 SID。
        model, tokenizer, _token_ids, _original_vocab = self._load_model_and_tokenizer(initial_model)
        self._maybe_enable_gradient_checkpointing(model)
        train_dataset = OneRecThinkChatSFTDataset(
            self.bundle.rec_train_jsonl,
            tokenizer,
            stage="rec",
            max_len=int(self.config.get("cutoff_len", 4096)),
            loss_mask_start=str(self.config.get("loss_mask_start", "user")),
        )
        val_dataset = OneRecThinkChatSFTDataset(
            self.bundle.rec_val_jsonl,
            tokenizer,
            stage="rec",
            max_len=int(self.config.get("cutoff_len", 4096)),
            loss_mask_start=str(self.config.get("loss_mask_start", "user")),
        )
        trainer = OneRecThinkHFStageTrainer(
            self.config,
            model,
            tokenizer,
            self.logger,
            stage_name="Semantic ID Recommendation",
            output_dir=self.rec_dir,
            stage_prefix="rec",
            bundle=self.bundle,
            eval_data_kind="rec",
            swanlab_step_offset=self._experiment_step_offset,
        )
        fit_result = trainer.fit(train_dataset, val_dataset)
        self._experiment_step_offset += fit_result.final_global_step
        del trainer
        self._free_memory(model, self.config.get("accelerator"))
        return fit_result.selected_checkpoint

    def run_ra(self, initial_model: str) -> str:
        # 方法说明：Reasoning Activation 逐 epoch 训练；epoch 间可用 reconstruction 更新下一轮训练样本。
        # RA 外层循环的特殊点：
        # - 每个 epoch 都创建一个独立 epoch_dir，保存该轮 final/best checkpoint。
        # - selection_state 在外层共享，因此 best 可以跨 epoch 比较，而不是每轮重新开始。
        # - reconstruction 只影响下一轮训练 JSONL，不会改原始 cache 中的 ra_train_jsonl。
        accelerator = self.config.get("accelerator")
        n_epochs = int(self.config.get("ra_epochs", 2))
        # 超参数说明：ra_epochs 是 RA 外层循环轮数，每轮内部固定训练 1 epoch，便于中间重构 training JSONL。
        current_model = initial_model
        current_train_jsonl = self.bundle.ra_train_jsonl
        final_checkpoint = initial_model
        checkpoint_metric = _checkpoint_metric(self.config, "ra")
        selection_state = StageSelectionState.create(checkpoint_metric)
        global_step_offset = 0
        for epoch_idx in range(1, n_epochs + 1):
            epoch_dir = os.path.join(self.ra_dir, f"epoch_{epoch_idx}")
            # RA 与 rec 的主要区别不是模型结构，而是监督文本：
            # assistant 先输出 <think>自然语言推理</think>，再输出目标 SID；
            # 这样评估时可以先采样多条 reasoning，再让每条 reasoning 分别生成候选 SID。
            self._log(
                f"[OneRecThink Reasoning Activation] Epoch loop {epoch_idx}/{n_epochs}: "
                f"model={current_model}, train_jsonl={current_train_jsonl}"
            )
            model, tokenizer, _token_ids, _original_vocab = self._load_model_and_tokenizer(current_model)
            self._maybe_enable_gradient_checkpointing(model)
            train_dataset = OneRecThinkChatSFTDataset(
                current_train_jsonl,
                tokenizer,
                stage="ra",
                max_len=int(self.config.get("cutoff_len", 4096)),
                loss_mask_start=str(self.config.get("loss_mask_start", "user")),
                ra_cot_template=str(self.config.get("ra_cot_template", "category")),
            )
            val_dataset = OneRecThinkChatSFTDataset(
                self.bundle.ra_val_jsonl,
                tokenizer,
                stage="ra",
                max_len=int(self.config.get("cutoff_len", 4096)),
                loss_mask_start=str(self.config.get("loss_mask_start", "user")),
                ra_cot_template=str(self.config.get("ra_cot_template", "category")),
            )
            trainer = OneRecThinkHFStageTrainer(
                self.config,
                model,
                tokenizer,
                self.logger,
                stage_name=f"Reasoning Activation epoch_{epoch_idx}",
                output_dir=epoch_dir,
                stage_prefix="ra",
                bundle=self.bundle,
                eval_data_kind="ra",
                num_epochs_override=1,
                selection_state=selection_state,
                global_step_offset=global_step_offset,
                epoch_number_offset=epoch_idx - 1,
                swanlab_step_offset=self._experiment_step_offset,
                is_stage_final_fit=epoch_idx == n_epochs,
            )
            fit_result = trainer.fit(
                train_dataset,
                val_dataset,
            )
            del trainer
            self._free_memory(model, accelerator)
            final_checkpoint = fit_result.final_checkpoint
            current_model = fit_result.final_checkpoint
            global_step_offset = fit_result.final_global_step

            if fit_result.early_stopped:
                self._log(
                    f"[OneRecThink Reasoning Activation] Stop outer epoch loop at "
                    f"epoch={epoch_idx}, step={global_step_offset}."
                )
                break

            if bool(self.config.get("ra_enable_reconstruction", True)) and epoch_idx < n_epochs:
                # 超参数说明：ra_enable_reconstruction=True 时，非最后一轮会重构 reasoning_enabled，筛掉不能命中目标 SID 的 thinking。
                reconstructed_jsonl = os.path.join(epoch_dir, "reconstructed_train.jsonl")
                if accelerator is None or accelerator.is_main_process:
                    reconstruct_reasoning_activation_data(
                        self.config,
                        self.bundle,
                        fit_result.final_checkpoint,
                        self.bundle.ra_train_jsonl,
                        reconstructed_jsonl,
                        self.logger,
                    )
                if accelerator is not None:
                    accelerator.wait_for_everyone()
                current_train_jsonl = reconstructed_jsonl
        self._experiment_step_offset += global_step_offset
        selection = str(
            self.config.get(
                "ra_checkpoint_selection",
                self.config.get("stage_checkpoint_selection", "final"),
            )
        ).lower()
        if selection == "best" and selection_state.best_checkpoint is not None:
            self._log(
                f"[OneRecThink Reasoning Activation] Selected global best checkpoint: "
                f"metric={checkpoint_metric}, value={selection_state.best_metric_value:.8f}, "
                f"epoch={selection_state.best_epoch}, step={selection_state.best_global_step}, "
                f"checkpoint={selection_state.best_checkpoint}"
            )
            return selection_state.best_checkpoint
        if selection not in {"final", "latest", "latest_epoch", "best"}:
            raise ValueError(
                "OneRecThink checkpoint selection must be one of: "
                "final, latest, latest_epoch, best"
            )
        return final_checkpoint

    def evaluate_checkpoint(self, checkpoint_dir: str, title: str, mode: str = "direct", data_kind: str = "rec"):
        # 方法说明：对指定 checkpoint 做 test 集评估；mode=direct/cot，data_kind=rec/ra。
        accelerator = self.config.get("accelerator")
        self._log(
            f"[OneRecThink] Evaluating {title}: checkpoint={checkpoint_dir}, "
            f"mode={mode}, data_kind={data_kind}"
        )
        results = evaluate_checkpoint(
            self.config,
            self.bundle,
            checkpoint_dir,
            split="test",
            mode=mode,
            accelerator=accelerator,
            data_kind=data_kind,
        )
        self._print_results(title, results)
        return results

    def _load_model_and_tokenizer(self, model_path: str):
        # 方法说明：加载 HF CausalLM/tokenizer，追加 OneRecThink SID special tokens，并把 embedding 行数对齐到 256 倍数。
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        trust_remote_code = bool(self.config.get("trust_remote_code", True))
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.padding_side = "right"
        original_vocab = len(tokenizer)
        token_list = special_tokens(int(self.config.get("codebook_size", 256)))
        # token_ids 是新增/已有 SID token 在 tokenizer 中的 id 列表，alignment 阶段只训练这些 token 行。
        added = add_special_tokens_keep_existing(tokenizer, token_list)

        dtype = self._resolve_dtype()
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
        )
        target_size = _round_up(len(tokenizer), 256)
        if added > 0 or model.get_input_embeddings().weight.shape[0] != target_size:
            model.resize_token_embeddings(target_size)
            # resize_token_embeddings 会同时扩展输入 embedding 和 LM head；
            # 新增 SID token 的行一开始是随机/默认初始化，alignment 阶段会专门训练这些行。
            # target_size 向 256 对齐是大模型训练里常见的张量维度优化，也避免部分并行后端对 vocab padding 敏感。
            if hasattr(model, "config"):
                model.config.vocab_size = target_size
        if getattr(model.config, "pad_token_id", None) is None:
            model.config.pad_token_id = tokenizer.pad_token_id
        if getattr(model.config, "eos_token_id", None) is None:
            model.config.eos_token_id = tokenizer.eos_token_id
        token_ids = []
        for token in token_list:
            raw_id = tokenizer.convert_tokens_to_ids(token)
            if raw_id is None:
                continue
            token_id = int(raw_id)
            if token_id >= 0 and token_id != tokenizer.unk_token_id:
                token_ids.append(token_id)
        # token_ids: list[int]，长度约为 2 + 4*codebook_size；这些 id 对应新增/已存在的 SID special token。
        self._log(
            f"[OneRecThink] Loaded model={model_path}; tokenizer_len={len(tokenizer)}, "
            f"special_tokens={len(token_ids)}, added={added}, embedding_rows={model.get_input_embeddings().weight.shape[0]}"
        )
        return model, tokenizer, token_ids, original_vocab

    def _save_expanded_base(self, model, tokenizer, output_dir: str) -> None:
        accelerator = self.config.get("accelerator")
        if accelerator is None or accelerator.is_main_process:
            os.makedirs(output_dir, exist_ok=True)
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            self._log(f"[OneRecThink] Saved expanded base model for alignment PEFT merge: {output_dir}")
        if accelerator is not None:
            accelerator.wait_for_everyone()

    def _apply_trainable_tokens_adapter(self, model, token_ids: list[int]):
        # 方法说明：PEFT TrainableTokens 只放开 SID token embedding 行，其余 LLM 参数保持冻结。
        # 这和 LoRA 不同：LoRA 通常在 attention/MLP 权重旁边加低秩矩阵；
        # TrainableTokens 只训练指定 token 的 embedding 行，目标是让新加入的 SID token 获得合理语义位置。
        # 因此 alignment 阶段显存和可训练参数量都很小，但它不能替代后续 rec/RA 的推荐任务微调。
        try:
            from peft import TrainableTokensConfig, get_peft_model
        except ImportError as exc:
            raise ImportError("OneRecThink alignment trainable-tokens adapter requires peft.") from exc

        unique_token_ids = sorted(set(int(token_id) for token_id in token_ids))
        if not unique_token_ids:
            raise ValueError("OneRecThink alignment cannot find trainable SID token ids in the tokenizer.")
        target_modules = str(self.config.get("alignment_trainable_token_target_modules", "embed_tokens"))
        # 超参数说明：alignment_trainable_token_target_modules 指定哪些 embedding 模块应用 TrainableTokens。
        target_modules = [part.strip() for part in target_modules.split(",") if part.strip()]
        if not target_modules:
            raise ValueError("OneRecThink alignment trainable token target modules cannot be empty.")
        adapter_config = TrainableTokensConfig(
            token_indices=unique_token_ids,
            target_modules=target_modules,
            init_weights=True,
        )
        model = get_peft_model(model, adapter_config)
        self._log(
            f"[OneRecThink] Enabled alignment trainable-token adapter: "
            f"target_modules={target_modules}, trainable_sid_tokens={len(unique_token_ids)}"
        )
        return model

    def _merge_peft_checkpoint(self, expanded_base_dir: str, adapter_dir: str, merged_dir: str) -> str:
        # 方法说明：把 alignment 阶段的 TrainableTokens adapter 合并回扩表后的 base model。
        # 合并后的 merged_checkpoint 不再依赖 PEFT adapter 包装，后续 rec/RA 可以像普通 HF CausalLM 一样加载和保存。
        accelerator = self.config.get("accelerator")
        if accelerator is None or accelerator.is_main_process:
            try:
                import torch
                from peft import PeftModel
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise ImportError("OneRecThink alignment PEFT merge requires torch, transformers and peft.") from exc

            trust_remote_code = bool(self.config.get("trust_remote_code", True))
            base_model = AutoModelForCausalLM.from_pretrained(
                expanded_base_dir,
                torch_dtype=self._resolve_dtype(),
                trust_remote_code=trust_remote_code,
            )
            peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
            merged_model = peft_model.merge_and_unload()
            tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=trust_remote_code)
            os.makedirs(merged_dir, exist_ok=True)
            merged_model.save_pretrained(merged_dir)
            tokenizer.save_pretrained(merged_dir)
            self._log(
                f"[OneRecThink] Merged alignment PEFT checkpoint: adapter={adapter_dir}, "
                f"merged_checkpoint={merged_dir}"
            )
            del merged_model
            del peft_model
            del base_model
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        if accelerator is not None:
            accelerator.wait_for_everyone()
        return merged_dir

    def _resolve_dtype(self):
        # 方法说明：统一解析 torch_dtype 配置；CUDA 可用时支持 bf16/fp16，否则使用 float32。
        import torch

        raw = str(self.config.get("torch_dtype", "fp16")).lower()
        if raw == "auto":
            return "auto"
        if raw in {"bf16", "bfloat16"}:
            return torch.bfloat16 if torch.cuda.is_available() else torch.float32
        if raw in {"fp16", "float16"}:
            return torch.float16 if torch.cuda.is_available() else torch.float32
        if raw in {"fp32", "float32"}:
            return torch.float32
        raise ValueError(f"Unsupported OneRecThink torch_dtype: {self.config.get('torch_dtype')}")

    def _maybe_enable_gradient_checkpointing(self, model) -> None:
        # 超参数说明：gradient_checkpointing=True 用计算换显存；训练时必须关闭 use_cache。
        if not bool(self.config.get("gradient_checkpointing", True)):
            return
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "config"):
            model.config.use_cache = False

    @staticmethod
    def _free_memory(model, accelerator=None) -> None:
        try:
            import torch

            del model
            if accelerator is not None:
                try:
                    accelerator.free_memory()
                except Exception:
                    pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _print_results(self, title: str, results):
        accelerator = self.config.get("accelerator")
        if accelerator is not None and not accelerator.is_main_process:
            return
        self._log(f"[{title}] Test Results: {_format_metrics_for_log(results)}")
        print(_format_colored_metrics_for_console(results))

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger.info(message)
