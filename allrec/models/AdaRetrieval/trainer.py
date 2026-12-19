# ==============================
# 1. Python 内置标准库
# ==============================
from bisect import bisect_left
import os
import sys
import json
import time
from datetime import datetime
from collections import defaultdict, OrderedDict
from logging import getLogger
from typing import Union
import time

# ==============================
# 2. 第三方库 (深度学习与工具类)
# ==============================
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_

# HuggingFace 生态
from accelerate import Accelerator
from transformers.optimization import get_scheduler

# 实验管理与进度显示
from tqdm import tqdm
from swanlab import init as swanlab_init
from swanlab import log as swanlab_log

# ==============================
# 3. 项目自定义模块
# ==============================
from allrec.efficiency import get_monitor, measure_evaluation, predict_batch
from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer
from allrec.evaluator import Evaluator
from allrec.models.item_frequency_analysis import (
    TargetItemFrequencyAnalysisMixin,
)
from allrec.models.sequence_length_analysis import (
    SequenceLengthAnalysisMixin,
)
from allrec.models.AdaRetrieval.transition_metric_levels import (
    transition_group_enabled,
    transition_level_enabled,
)
from allrec.utils import (get_file_name, load_best_checkpoint, log, Colors)


class AdaRetrieval_Trainer(
    SequenceLengthAnalysisMixin,
    TargetItemFrequencyAnalysisMixin,
):
    """
    AdaRetrieval 训练器, 负责模型训练, 验证与评估.

    参数:
        config (dict): 训练配置字典, 包含学习率, 训练轮数, 评估频率等超参数.
        model (AbstractModel): 已实例化的推荐模型.
        tokenizer (AbstractTokenizer): 与模型配套的 tokenizer 实例.

    属性:
        dataset (AbstractDataset): 由 tokenizer 挂接的数据集实例, 用于评估阶段访问数据集信息.
        accelerator (Accelerator): 分布式与混合精度训练封装.
        evaluator (Evaluator): 指标评估器, 负责计算 recall, ndcg 等排序指标.
        saved_model_ckpt (str): 当前配置对应的最优模型 checkpoint 保存路径.
    """

    TRANSITION_MODEL_WIDTH = 24
    TRANSITION_GROUP_WIDTH = 36
    TRANSITION_COUNT_WIDTH = 8
    TRANSITION_VALUE_WIDTH = 7
    FREQUENCY_GROUPING_MODES = (
        'training_item_count_3_4_3',
        'validation_sample_quantile',
    )

    def __init__(self, config: dict, model: AbstractModel, tokenizer: AbstractTokenizer):
        self.config = config
        self.model = model
        self.dataset = tokenizer.dataset
        self.accelerator: Accelerator = config['accelerator']
        self.evaluator = Evaluator(config, tokenizer)
        self.logger = getLogger()

        self.saved_model_ckpt = os.path.join(
            self.config['ckpt_dir'],
            self.config['model'],
            get_file_name(self.config, suffix='.pth')
        )
        os.makedirs(os.path.dirname(self.saved_model_ckpt), exist_ok=True)

    def _transition_group_metrics_enabled(self):
        return transition_level_enabled(self.config, 1)

    def _frequency_transition_metrics_enabled(self):
        return bool(
            self.config.get(
                'log_recent_item_frequency_transition_metrics', False
            )
        )

    def _recent_item_frequency_grouping(self):
        mode = self.config.get(
            'recent_item_frequency_grouping',
            'training_item_count_3_4_3',
        )
        if mode not in self.FREQUENCY_GROUPING_MODES:
            allowed = ', '.join(self.FREQUENCY_GROUPING_MODES)
            raise ValueError(
                'recent_item_frequency_grouping must be one of '
                f'({allowed}), got {mode!r}.'
            )
        return mode

    def _get_train_recent_item_counts(self, model):
        """Count recent items from raw train sequences before tokenization."""
        dataset = model.dataset
        if dataset.split_data is None or 'train' not in dataset.split_data:
            raise ValueError(
                "Training split is required to count recent history items."
            )
        counts = torch.zeros(dataset.n_items, dtype=torch.long)
        for item_sequence in dataset.split_data['train']['item_seq']:
            for recent_item in item_sequence[:-1]:
                counts[dataset.item2id[recent_item]] += 1
        return counts

    def _get_recent_item_frequency_thresholds(
        self, model, train_counts=None
    ):
        """Derive frequency cut points using the configured grouping mode."""
        dataset = model.dataset
        if train_counts is None:
            train_counts = self._get_train_recent_item_counts(model)
        if self._recent_item_frequency_grouping() == 'training_item_count_3_4_3':
            return self._get_training_item_count_thresholds(train_counts)

        if dataset.split_data is None or 'val' not in dataset.split_data:
            raise ValueError(
                "Validation split is required to derive recent-item frequency "
                "thresholds."
            )
        validation_counts = []
        for item_sequence in dataset.split_data['val']['item_seq']:
            if len(item_sequence) < 2:
                continue
            recent_item_id = dataset.item2id[item_sequence[-2]]
            validation_counts.append(int(train_counts[recent_item_id].item()))
        if not validation_counts:
            raise ValueError(
                "No validation samples are available to derive recent-item "
                "frequency thresholds."
            )
        validation_counts.sort()
        sample_count = len(validation_counts)
        low_index = max((sample_count + 2) // 3 - 1, 0)
        medium_index = max((2 * sample_count + 2) // 3 - 1, 0)
        low_max = validation_counts[low_index]
        medium_max = validation_counts[medium_index]
        if low_max >= medium_max:
            raise ValueError(
                "Validation recent-item frequencies cannot form three distinct "
                "groups because the 33% and 66% quantiles are both "
                f"{low_max}."
            )
        return low_max, medium_max

    @staticmethod
    def _get_training_item_count_thresholds(train_counts):
        """Choose whole-frequency boundaries closest to a 3:4:3 item split."""
        if train_counts.ndim != 1 or train_counts.numel() <= 1:
            raise ValueError(
                "At least one real item is required for frequency grouping."
            )
        real_item_counts = train_counts[1:].detach().cpu().long()
        frequencies, items_per_frequency = torch.unique(
            real_item_counts,
            sorted=True,
            return_counts=True,
        )
        if frequencies.numel() < 3:
            raise ValueError(
                "training_item_count_3_4_3 requires at least three distinct "
                "training_recent_count values so all three groups are non-empty."
            )

        cumulative = items_per_frequency.cumsum(dim=0).tolist()
        cumulative_x10 = [10 * int(value) for value in cumulative]
        total_items = int(real_item_counts.numel())
        n_frequency_values = len(cumulative)
        best = None
        for low_index in range(n_frequency_values - 2):
            low_items = int(cumulative[low_index])
            first_medium_index = low_index + 1
            medium_stop = n_frequency_values - 1
            first_target = 10 * low_items + 4 * total_items
            second_target = 7 * total_items
            candidate_indices = {
                first_medium_index,
                medium_stop - 1,
            }
            for target in (
                first_target,
                second_target,
                (first_target + second_target) // 2,
                (first_target + second_target + 1) // 2,
            ):
                position = bisect_left(
                    cumulative_x10,
                    target,
                    lo=first_medium_index,
                    hi=medium_stop,
                )
                if position < medium_stop:
                    candidate_indices.add(position)
                if position - 1 >= first_medium_index:
                    candidate_indices.add(position - 1)

            for medium_index in candidate_indices:
                cumulative_medium = int(cumulative[medium_index])
                medium_items = cumulative_medium - low_items
                high_items = total_items - cumulative_medium
                deviations = (
                    abs(10 * low_items - 3 * total_items),
                    abs(10 * medium_items - 4 * total_items),
                    abs(10 * high_items - 3 * total_items),
                )
                score = (
                    sum(deviations),
                    max(deviations),
                    deviations,
                    low_index,
                    medium_index,
                )
                if best is None or score < best[0]:
                    best = (score, low_index, medium_index)

        _, low_index, medium_index = best
        return (
            int(frequencies[low_index].item()),
            int(frequencies[medium_index].item()),
        )

    @staticmethod
    def _get_recent_item_frequency_item_group_counts(train_counts, thresholds):
        low_max, medium_max = thresholds
        real_item_counts = train_counts[1:].detach().cpu().long()
        return (
            int((real_item_counts <= low_max).sum().item()),
            int(
                (
                    (real_item_counts > low_max)
                    & (real_item_counts <= medium_max)
                ).sum().item()
            ),
            int((real_item_counts > medium_max).sum().item()),
        )

    def _get_train_transition_pairs(self, model):
        """Return exact adjacent item pairs observed in the training split."""
        if hasattr(self, '_train_transition_pairs'):
            return self._train_transition_pairs

        dataset = model.dataset
        if dataset.split_data is None or 'train' not in dataset.split_data:
            raise ValueError(
                "Training split is required to build transition groups."
            )

        transition_pairs = set()
        for item_sequence in dataset.split_data['train']['item_seq']:
            item_ids = [dataset.item2id[item] for item in item_sequence]
            transition_pairs.update(zip(item_ids[:-1], item_ids[1:]))

        self._train_transition_pairs = frozenset(transition_pairs)
        return self._train_transition_pairs

    @staticmethod
    def _extract_last_history_items(input_ids, attention_mask):
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError(
                "input_ids and attention_mask must both have shape [B, L]."
            )

        valid = attention_mask.to(dtype=torch.bool)
        if not torch.all(valid.any(dim=1)):
            raise ValueError(
                "Every evaluation sample needs at least one history item."
            )

        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        last_positions = positions.unsqueeze(0).expand_as(input_ids)
        last_positions = last_positions.masked_fill(~valid, -1).max(dim=1).values
        return input_ids.gather(1, last_positions.unsqueeze(1)).squeeze(1)

    @staticmethod
    def _extract_eval_labels(labels, ignored_label, expected_size):
        if labels.dim() == 1:
            eval_labels = labels
        elif labels.dim() == 2 and labels.size(1) == 1:
            eval_labels = labels.squeeze(1)
        elif labels.dim() == 2:
            valid = labels != ignored_label
            has_valid = valid.any(dim=1)
            reverse_valid_idx = valid.long().flip(dims=[1]).argmax(dim=1)
            label_idx = labels.size(1) - 1 - reverse_valid_idx
            eval_labels = labels.gather(1, label_idx.unsqueeze(1)).squeeze(1)
            eval_labels = torch.where(
                has_valid,
                eval_labels,
                torch.full_like(eval_labels, ignored_label),
            )
        else:
            raise ValueError(f"Unexpected eval labels shape: {tuple(labels.shape)}")

        if eval_labels.size(0) != expected_size:
            raise ValueError(
                f"Label count {eval_labels.size(0)} does not match sample "
                f"count {expected_size}."
            )
        return eval_labels

    @staticmethod
    def _mean_metric_values(metric_values, mask):
        means = OrderedDict()
        for key, values in metric_values.items():
            selected = values[mask]
            means[key] = (
                selected.detach().mean().item()
                if selected.numel() > 0
                else None
            )
        return means

    def _build_transition_group_masks(
        self,
        last_history_items,
        labels,
        model,
    ):
        if not transition_level_enabled(self.config, 1):
            return OrderedDict()

        target_items = self._extract_eval_labels(
            labels,
            ignored_label=model.tokenizer.ignored_label,
            expected_size=last_history_items.size(0),
        )
        if torch.any(target_items == model.tokenizer.ignored_label):
            raise ValueError(
                "Transition-group evaluation requires one valid target per sample."
            )

        train_pairs = self._get_train_transition_pairs(model)
        seen_mask = torch.tensor(
            [
                (int(previous), int(target)) in train_pairs
                for previous, target in zip(
                    last_history_items.detach().cpu().tolist(),
                    target_items.detach().cpu().tolist(),
                )
            ],
            dtype=torch.bool,
            device=last_history_items.device,
        )

        return OrderedDict([
            ('Seen transition', seen_mask),
            ('Unseen transition', ~seen_mask),
        ])

    def _summarize_masks(self, metric_values, masks):
        return OrderedDict(
            (
                name,
                {
                    'count': int(mask.sum().item()),
                    'metrics': self._mean_metric_values(metric_values, mask),
                },
            )
            for name, mask in masks.items()
        )

    def _calculate_transition_group_metrics(
        self,
        metric_values,
        last_history_items,
        labels,
        model,
    ):
        masks = self._build_transition_group_masks(
            last_history_items, labels, model
        )
        return self._summarize_masks(metric_values, masks)

    def _calculate_frequency_transition_group_metrics(
        self,
        metric_values,
        last_history_items,
        labels,
        model,
        train_counts=None,
        thresholds=None,
    ):
        if train_counts is None:
            train_counts = self._get_train_recent_item_counts(model)
        if thresholds is None:
            thresholds = self._get_recent_item_frequency_thresholds(
                model, train_counts=train_counts
            )
        low_max, medium_max = thresholds
        recent_counts = train_counts[
            last_history_items.detach().cpu().long()
        ].to(last_history_items.device)
        frequency_masks = OrderedDict([
            (f'Low frequency (0-{low_max})', recent_counts <= low_max),
            (
                f'Medium frequency ({low_max + 1}-{medium_max})',
                (recent_counts > low_max) & (recent_counts <= medium_max),
            ),
            (f'High frequency ({medium_max + 1}+)', recent_counts > medium_max),
        ])
        transition_masks = self._build_transition_group_masks(
            last_history_items, labels, model
        )

        grouped = OrderedDict()
        for frequency_name, frequency_mask in frequency_masks.items():
            grouped[frequency_name] = {
                'count': int(frequency_mask.sum().item()),
                'metrics': self._mean_metric_values(
                    metric_values, frequency_mask
                ),
                'transition_groups': self._summarize_masks(
                    metric_values,
                    OrderedDict(
                        (name, frequency_mask & transition_mask)
                        for name, transition_mask in transition_masks.items()
                    ),
                ),
            }
        return grouped

    def _format_transition_group_metrics(self, group_metrics, split, model_name):
        metric_keys = [
            f'{metric}@{k}'
            for metric in self.config['metrics']
            for k in self.config['topk']
        ]
        lines = []
        for group_name, group_values in group_metrics.items():
            if not transition_group_enabled(self.config, group_name):
                continue
            metrics = group_values['metrics']
            formatted_metrics = ' | '.join(
                f"{key}=" + (
                    f"{metrics[key]:>{self.TRANSITION_VALUE_WIDTH}.5f}"
                    if metrics.get(key) is not None
                    else f"{'N/A':>{self.TRANSITION_VALUE_WIDTH}}"
                )
                for key in metric_keys
                if key in metrics
            )
            lines.append(
                f"[{model_name:<{self.TRANSITION_MODEL_WIDTH}}]"
                f"[{split}] "
                f"{group_name:<{self.TRANSITION_GROUP_WIDTH}} | "
                f"samples={group_values['count']:>{self.TRANSITION_COUNT_WIDTH}d} | "
                f"{formatted_metrics}"
            )
        return lines

    def _format_frequency_transition_group_metrics(
        self, group_metrics, split, model_name
    ):
        lines = []
        for frequency_name, frequency_values in group_metrics.items():
            lines.extend(
                self._format_transition_group_metrics(
                    OrderedDict([(frequency_name, {
                        'count': frequency_values['count'],
                        'metrics': frequency_values['metrics'],
                    })]),
                    split,
                    model_name,
                )
            )
            lines.extend(
                self._format_transition_group_metrics(
                    OrderedDict(
                        (f'  {name}', values)
                        for name, values in frequency_values[
                            'transition_groups'
                        ].items()
                    ),
                    split,
                    model_name,
                )
            )
            lines.append(
                f"[{model_name:<{self.TRANSITION_MODEL_WIDTH}}]"
                f"[{split}] "
                + "-" * 120
            )
        return lines

    def _format_recent_item_frequency_ranges(
        self, low_max, medium_max, split, model_name
    ):
        return (
            f"[{model_name:<{self.TRANSITION_MODEL_WIDTH}}]"
            f"[{split}] Recent-item frequency ranges | "
            f"mode={self._recent_item_frequency_grouping()} | "
            f"low=0-{low_max} | "
            f"medium={low_max + 1}-{medium_max} | "
            f"high={medium_max + 1}+"
        )

    def _format_recent_item_frequency_item_distribution(
        self, train_counts, thresholds, split, model_name
    ):
        group_counts = self._get_recent_item_frequency_item_group_counts(
            train_counts, thresholds
        )
        total_items = sum(group_counts)
        names = ('low', 'medium', 'high')
        values = ' | '.join(
            f"{name}={count}/{total_items} ({count / total_items:.2%})"
            for name, count in zip(names, group_counts)
        )
        return (
            f"[{model_name:<{self.TRANSITION_MODEL_WIDTH}}]"
            f"[{split}] Recent-item frequency item distribution | {values}"
        )

    def _export_item_collaborative_embs_from_best_ckpt(self) -> None:
        """无论是否早停，都使用最佳 checkpoint 导出 item collaborative embeddings。"""
        if not self.config.get('save_item_collaborative_embs'):
            return
        if not self.accelerator.is_main_process:
            return
        if not os.path.isfile(self.saved_model_ckpt):
            self.log(
                f'Skip exporting item collaborative embeddings because best checkpoint is missing: {self.saved_model_ckpt}',
                level='warning'
            )
            return

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_model.load_state_dict(
            torch.load(self.saved_model_ckpt, map_location='cpu', weights_only=True)
        )

        processed_dir = os.path.join(self.dataset.cache_dir, 'processed', 'AdaRetrieval')
        os.makedirs(processed_dir, exist_ok=True)
        item_collaborative_embs_file = os.path.join(
            processed_dir, 'item_collaborative_embs.json'
        )
        with open(item_collaborative_embs_file, 'w') as f:
            json.dump(
                unwrapped_model.item_embs.weight.detach().cpu().numpy().tolist(),
                f,
                indent=4,
                ensure_ascii=False
            )
        self.log(f'Saved item collaborative embeddings to {item_collaborative_embs_file}')

    def fit(self, train_dataloader, val_dataloader):
        """先恢复最佳单轮骨干，再联合微调；仅包装一次模型与数据加载器。"""
        epochs = int(self.config['epochs'])
        pretrain_epochs = self.config.get('ada_pretrain_epochs')
        pretrain_epochs = epochs if pretrain_epochs is None else int(pretrain_epochs)
        if epochs < 1 or pretrain_epochs < 1:
            raise ValueError('Both training stages require at least one epoch.')
        checkpoint = self.config.get('ada_pretrained_checkpoint')
        if checkpoint is not None:
            self.model.load_pretrained_backbone(checkpoint)
        else:
            self.model.set_stage(False)
        self.model, train_dataloader, val_dataloader = self.accelerator.prepare(
            self.model, train_dataloader, val_dataloader
        )
        final_checkpoint = self.saved_model_ckpt
        pretrain_checkpoint = os.path.splitext(final_checkpoint)[0] + '.pretrain.pth'
        if checkpoint is None:
            self.saved_model_ckpt = pretrain_checkpoint
            self.log('AdaRetrieval stage 1: pretrain single-round SASRec with sampled BCE.')
            pretrain_epoch, _ = self._fit_stage(train_dataloader, val_dataloader, pretrain_epochs)
            self.accelerator.wait_for_everyone()
            self.accelerator.unwrap_model(self.model).load_state_dict(
                load_best_checkpoint(pretrain_checkpoint, pretrain_epoch, weights_only=True)
            )
        self.saved_model_ckpt = final_checkpoint
        self.accelerator.unwrap_model(self.model).set_stage(True)
        self.log('AdaRetrieval stage 2: jointly finetune backbone and both adapters.')
        return self._fit_stage(train_dataloader, val_dataloader, epochs)

    def _fit_stage(self, train_dataloader, val_dataloader, epochs):
        """
        训练入口. 执行完整的训练与验证流程.

        参数:
            train_dataloader:
                训练集 DataLoader. 每个 batch 通常包含:
                    {
                        "input_ids": torch.LongTensor, shape=(B, L),
                        "attention_mask": torch.LongTensor, shape=(B, L),
                        "labels": torch.LongTensor, shape=(B, L),
                        "seq_lens": torch.LongTensor, shape=(B,)
                    }

            val_dataloader:
                验证集 DataLoader. 评估阶段通常只使用最后一个监督目标.
        """
        # 以单卡视角估算训练总步数.
        total_n_steps = len(train_dataloader) * epochs
        warmup_steps = int(self.config['warmup_rate'] * total_n_steps)
        n_epochs = np.ceil(total_n_steps / len(train_dataloader)).astype(int)

        self.log(f'Total training steps (per device): {total_n_steps}, warmup_steps: {warmup_steps}')
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config['lr'],
            weight_decay=self.config['weight_decay']
        )
        # 初始化学习率调度器.
        scheduler = get_scheduler(
            name="cosine",
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_n_steps,
        )

        # 这里的总步数已按包装后的本地 DataLoader 计算，手动逐步调度，
        # 避免 AcceleratedScheduler 再乘进程数而提前结束余弦周期。
        optimizer = self.accelerator.prepare(optimizer)
        print(f"n_epochs: {n_epochs}, rank: {self.accelerator.process_index}, num_processes: {self.accelerator.num_processes},len(train_dataloader): {len(train_dataloader)}")
        self.log(f"n_epochs: {n_epochs}, rank: {self.accelerator.process_index}, num_processes: {self.accelerator.num_processes},len(train_dataloader): {len(train_dataloader)}")
        best_epoch = 0
        best_val_score = -1   # 验证集最优指标 (默认 -1,保证任何结果都能刷新)

        # 主训练循环.
        efficiency = get_monitor(self)
        for epoch in range(n_epochs):
            if efficiency:
                efficiency.stage = "Pretrain" if self.saved_model_ckpt.endswith(".pretrain.pth") else "Finetune"
                efficiency.start("train")
            # 进入训练模式.
            train_start_time = time.time()
            self.model.train()
            total_loss = torch.tensor(0.0, device = self.accelerator.device)
            # tqdm 显示当前 epoch 的 batch 进度.
            train_progress_bar = tqdm(
                train_dataloader,
                total=len(train_dataloader),
                desc=f"{Colors.CYAN}Training{Colors.RESET} {Colors.YELLOW}[Epoch {epoch + 1:>3}{Colors.RESET}]",
                disable=not self.accelerator.is_main_process,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{postfix}]"
            )

            # 遍历当前 epoch 的所有 batch.
            for batch_idx, batch in enumerate(train_progress_bar):
                optimizer.zero_grad()            # 梯度清零.
                outputs = self.model(batch)      # 前向传播.
                loss = outputs.loss              # 标量损失.
                self.accelerator.backward(loss)  # 反向传播, 兼容 DDP.

                # 梯度裁剪, 防止梯度爆炸.
                if self.config['max_grad_norm'] is not None:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), self.config['max_grad_norm'])
                    # torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.1)
                optimizer.step()   # 更新参数.
                if not optimizer.step_was_skipped:
                    scheduler.step()   # 更新学习率.
                total_loss += loss.detach()
            # Epoch 结束后先算本地均值, 再跨卡取均值.
            local_avg_loss = total_loss / len(train_dataloader)
            avg_loss = self.accelerator.reduce(local_avg_loss, reduction="mean").item()
            if efficiency:
                efficiency.finish()

            # 使用 SwanLab 记录训练损失与学习率.
            if self.config['use_swanlab'] and self.accelerator.is_main_process:
                swanlab_log(
                    {
                        "Loss/epoch_loss": avg_loss,
                        "lr/epoch": scheduler.get_last_lr()[0]
                    },
                    step=epoch + 1
                )

            msg = f'[Epoch {epoch + 1}] Train Loss: {avg_loss:.8f}'
            train_end_time = time.time()
            train_time = train_end_time - train_start_time
            if not efficiency:
                msg += f' Train Time: {train_time:.2f}s'
            self.log(msg)

            # 每隔 eval_interval 执行一次验证.
            if (epoch + 1) % self.config['eval_interval'] == 0 or epoch + 1 == n_epochs:
                eval_start_time = time.time()
                all_results = self.evaluate(val_dataloader, split='val')
                if efficiency:
                    efficiency.log_epoch(self.log, epoch + 1)
                eval_end_time = time.time()
                eval_time = eval_end_time - eval_start_time

                # 只在主进程打印和记录日志.
                if self.accelerator.is_main_process:
                    for key in all_results:
                        if self.config['use_swanlab']:
                            swanlab_log(
                                {f"Val_Metric/{key}": all_results[key]}, step=epoch + 1
                            )
                        # 最后一个指标后补换行.
                        print(f'{Colors.GREEN}{key}: {Colors.MAGENTA}{all_results[key]:.5f}{Colors.RESET} ', end="")
                        if key == list(all_results.keys())[-1]:
                            print()
                    self.log(f'[Epoch {epoch + 1}] Val Results: {all_results}' + ("" if efficiency else f', Val Time: {eval_time:.2f}s'))

                val_score = all_results[self.config['val_metric']]
                # 优于历史最佳时保存 checkpoint.
                if val_score > best_val_score:
                    best_val_score = val_score
                    best_epoch = epoch + 1
                    with self.accelerator.main_process_first():
                        if self.accelerator.is_main_process:
                            unwrapped_model = self.accelerator.unwrap_model(
                                self.model)
                            torch.save(unwrapped_model.state_dict(),
                                        self.saved_model_ckpt)
                            self.log(f'[Epoch {epoch + 1}] Saved model checkpoint to {self.saved_model_ckpt}')
                # patience 命中时提前停止.
                if self.config['patience'] is not None and epoch + 1 - best_epoch >= self.config['patience']:
                    self.log(f'Early stopping at epoch {epoch + 1}')
                    break
            elif efficiency:
                efficiency.log_epoch(self.log, epoch + 1)
        # 先释放本阶段梯度和 Adam 状态，避免进入下一阶段时保留旧显存。
        optimizer.zero_grad(set_to_none=True)
        optimizer.state.clear()
        # Accelerate 没有单独注销优化器的公共接口；只移除本阶段对象，
        # 不释放模型、数据加载器或同一 Accelerator 上的其他优化器。
        self.accelerator._optimizers[:] = [
            registered for registered in self.accelerator._optimizers
            if registered is not optimizer
        ]

        # 训练结束后打印最优结果.
        self.log(f'Best epoch: {best_epoch}, Best val score: {best_val_score}')
        with self.accelerator.main_process_first():
            if best_epoch > 0:
                self._export_item_collaborative_embs_from_best_ckpt()

        if efficiency:
            efficiency.best_epoch = best_epoch
        return best_epoch, best_val_score

    @measure_evaluation
    def evaluate(self, dataloader, split='test'):
        """
        在指定 dataloader 上评估模型性能.

        参数:
            dataloader:
                验证或测试 DataLoader. 每个 batch 通常包含:
                    {
                        "input_ids": torch.LongTensor, shape=(B, L),
                        "attention_mask": torch.LongTensor, shape=(B, L),
                        "labels": torch.LongTensor, shape=(B, 1),
                        "seq_lens": torch.LongTensor, shape=(B,)
                    }

            split:
                当前评估数据划分名称, 例如 "val" 或 "test".

        返回:
            OrderedDict:
                key 是指标名, value 是全局平均指标值.
        """
        # 切换到评估模式, 关闭 dropout 等训练行为.
        self.model.eval()
        log_transition_metrics = self._transition_group_metrics_enabled()
        log_frequency_transition_metrics = (
            self._frequency_transition_metrics_enabled()
        )
        collect_last_history_items = (
            log_transition_metrics or log_frequency_transition_metrics
        )
        collect_sequence_lengths = self._sequence_length_groups_enabled(split)

        # 评估进度条.
        val_progress_bar = tqdm(
            dataloader,
            total=len(dataloader),
            desc=f"{Colors.CYAN}Eval{Colors.RESET} - {Colors.YELLOW}{split}{Colors.RESET}",   # e.g. "Eval - test"
            disable=not self.accelerator.is_main_process,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}"
        )
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        # 遍历所有评估 batch, 收集预测结果与真实标签.
        all_preds_list = []
        all_labels_list = []
        all_last_history_items_list = []
        all_sequence_lengths_list = []
        for batch in val_progress_bar:
            with torch.no_grad():
                preds = predict_batch(self, dataloader, unwrapped_model.generate,
                    batch,
                    n_return_sequences=self.evaluator.maxk
                )
                tensors = [preds, batch['labels']]
                if collect_last_history_items:
                    tensors.append(self._extract_last_history_items(batch['input_ids'], batch['attention_mask']))
                if collect_sequence_lengths:
                    tensors.append(self._extract_batch_sequence_lengths(batch))
                gathered = self.accelerator.gather_for_metrics(tuple(tensors))
                all_preds_list.append(gathered[0])
                all_labels_list.append(gathered[1])
                if collect_last_history_items:
                    all_last_history_items_list.append(gathered[2])
                if collect_sequence_lengths:
                    all_sequence_lengths_list.append(gathered[-1])
        all_preds = torch.cat(all_preds_list, dim=0)
        all_labels = torch.cat(all_labels_list, dim=0)
        del all_preds_list, all_labels_list
        tensors_to_gather = [all_preds, all_labels]
        if collect_last_history_items:
            all_last_history_items = torch.cat(
                all_last_history_items_list, dim=0
            )
            del all_last_history_items_list
            tensors_to_gather.append(all_last_history_items)
        if collect_sequence_lengths:
            all_sequence_lengths = torch.cat(
                all_sequence_lengths_list, dim=0
            )
            del all_sequence_lengths_list
            tensors_to_gather.append(all_sequence_lengths)

        gathered = tuple(tensors_to_gather)
        global_preds, global_labels = gathered[:2]
        if collect_last_history_items:
            global_last_history_items = gathered[2]
        if collect_sequence_lengths:
            global_sequence_lengths = gathered[-1]
        # 每个 value 都是所有样本对应的逐样本指标值.
        results = self.evaluator.calculate_metrics(global_preds, global_labels)

        # 对逐样本指标取均值, 得到最终标量结果.
        output_results = OrderedDict()
        for metric in self.config['metrics']:   # e.g. ["ndcg", "recall"]
            for k in self.config['topk']:       # e.g. [5, 10, 20]
                key = f"{metric}@{k}"          # e.g. "ndcg@10"
                if key in results:
                    output_results[key] = results[key].detach().mean().item()
                else:
                    output_results[key] = 0.0

        if log_transition_metrics:
            transition_group_metrics = self._calculate_transition_group_metrics(
                results,
                global_last_history_items,
                global_labels,
                unwrapped_model,
            )
            if self.accelerator.is_main_process:
                transition_lines = self._format_transition_group_metrics(
                    transition_group_metrics,
                    split,
                    type(unwrapped_model).__name__,
                )
                for line in transition_lines:
                    self.log(line)

        if log_frequency_transition_metrics:
            train_recent_item_counts = self._get_train_recent_item_counts(
                unwrapped_model
            )
            frequency_thresholds = self._get_recent_item_frequency_thresholds(
                unwrapped_model,
                train_counts=train_recent_item_counts,
            )
            frequency_group_metrics = (
                self._calculate_frequency_transition_group_metrics(
                    results,
                    global_last_history_items,
                    global_labels,
                    unwrapped_model,
                    train_counts=train_recent_item_counts,
                    thresholds=frequency_thresholds,
                )
            )
            if self.accelerator.is_main_process:
                low_max, medium_max = frequency_thresholds
                self.log(
                    self._format_recent_item_frequency_ranges(
                        low_max,
                        medium_max,
                        split,
                        type(unwrapped_model).__name__,
                    )
                )
                self.log(
                    self._format_recent_item_frequency_item_distribution(
                        train_recent_item_counts,
                        frequency_thresholds,
                        split,
                        type(unwrapped_model).__name__,
                    )
                )
                for line in self._format_frequency_transition_group_metrics(
                    frequency_group_metrics,
                    split,
                    type(unwrapped_model).__name__,
                ):
                    self.log(line)

        if self._item_frequency_groups_enabled(split):
            self._log_target_item_frequency_groups(
                results,
                global_labels,
                unwrapped_model,
                split=split,
            )

        if collect_sequence_lengths:
            self._log_sequence_length_groups(
                results,
                global_sequence_lengths,
                unwrapped_model,
                split=split,
            )

        self.accelerator.wait_for_everyone()

        return output_results


    def end(self):
        """
        结束训练并释放 Accelerator 资源.
        """
        self.accelerator.end_training()

    def log(self, message, level='info'):
        return log(message, self.config['accelerator'], self.logger, level=level)
