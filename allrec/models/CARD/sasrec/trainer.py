"""CARD 协同阶段复用公共训练和评估，按需启用已见和未见转移分组。"""

from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import torch
from tqdm import tqdm

from allrec.efficiency import measure_evaluation, predict_batch
from allrec.trainer import Trainer
from allrec.utils import Colors
from ..cache_paths import collaborative_parameters


class SASRec_allitem_InfoNCE_Trainer(Trainer):
    TRANSITION_MODEL_WIDTH = 24
    TRANSITION_GROUP_WIDTH = 17
    TRANSITION_COUNT_WIDTH = 8
    TRANSITION_VALUE_WIDTH = 7

    def __init__(self, config, model, tokenizer):
        super().__init__(config, model, tokenizer)
        # 每次运行使用独立的最佳检查点。所有进程都读取主进程选定的路径。
        run_time = [datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")]
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.broadcast_object_list(run_time, src=0)
        directory = Path(config["ckpt_dir"]) / collaborative_parameters(config) / ("run_" + run_time[0])
        directory.mkdir(parents=True, exist_ok=True)
        self.saved_model_ckpt = str(directory / "best.pth")

    def end(self):
        """公共 Pipeline 先返回，等主进程发布 NPZ 并完成同步后再关闭进程组。"""

    def finish_card_export(self):
        super().end()

    def evaluate(self, dataloader, split="test"):
        if not self.config.get("log_transition_group_metrics", False):
            return super().evaluate(dataloader, split=split)
        return self._evaluate_with_transitions(dataloader, split=split)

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

    def _calculate_transition_group_metrics(
        self,
        metric_values,
        last_history_items,
        labels,
        model,
    ):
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
            ('Seen transition', {
                'count': int(seen_mask.sum().item()),
                'metrics': self._mean_metric_values(metric_values, seen_mask),
            }),
            ('Unseen transition', {
                'count': int((~seen_mask).sum().item()),
                'metrics': self._mean_metric_values(metric_values, ~seen_mask),
            }),
        ])

    def _format_transition_group_metrics(self, group_metrics, split, model_name):
        metric_keys = [
            f'{metric}@{k}'
            for metric in self.config['metrics']
            for k in self.config['topk']
        ]
        lines = []
        for group_name, group_values in group_metrics.items():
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

    @measure_evaluation
    def _evaluate_with_transitions(self, dataloader, split="test"):
        """在同一次预测中收集最后一个历史物品，分组仅用于日志。"""
        self.model.eval()
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        predictions, targets, last_items = [], [], []
        for batch in tqdm(
            dataloader,
            total=len(dataloader),
            desc=f"{Colors.CYAN}Eval{Colors.RESET} - {Colors.YELLOW}{split}{Colors.RESET}",
            disable=not self.accelerator.is_main_process,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}",
        ):
            with torch.no_grad():
                preds = predict_batch(
                    self, dataloader, unwrapped_model.generate, batch,
                    n_return_sequences=self.evaluator.maxk,
                )
                last = self._extract_last_history_items(batch["input_ids"], batch["attention_mask"])
                preds, labels, last = self.accelerator.gather_for_metrics((preds, batch["labels"], last))
                predictions.append(preds)
                targets.append(labels)
                last_items.append(last)

        predictions = torch.cat(predictions, dim=0)
        targets = torch.cat(targets, dim=0)
        last_items = torch.cat(last_items, dim=0)
        results = self.evaluator.calculate_metrics(predictions, targets)
        output_results = OrderedDict()
        for metric in self.config["metrics"]:
            for k in self.config["topk"]:
                key = f"{metric}@{k}"
                output_results[key] = results[key].detach().mean().item() if key in results else 0.0

        if self.accelerator.is_main_process:
            groups = self._calculate_transition_group_metrics(results, last_items, targets, unwrapped_model)
            for line in self._format_transition_group_metrics(groups, split, type(unwrapped_model).__name__):
                self.log(line)
        self.accelerator.wait_for_everyone()
        return output_results
