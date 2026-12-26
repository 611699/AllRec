from collections import OrderedDict

import torch
from tqdm import tqdm

from allrec.efficiency import measure_evaluation, predict_batch
from allrec.trainer import Trainer
from allrec.models.item_frequency_analysis import (
    TargetItemFrequencyAnalysisMixin,
)
from allrec.models.sequence_length_analysis import (
    SequenceLengthAnalysisMixin,
)
from .transition_metric_levels import (
    transition_group_enabled,
    transition_level_enabled,
)
from allrec.utils import Colors


class SASRec_GPT2_Trainer(
    SequenceLengthAnalysisMixin,
    TargetItemFrequencyAnalysisMixin,
    Trainer,
):
    """Independent SASRec_GPT2 trainer with optional evaluation diagnostics."""

    TRANSITION_MODEL_WIDTH = 24
    TRANSITION_GROUP_WIDTH = 36
    TRANSITION_COUNT_WIDTH = 8
    TRANSITION_VALUE_WIDTH = 7

    def _transition_group_metrics_enabled(self):
        return transition_level_enabled(self.config, 1)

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

    @measure_evaluation
    def evaluate(self, dataloader, split='test'):
        self.model.eval()
        log_transition_metrics = self._transition_group_metrics_enabled()
        collect_sequence_lengths = self._sequence_length_groups_enabled(split)

        progress_bar = tqdm(
            dataloader,
            total=len(dataloader),
            desc=(
                f"{Colors.CYAN}Eval{Colors.RESET} - "
                f"{Colors.YELLOW}{split}{Colors.RESET}"
            ),
            disable=not self.accelerator.is_main_process,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}",
        )
        unwrapped_model = self.accelerator.unwrap_model(self.model)

        gathered_batches = []
        for batch in progress_bar:
            with torch.no_grad():
                preds = predict_batch(self, dataloader, unwrapped_model.generate,
                    batch,
                    n_return_sequences=self.evaluator.maxk,
                )
                tensors = [preds, batch["labels"]]
                if log_transition_metrics:
                    tensors.append(self._extract_last_history_items(
                        batch["input_ids"], batch["attention_mask"]
                    ))
                if collect_sequence_lengths:
                    tensors.append(self._extract_batch_sequence_lengths(batch))
                gathered_batches.append(self.accelerator.gather_for_metrics(tuple(tensors)))

        gathered = [torch.cat(parts, dim=0) for parts in zip(*gathered_batches)]
        del gathered_batches
        global_preds, global_labels = gathered[:2]
        if log_transition_metrics:
            global_last_history_items = gathered[2]
        if collect_sequence_lengths:
            global_sequence_lengths = gathered[-1]

        results = self.evaluator.calculate_metrics(global_preds, global_labels)

        output_results = OrderedDict()
        for metric in self.config['metrics']:
            for k in self.config['topk']:
                key = f"{metric}@{k}"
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
