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
from allrec.utils import Colors

TRANSITION_LEVEL_GROUPS = {
    "Seen transition": 1,
    "Unseen transition": 1,
    "Unseen + SID2 seen": 2,
    "Unseen + SID2 unseen": 2,
    "Unseen + SID2 unseen + SID1 seen": 3,
    "Unseen + SID2 unseen + SID1 unseen": 3,
}


def transition_metric_levels(config):
    """Return the three logging switches with repository-wide defaults."""
    return (
        bool(config.get("log_transition_level1_metrics", True)),
        bool(config.get("log_transition_level2_metrics", False)),
        bool(config.get("log_transition_level3_metrics", False)),
    )


def transition_metrics_enabled(config):
    """Whether at least one transition-metric level is requested."""
    return any(transition_metric_levels(config))


def transition_level_enabled(config, level):
    """Return one 1-based transition logging switch."""
    if level not in (1, 2, 3):
        raise ValueError(f"transition metric level must be 1, 2, or 3, got {level}.")
    return transition_metric_levels(config)[level - 1]


def transition_group_enabled(config, group_name):
    """Whether a formatted transition row belongs to an enabled level.

    Unknown rows, such as frequency parents or model-specific ``Overall``
    summaries, are left untouched by the hierarchical switches.
    """
    normalized_name = str(group_name).strip()
    level = TRANSITION_LEVEL_GROUPS.get(normalized_name)
    if level is None:
        return True
    return transition_level_enabled(config, level)


class PRISM_Trainer(
    SequenceLengthAnalysisMixin,
    TargetItemFrequencyAnalysisMixin,
    Trainer,
):
    """PRISM trainer with SID token-prefix generation diagnostics."""

    TRANSITION_MODEL_WIDTH = 24
    TRANSITION_GROUP_WIDTH = 36
    TRANSITION_COUNT_WIDTH = 8
    TRANSITION_VALUE_WIDTH = 7

    def _token_prefix_stats_enabled(self):
        return bool(self.config.get('log_token_prefix_stats', False))

    def _transition_group_metrics_enabled(self):
        return transition_metrics_enabled(self.config)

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

    def _get_train_sid2_transition_pairs(self, model):
        """Return adjacent transitions between two-token SID prefixes."""
        if hasattr(self, '_train_sid2_transition_pairs'):
            return self._train_sid2_transition_pairs

        item_id2tokens = model.item_id2tokens.detach().cpu()
        if item_id2tokens.ndim != 2 or item_id2tokens.size(1) < 2:
            raise ValueError(
                "SID2 transition evaluation requires at least two SID tokens "
                "per item."
            )

        sid2_transition_pairs = set()
        for previous, target in self._get_train_transition_pairs(model):
            previous_sid2 = tuple(item_id2tokens[previous, :2].tolist())
            target_sid2 = tuple(item_id2tokens[target, :2].tolist())
            sid2_transition_pairs.add((previous_sid2, target_sid2))

        self._train_sid2_transition_pairs = frozenset(sid2_transition_pairs)
        return self._train_sid2_transition_pairs

    def _get_train_sid1_transition_pairs(self, model):
        """Return adjacent transitions between one-token SID prefixes."""
        if hasattr(self, '_train_sid1_transition_pairs'):
            return self._train_sid1_transition_pairs

        item_id2tokens = model.item_id2tokens.detach().cpu()
        if item_id2tokens.ndim != 2 or item_id2tokens.size(1) < 1:
            raise ValueError(
                "SID1 transition evaluation requires at least one SID token "
                "per item."
            )

        sid1_transition_pairs = set()
        for previous, target in self._get_train_transition_pairs(model):
            previous_sid1 = int(item_id2tokens[previous, 0].item())
            target_sid1 = int(item_id2tokens[target, 0].item())
            sid1_transition_pairs.add((previous_sid1, target_sid1))

        self._train_sid1_transition_pairs = frozenset(sid1_transition_pairs)
        return self._train_sid1_transition_pairs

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
    def _mean_metric_values(metric_values, mask=None):
        means = OrderedDict()
        for key, values in metric_values.items():
            selected = values if mask is None else values[mask]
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
        level1_enabled = transition_level_enabled(self.config, 1)
        level2_enabled = transition_level_enabled(self.config, 2)
        level3_enabled = transition_level_enabled(self.config, 3)
        if not (level1_enabled or level2_enabled or level3_enabled):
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
        previous_items = last_history_items.detach().cpu().tolist()
        target_items_list = target_items.detach().cpu().tolist()
        seen_values = [
            (int(previous), int(target)) in train_pairs
            for previous, target in zip(
                previous_items,
                target_items_list,
            )
        ]
        seen_mask = torch.tensor(
            seen_values,
            dtype=torch.bool,
            device=last_history_items.device,
        )
        unseen_mask = ~seen_mask

        masks = OrderedDict()
        if level1_enabled:
            masks.update([
                ('Seen transition', seen_mask),
                ('Unseen transition', unseen_mask),
            ])
        if not (level2_enabled or level3_enabled):
            return masks

        train_sid2_pairs = self._get_train_sid2_transition_pairs(model)
        item_id2tokens = model.item_id2tokens.detach().cpu()
        if item_id2tokens.ndim != 2 or item_id2tokens.size(1) < 2:
            raise ValueError(
                "SID2 transition evaluation requires at least two SID tokens "
                "per item."
            )
        sid2_seen_values = []
        for previous, target in zip(previous_items, target_items_list):
            previous_sid2 = tuple(item_id2tokens[int(previous), :2].tolist())
            target_sid2 = tuple(item_id2tokens[int(target), :2].tolist())
            sid2_seen_values.append(
                (previous_sid2, target_sid2) in train_sid2_pairs
            )
        sid2_seen_mask = torch.tensor(
            sid2_seen_values,
            dtype=torch.bool,
            device=last_history_items.device,
        )
        unseen_sid2_seen_mask = unseen_mask & sid2_seen_mask
        unseen_sid2_unseen_mask = unseen_mask & ~sid2_seen_mask
        if level2_enabled:
            masks.update([
                ('Unseen + SID2 seen', unseen_sid2_seen_mask),
                ('Unseen + SID2 unseen', unseen_sid2_unseen_mask),
            ])
        if not level3_enabled:
            return masks

        train_sid1_pairs = self._get_train_sid1_transition_pairs(model)
        sid1_seen_values = []
        for previous, target in zip(previous_items, target_items_list):
            previous_sid1 = int(item_id2tokens[int(previous), 0].item())
            target_sid1 = int(item_id2tokens[int(target), 0].item())
            sid1_seen_values.append(
                (previous_sid1, target_sid1) in train_sid1_pairs
            )
        sid1_seen_mask = torch.tensor(
            sid1_seen_values,
            dtype=torch.bool,
            device=last_history_items.device,
        )
        unseen_sid2_unseen_sid1_seen_mask = (
            unseen_sid2_unseen_mask & sid1_seen_mask
        )
        unseen_sid2_unseen_sid1_unseen_mask = (
            unseen_sid2_unseen_mask & ~sid1_seen_mask
        )
        masks.update([
            (
                'Unseen + SID2 unseen + SID1 seen',
                unseen_sid2_unseen_sid1_seen_mask,
            ),
            (
                'Unseen + SID2 unseen + SID1 unseen',
                unseen_sid2_unseen_sid1_unseen_mask,
            ),
        ])
        return masks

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
        lines = []
        metric_keys = [
            f'{metric}@{k}'
            for metric in self.config['metrics']
            for k in self.config['topk']
        ]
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
        log_token_prefix_stats = self._token_prefix_stats_enabled()
        log_transition_metrics = self._transition_group_metrics_enabled()
        collect_sequence_lengths = self._sequence_length_groups_enabled(split)

        val_progress_bar = tqdm(
            dataloader,
            total=len(dataloader),
            desc=f"{Colors.CYAN}Eval{Colors.RESET} - {Colors.YELLOW}{split}{Colors.RESET}",
            disable=not self.accelerator.is_main_process,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}"
        )
        unwrapped_model = self.accelerator.unwrap_model(self.model)

        gathered_batches = []
        for batch in val_progress_bar:
            with torch.no_grad():
                if log_token_prefix_stats:
                    preds, generated_tokens = predict_batch(self, dataloader, unwrapped_model.generate,
                        batch,
                        n_return_sequences=self.evaluator.maxk,
                        return_tokens=True
                    )
                else:
                    preds = predict_batch(self, dataloader, unwrapped_model.generate,
                        batch,
                        n_return_sequences=self.evaluator.maxk,
                    )
                tensors = [preds, batch["labels"]]
                if log_token_prefix_stats:
                    tensors.append(generated_tokens)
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
        gathered_index = 2
        if log_token_prefix_stats:
            global_generated_tokens = gathered[gathered_index]
            gathered_index += 1
        if log_transition_metrics:
            global_last_history_items = gathered[gathered_index]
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

        if log_token_prefix_stats:
            token_prefix_stats = self._calculate_token_prefix_stats(
                global_generated_tokens,
                global_labels,
                unwrapped_model
            )
            if self.accelerator.is_main_process:
                self.log(self._format_token_prefix_stats(token_prefix_stats, split))

        self.accelerator.wait_for_everyone()
        return output_results

    def _calculate_token_prefix_stats(self, generated_tokens, labels, model):
        labels = self._extract_eval_labels(
            labels,
            ignored_label=model.tokenizer.ignored_label,
            expected_size=generated_tokens.size(0)
        )
        valid_mask = labels != model.tokenizer.ignored_label
        labels = labels[valid_mask]
        generated_tokens = generated_tokens[valid_mask]

        stats = OrderedDict()
        if labels.numel() == 0:
            for step in range(1, model.tokenizer.n_codebook + 1):
                stats[step] = {"base": 0, "correct": 0, "prob": 0.0}
            return stats

        target_tokens = model.item_id2tokens[labels]
        match = generated_tokens == target_tokens.unsqueeze(1)
        prefix_match = match.cumprod(dim=-1).bool()

        batch_size, n_beams, n_codebook = generated_tokens.shape
        for step_idx in range(n_codebook):
            if step_idx == 0:
                base = batch_size * n_beams
            else:
                base = prefix_match[:, :, step_idx - 1].sum().item()
            correct = prefix_match[:, :, step_idx].sum().item()
            prob = correct / base if base > 0 else 0.0
            stats[step_idx + 1] = {
                "base": int(base),
                "correct": int(correct),
                "prob": float(prob),
            }
        return stats

    def _extract_eval_labels(self, labels, ignored_label, expected_size):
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
                torch.full_like(eval_labels, ignored_label)
            )
        else:
            raise ValueError(f"Unexpected eval labels shape: {tuple(labels.shape)}")

        if eval_labels.size(0) != expected_size:
            raise ValueError(
                f"Label count {eval_labels.size(0)} does not match generated token "
                f"count {expected_size}."
            )
        return eval_labels

    def _format_token_prefix_stats(self, token_prefix_stats, split):
        headers = ("step", "prob", "base", "correct")
        rows = [
            (
                str(step),
                f"{values['prob']:.6f}",
                str(values['base']),
                str(values['correct']),
            )
            for step, values in token_prefix_stats.items()
        ]
        widths = [len(header) for header in headers]
        for row in rows:
            for index, cell in enumerate(row):
                widths[index] = max(widths[index], len(cell))

        def format_row(cells):
            return " | ".join(
                f"{cell:>{widths[index]}}"
                for index, cell in enumerate(cells)
            )

        lines = [
            f"[PRISM] SID token prefix stats ({split})",
            format_row(headers),
            " | ".join("-" * width for width in widths),
        ]
        lines.extend(format_row(row) for row in rows)
        return "\n".join(lines)
