"""Optional test metrics grouped by target-item training frequency."""

from collections import OrderedDict

import torch


class TargetItemFrequencyAnalysisMixin:
    """Compute four target-frequency groups without changing base metrics."""

    ITEM_FREQUENCY_CONFIG_KEY = "log_item_frequency_groups"

    def _item_frequency_groups_enabled(self, split):
        return (
            split == "test"
            and bool(self.config.get(self.ITEM_FREQUENCY_CONFIG_KEY, False))
        )

    def _get_target_item_train_counts(self, model):
        """Count every occurrence in the original, unexpanded train sequences."""
        dataset = model.dataset
        cached_dataset = getattr(
            self, "_target_item_train_counts_dataset", None
        )
        if (
            cached_dataset is dataset
            and hasattr(self, "_target_item_train_counts")
        ):
            return self._target_item_train_counts

        if dataset.split_data is None or "train" not in dataset.split_data:
            raise ValueError(
                "Target-item frequency evaluation requires the original "
                "training split."
            )

        counts = torch.zeros(int(dataset.n_items), dtype=torch.long)
        for item_sequence in dataset.split_data["train"]["item_seq"]:
            for item in item_sequence:
                item_id = int(dataset.item2id[item])
                if item_id <= 0 or item_id >= dataset.n_items:
                    raise ValueError(
                        f"Training item ID {item_id} is outside the real-item "
                        f"range [1, {dataset.n_items - 1}]."
                    )
                counts[item_id] += 1

        self._target_item_train_counts_dataset = dataset
        self._target_item_train_counts = counts
        return counts

    @staticmethod
    def _extract_target_item_ids(labels, model, expected_size):
        """Extract one item target per sample from supported label layouts."""
        labels = labels.detach().cpu()
        ignored_label = model.tokenizer.ignored_label
        if labels.ndim == 1:
            target_ids = labels
        elif labels.ndim == 2 and labels.size(1) == 1:
            target_ids = labels[:, 0]
        elif labels.ndim == 2:
            valid = labels != ignored_label
            has_valid = valid.any(dim=1)
            reverse_index = valid.long().flip(dims=[1]).argmax(dim=1)
            target_index = labels.size(1) - 1 - reverse_index
            target_ids = labels.gather(
                1, target_index.unsqueeze(1)
            ).squeeze(1)
            target_ids = torch.where(
                has_valid,
                target_ids,
                torch.full_like(target_ids, ignored_label),
            )
        else:
            raise ValueError(
                f"Unexpected evaluation labels shape: {tuple(labels.shape)}"
            )

        if target_ids.numel() != expected_size:
            raise ValueError(
                f"Target count {target_ids.numel()} does not match metric "
                f"sample count {expected_size}."
            )
        if torch.any(target_ids == ignored_label):
            raise ValueError(
                "Target-item frequency evaluation requires one valid target "
                "per sample."
            )
        if torch.any(target_ids <= 0) or torch.any(
            target_ids >= model.dataset.n_items
        ):
            raise ValueError("A target item ID is outside the dataset range.")
        return target_ids.long()

    def _calculate_target_item_frequency_groups(
        self,
        metric_values,
        labels,
        model,
    ):
        if not metric_values:
            raise ValueError(
                "Target-item frequency evaluation requires per-sample metrics."
            )

        first_values = next(iter(metric_values.values()))
        expected_size = int(first_values.numel())
        target_ids = self._extract_target_item_ids(
            labels, model, expected_size
        )
        train_counts = self._get_target_item_train_counts(model)
        target_counts = train_counts[target_ids]

        masks = OrderedDict([
            ("0", target_counts == 0),
            ("1-5", (target_counts >= 1) & (target_counts <= 5)),
            ("6-10", (target_counts >= 6) & (target_counts <= 10)),
            (">10", target_counts > 10),
        ])
        membership = torch.stack(list(masks.values())).sum(dim=0)
        if torch.any(membership != 1):
            raise RuntimeError(
                "Target-item frequency groups must be mutually exclusive and "
                "cover every sample."
            )

        metric_values_cpu = OrderedDict()
        for key, values in metric_values.items():
            values = values.detach().cpu().reshape(-1)
            if values.numel() != expected_size:
                raise ValueError(
                    f"Metric {key!r} has {values.numel()} samples; expected "
                    f"{expected_size}."
                )
            metric_values_cpu[key] = values

        grouped = OrderedDict()
        for group_name, mask in masks.items():
            sample_count = int(mask.sum().item())
            grouped[group_name] = {
                "items": int(torch.unique(target_ids[mask]).numel()),
                "count": sample_count,
                "metrics": OrderedDict(
                    (
                        key,
                        values[mask].mean().item() if sample_count else None,
                    )
                    for key, values in metric_values_cpu.items()
                ),
            }
        return grouped

    def _format_target_item_frequency_groups(
        self,
        grouped,
        split,
        model_name,
        stage=None,
    ):
        metric_keys = [
            f"{metric}@{k}"
            for metric in self.config["metrics"]
            for k in self.config["topk"]
        ]
        prefix = f"[{model_name}][{split}][TargetItemFrequency]"
        if stage is not None:
            prefix += f"[{stage}]"
        lines = [
            f"{prefix} | {'Group':>5} | {'Items':>8} | {'Samples':>8}"
            + "".join(f" | {key:>10}" for key in metric_keys)
        ]
        for group_name, values in grouped.items():
            line = (
                f"{prefix} | {group_name:>5} | "
                f"{values['items']:>8d} | {values['count']:>8d}"
            )
            for key in metric_keys:
                value = values["metrics"].get(key)
                rendered = f"{value:.5f}" if value is not None else "N/A"
                line += f" | {rendered:>10}"
            lines.append(line)
        return lines

    def _log_target_item_frequency_groups(
        self,
        metric_values,
        labels,
        model,
        split="test",
        stage=None,
    ):
        grouped = self._calculate_target_item_frequency_groups(
            metric_values, labels, model
        )
        if self.accelerator.is_main_process:
            for line in self._format_target_item_frequency_groups(
                grouped,
                split,
                type(model).__name__,
                stage=stage,
            ):
                self.log(line)
        return grouped
