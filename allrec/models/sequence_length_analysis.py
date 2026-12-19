"""Optional test metrics grouped by effective history sequence length."""

from collections import OrderedDict

import torch


class SequenceLengthAnalysisMixin:
    """Group per-sample test metrics by the number of historical items."""

    SEQUENCE_LENGTH_CONFIG_KEY = "log_sequence_length_groups"

    def _sequence_length_groups_enabled(self, split):
        return (
            split == "test"
            and bool(self.config.get(self.SEQUENCE_LENGTH_CONFIG_KEY, False))
        )

    @staticmethod
    def _extract_batch_sequence_lengths(batch):
        """Return true item-history lengths, never token or padded lengths."""
        if "seq_lens" not in batch:
            raise KeyError(
                "Sequence-length evaluation requires batch['seq_lens']."
            )

        labels = batch["labels"]
        sequence_lengths = batch["seq_lens"]
        if not torch.is_tensor(sequence_lengths):
            sequence_lengths = torch.as_tensor(
                sequence_lengths, device=labels.device
            )
        else:
            sequence_lengths = sequence_lengths.to(device=labels.device)
        sequence_lengths = sequence_lengths.reshape(-1).long()

        if sequence_lengths.numel() != labels.size(0):
            raise ValueError(
                f"Sequence-length count {sequence_lengths.numel()} does not "
                f"match batch size {labels.size(0)}."
            )
        if torch.any(sequence_lengths < 0):
            raise ValueError("History sequence lengths must be non-negative.")
        return sequence_lengths

    def _calculate_sequence_length_groups(
        self,
        metric_values,
        sequence_lengths,
    ):
        if not metric_values:
            raise ValueError(
                "Sequence-length evaluation requires per-sample metrics."
            )

        first_values = next(iter(metric_values.values()))
        expected_size = int(first_values.numel())
        sequence_lengths = sequence_lengths.detach().cpu().reshape(-1).long()
        if sequence_lengths.numel() != expected_size:
            raise ValueError(
                f"Sequence-length count {sequence_lengths.numel()} does not "
                f"match metric sample count {expected_size}."
            )
        if torch.any(sequence_lengths < 0):
            raise ValueError("History sequence lengths must be non-negative.")

        masks = OrderedDict([
            ("0-5", sequence_lengths <= 5),
            ("6-10", (sequence_lengths >= 6) & (sequence_lengths <= 10)),
            ("11-15", (sequence_lengths >= 11) & (sequence_lengths <= 15)),
            ("16+", sequence_lengths >= 16),
        ])
        membership = torch.stack(list(masks.values())).sum(dim=0)
        if torch.any(membership != 1):
            raise RuntimeError(
                "Sequence-length groups must be mutually exclusive and cover "
                "every sample."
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

    def _format_sequence_length_groups(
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
        prefix = f"[{model_name}][{split}][SequenceLength]"
        if stage is not None:
            prefix += f"[{stage}]"
        lines = [
            f"{prefix} | {'Group':>5} | {'Users':>8}"
            + "".join(f" | {key:>10}" for key in metric_keys)
        ]
        for group_name, values in grouped.items():
            line = (
                f"{prefix} | {group_name:>5} | "
                f"{values['count']:>8d}"
            )
            for key in metric_keys:
                value = values["metrics"].get(key)
                rendered = f"{value:.5f}" if value is not None else "N/A"
                line += f" | {rendered:>10}"
            lines.append(line)
        return lines

    def _log_sequence_length_groups(
        self,
        metric_values,
        sequence_lengths,
        model,
        split="test",
        stage=None,
    ):
        grouped = self._calculate_sequence_length_groups(
            metric_values, sequence_lengths
        )
        if self.accelerator.is_main_process:
            for line in self._format_sequence_length_groups(
                grouped,
                split,
                type(model).__name__,
                stage=stage,
            ):
                self.log(line)
        return grouped
