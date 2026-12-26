# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 TMGRec contributors.

"""Trainer with SID diagnostics and explicit loss-component logging."""

import time
from contextlib import contextmanager
from collections import OrderedDict

import numpy as np
import torch
from swanlab import log as swanlab_log
from torch.optim import AdamW
from tqdm import tqdm
from transformers.optimization import get_scheduler

from .base_trainer import SequenceGenerationTrainer
from .transition_metric_levels import transition_group_enabled
from .memory_cache import HistoryMemoryCache
from allrec.efficiency import get_monitor, measure_evaluation, predict_batch
from allrec.utils import Colors


class TMGRec_Trainer(SequenceGenerationTrainer):
    """Train sequence generation and report individual loss components."""

    def _format_transition_group_metrics(self, group_metrics, split, model_name):
        if split == "test" and getattr(self, "_collect_test_comparison", False):
            self._test_transition_metrics = {
                name: values for name, values in group_metrics.items()
                if transition_group_enabled(self.config, name)
            }
            return []
        return super()._format_transition_group_metrics(group_metrics, split, model_name)

    @contextmanager
    def efficiency_replay_guard(self):
        """重放不能重复累加检索耗时、候选统计或输出样本日志。"""
        model = self.accelerator.unwrap_model(self.model)
        stats = model.generation_stats
        memory = model.history_memory
        runtime = memory.runtime_stats if memory is not None else None
        config = model.config
        try:
            model.generation_stats = None
            if runtime is not None:
                memory.runtime_stats = runtime.copy()
            model.config = dict(config, log_memory_sample_details=False)
            yield
        finally:
            model.config = config
            model.generation_stats = stats
            if runtime is not None:
                memory.runtime_stats = runtime

    @measure_evaluation
    @torch.no_grad()
    def evaluate_base_and_memory(self, dataloader):
        """Accumulate paired prediction metrics using the same evaluation protocol."""
        if getattr(self, "efficiency", None):
            self.efficiency.stage = "Base + Memory (shared)"
        self.model.eval()
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        log_token_prefix_stats = self._token_prefix_stats_enabled()
        log_transition_metrics = self._transition_group_metrics_enabled()
        collect_sequence_lengths = self._sequence_length_groups_enabled("test")

        gathered_batches = []
        progress = tqdm(
            dataloader,
            total=len(dataloader),
            desc=(
                f"{Colors.CYAN}Eval{Colors.RESET} - "
                f"{Colors.YELLOW}base+memory{Colors.RESET}"
            ),
            disable=not self.accelerator.is_main_process,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}",
        )
        for batch in progress:
            if log_token_prefix_stats:
                base_items, base_sid, memory_items, memory_sid = (
                    predict_batch(self, dataloader, unwrapped_model.generate_base_and_memory,
                        batch,
                        n_return_sequences=self.evaluator.maxk,
                        return_tokens=True,
                    )
                )
            else:
                base_items, memory_items = (
                    predict_batch(self, dataloader, unwrapped_model.generate_base_and_memory,
                        batch,
                        n_return_sequences=self.evaluator.maxk,
                    )
                )
            tensors = [base_items, memory_items, batch["labels"]]
            if log_transition_metrics:
                tensors.append(self._extract_last_history_items(
                    batch["input_ids"], batch["attention_mask"]
                ))
            if log_token_prefix_stats:
                tensors.extend((base_sid, memory_sid))
            if collect_sequence_lengths:
                tensors.append(self._extract_batch_sequence_lengths(batch))
            gathered_batches.append(self.accelerator.gather_for_metrics(tuple(tensors)))

        gathered = [torch.cat(parts, dim=0) for parts in zip(*gathered_batches)]
        del gathered_batches
        global_base, global_memory, global_labels = gathered[:3]
        offset = 3
        global_last_items = None
        if log_transition_metrics:
            global_last_items = gathered[offset]
            offset += 1
        if log_token_prefix_stats:
            global_base_tokens, global_memory_tokens = gathered[offset:offset + 2]
        if collect_sequence_lengths:
            global_sequence_lengths = gathered[-1]

        stage_predictions = {
            "Base": global_base,
            "Memory": global_memory,
        }
        output = {}
        reports = {}
        for stage, predictions in stage_predictions.items():
            metric_values = self.evaluator.calculate_metrics(
                predictions, global_labels
            )
            stage_results = OrderedDict()
            for metric in self.config["metrics"]:
                for k in self.config["topk"]:
                    key = f"{metric}@{k}"
                    value = metric_values.get(key)
                    stage_results[key] = (
                        value.detach().mean().item()
                        if value is not None else 0.0
                    )
            report = {
                "Overall": {
                    "count": int(global_labels.size(0)),
                    "metrics": dict(stage_results),
                }
            }
            if log_transition_metrics:
                grouped = self._calculate_transition_group_metrics(
                    metric_values,
                    global_last_items,
                    global_labels,
                    unwrapped_model,
                )
                report.update({
                    name: values
                    for name, values in grouped.items()
                    if transition_group_enabled(self.config, name)
                })
            if self._item_frequency_groups_enabled("test"):
                self._log_target_item_frequency_groups(
                    metric_values,
                    global_labels,
                    unwrapped_model,
                    split="test",
                    stage=stage,
                )
            if collect_sequence_lengths:
                self._log_sequence_length_groups(
                    metric_values,
                    global_sequence_lengths,
                    unwrapped_model,
                    split="test",
                    stage=stage,
                )
            output[stage] = stage_results
            reports[stage] = report

        if log_token_prefix_stats and self.accelerator.is_main_process:
            for stage, generated_tokens in (
                ("Base", global_base_tokens),
                ("Memory", global_memory_tokens),
            ):
                stats = self._calculate_token_prefix_stats(
                    generated_tokens, global_labels, unwrapped_model
                )
                self.log(f"[{stage}] " + self._format_token_prefix_stats(
                    stats, "test"
                ))

        self.accelerator.wait_for_everyone()
        return output, reports

    def evaluate(self, dataloader, split="test"):
        """Select the validation/test beam width before SID evaluation."""
        beam_config_key = {
            "val": "val_num_beams",
            "test": "test_num_beams",
        }.get(split)
        if beam_config_key is None:
            raise ValueError(
                f"TMGRec only supports split='val' or split='test', got {split!r}."
            )

        num_beams = int(self.config[beam_config_key])
        if num_beams < self.evaluator.maxk:
            raise ValueError(
                f"{beam_config_key}={num_beams} must be at least "
                f"max(topk)={self.evaluator.maxk}."
            )

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        if unwrapped_model.use_text_rerank and self.evaluator.maxk > 1:
            self.model.eval()
            unwrapped_model.prepare_rerank_items()
        return self._evaluate_prepared(dataloader, split, unwrapped_model, num_beams)

    @measure_evaluation
    def _evaluate_prepared(self, dataloader, split, unwrapped_model, num_beams):
        if split == "test" and getattr(self, "efficiency", None):
            self.efficiency.stage = "Memory" if unwrapped_model.memory_enabled else "Base (TMGRec-B)"
        previous_num_beams = unwrapped_model.num_beams
        unwrapped_model.num_beams = num_beams
        try:
            if self._item_frequency_groups_enabled(split):
                return self._evaluate_with_item_frequency_groups(
                    dataloader, split
                )
            return super().evaluate(dataloader, split=split)
        finally:
            unwrapped_model.num_beams = previous_num_beams

    def _evaluate_with_item_frequency_groups(self, dataloader, split):
        """Evaluate recommendations with optional target-frequency groups."""
        self.model.eval()
        log_token_prefix_stats = self._token_prefix_stats_enabled()
        log_transition_metrics = self._transition_group_metrics_enabled()
        collect_last_history_items = log_transition_metrics
        collect_sequence_lengths = self._sequence_length_groups_enabled(split)

        progress = tqdm(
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
        for batch in progress:
            with torch.no_grad():
                if log_token_prefix_stats:
                    batch_predictions, batch_tokens = (
                        predict_batch(self, dataloader, unwrapped_model.generate,
                            batch,
                            n_return_sequences=self.evaluator.maxk,
                            return_tokens=True,
                        )
                    )
                else:
                    batch_predictions = predict_batch(self, dataloader, unwrapped_model.generate,
                        batch,
                        n_return_sequences=self.evaluator.maxk,
                    )
                tensors = [batch_predictions, batch["labels"]]
                if log_token_prefix_stats:
                    tensors.append(batch_tokens)
                if collect_last_history_items:
                    tensors.append(self._extract_last_history_items(
                        batch["input_ids"], batch["attention_mask"]
                    ))
                if collect_sequence_lengths:
                    tensors.append(self._extract_batch_sequence_lengths(batch))
                gathered_batches.append(self.accelerator.gather_for_metrics(tuple(tensors)))

        gathered = [torch.cat(parts, dim=0) for parts in zip(*gathered_batches)]
        del gathered_batches
        global_predictions, global_labels = gathered[:2]
        gathered_index = 2
        if log_token_prefix_stats:
            global_generated_tokens = gathered[gathered_index]
            gathered_index += 1
        if collect_last_history_items:
            global_last_history_items = gathered[gathered_index]
        if collect_sequence_lengths:
            global_sequence_lengths = gathered[-1]

        metric_values = self.evaluator.calculate_metrics(
            global_predictions, global_labels
        )
        output = OrderedDict()
        for metric in self.config["metrics"]:
            for k in self.config["topk"]:
                key = f"{metric}@{k}"
                values = metric_values.get(key)
                output[key] = (
                    values.detach().mean().item()
                    if values is not None else 0.0
                )

        if log_transition_metrics:
            transition_groups = self._calculate_transition_group_metrics(
                metric_values,
                global_last_history_items,
                global_labels,
                unwrapped_model,
            )
            if self.accelerator.is_main_process:
                for line in self._format_transition_group_metrics(
                    transition_groups,
                    split,
                    type(unwrapped_model).__name__,
                ):
                    self.log(line)


        self._log_target_item_frequency_groups(
            metric_values,
            global_labels,
            unwrapped_model,
            split=split,
        )

        if collect_sequence_lengths:
            self._log_sequence_length_groups(
                metric_values,
                global_sequence_lengths,
                unwrapped_model,
                split=split,
            )

        if log_token_prefix_stats:
            token_prefix_stats = self._calculate_token_prefix_stats(
                global_generated_tokens,
                global_labels,
                unwrapped_model,
            )
            if self.accelerator.is_main_process:
                self.log(
                    self._format_token_prefix_stats(
                        token_prefix_stats, split
                    )
                )

        self.accelerator.wait_for_everyone()
        return output

    def fit(self, train_dataloader, val_dataloader):
        total_n_steps = len(train_dataloader) * self.config["epochs"]
        warmup_steps = int(self.config["warmup_rate"] * total_n_steps)
        n_epochs = int(np.ceil(total_n_steps / len(train_dataloader)))
        self.log(
            f"Total training steps (per device): {total_n_steps}, "
            f"warmup_steps: {warmup_steps}"
        )

        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config["lr"],
            weight_decay=self.config["weight_decay"],
        )
        scheduler = get_scheduler(
            name="cosine",
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_n_steps,
        )
        (
            self.model,
            optimizer,
            scheduler,
            train_dataloader,
            val_dataloader,
        ) = self.accelerator.prepare(
            self.model,
            optimizer,
            scheduler,
            train_dataloader,
            val_dataloader,
        )
        self.log(
            f"n_epochs: {n_epochs}, rank: {self.accelerator.process_index}, "
            f"num_processes: {self.accelerator.num_processes}, "
            f"len(train_dataloader): {len(train_dataloader)}"
        )

        best_epoch = 0
        best_val_score = -1
        efficiency = get_monitor(self)
        for epoch in range(n_epochs):
            if efficiency:
                efficiency.start("train")
            train_start_time = time.time()
            self.model.train()
            totals = {
                "total": torch.tensor(0.0, device=self.accelerator.device),
                "generation": torch.tensor(0.0, device=self.accelerator.device),
                "weighted_contrastive": torch.tensor(
                    0.0, device=self.accelerator.device
                ),
            }
            progress = tqdm(
                train_dataloader,
                total=len(train_dataloader),
                desc=(
                    f"{Colors.CYAN}Training{Colors.RESET} "
                    f"{Colors.YELLOW}[Epoch {epoch + 1:>3}{Colors.RESET}]"
                ),
                disable=not self.accelerator.is_main_process,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{postfix}]",
            )

            for batch in progress:
                optimizer.zero_grad()
                outputs = self.model(batch)
                self.accelerator.backward(outputs.loss)
                if self.config["max_grad_norm"] is not None:
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(),
                        self.config["max_grad_norm"],
                    )
                optimizer.step()
                scheduler.step()

                totals["total"] += outputs.loss.detach()
                totals["generation"] += outputs.generation_loss.detach()
                totals["weighted_contrastive"] += (
                    outputs.weighted_contrastive_loss.detach()
                )

            averages = {
                name: self.accelerator.reduce(
                    value / len(train_dataloader), reduction="mean"
                ).item()
                for name, value in totals.items()
            }
            if efficiency:
                efficiency.finish()
            if self.config["use_swanlab"] and self.accelerator.is_main_process:
                swanlab_log(
                    {
                        "Loss/epoch_loss": averages["total"],
                        "Loss/generation_loss": averages["generation"],
                        "Loss/weighted_contrastive_loss": averages[
                            "weighted_contrastive"
                        ],
                        "lr/epoch": scheduler.get_last_lr()[0],
                    },
                    step=epoch + 1,
                )
            self.log(
                f"[Epoch {epoch + 1}] Train Loss: {averages['total']:.8f} | "
                f"generation_loss={averages['generation']:.8f} | "
                "weighted_contrastive_loss="
                f"{averages['weighted_contrastive']:.8f}"
                + ("" if efficiency else f" | Train Time: {time.time() - train_start_time:.2f}s")
            )

            if (epoch + 1) % self.config["eval_interval"] != 0:
                if efficiency:
                    efficiency.log_epoch(self.log, epoch + 1)
                continue

            eval_start_time = time.time()
            results = self.evaluate(val_dataloader, split="val")
            if efficiency:
                efficiency.log_epoch(self.log, epoch + 1)
            eval_time = time.time() - eval_start_time
            if self.accelerator.is_main_process:
                for key, value in results.items():
                    if self.config["use_swanlab"]:
                        swanlab_log(
                            {f"Val_Metric/{key}": value},
                            step=epoch + 1,
                        )
                    print(
                        f"{Colors.GREEN}{key}: "
                        f"{Colors.MAGENTA}{value:.5f}{Colors.RESET} ",
                        end="",
                    )
                print()
                self.log(
                    f"[Epoch {epoch + 1}] Val Results: {results}"
                    + ("" if efficiency else f", Val Time: {eval_time:.2f}s")
                )

            val_score = results[self.config["val_metric"]]
            if val_score > best_val_score:
                best_val_score = val_score
                best_epoch = epoch + 1
                if self.accelerator.is_main_process:
                    unwrapped_model = self.accelerator.unwrap_model(self.model)
                    torch.save(
                        unwrapped_model.state_dict(),
                        self.saved_model_ckpt,
                    )
                    self.log(
                        f"[Epoch {epoch + 1}] Saved model checkpoint to "
                        f"{self.saved_model_ckpt}"
                    )
            if (
                self.config["patience"] is not None
                and epoch + 1 - best_epoch >= self.config["patience"]
            ):
                self.log(f"Early stopping at epoch {epoch + 1}")
                break

        self.log(f"Best epoch: {best_epoch}, Best val score: {best_val_score}")
        if best_epoch == 0:
            raise RuntimeError("Training produced no best checkpoint; check epochs and eval_interval.")
        if self.accelerator.is_main_process:
            unwrapped_model = self.accelerator.unwrap_model(self.model)
            cache = HistoryMemoryCache(
                unwrapped_model.dataset.processed_dir, self.saved_model_ckpt,
                unwrapped_model.tokenizer.max_history_sequence_len, unwrapped_model.num_beams,
            )
            # Snapshot the best checkpoint from disk.
            cache.save_checkpoint()
            self.log(f"Best model snapshot saved to the memory directory: {cache.checkpoint_cache_path}")
        # Release optimizer state and gradients before memory construction.
        optimizer.zero_grad(set_to_none=True)
        optimizer.state.clear()
        self.accelerator._optimizers = [registered for registered in self.accelerator._optimizers
                                        if registered is not optimizer]
        self.accelerator._schedulers = [registered for registered in self.accelerator._schedulers
                                        if registered is not scheduler]
        if efficiency:
            efficiency.best_epoch = best_epoch
        return best_epoch, best_val_score

    def _format_token_prefix_stats(self, token_prefix_stats, split):
        formatted = super()._format_token_prefix_stats(token_prefix_stats, split)
        return formatted.replace(
            "[SID] SID token prefix stats",
            "[TMGRec] "
            "target SID token prefix stats",
            1,
        )
