import os
import time
from collections import OrderedDict
from logging import getLogger

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from tqdm import tqdm
from transformers.optimization import get_scheduler

from allrec.efficiency import get_monitor, measure_evaluation, predict_batch
from allrec.evaluator import Evaluator
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer
from allrec.utils import Colors, get_file_name, get_total_steps, log


class DiffGRM_Trainer:
    def __init__(self, config: dict, model: AbstractModel, tokenizer: AbstractTokenizer):
        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        self.accelerator = config["accelerator"]
        self.evaluator = Evaluator(config, tokenizer)
        self.logger = getLogger()

        self.saved_model_ckpt = os.path.join(
            self.config["ckpt_dir"],
            self.config["model"],
            get_file_name(self.config, suffix=".pth"),
        )
        os.makedirs(os.path.dirname(self.saved_model_ckpt), exist_ok=True)

    def fit(self, train_dataloader, val_dataloader):
        total_n_steps = get_total_steps(self.config, train_dataloader)
        warmup_steps = int(float(self.config["warmup_rate"]) * total_n_steps)
        n_epochs = int(np.ceil(total_n_steps / len(train_dataloader)))

        optimizer = AdamW(
            self.model.parameters(),
            lr=float(self.config["lr"]),
            weight_decay=float(self.config["weight_decay"]),
        )
        scheduler = get_scheduler(
            name="cosine",
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_n_steps,
        )

        self.model, optimizer, scheduler, train_dataloader, val_dataloader = self.accelerator.prepare(
            self.model,
            optimizer,
            scheduler,
            train_dataloader,
            val_dataloader,
        )

        best_epoch = 0
        best_val_score = float("-inf")
        eval_interval = int(self.config["eval_interval"])

        self.log(
            f"Total training steps: {total_n_steps}, warmup_steps: {warmup_steps}, "
            f"n_epochs: {n_epochs}, eval_interval: {eval_interval}"
        )

        efficiency = get_monitor(self)
        for epoch in range(n_epochs):
            if efficiency:
                efficiency.start("train")
            train_start_time = time.time()
            self.model.train()
            total_loss = torch.tensor(0.0, device=self.accelerator.device)

            train_progress_bar = tqdm(
                train_dataloader,
                total=len(train_dataloader),
                desc=f"{Colors.CYAN}Training{Colors.RESET} {Colors.YELLOW}[Epoch {epoch + 1:>3}{Colors.RESET}]",
                disable=not self.accelerator.is_main_process,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}",
            )

            for batch in train_progress_bar:
                optimizer.zero_grad()
                outputs = self.model(batch)
                loss = outputs.loss
                self.accelerator.backward(loss)

                if self.config["max_grad_norm"] is not None:
                    clip_grad_norm_(self.model.parameters(), float(self.config["max_grad_norm"]))

                optimizer.step()
                scheduler.step()
                total_loss += loss.detach()

            local_avg_loss = total_loss / len(train_dataloader)
            avg_loss = self.accelerator.reduce(local_avg_loss, reduction="mean").item()
            if efficiency:
                efficiency.finish()
            train_time = time.time() - train_start_time
            self.log(f"[Epoch {epoch + 1}] Train Loss: {avg_loss:.8f}" + ("" if efficiency else f" Train Time: {train_time:.2f}s"))

            should_eval = (epoch + 1) % eval_interval == 0
            if not should_eval:
                if efficiency:
                    efficiency.log_epoch(self.log, epoch + 1)
                continue

            eval_start_time = time.time()
            all_results = self.evaluate(val_dataloader, split="val")
            if efficiency:
                efficiency.log_epoch(self.log, epoch + 1)
            eval_time = time.time() - eval_start_time

            if self.accelerator.is_main_process:
                for key, value in all_results.items():
                    print(f"{Colors.GREEN}{key}: {Colors.MAGENTA}{value:.5f}{Colors.RESET} ", end="")
                    if key == list(all_results.keys())[-1]:
                        print()
                self.log(f"[Epoch {epoch + 1}] Val Results: {all_results}" + ("" if efficiency else f", Val Time: {eval_time:.2f}s"))

            val_score = all_results[self.config["val_metric"]]
            if val_score > best_val_score:
                best_val_score = val_score
                best_epoch = epoch + 1
                if self.accelerator.is_main_process:
                    unwrapped_model = self.accelerator.unwrap_model(self.model)
                    torch.save(unwrapped_model.state_dict(), self.saved_model_ckpt)
                    self.log(f"[Epoch {epoch + 1}] Saved model checkpoint to {self.saved_model_ckpt}")

            if self.config["patience"] is not None and epoch + 1 - best_epoch >= int(self.config["patience"]):
                self.log(f"Early stopping at epoch {epoch + 1}")
                break

        self.log(f"Best epoch: {best_epoch}, Best val score: {best_val_score}")
        if efficiency:
            efficiency.best_epoch = best_epoch
        return best_epoch, best_val_score

    @measure_evaluation
    def evaluate(self, dataloader, split: str = "test") -> OrderedDict:
        self.model.eval()
        val_progress_bar = tqdm(
            dataloader,
            total=len(dataloader),
            desc=f"{Colors.CYAN}Eval{Colors.RESET} - {Colors.YELLOW}{split}{Colors.RESET}",
            disable=not self.accelerator.is_main_process,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}",
        )

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        all_preds_list = []
        all_labels_list = []
        candidate_totals = torch.zeros(3, dtype=torch.long, device=self.accelerator.device)

        for batch in val_progress_bar:
            with torch.no_grad():
                unwrapped_model.config["current_split"] = split
                preds, diagnostics = predict_batch(self, dataloader, unwrapped_model.generate,
                    batch,
                    n_return_sequences=self.evaluator.maxk,
                    return_diagnostics=True,
                )
                labels = batch["labels"]
                preds, labels, counts = self.accelerator.gather_for_metrics(
                    (preds, labels, diagnostics["per_sample_counts"])
                )
                candidate_totals += counts.sum(dim=0)
                all_preds_list.append(preds)
                all_labels_list.append(labels)

        global_preds = torch.cat(all_preds_list, dim=0)
        global_labels = torch.cat(all_labels_list, dim=0)
        del all_preds_list, all_labels_list


        eval_match_mode = str(self.config.get("eval_match_mode", "item_id")).lower()
        if eval_match_mode == "sid":
            global_preds = self._to_sid_keys(unwrapped_model, global_preds)
            global_labels = self._to_sid_keys(unwrapped_model, global_labels)
        elif eval_match_mode != "item_id":
            raise ValueError(
                f"Unknown eval_match_mode: {eval_match_mode}. Expected 'item_id' or 'sid'."
            )

        results = self.evaluator.calculate_metrics(global_preds, global_labels)

        output_results = OrderedDict()
        for metric in self.config["metrics"]:
            for k in self.config["topk"]:
                key = f"{metric}@{k}"
                output_results[key] = (
                    results[key].detach().mean().item() if key in results else 0.0
                )

        global_duplicate_count, global_invalid_count, global_candidate_count = candidate_totals.tolist()
        if global_candidate_count > 0:
            output_results[f"raw_duplicate_rate@{self.evaluator.maxk}"] = (
                global_duplicate_count / global_candidate_count
            )
            output_results[f"raw_invalid_rate@{self.evaluator.maxk}"] = (
                global_invalid_count / global_candidate_count
            )
        else:
            output_results[f"raw_duplicate_rate@{self.evaluator.maxk}"] = 0.0
            output_results[f"raw_invalid_rate@{self.evaluator.maxk}"] = 0.0

        self.accelerator.wait_for_everyone()
        return output_results

    @staticmethod
    def _to_sid_keys(model, item_ids: torch.Tensor) -> torch.Tensor:
        """
        把 item_id tensor 转成 packed SID key, 用于 SID 粒度的命中判断.
        item_id=0 (无效/兜底) 映射到 -1, 确保不会与任何合法 SID key 命中.
        """
        valid = item_ids > 0
        safe_ids = item_ids.clamp_min(0).long()
        codebooks = model.item_id_to_codebooks[safe_ids]
        sid_keys = (codebooks * model.sid_key_powers).sum(dim=-1)
        return torch.where(valid, sid_keys, torch.full_like(sid_keys, -1))

    def end(self):
        self.accelerator.end_training()

    def log(self, message, level: str = "info"):
        return log(message, self.accelerator, self.logger, level=level)
