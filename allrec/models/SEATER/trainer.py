import os
import time
from collections import OrderedDict
from logging import getLogger

import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers.optimization import get_scheduler
from swanlab import log as swanlab_log

from allrec.efficiency import get_monitor, measure_evaluation, predict_batch
from allrec.evaluator import Evaluator
from allrec.utils import Colors, get_file_name, log


class SEATER_Trainer:
    """SEATER trainer that keeps the default AllRec flow and logs loss components."""

    def __init__(self, config: dict, model, tokenizer):
        self.config = config
        self.model = model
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
        total_n_steps = len(train_dataloader) * self.config["epochs"]
        warmup_steps = int(self.config["warmup_rate"] * total_n_steps)
        n_epochs = np.ceil(total_n_steps / len(train_dataloader)).astype(int)
        self.log(f"Total training steps (per device): {total_n_steps}, warmup_steps: {warmup_steps}")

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
        self.model, optimizer, scheduler, train_dataloader, val_dataloader = self.accelerator.prepare(
            self.model, optimizer, scheduler, train_dataloader, val_dataloader
        )
        self.log(
            f"n_epochs: {n_epochs}, rank: {self.accelerator.process_index}, "
            f"num_processes: {self.accelerator.num_processes}, len(train_dataloader): {len(train_dataloader)}"
        )
        best_epoch = 0
        best_val_score = -1

        efficiency = get_monitor(self)
        for epoch in range(n_epochs):
            if efficiency:
                efficiency.start("train")
            train_start_time = time.time()
            self.model.train()
            total_loss = torch.tensor(0.0, device=self.accelerator.device)
            total_decode = torch.tensor(0.0, device=self.accelerator.device)
            total_ranking = torch.tensor(0.0, device=self.accelerator.device)
            total_info_nce = torch.tensor(0.0, device=self.accelerator.device)
            train_progress_bar = tqdm(
                train_dataloader,
                total=len(train_dataloader),
                desc=f"{Colors.CYAN}Training{Colors.RESET} {Colors.YELLOW}[Epoch {epoch + 1:>3}{Colors.RESET}]",
                disable=not self.accelerator.is_main_process,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{postfix}]",
            )
            for batch in train_progress_bar:
                optimizer.zero_grad()
                outputs = self.model(batch)
                loss = outputs.loss
                self.accelerator.backward(loss)
                if self.config["max_grad_norm"] is not None:
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.config["max_grad_norm"]
                    )
                optimizer.step()
                scheduler.step()
                total_loss += loss.detach()
                total_decode += outputs.decode_loss.detach()
                total_ranking += outputs.ranking_loss.detach()
                total_info_nce += outputs.info_nce_loss.detach()

            denom = len(train_dataloader)
            avg_loss = self.accelerator.reduce(total_loss / denom, reduction="mean").item()
            avg_decode = self.accelerator.reduce(total_decode / denom, reduction="mean").item()
            avg_ranking = self.accelerator.reduce(total_ranking / denom, reduction="mean").item()
            avg_info_nce = self.accelerator.reduce(total_info_nce / denom, reduction="mean").item()
            if efficiency:
                efficiency.finish()

            if self.config["use_swanlab"] and self.accelerator.is_main_process:
                swanlab_log(
                    {
                        "Loss/epoch_loss": avg_loss,
                        "Loss/decode_loss": avg_decode,
                        "Loss/ranking_loss": avg_ranking,
                        "Loss/info_nce_loss": avg_info_nce,
                        "lr/epoch": scheduler.get_last_lr()[0],
                    },
                    step=epoch + 1,
                )

            train_time = time.time() - train_start_time
            self.log(
                f"[Epoch {epoch + 1}] Train Loss: {avg_loss:.8f} "
                f"decode: {avg_decode:.8f} ranking: {avg_ranking:.8f} "
                f"info_nce: {avg_info_nce:.8f}" + ("" if efficiency else f" Train Time: {train_time:.2f}s")
            )

            if (epoch + 1) % self.config["eval_interval"] == 0:
                eval_start_time = time.time()
                all_results = self.evaluate(val_dataloader, split="val")
                if efficiency:
                    efficiency.log_epoch(self.log, epoch + 1)
                eval_time = time.time() - eval_start_time
                if self.accelerator.is_main_process:
                    for key in all_results:
                        if self.config["use_swanlab"]:
                            swanlab_log({f"Val_Metric/{key}": all_results[key]}, step=epoch + 1)
                        print(f"{Colors.GREEN}{key}: {Colors.MAGENTA}{all_results[key]:.5f}{Colors.RESET} ", end="")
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
                if self.config["patience"] is not None and epoch + 1 - best_epoch >= self.config["patience"]:
                    self.log(f"Early stopping at epoch {epoch + 1}")
                    break
            elif efficiency:
                efficiency.log_epoch(self.log, epoch + 1)
        self.log(f"Best epoch: {best_epoch}, Best val score: {best_val_score}")
        if efficiency:
            efficiency.best_epoch = best_epoch
        return best_epoch, best_val_score

    @measure_evaluation
    def evaluate(self, dataloader, split="test"):
        self.model.eval()
        val_progress_bar = tqdm(
            dataloader,
            total=len(dataloader),
            desc=f"{Colors.CYAN}Eval{Colors.RESET} - {Colors.YELLOW}{split}{Colors.RESET}",
            disable=not self.accelerator.is_main_process,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}",
        )
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        beam_size = max(int(self.config.get("eval_beam_size", 0)), self.evaluator.maxk)
        all_preds_list = []
        all_labels_list = []
        for batch in val_progress_bar:
            with torch.no_grad():
                preds = predict_batch(self, dataloader, unwrapped_model.generate, batch, n_return_sequences=beam_size)
                preds, labels = self.accelerator.gather_for_metrics((preds, batch["labels"]))
                all_preds_list.append(preds)
                all_labels_list.append(labels)
        global_preds = torch.cat(all_preds_list, dim=0)
        global_labels = torch.cat(all_labels_list, dim=0)
        del all_preds_list, all_labels_list
        results = self.evaluator.calculate_metrics(global_preds, global_labels)

        output_results = OrderedDict()
        for metric in self.config["metrics"]:
            for k in self.config["topk"]:
                key = f"{metric}@{k}"
                output_results[key] = results[key].detach().mean().item() if key in results else 0.0
        self.accelerator.wait_for_everyone()
        return output_results

    def end(self):
        self.accelerator.end_training()

    def log(self, message, level="info"):
        return log(message, self.config["accelerator"], self.logger, level=level)
