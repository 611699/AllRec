import os
import time
from collections import OrderedDict
from logging import getLogger

import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm
from swanlab import log as swanlab_log
from transformers.optimization import get_scheduler

from allrec.efficiency import get_monitor, measure_evaluation, predict_batch
from allrec.evaluator import Evaluator
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer
from allrec.utils import Colors, get_file_name, log


class S3Rec_Trainer:
    """
    S3Rec trainer with two stages:
    - official-style self-supervised pre-training
    - causal fine-tuning with full-sort evaluation from the current framework
    """

    def __init__(self, config: dict, model: AbstractModel, tokenizer: AbstractTokenizer):
        self.config = config
        self.model = model
        self.accelerator = config["accelerator"]
        self.evaluator = Evaluator(config, tokenizer)
        self.logger = getLogger()

        checkpoint_root = os.path.join(
            self.config["ckpt_dir"], self.config["model"], get_file_name(self.config)
        )
        self.saved_model_ckpt = os.path.join(checkpoint_root, "finetune", "best.pth")
        os.makedirs(os.path.dirname(self.saved_model_ckpt), exist_ok=True)
        self.pretrain_ckpt = os.path.join(checkpoint_root, "pretrain", "final.pth")
        self.eval_seen_items = self._build_eval_seen_items()

    def _build_eval_seen_items(self) -> dict[str, dict[int, set[int]]]:
        dataset = self.model.dataset
        eval_seen_items = {"val": {}, "test": {}}
        for user, item_seq in dataset.all_item_seqs.items():
            user_id = dataset.user2id[user]
            item_ids = [dataset.item2id[item] for item in item_seq]
            eval_seen_items["val"][user_id] = set(item_ids[:-2]) if len(item_ids) > 2 else set()
            eval_seen_items["test"][user_id] = set(item_ids[:-1]) if len(item_ids) > 1 else set()
        return eval_seen_items

    def pretrain(self, pretrain_dataloader):
        if int(self.config.get("pretrain_epochs", 0)) <= 0:
            return

        total_n_steps = max(len(pretrain_dataloader) * int(self.config["pretrain_epochs"]), 1)
        warmup_steps = int(self.config.get("warmup_rate", 0.0) * total_n_steps)
        self.log(
            f"Pretrain total steps (per device): {total_n_steps}, warmup_steps: {warmup_steps}"
        )

        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config["lr"],
            betas=(
                self.config.get("adam_beta1", 0.9),
                self.config.get("adam_beta2", 0.999),
            ),
            weight_decay=self.config["weight_decay"],
        )
        scheduler = get_scheduler(
            name="cosine",
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_n_steps,
        )

        self.model, optimizer, scheduler, pretrain_dataloader = self.accelerator.prepare(
            self.model,
            optimizer,
            scheduler,
            pretrain_dataloader,
        )

        efficiency = get_monitor(self)
        for epoch in range(int(self.config["pretrain_epochs"])):
            if efficiency:
                efficiency.stage = 'Pretrain'
                efficiency.start("train")
            self.model.train()
            epoch_start = time.time()
            aap_loss_sum = torch.tensor(0.0, device=self.accelerator.device)
            mip_loss_sum = torch.tensor(0.0, device=self.accelerator.device)
            map_loss_sum = torch.tensor(0.0, device=self.accelerator.device)
            sp_loss_sum = torch.tensor(0.0, device=self.accelerator.device)

            progress_bar = tqdm(
                pretrain_dataloader,
                total=len(pretrain_dataloader),
                desc=f"{Colors.CYAN}Pretrain{Colors.RESET} {Colors.YELLOW}[Epoch {epoch + 1:>3}{Colors.RESET}]",
                disable=not self.accelerator.is_main_process,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{postfix}]",
            )

            for batch in progress_bar:
                optimizer.zero_grad()
                aap_loss, mip_loss, map_loss, sp_loss = self.model.pretrain_step(batch)
                joint_loss = (
                    self.config["aap_weight"] * aap_loss
                    + self.config["mip_weight"] * mip_loss
                    + self.config["map_weight"] * map_loss
                    + self.config["sp_weight"] * sp_loss
                )
                self.accelerator.backward(joint_loss)
                if self.config["max_grad_norm"] is not None:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), self.config["max_grad_norm"])
                optimizer.step()
                scheduler.step()

                aap_loss_sum += aap_loss.detach()
                mip_loss_sum += mip_loss.detach()
                map_loss_sum += map_loss.detach()
                sp_loss_sum += sp_loss.detach()

            denom = max(len(pretrain_dataloader) * int(self.config["pretrain_batch_size"]), 1)
            stats = {
                "aap_loss_avg": self.accelerator.reduce(aap_loss_sum / denom, reduction="mean").item(),
                "mip_loss_avg": self.accelerator.reduce(mip_loss_sum / denom, reduction="mean").item(),
                "map_loss_avg": self.accelerator.reduce(map_loss_sum / denom, reduction="mean").item(),
                "sp_loss_avg": self.accelerator.reduce(sp_loss_sum / denom, reduction="mean").item(),
            }
            if efficiency:
                efficiency.finish()
                efficiency.log_epoch(self.log, epoch + 1)
            elapsed = time.time() - epoch_start
            self.log(f"[Pretrain Epoch {epoch + 1}] {stats}" + ("" if efficiency else f", Time: {elapsed:.2f}s"))

            if self.config["use_swanlab"] and self.accelerator.is_main_process:
                swanlab_log(
                    {
                        "Pretrain/aap_loss_avg": stats["aap_loss_avg"],
                        "Pretrain/mip_loss_avg": stats["mip_loss_avg"],
                        "Pretrain/map_loss_avg": stats["map_loss_avg"],
                        "Pretrain/sp_loss_avg": stats["sp_loss_avg"],
                    },
                    step=epoch + 1,
                )

        self.accelerator.wait_for_everyone()
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        if self.accelerator.is_main_process and self.config.get("save_pretrain_ckpt", True):
            os.makedirs(os.path.dirname(self.pretrain_ckpt), exist_ok=True)
            torch.save(unwrapped_model.state_dict(), self.pretrain_ckpt)
            self.log(f"Saved pretrain checkpoint to {self.pretrain_ckpt}")
        self.model = unwrapped_model

    def fit(self, train_dataloader, val_dataloader):
        total_n_steps = max(len(train_dataloader) * int(self.config["epochs"]), 1)
        warmup_steps = int(self.config.get("warmup_rate", 0.0) * total_n_steps)
        self.log(
            f"Finetune total steps (per device): {total_n_steps}, warmup_steps: {warmup_steps}"
        )

        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config["lr"],
            betas=(
                self.config.get("adam_beta1", 0.9),
                self.config.get("adam_beta2", 0.999),
            ),
            weight_decay=self.config["weight_decay"],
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
        self.log(
            f"n_epochs: {self.config['epochs']}, rank: {self.accelerator.process_index}, "
            f"num_processes: {self.accelerator.num_processes}, len(train_dataloader): {len(train_dataloader)}"
        )

        best_epoch = 0
        best_val_score = -1.0

        efficiency = get_monitor(self)
        for epoch in range(int(self.config["epochs"])):
            if efficiency:
                efficiency.stage = "Finetune"
                efficiency.start("train")
            train_start_time = time.time()
            self.model.train()
            total_loss = torch.tensor(0.0, device=self.accelerator.device)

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
                    self.accelerator.clip_grad_norm_(self.model.parameters(), self.config["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                total_loss += loss.detach()

            avg_loss = self.accelerator.reduce(total_loss / len(train_dataloader), reduction="mean").item()
            if efficiency:
                efficiency.finish()
            train_time = time.time() - train_start_time
            self.log(f"[Epoch {epoch + 1}] Train Loss: {avg_loss:.8f}" + ("" if efficiency else f" Train Time: {train_time:.2f}s"))

            if self.config["use_swanlab"] and self.accelerator.is_main_process:
                swanlab_log({"Loss/epoch_loss": avg_loss}, step=epoch + 1)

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

    def _predict_full_sort(self, batch: dict, split: str) -> torch.Tensor:
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        outputs = unwrapped_model.forward(batch, return_loss=False)
        final_states = outputs.final_states
        states = final_states.gather(
            dim=1,
            index=(batch["seq_lens"] - 1).view(-1, 1, 1).expand(-1, 1, unwrapped_model.hidden_size),
        ).squeeze(1)

        item_embs = unwrapped_model.item_embeddings.weight[1 : unwrapped_model.real_item_upper_bound]
        item_logits = torch.matmul(states, item_embs.transpose(0, 1))

        if split in self.eval_seen_items and "user_id" in batch:
            item_logits = item_logits.clone()
            user_ids = batch["user_id"].detach().cpu().tolist()
            for row_idx, user_id in enumerate(user_ids):
                seen_items = self.eval_seen_items[split].get(int(user_id), set())
                seen_indices = [
                    item_id - 1
                    for item_id in seen_items
                    if 1 <= item_id < unwrapped_model.real_item_upper_bound
                ]
                if not seen_indices:
                    continue
                seen_indices = torch.tensor(
                    seen_indices,
                    dtype=torch.long,
                    device=item_logits.device,
                )
                item_logits[row_idx, seen_indices] = 0.0

        return item_logits.topk(self.evaluator.maxk, dim=-1).indices + 1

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
        all_preds_list = []
        all_labels_list = []
        for batch in val_progress_bar:
            with torch.no_grad():
                preds = predict_batch(self, dataloader, self._predict_full_sort, batch, split=split)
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
