import os
import time
from collections import OrderedDict
from logging import getLogger

import numpy as np
import torch
from tqdm import tqdm
from torch.optim import AdamW
from transformers.optimization import get_scheduler

from allrec.efficiency import get_monitor, measure_evaluation, predict_batch
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer
from allrec.utils import Colors, get_file_name, get_total_steps, log


class LLaDARec_Trainer:
    def __init__(self, config: dict, model: AbstractModel, tokenizer: AbstractTokenizer):
        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        self.accelerator = config["accelerator"]
        self.logger = getLogger()
        self.eval_protocol = self._normalize_eval_protocol(config.get("eval_protocol", "official"))
        self.topk = [int(k) for k in config["topk"]]
        self.val_topk = [int(k) for k in config.get("val_topk", config["topk"])]
        self.maxk = max(self.topk)
        self.maxk_eval = max(self.val_topk)

        self.saved_model_ckpt = os.path.join(
            self.config["ckpt_dir"],
            self.config["model"],
            get_file_name(self.config, suffix=".pth"),
        )
        os.makedirs(os.path.dirname(self.saved_model_ckpt), exist_ok=True)
        self.log(f"[Trainer] evaluation protocol: {self.eval_protocol}")

    @staticmethod
    def _normalize_eval_protocol(eval_protocol: str) -> str:
        protocol = str(eval_protocol).strip().lower()
        if protocol in {"official", "official_semantic_id", "semantic_id"}:
            return "official"
        if protocol in {"allrec", "allrec_item_id", "item_id"}:
            return "allrec_item_id"
        raise ValueError(
            "Unsupported eval_protocol={!r}. Expected one of: "
            "'official', 'official_semantic_id', 'semantic_id', "
            "'allrec_item_id', 'allrec', 'item_id'.".format(eval_protocol)
        )

    def _topk_list_for_split(self, split: str) -> list[int]:
        return self.val_topk if split == "val" else self.topk

    def _maxk_for_split(self, split: str) -> int:
        return self.maxk_eval if split == "val" else self.maxk

    @staticmethod
    def _first_match_pos_index(matches: torch.Tensor) -> torch.Tensor:
        pos_index = torch.zeros_like(matches, dtype=torch.bool)
        has_match = matches.any(dim=1)
        if has_match.any():
            first_match_idx = matches.to(dtype=torch.int64).argmax(dim=1)
            row_idx = torch.arange(matches.size(0), device=matches.device)
            pos_index[row_idx[has_match], first_match_idx[has_match]] = True
        return pos_index

    def _semantic_pos_index(self, preds: torch.Tensor, labels: torch.Tensor, split: str) -> torch.Tensor:
        expected_topk = self._maxk_for_split(split)
        if preds.dim() != 3:
            raise ValueError(f"Official semantic evaluation expects preds with shape [B, K, n_digit], got {preds.shape}.")
        if labels.dim() != 2:
            raise ValueError(f"Official semantic evaluation expects labels with shape [B, n_digit], got {labels.shape}.")
        if preds.shape[1] != expected_topk:
            raise ValueError(f"preds.shape[1]={preds.shape[1]} does not match expected top-k={expected_topk} for split={split}.")
        matches = preds.eq(labels.unsqueeze(1)).all(dim=-1)
        return self._first_match_pos_index(matches)

    def _item_pos_index(self, preds: torch.Tensor, labels: torch.Tensor, split: str) -> torch.Tensor:
        expected_topk = self._maxk_for_split(split)
        if preds.dim() != 2:
            raise ValueError(f"Item-id evaluation expects preds with shape [B, K], got {preds.shape}.")
        if labels.dim() == 1:
            labels = labels.unsqueeze(1)
        if labels.dim() != 2:
            raise ValueError(f"Item-id evaluation expects labels with shape [B, 1], got {labels.shape}.")
        if preds.shape[1] != expected_topk:
            raise ValueError(f"preds.shape[1]={preds.shape[1]} does not match expected top-k={expected_topk} for split={split}.")
        matches = preds.eq(labels)
        return self._first_match_pos_index(matches)

    @staticmethod
    def _recall_at_k(pos_index: torch.Tensor, k: int) -> torch.Tensor:
        return pos_index[:, :k].sum(dim=1).float()

    @staticmethod
    def _ndcg_at_k(pos_index: torch.Tensor, k: int) -> torch.Tensor:
        ranks = torch.arange(1, pos_index.shape[-1] + 1, device=pos_index.device)
        dcg = 1.0 / torch.log2(ranks + 1)
        dcg = torch.where(pos_index, dcg, 0.0)
        return dcg[:, :k].sum(dim=1).float()

    def _metrics_from_pos_index(self, pos_index: torch.Tensor, split: str) -> dict[str, torch.Tensor]:
        results = {}
        for metric in self.config["metrics"]:
            for k in self._topk_list_for_split(split):
                key = f"{metric}@{k}"
                if metric == "recall":
                    results[key] = self._recall_at_k(pos_index, k)
                elif metric == "ndcg":
                    results[key] = self._ndcg_at_k(pos_index, k)
                else:
                    raise ValueError(f"Unsupported metric: {metric}")
        return results

    def fit(self, train_dataloader, val_dataloader):
        total_n_steps = get_total_steps(self.config, train_dataloader)
        if total_n_steps == 0:
            self.log("No training steps needed.")
            return None, None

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
            total_his_mask_loss = torch.tensor(0.0, device=self.accelerator.device)
            total_target_mask_loss = torch.tensor(0.0, device=self.accelerator.device)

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
                    self.accelerator.clip_grad_norm_(self.model.parameters(), float(self.config["max_grad_norm"]))

                optimizer.step()
                scheduler.step()

                total_loss += loss.detach()
                total_his_mask_loss += outputs.his_mask_loss.detach()
                total_target_mask_loss += outputs.target_mask_loss.detach()

            local_avg_loss = total_loss / len(train_dataloader)
            local_avg_his_loss = total_his_mask_loss / len(train_dataloader)
            local_avg_target_loss = total_target_mask_loss / len(train_dataloader)

            avg_loss = self.accelerator.reduce(local_avg_loss, reduction="mean").item()
            avg_his_loss = self.accelerator.reduce(local_avg_his_loss, reduction="mean").item()
            avg_target_loss = self.accelerator.reduce(local_avg_target_loss, reduction="mean").item()
            if efficiency:
                efficiency.finish()
            train_time = time.time() - train_start_time

            self.log(
                f"[Epoch {epoch + 1}] Train Loss: {avg_loss:.6f} "
                f"His_Mask Loss: {avg_his_loss:.6f} "
                f"Target_Mask Loss: {avg_target_loss:.6f}"
                + ("" if efficiency else f" Train Time: {train_time:.2f}s")
            )

            if (epoch + 1) % eval_interval != 0:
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
        progress_bar = tqdm(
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
        max_return_sequences = self._maxk_for_split(split)
        for batch in progress_bar:
            with torch.no_grad():
                batch["split"] = split
                preds, diagnostics = predict_batch(self, dataloader, unwrapped_model.generate,
                    batch,
                    n_return_sequences=max_return_sequences,
                    return_diagnostics=True,
                )
                labels = batch["labels"].long()
                if self.eval_protocol == "official":
                    labels = unwrapped_model.item_id_to_tokens[labels.view(-1)].reshape(labels.shape[0], -1)
                    preds, labels = self.accelerator.gather_for_metrics((preds, labels))
                else:
                    preds, labels, counts = self.accelerator.gather_for_metrics(
                        (preds, labels, diagnostics["per_sample_counts"])
                    )
                    candidate_totals += counts.sum(dim=0)
                all_preds_list.append(preds)
                all_labels_list.append(labels)

        global_preds = torch.cat(all_preds_list, dim=0)
        global_labels = torch.cat(all_labels_list, dim=0)
        del all_preds_list, all_labels_list

        if self.eval_protocol == "official":
            pos_index = self._semantic_pos_index(global_preds, global_labels, split)
        else:
            pos_index = self._item_pos_index(global_preds, global_labels, split)
        results = self._metrics_from_pos_index(pos_index, split)

        output_results = OrderedDict()
        for metric in self.config["metrics"]:
            for k in self._topk_list_for_split(split):
                key = f"{metric}@{k}"
                output_results[key] = results[key].detach().mean().item()

        if self.eval_protocol != "official":
            global_duplicate_count, global_invalid_count, global_candidate_count = candidate_totals.tolist()
            if global_candidate_count > 0:
                output_results[f"raw_duplicate_rate@{max_return_sequences}"] = (
                    global_duplicate_count / global_candidate_count
                )
                output_results[f"raw_invalid_rate@{max_return_sequences}"] = (
                    global_invalid_count / global_candidate_count
                )
            else:
                output_results[f"raw_duplicate_rate@{max_return_sequences}"] = 0.0
                output_results[f"raw_invalid_rate@{max_return_sequences}"] = 0.0

        self.accelerator.wait_for_everyone()
        return output_results

    def end(self):
        self.accelerator.end_training()

    def log(self, message, level: str = "info"):
        return log(message, self.accelerator, self.logger, level=level)
