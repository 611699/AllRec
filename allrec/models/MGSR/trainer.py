"""MGSR's Adam/ReduceLROnPlateau training loop on the AllRec scaffold."""

from __future__ import annotations

import time

import torch
from tqdm import tqdm

from allrec.efficiency import get_monitor
from allrec.trainer import Trainer
from allrec.utils import Colors


class MGSR_Trainer(Trainer):
    def fit(self, train_dataloader, val_dataloader):
        if len(train_dataloader) == 0:
            raise ValueError("MGSR training dataloader is empty.")
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(self.config["lr"]),
            weight_decay=float(self.config["weight_decay"]),
        )
        self.model, optimizer, train_dataloader, val_dataloader = self.accelerator.prepare(
            self.model, optimizer, train_dataloader, val_dataloader
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(self.config["lr_decay_factor"]),
            patience=int(self.config["lr_decay_patience"]),
            min_lr=float(self.config["min_lr"]),
        )
        epochs = int(self.config["epochs"])
        self.log(
            f"[MGSR] Adam training: epochs={epochs}, lr={self.config['lr']}, "
            f"contrastive_weight={self.config['contrastive_loss_weight']}"
        )
        best_epoch = 0
        best_score = -1.0
        global_step = 0
        efficiency = get_monitor(self)

        for epoch in range(epochs):
            if efficiency:
                efficiency.start("train")
            start_time = time.time()
            self.model.train()
            totals = {
                "loss": torch.zeros((), device=self.accelerator.device),
                "retrieval": torch.zeros((), device=self.accelerator.device),
                "contrastive": torch.zeros((), device=self.accelerator.device),
            }
            progress = tqdm(
                train_dataloader,
                total=len(train_dataloader),
                desc=(
                    f"{Colors.CYAN}Training{Colors.RESET} "
                    f"{Colors.YELLOW}[Epoch {epoch + 1:>3}{Colors.RESET}]"
                ),
                disable=not self.accelerator.is_main_process,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}",
            )
            for batch in progress:
                optimizer.zero_grad()
                output = self.model(batch, training_step=global_step)
                self.accelerator.backward(output.loss)
                if self.config["max_grad_norm"] is not None:
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(), float(self.config["max_grad_norm"])
                    )
                optimizer.step()
                totals["loss"] += output.loss.detach()
                totals["retrieval"] += output.retrieval_loss.detach()
                totals["contrastive"] += output.contrastive_loss.detach()
                global_step += 1

            averages = {
                name: self.accelerator.reduce(
                    value / len(train_dataloader), reduction="mean"
                ).item()
                for name, value in totals.items()
            }
            if efficiency:
                efficiency.finish()
            message = (
                f"[Epoch {epoch + 1}] Train Loss: {averages['loss']:.8f}, "
                f"Retrieval: {averages['retrieval']:.8f}, "
                f"Contrastive: {averages['contrastive']:.8f}, "
                f"LR: {optimizer.param_groups[0]['lr']:.8g}"
            )
            if not efficiency:
                message += f", Train Time: {time.time() - start_time:.2f}s"
            self.log(message)

            if (epoch + 1) % int(self.config["eval_interval"]) != 0:
                if efficiency:
                    efficiency.log_epoch(self.log, epoch + 1)
                continue
            eval_start = time.time()
            results = self.evaluate(val_dataloader, split="val")
            if efficiency:
                efficiency.log_epoch(self.log, epoch + 1)
            score = results[self.config["val_metric"]]
            scheduler.step(score)
            if self.accelerator.is_main_process:
                rendered = " ".join(
                    f"{key}: {value:.5f}" for key, value in results.items()
                )
                print(rendered)
                message = f"[Epoch {epoch + 1}] Val Results: {results}"
                if not efficiency:
                    message += f", Val Time: {time.time() - eval_start:.2f}s"
                self.log(message)
            if score > best_score:
                best_score = score
                best_epoch = epoch + 1
                if self.accelerator.is_main_process:
                    model = self.accelerator.unwrap_model(self.model)
                    torch.save(model.state_dict(), self.saved_model_ckpt)
                    self.log(
                        f"[Epoch {epoch + 1}] Saved model checkpoint to "
                        f"{self.saved_model_ckpt}"
                    )
            patience = self.config["patience"]
            if patience is not None and epoch + 1 - best_epoch >= int(patience):
                self.log(f"Early stopping at epoch {epoch + 1}")
                break

        self.log(f"Best epoch: {best_epoch}, Best val score: {best_score}")
        if efficiency:
            efficiency.best_epoch = best_epoch
        return best_epoch, best_score
